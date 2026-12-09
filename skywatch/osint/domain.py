"""Domain OSINT: DNS (over HTTPS), RDAP registration, certificate transparency, hosting networks.

Privacy rule: RDAP contact data for people is never returned. We keep the registrar,
dates, statuses, nameservers and DNSSEC, and a registrant *organisation* name only when
the record says it is an organisation. Names, emails, phones and addresses are redacted.
"""

from __future__ import annotations

import datetime as dt
import json
import re
import time
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from typing import Any
from urllib.parse import quote

from .fetch import FetchBlocked, SafeFetcher

DOH = "https://cloudflare-dns.com/dns-query"
IANA_DNS_BOOTSTRAP = "https://data.iana.org/rdap/dns.json"
RR_TYPES = {"A": 1, "AAAA": 28, "CNAME": 5, "MX": 15, "NS": 2, "TXT": 16, "CAA": 257, "SOA": 6}
_LABEL = re.compile(r"^(?!-)[a-z0-9-]{1,63}(?<!-)$")


def normalize_domain(name: str) -> str:
    """Lower-case, strip scheme/path/port, IDNA-encode, validate. Raises ValueError."""
    n = name.strip().lower()
    n = re.sub(r"^[a-z][a-z0-9+.-]*://", "", n).split("/")[0].split("?")[0].split("#")[0]
    n = n.rsplit("@", 1)[-1].split(":")[0].rstrip(".")
    try:
        n = n.encode("idna").decode("ascii")
    except UnicodeError as e:
        raise ValueError(f"invalid domain: {e}") from None
    labels = n.split(".")
    if len(labels) < 2 or len(n) > 253 or not all(_LABEL.match(x) for x in labels) or labels[-1].isdigit():
        raise ValueError(f"invalid domain '{name}'")
    return n


def _json(f: SafeFetcher, url: str, accept: str = "application/json") -> Any:
    r = f.get(url, accept=accept)
    if r.status != 200:
        err = r.chain[-1].error if r.chain else None
        raise LookupError(f"HTTP {r.status} from {url.split('?')[0]}" + (f" ({err})" if err else ""))
    return json.loads(r.body)


def dns_records(domain: str, f: SafeFetcher, types: tuple[str, ...] = ("A", "AAAA", "CNAME", "MX", "NS", "TXT", "CAA")) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for t in types:
        j = _json(f, f"{DOH}?name={quote(domain)}&type={t}", "application/dns-json")
        status = j.get("Status")
        out[t] = [a["data"] for a in j.get("Answer", []) if a.get("type") == RR_TYPES[t]] if status == 0 else []
        if status == 3:  # NXDOMAIN
            out["_nxdomain"] = True
            break
    return out


@lru_cache(maxsize=1)
def _bootstrap_cached(raw: str) -> dict[str, str]:
    table: dict[str, str] = {}
    for tlds, urls in json.loads(raw)["services"]:
        base = next((u for u in urls if u.startswith("https://")), urls[0])
        for t in tlds:
            table[t.lower()] = base if base.endswith("/") else base + "/"
    return table


def rdap_base(domain: str, f: SafeFetcher) -> str | None:
    r = f.get(IANA_DNS_BOOTSTRAP)
    if r.status != 200:
        raise LookupError("IANA RDAP bootstrap unavailable")
    table = _bootstrap_cached(r.body.decode())
    labels = domain.split(".")
    for i in range(len(labels) - 1):  # longest matching suffix
        base = table.get(".".join(labels[i + 1:]))
        if base:
            return base
    return None


def _vcard(entity: dict[str, Any]) -> dict[str, str]:
    out: dict[str, str] = {}
    for prop in (entity.get("vcardArray") or [None, []])[1]:
        if len(prop) >= 4 and isinstance(prop[3], str):
            out[prop[0]] = prop[3]
    return out


def _events(obj: dict[str, Any]) -> dict[str, str]:
    return {e.get("eventAction", "?"): e.get("eventDate", "") for e in obj.get("events", [])}


def parse_rdap_domain(d: dict[str, Any]) -> dict[str, Any]:
    registrar, registrant_org, contacts = None, None, []
    for e in d.get("entities", []):
        roles = e.get("roles", [])
        vc = _vcard(e)
        if "registrar" in roles:
            iana = next((p.get("identifier") for p in e.get("publicIds", []) if "IANA" in p.get("type", "")), None)
            registrar = {"name": vc.get("fn"), "iana_id": iana}
        elif "registrant" in roles and vc.get("kind") == "org" and vc.get("fn") and "redact" not in vc.get("fn", "").lower():
            registrant_org = vc.get("fn")
        else:
            contacts.append({"roles": roles, "data": "redacted (personal data is never returned)"})
    ev = _events(d)
    return {
        "domain": (d.get("ldhName") or "").lower(), "status": d.get("status", []), "registrar": registrar,
        "registrant_organization": registrant_org, "contacts": contacts,
        "registered": ev.get("registration"), "expires": ev.get("expiration"), "last_changed": ev.get("last changed"),
        "nameservers": sorted((n.get("ldhName") or "").lower() for n in d.get("nameservers", [])),
        "dnssec": bool((d.get("secureDNS") or {}).get("delegationSigned")),
    }


def rdap_domain(domain: str, f: SafeFetcher) -> dict[str, Any]:
    base = rdap_base(domain, f)
    if not base:
        return {"available": False, "reason": "no RDAP service for this TLD"}
    # query the registrable name (registries answer for e.g. example.co.uk, not www.example.co.uk)
    labels = domain.split(".")
    last_err = None
    for i in range(len(labels) - 1):
        name = ".".join(labels[i:])
        try:
            return {"available": True, "queried": name, **parse_rdap_domain(_json(f, f"{base}domain/{quote(name)}", "application/rdap+json"))}
        except LookupError as e:
            last_err = e
    return {"available": False, "reason": str(last_err)}


def ct_subdomains(domain: str, f: SafeFetcher, limit: int = 200, retry_wait_s: float = 3.0) -> dict[str, Any]:
    """Hostnames seen in public certificate-transparency logs (crt.sh)."""
    # unexpired certificates only: keeps responses small enough for large domains
    slow = f.with_timeout(max(f.timeout_s, 45.0))
    url = f"https://crt.sh/?q={quote('%.' + domain)}&output=json&exclude=expired"
    try:
        rows = _json(slow, url)
    except LookupError:  # crt.sh intermittently returns 404/5xx under load: one retry
        time.sleep(retry_wait_s)
        rows = _json(slow, url)
    names: set[str] = set()
    issuers: dict[str, int] = {}
    first, last = None, None
    for r in rows:
        for n in str(r.get("name_value", "")).lower().split("\n"):
            n = n.strip().lstrip("*.")
            if n and "@" not in n and (n == domain or n.endswith("." + domain)):
                names.add(n)
        iss = re.search(r"O=([^,]+)", r.get("issuer_name", ""))
        if iss:
            issuers[iss.group(1).strip('"')] = issuers.get(iss.group(1).strip('"'), 0) + 1
        nb = r.get("not_before")
        if nb:
            first = nb if first is None or nb < first else first
            last = nb if last is None or nb > last else last
    return {"certificates": len(rows), "hostnames": sorted(names)[:limit], "hostname_count": len(names),
            "issuers": dict(sorted(issuers.items(), key=lambda x: -x[1])[:8]), "first_seen": first, "last_seen": last}


def ip_network(ip: str, f: SafeFetcher) -> dict[str, Any]:
    d = _json(f, f"https://rdap.org/ip/{quote(ip, safe=':')}", "application/rdap+json")  # ':' is valid in the path
    org = next((_vcard(e).get("fn") for e in d.get("entities", []) if {"registrant", "administrative"} & set(e.get("roles", []))
                and _vcard(e).get("kind") == "org"), None)
    return {"ip": ip, "network": d.get("name"), "handle": d.get("handle"), "range": [d.get("startAddress"), d.get("endAddress")],
            "country": d.get("country"), "organization": org}


@dataclass
class DomainReport:
    domain: str
    registered_domain: str = ""
    dns: dict[str, Any] = field(default_factory=dict)
    rdap: dict[str, Any] = field(default_factory=dict)
    certificates: dict[str, Any] = field(default_factory=dict)
    hosting: list[dict[str, Any]] = field(default_factory=list)
    signals: list[str] = field(default_factory=list)
    errors: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def age_days(iso: str | None, now: dt.datetime | None = None) -> int | None:
    if not iso:
        return None
    try:
        t = dt.datetime.fromisoformat(iso.replace("Z", "+00:00"))
    except ValueError:
        return None
    if t.tzinfo is None:
        t = t.replace(tzinfo=dt.UTC)
    return ((now or dt.datetime.now(dt.UTC)) - t).days


def signals(rep: DomainReport, now: dt.datetime | None = None) -> list[str]:
    s = []
    age = age_days(rep.rdap.get("registered"), now)
    if age is not None and age < 30:
        s.append(f"newly registered ({age} days old): common for phishing and disinformation sites")
    exp = age_days(rep.rdap.get("expires"), now)
    if exp is not None and -exp < 60:
        s.append("expires within 60 days")
    if rep.dns.get("_nxdomain"):
        s.append("domain does not resolve (NXDOMAIN)")
    mx = rep.dns.get("apex_MX", rep.dns.get("MX"))
    if rep.dns and not mx and not rep.dns.get("_nxdomain") and "dns" not in rep.errors:
        s.append("no MX records on the registered domain (does not receive mail)")
    if any("clientHold" in x or "serverHold" in x for x in rep.rdap.get("status", [])):
        s.append("registry/registrar hold status (often abuse or non-payment)")
    if rep.rdap.get("available") and not rep.rdap.get("dnssec"):
        s.append("DNSSEC not enabled")
    first = rep.certificates.get("first_seen")
    if first and age is not None and (age_days(first, now) or 0) < 14:
        s.append("first certificate issued in the last 14 days")
    return s


def domain_report(name: str, f: SafeFetcher | None = None, with_ct: bool = True, now: dt.datetime | None = None) -> DomainReport:
    f = f or SafeFetcher()
    d = normalize_domain(name)
    rep = DomainReport(d)
    errs = (LookupError, FetchBlocked, ValueError, KeyError)
    for key, fn in (("rdap", lambda: rdap_domain(d, f)), ("dns", lambda: dns_records(d, f))):
        try:
            setattr(rep, key, fn())
        except errs as e:
            rep.errors[key] = f"{type(e).__name__}: {str(e)[:200]}"
    # certificate transparency and mail checks belong to the registered domain, not the exact host
    rep.registered_domain = rep.rdap.get("queried") or d
    if rep.registered_domain != d and "dns" not in rep.errors:
        try:
            rep.dns["apex_MX"] = dns_records(rep.registered_domain, f, ("MX",))["MX"]
        except errs as e:
            rep.errors["dns:apex"] = f"{type(e).__name__}: {str(e)[:200]}"
    if with_ct:
        try:
            rep.certificates = ct_subdomains(rep.registered_domain, f)
        except errs as e:
            rep.errors["certificates"] = f"{type(e).__name__}: {str(e)[:200]}"
    for ip in (rep.dns.get("A", []) + rep.dns.get("AAAA", []))[:4]:
        try:
            rep.hosting.append(ip_network(ip, f))
        except (LookupError, FetchBlocked, ValueError, KeyError) as e:
            rep.errors[f"hosting:{ip}"] = f"{type(e).__name__}: {str(e)[:200]}"
    rep.signals = signals(rep, now)
    return rep
