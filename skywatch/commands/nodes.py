"""`skywatch nodes`: add sensor nodes, rotate or revoke their keys (see ingest/node_keys.py)."""

from __future__ import annotations

import argparse
import datetime as dt
import time
from pathlib import Path


def run(a: argparse.Namespace) -> int:
    from ..ingest.node_keys import NodeRegistry, RegistryError, key_fingerprint
    reg = NodeRegistry(Path(a.data_dir) / "keys" / "node_keys.json")
    try:
        if a.action == "list":
            nodes, now = reg.nodes(), time.time()
            if not nodes:
                print("no managed nodes (keys in $SKYWATCH_NODE_KEYS are not listed here)")
            for name, n in sorted(nodes.items()):
                pos = f"pinned to {n['lat']}, {n['lon']}" if n.get("lat") is not None else "position trusted on first use"
                print(f"{name}: {'REVOKED' if n['revoked'] else pos}")
                for k in n["keys"]:
                    if k["expires"] is None or k["expires"] > now:
                        until = "" if k["expires"] is None else " until " + dt.datetime.fromtimestamp(
                            k["expires"], dt.UTC).strftime("%Y-%m-%d %H:%M UTC")
                        print(f"  key {key_fingerprint(k['key'])} accepted{until}")
        elif a.action == "add":
            print(f"{a.node} key (shown once, enter it on the node): {reg.add(a.node, a.key, a.lat, a.lon)}")
        elif a.action == "rotate":
            key = reg.rotate(a.node, a.key, a.grace_hours * 3600)
            print(f"{a.node} new key (shown once, enter it on the node): {key}")
            print(f"the old key keeps working for {a.grace_hours:g} h" if a.grace_hours else "the old key stopped working")
        else:
            reg.revoke(a.node)
            print(f"{a.node} revoked; its events are refused from now on")
    except RegistryError as e:
        print(f"error: {e}")
        return 2
    return 0


def register(sub) -> None:
    from ..config import data_dir
    p = sub.add_parser("nodes", help="add sensor nodes, rotate or revoke their keys")
    act = p.add_subparsers(dest="action", required=True)
    for name, text in (("list", "show managed nodes (never prints keys)"), ("add", "register a node and create its key"),
                       ("rotate", "give a node a new key; the old one works for a grace period"),
                       ("revoke", "refuse a node from now on")):
        q = act.add_parser(name, help=text)
        q.add_argument("--data-dir", default=data_dir())
        if name != "list":
            q.add_argument("node")
        if name in ("add", "rotate"):
            q.add_argument("--key", help="use this key instead of a random one")
        if name == "add":
            q.add_argument("--lat", type=float, help="pin the position, so the first event cannot choose it")
            q.add_argument("--lon", type=float)
        if name == "rotate":
            q.add_argument("--grace-hours", type=float, default=24.0)
        q.set_defaults(fn=run)
