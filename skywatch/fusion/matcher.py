"""Probabilistic matching of acoustic events to ADS-B tracks.

For each candidate track we compute a log-likelihood from independent terms:

* time:     observed loudness peak vs. predicted peak (CPA emission + sound delay)
* range:    probability a source of that class is audible at the CPA range
* class:    acoustic class probabilities vs. class implied by ADS-B emitter category
* bearing:  (only for nodes that measure bearing) observed bearing vs. bearing to
            the aircraft at its *emission* position, not its current one

A null hypothesis "no ADS-B aircraft caused this" competes with every track.
The posterior of the null is the probability the event is unidentified. Every
result carries its full evidence breakdown, never a bare label.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from typing import Any

from ..geo import angle_diff_deg
from ..models import AIRCRAFT_CLASSES, AcousticEvent, Station, Track
from .doppler import NULL_LOG_RATIO_RANGE, ll_ratio, min_speed, predicted_ratio
from .sound_delay import approaches, effective_c, emission_time


@dataclass
class FusionParams:
    temp_c: float = 15.0
    sigma_clock_s: float = 1.0          # node timing uncertainty after NTP
    sigma_peak_base_s: float = 3.0      # loudness-peak picking uncertainty
    sigma_peak_per_km_s: float = 1.5    # distant passes have broad, flat peaks
    null_time_window_s: float = 120.0   # time density of an unexplained source
    null_prior: float = 0.25            # rate of unidentified sources relative to an audible ADS-B track
    unknown_threshold: float = 0.5      # p_unknown above this -> flag "unknown"
    noise_threshold: float = 0.45       # p_aircraft below this -> treat as noise...
    noise_override_posterior: float = 0.97  # ...unless one track explains it this well
    max_candidate_range_m: float = 30_000.0
    sound_delay_correction: bool = True  # False only for the ablation benchmark
    # wind along the sound path changes the delay (#7). Meteorological convention: direction the
    # wind blows FROM. Set from observed weather with `with_weather`; 0 m/s = still air.
    wind_speed_mps: float = 0.0
    wind_from_deg: float = 0.0
    # explain all events of a node together, with noise as a competing cause (fusion/association.py).
    # When on, noise is decided by the noise_* and match_noise_limit fields; noise_threshold, noise_override_posterior,
    # one_to_one and joint_weight only apply to the older one-event-at-a-time matcher.
    joint_association: bool = True
    noise_prior: float = 0.35            # rate of non-aircraft sounds relative to an audible ADS-B track
    noise_posterior: float = 0.45        # p(noise) above this -> noise
    # Naming an aircraft needs more certainty that it was one than asking a human to look. Chosen on dev
    # seeds of the simulator and of rendered audio (docs/evaluation.md), so it is not in benchmark.GRID.
    match_noise_limit: float = 0.2       # p(noise) above this -> never matched to an aircraft
    # temperature scaling of all log-likelihoods before normalising (eval/calibration.py, #13)
    temperature: float = 1.0
    one_to_one: bool = False             # Hungarian assignment (fusion/assignment.py, #8); superseded
    joint_weight: float = 0.0            # joint multi-node likelihood (fusion/joint.py, #9); 0 = per-node
    use_doppler: bool = False            # Doppler ratio term (fusion/doppler.py, #12); see docs/evaluation.md
    # range at which each class is heard 50% of the time, and logistic scale
    audible_r50_m: dict[str, float] = field(default_factory=lambda: {
        "jet": 12_000.0, "prop": 6_000.0, "helicopter": 7_000.0, "drone": 400.0})
    audible_scale_m: dict[str, float] = field(default_factory=lambda: {
        "jet": 2_500.0, "prop": 1_500.0, "helicopter": 1_500.0, "drone": 120.0})

    @property
    def c(self) -> float:
        return 331.3 * math.sqrt(1.0 + self.temp_c / 273.15)

    def c_along(self, source_bearing_deg: float | None) -> float:
        """Speed of sound from a source at ``source_bearing_deg`` (seen from the node) to the node."""
        return effective_c(self.temp_c, self.wind_speed_mps, self.wind_from_deg, source_bearing_deg)

    def with_weather(self, wx: dict[str, Any] | None) -> "FusionParams":
        """Copy with temperature and surface wind from a weather record (open-meteo / scenario)."""
        if not wx:
            return self
        p = dataclasses.replace(self)
        for k in ("temp_c", "wind_speed_mps", "wind_from_deg"):
            v = wx.get(k)
            if isinstance(v, (int, float)) and math.isfinite(v):
                setattr(p, k, float(v))
        return p

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "FusionParams":
        p = cls()
        for k, v in d.items():
            if hasattr(p, k):
                setattr(p, k, v)
        return p


@dataclass
class Candidate:
    icao24: str
    callsign: str
    expected_class: str | None
    dt_s: float
    sigma_t_s: float
    cpa_range_m: float
    sound_delay_s: float
    emit_lat: float | None
    emit_lon: float | None
    predicted_bearing_deg: float | None
    ll_time: float
    ll_range: float
    ll_class: float
    ll_bearing: float
    log_likelihood: float
    posterior: float = 0.0
    ll_doppler: float = 0.0
    predicted_doppler: float | None = None


@dataclass
class MatchResult:
    event_id: str
    node_id: str
    status: str                      # matched | unknown | noise
    confidence: float                # posterior of the chosen hypothesis
    p_unknown: float
    p_aircraft: float
    acoustic_class: str
    fused_class: str
    icao24: str | None
    callsign: str | None
    candidates: list[Candidate]
    null_log_likelihood: float
    notes: list[str] = field(default_factory=list)
    p_noise: float | None = None     # joint association only; p_unknown is then given "not noise"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d


def _log_norm(x: float, sigma: float) -> float:
    return -0.5 * (x / sigma) ** 2 - math.log(sigma * math.sqrt(2 * math.pi))


def audibility(range_m: float, cls: str | None, p: FusionParams) -> float:
    if cls is None:  # unknown category: average over aircraft classes
        return sum(audibility(range_m, c, p) for c in AIRCRAFT_CLASSES) / len(AIRCRAFT_CLASSES)
    r50, s = p.audible_r50_m[cls], p.audible_scale_m[cls]
    z = max(min((range_m - r50) / s, 50.0), -50.0)
    return 1.0 / (1.0 + math.exp(z))


def class_likelihood(ev: AcousticEvent, expected: str | None) -> float:
    if expected is None:
        return 0.05 + 0.95 * ev.p_aircraft / len(AIRCRAFT_CLASSES)
    return 0.05 + 0.95 * ev.class_probs.get(expected, 0.0)


NULL_CLASS_LIKELIHOOD = 0.25  # uninformed over the 4 aircraft classes


def score_candidate(ev: AcousticEvent, st: Station, tr: Track, p: FusionParams) -> Candidate | None:
    t_obs = ev.t_obs - st.clock_offset_s
    exp_cls = tr.expected_class
    best = None
    for a in approaches(tr, st, p.c, t_min=t_obs - 400.0, t_max=t_obs + 30.0):
        if a.range_m > p.max_candidate_range_m:
            continue
        # sound from the CPA position travels along (bearing to source + 180) to the node
        c_path = p.c_along(tr.bearing_from(a.t_cpa, st)) if p.wind_speed_mps else p.c
        dt = t_obs - (a.t_cpa + a.range_m / c_path if p.sound_delay_correction else a.t_cpa)
        sigma_t = math.hypot(p.sigma_clock_s, p.sigma_peak_base_s + p.sigma_peak_per_km_s * a.range_m / 1000.0)
        ll_time = _log_norm(dt, sigma_t)
        ll_range = math.log(max(audibility(a.range_m, exp_cls, p), 1e-6))
        if best is None or ll_time + ll_range > best[0]:   # the pass that explains this event best
            best = (ll_time + ll_range, a, c_path, dt, sigma_t, ll_time, ll_range)
    if best is None:
        return None
    _, cpa, c_path, dt, sigma_t, ll_time, ll_range = best
    ll_class = math.log(class_likelihood(ev, exp_cls))

    em = emission_time(tr, st, t_obs, c_path if p.sound_delay_correction else 1e12)
    emit_pos = tr.position_at(em.t_emit) if em else None
    pred_brg = tr.bearing_from(em.t_emit, st) if em else None
    ll_bearing = 0.0
    if ev.bearing_deg is not None and pred_brg is not None:
        d = angle_diff_deg(ev.bearing_deg, pred_brg)
        ll_bearing = _log_norm(d, ev.bearing_sigma_deg)
    ll_dop, pred_dop = 0.0, None
    if p.use_doppler and ev.doppler_ratio:
        pred_dop = predicted_ratio(tr, st, cpa.t_cpa, c_path)
        if pred_dop:
            ll_dop = ll_ratio(ev.doppler_ratio, pred_dop, ev.doppler_sigma)
    ll = ll_time + ll_range + ll_class + ll_bearing + ll_dop
    return Candidate(
        icao24=tr.icao24, callsign=tr.callsign, expected_class=exp_cls, dt_s=round(dt, 2),
        sigma_t_s=round(sigma_t, 2), cpa_range_m=round(cpa.range_m, 1),
        sound_delay_s=round(em.delay_s, 2) if em else round(cpa.range_m / c_path, 2),
        emit_lat=emit_pos[0] if emit_pos else None, emit_lon=emit_pos[1] if emit_pos else None,
        predicted_bearing_deg=round(pred_brg, 1) if pred_brg is not None else None,
        ll_time=round(ll_time, 3), ll_range=round(ll_range, 3), ll_class=round(ll_class, 3),
        ll_bearing=round(ll_bearing, 3), log_likelihood=ll, ll_doppler=round(ll_dop, 3),
        predicted_doppler=round(pred_dop, 4) if pred_dop else None)


def null_log_likelihood(ev: AcousticEvent, p: FusionParams) -> float:
    ll = -math.log(p.null_time_window_s) + math.log(NULL_CLASS_LIKELIHOOD)
    if ev.bearing_deg is not None:
        ll += -math.log(360.0)
    if p.use_doppler and ev.doppler_ratio:
        ll += -math.log(NULL_LOG_RATIO_RANGE)
    return ll


def score_event(ev: AcousticEvent, st: Station, tracks: Iterable[Track], p: FusionParams) -> list[Candidate]:
    """Geometry-dependent part: one Candidate per plausible track (expensive)."""
    t_obs = ev.t_obs - st.clock_offset_s
    cands = []
    for tr in tracks:
        if not tr.points or tr.t_end < t_obs - 500 or tr.t_start > t_obs + 60:
            continue
        c = score_candidate(ev, st, tr, p)
        if c is not None:
            cands.append(c)
    return cands


def decide(ev: AcousticEvent, cands: list[Candidate], p: FusionParams) -> MatchResult:
    """Decision part: posteriors and status from precomputed candidates (cheap).
    Re-running only this is what makes threshold replay in the dashboard instant."""
    cands = [dataclasses.replace(c) for c in cands]
    null_ll = null_log_likelihood(ev, p)
    # Rate formulation: each track contributes events at a rate proportional to its
    # audibility (already in ll_range); unidentified sources contribute at relative
    # rate null_prior. The prior is NOT split across candidates, so a crowded sky
    # does not make every event look unidentified.
    temp = p.temperature if p.temperature > 0 else 1.0
    logs = [c.log_likelihood / temp for c in cands]
    logs.append((math.log(p.null_prior) + null_ll) / temp)
    m = max(logs)
    z = sum(math.exp(x - m) for x in logs)
    for c, lw in zip(cands, logs):
        c.posterior = round(math.exp(lw - m) / z, 4)
    p_unknown = math.exp(logs[-1] - m) / z
    cands.sort(key=lambda c: c.posterior, reverse=True)
    best = cands[0] if cands else None

    notes: list[str] = []
    pa = ev.p_aircraft
    if pa < p.noise_threshold and (best is None or best.posterior < p.noise_override_posterior):
        status, conf = "noise", 1 - pa
        notes.append(f"acoustic aircraft probability {pa:.2f} below noise threshold {p.noise_threshold}")
    elif p_unknown >= p.unknown_threshold or best is None:
        status, conf = "unknown", p_unknown
    else:
        status, conf = "matched", best.posterior
    return finish(ev, cands, p, status, conf, p_unknown, null_ll, notes)


def finish(ev: AcousticEvent, cands: list[Candidate], p: FusionParams, status: str, conf: float, p_unknown: float,
           null_ll: float, notes: list[str], p_noise: float | None = None) -> MatchResult:
    """Build the result for a decided status. ``cands`` are sorted, best first."""
    if status == "unknown":
        notes.insert(0, "no ADS-B track explains this event well enough; queued for investigation")
        if ev.doppler_ratio:
            notes.append(f"Doppler ratio {ev.doppler_ratio:.3f}: source speed at least {min_speed(ev.doppler_ratio, p.c):.0f} m/s")
    pa = ev.p_aircraft
    acoustic_cls = max(AIRCRAFT_CLASSES, key=lambda c: ev.class_probs.get(c, 0.0)) if pa >= 0.5 else ev.top_class
    # "matched" is only ever chosen when a best candidate exists; make that explicit for the type checker
    matched = cands[0] if status == "matched" and cands else None
    fused = (matched.expected_class or acoustic_cls) if matched is not None else acoustic_cls
    if matched is not None and matched.expected_class and matched.expected_class != acoustic_cls:
        notes.append(f"acoustic class '{acoustic_cls}' disagrees with ADS-B category class '{matched.expected_class}'")
    return MatchResult(
        event_id=ev.event_id, node_id=ev.node_id, status=status, confidence=round(conf, 4),
        p_unknown=round(p_unknown, 4), p_aircraft=round(pa, 4), acoustic_class=acoustic_cls,
        fused_class=fused, icao24=matched.icao24 if matched is not None else None,
        callsign=matched.callsign if matched is not None else None, candidates=cands[:5],
        null_log_likelihood=round(null_ll, 3), notes=notes,
        p_noise=round(p_noise, 4) if p_noise is not None else None)


def match_event(ev: AcousticEvent, st: Station, tracks: Iterable[Track], p: FusionParams | None = None) -> MatchResult:
    p = p or FusionParams()
    return decide(ev, score_event(ev, st, tracks, p), p)
