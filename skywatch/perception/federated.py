"""Federated learning prototype with trimmed-mean aggregation (#49).

Nodes keep their recordings. Each round, every node trains the shared linear probe
(perception/probe.py) on its own clips for a few local epochs, starting from the global
weights, and sends back only the weights. The server aggregates them.

Plain federated averaging trusts every node: one poisoned node (label flipping, or scaled
weights) can drag the shared model anywhere, and the threat model already lists nodes as
untrusted. Coordinate-wise trimmed mean drops the ``trim`` largest and smallest values of every
weight before averaging, so up to ``trim`` malicious nodes cannot move any coordinate outside the
range spanned by honest ones. ``simulate`` runs both aggregators side by side with optional
attackers so the difference is measured, not assumed.

What is shared: probe weights and feature standardisation only. Not audio, not features,
not labels. (Weights can still leak a little about local data; no differential privacy here.)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .probe import LinearProbe, report


@dataclass
class Client:
    node_id: str
    X: np.ndarray
    y: list[str]
    malicious: str | None = None      # None | "flip" (label flipping) | "scale" (boosted, sign-flipped update)


def trimmed_mean(stack: np.ndarray, trim: int) -> np.ndarray:
    """Coordinate-wise mean after dropping the ``trim`` lowest and highest values (axis 0 = clients)."""
    n = stack.shape[0]
    if trim <= 0 or n - 2 * trim < 1:
        return stack.mean(axis=0)
    s = np.sort(stack, axis=0)
    return s[trim:n - trim].mean(axis=0)


def local_update(global_p: LinearProbe, c: Client, epochs: int, rng: np.random.Generator) -> LinearProbe:
    p = LinearProbe(global_p.classes, global_p.kind, global_p.W.copy(), global_p.b.copy(), global_p.mu, global_p.sd)
    y = c.y
    if c.malicious == "flip":
        y = [p.classes[(p.classes.index(v) + 1) % len(p.classes)] for v in y]
    p.fit(c.X, y, epochs=epochs, standardise=False)
    if c.malicious == "scale":
        p.W = global_p.W - 10.0 * (p.W - global_p.W)
        p.b = global_p.b - 10.0 * (p.b - global_p.b)
    return p


def run_rounds(clients: list[Client], classes: list[str], kind: str, rounds: int = 15, local_epochs: int = 20,
               aggregator: str = "trimmed", trim: int = 1, seed: int = 0) -> LinearProbe:
    rng = np.random.default_rng(seed)
    allX = np.concatenate([c.X for c in clients])
    # standardisation from per-node summary statistics (means/variances are shared, never raw features)
    mu = allX.mean(axis=0)
    sd = allX.std(axis=0) + 1e-6
    g = LinearProbe.init(allX.shape[1], classes, kind)
    g.mu, g.sd = mu, sd
    for _ in range(rounds):
        ups = [local_update(g, c, local_epochs, rng) for c in clients]
        Ws, bs = np.stack([u.W for u in ups]), np.stack([u.b for u in ups])
        if aggregator == "trimmed":
            g.W, g.b = trimmed_mean(Ws, trim), trimmed_mean(bs, trim)
        else:
            g.W, g.b = Ws.mean(axis=0), bs.mean(axis=0)
    return g


def simulate(n_clients: int = 7, per_class: int = 12, attackers: int = 1, attack: str = "scale", seed: int = 0,
             rounds: int = 15) -> dict[str, Any]:
    """Synthetic clips split across nodes (each node hears a skewed class mix), then FedAvg vs trimmed mean."""
    from ..models import ALL_CLASSES
    from .probe import spectral_features, synthetic_clip
    rng = np.random.default_rng(seed)
    classes = list(ALL_CLASSES)
    clients = []
    for k in range(n_clients):
        favourite = classes[k % len(classes)]
        X, y = [], []
        for c in classes:
            for _ in range(per_class * (2 if c == favourite else 1)):
                X.append(spectral_features(synthetic_clip(c, rng), 16000))
                y.append(c)
        clients.append(Client(f"node-{k}", np.array(X), y, attack if k < attackers else None))
    test_X, test_y = [], []
    for c in classes:
        for _ in range(15):
            test_X.append(spectral_features(synthetic_clip(c, rng), 16000))
            test_y.append(c)
    TX = np.array(test_X)
    out: dict[str, Any] = {"clients": n_clients, "attackers": attackers, "attack": attack if attackers else None}
    for agg in ("fedavg", "trimmed"):
        g = run_rounds(clients, classes, "spectral", rounds=rounds, aggregator=agg, trim=max(1, attackers), seed=seed)
        out[agg] = report(test_y, g.predict(TX))["accuracy"]
    return out
