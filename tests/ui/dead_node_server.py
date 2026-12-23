"""Synthetic session in which node-B stops half way, for the browser test (tests/ui/operator.mjs).

    python tests/ui/dead_node_server.py [port]
"""

import os
import sys
import tempfile

os.environ["SKYWATCH_OFFLINE"] = "1"

import uvicorn  # noqa: E402

from skywatch.dashboard.app import create_app  # noqa: E402
from skywatch.sim.synthetic import generate  # noqa: E402

world = generate(seed=7)
world.events = [e for e in world.events if e.node_id != "node-B" or e.t_obs < world.t0 + 1800]
app = create_app(world, data_dir=tempfile.mkdtemp(), brain_kind="scripted")
uvicorn.run(app, host="127.0.0.1", port=int(sys.argv[1]) if len(sys.argv) > 1 else 8920, log_level="warning")
