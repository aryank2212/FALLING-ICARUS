"""The ESP32 firmware builds its JSON by hand; it must be byte-identical to the server's canonical form."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from skywatch.ingest.node_protocol import NodeGateway, canonical, sign

FW = Path(__file__).resolve().parents[1] / "firmware" / "esp32-node"


@pytest.mark.skipif(not shutil.which("g++"), reason="needs a host C++ compiler")
def test_firmware_payload_is_canonical(tmp_path):
    exe = tmp_path / "host_payload"
    subprocess.run(["g++", "-std=c++17", "-O1", "-o", str(exe), str(FW / "test" / "host_payload.cpp")], check=True)
    lines = subprocess.run([str(exe)], capture_output=True, text=True, check=True).stdout.splitlines()
    for line in lines[:2]:
        assert canonical(json.loads(line)).decode() == line          # bytes the HMAC is computed over
    signed = json.loads(lines[2])
    assert signed["sig"] == "deadbeef" and canonical(signed).decode() == lines[0]
    # end to end: a payload the firmware would sign is accepted by the gateway
    p = json.loads(lines[0])
    p["t"] = 1765000000.12
    p["sig"] = sign(p, "k")
    gw = NodeGateway(keys={"esp32-1": "k"})
    ev, st = gw.verify(p, now=1765000001.0)
    assert ev.node_id == "esp32-1" and st.lat == 52.05
