"""Build sumo/network.net.xml from the plain-XML node, edge and connection files.

Usage:  python sumo/build_network.py

netconvert generates a static traffic-light program with conflict-free phases:
through/right green for one axis, yellow, protected-left green, yellow, then the same
for the other axis. The simulation environment reads these phases at runtime, so the
controllers never hard-code phase indices.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from simulation.sumo_utils import NET_FILE, SUMO_DIR, find_binary  # noqa: E402


def build() -> Path:
    cmd = [
        find_binary("netconvert"),
        "--node-files", str(SUMO_DIR / "intersection.nod.xml"),
        "--edge-files", str(SUMO_DIR / "intersection.edg.xml"),
        "--connection-files", str(SUMO_DIR / "intersection.con.xml"),
        "--output-file", str(NET_FILE),
        "--tls.default-type", "static",
        "--tls.left-green.time", "10",   # dedicated protected-left phase
        "--tls.yellow.time", "3",
        "--no-turnarounds", "true",
    ]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)
    print(f"Network written to {NET_FILE}")
    return NET_FILE


if __name__ == "__main__":
    build()
