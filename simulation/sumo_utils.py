"""Locate SUMO binaries whether SUMO was installed from the website or via `pip install eclipse-sumo`."""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SUMO_DIR = PROJECT_ROOT / "sumo"
NET_FILE = SUMO_DIR / "network.net.xml"


def _candidate_homes():
    home = os.environ.get("SUMO_HOME")
    if home:
        yield Path(home)
    try:  # pip package `eclipse-sumo`
        import sumo  # type: ignore

        yield Path(sumo.SUMO_HOME)
    except Exception:
        pass


def find_binary(name: str) -> str:
    """Return the full path of a SUMO tool such as 'sumo', 'sumo-gui' or 'netconvert'."""
    exe = name + (".exe" if sys.platform.startswith("win") else "")
    for home in _candidate_homes():
        path = home / "bin" / exe
        if path.exists():
            return str(path)
    found = shutil.which(name)
    if found:
        return found
    raise FileNotFoundError(
        f"Could not find SUMO tool '{name}'. Install SUMO with `pip install eclipse-sumo` "
        "or set the SUMO_HOME environment variable to your SUMO installation folder."
    )
