#!/usr/bin/env python3
"""Compatibility entrypoint delegating to `kg_blind_play.py`."""

from __future__ import annotations

import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from kg_blind_play import *  # noqa: F401, F403, E402
from kg_blind_play import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
