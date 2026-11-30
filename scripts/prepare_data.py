#!/usr/bin/env python3
"""Prepare RoboWorld100 episodes from one task's native recordings."""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from roboworld100.data.prepare import main

if __name__ == "__main__":
    main()
