#!/usr/bin/env python3
"""Run the Tianji in-model RL application."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from roboworld100.applications.in_model_rl.cli import main

if __name__ == "__main__":
    main(default_mode="train")
