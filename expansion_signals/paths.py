"""Where a company's folder is. Every stage asks this module for config/ and data/; none builds the path itself.

EXPANSION_HOME names the company folder (default: this repo's folder, where the example company's files
already sit). data/ and config/ are under it. exhibit/ and evals/ sit beside data/, so they follow it too.
EXPANSION_DATA still overrides the data folder alone.
"""

from __future__ import annotations

import os
from pathlib import Path

type CompanyFolder = Path  # one company's folder: config/, data/, exhibit/ and evals/ beside each other

ROOT = Path(__file__).resolve().parent.parent


def home() -> CompanyFolder:
    """The folder named by EXPANSION_HOME, else checkout/prototype."""
    return Path(os.environ.get("EXPANSION_HOME") or ROOT)


def data_dir() -> Path:
    """The folder named by EXPANSION_DATA, else the data folder inside the home."""
    return Path(os.environ.get("EXPANSION_DATA") or home() / "data")


def config_dir() -> Path:
    """The config folder inside the home: the signal list, merchant list, rule sheets and role map."""
    return home() / "config"
