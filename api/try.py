"""The try page's one route on Vercel. Everything it does is in backbook/serve_try.py, which the clone runs too."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backbook.serve_try import app  # noqa: E402,F401  Vercel serves the name `app`
