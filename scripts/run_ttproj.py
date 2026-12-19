#!/usr/bin/env python
"""Run CLEVRER TT-projection experiment stages from the repository root."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ldclean.ttproj.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
