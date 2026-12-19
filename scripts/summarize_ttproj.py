#!/usr/bin/env python
"""Build artifacts_ttproj/summary_table.json and print the two comparison tables."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ldclean.ttproj.summary import main  # noqa: E402

if __name__ == "__main__":
    main()
