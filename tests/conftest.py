from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture()
def cleanroom_tmp(tmp_path: Path):
    """A throw-away external root and run roots."""
    external = tmp_path / "external"
    (external / "train").mkdir(parents=True)
    (external / "train" / "a.json").write_text("{}", encoding="utf-8")
    (external / "val").mkdir(parents=True)
    (external / "val" / "a.json").write_text("{}", encoding="utf-8")
    return external
