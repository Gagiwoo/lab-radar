from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


@pytest.fixture(autouse=True)
def _fixed_today(monkeypatch: pytest.MonkeyPatch) -> None:
    """CFP fixtures use January 2027 deadlines; the suite must not expire with them."""
    monkeypatch.setenv("LAB_RADAR_TODAY", "2026-12-11")


@pytest.fixture
def home(tmp_path: Path) -> Path:
    """An isolated copy of data/ and config/, with empty state and logs."""
    shutil.copytree(ROOT / "data", tmp_path / "data")
    shutil.copytree(ROOT / "config", tmp_path / "config")
    return tmp_path


@pytest.fixture
def engine(home: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LAB_RADAR_HOME", str(home))
    monkeypatch.setenv("LAB_RADAR_JUDGE", "heuristic")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    from lab_radar.config import Settings
    from lab_radar.engine import RadarEngine

    return RadarEngine(Settings.load(home))
