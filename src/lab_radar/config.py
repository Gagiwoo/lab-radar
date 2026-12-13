"""Runtime settings for Lab-Radar.

Everything the app writes lives under ``home`` (the repository by default):
``state/`` for the small JSON stores, ``logs/`` for the execution trace.
Set ``LAB_RADAR_HOME`` to run an isolated copy (the test-suite does).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_HOME = Path(__file__).resolve().parents[2]


def _int(name: str, default: int, low: int, high: int) -> int:
    try:
        value = int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default
    return max(low, min(high, value))


def _flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off", ""}


def load_dotenv(root: Path) -> None:
    """Read KEY=VALUE lines from ``.env`` without adding a dependency."""
    env_file = root / ".env"
    if not env_file.exists():
        return
    for raw in env_file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


@dataclass
class Settings:
    home: Path
    llm: str = "auto"          # auto | claude | deep | heuristic
    model: str = "claude-sonnet-5-5"
    use_langgraph: bool = True
    auto_seed: bool = True
    request_timeout: float = 20.0
    max_live_items: int = 12
    # Silenced papers per scan that still get a model's reading (0 turns it off).
    second_look: int = 3

    @classmethod
    def load(cls, home: str | Path | None = None) -> "Settings":
        root = Path(
            home or os.environ.get("LAB_RADAR_HOME") or DEFAULT_HOME
        ).expanduser().resolve()
        load_dotenv(root)
        settings = cls(
            home=root,
            llm=os.environ.get("LAB_RADAR_JUDGE", "auto").strip().lower(),
            model=os.environ.get("LAB_RADAR_MODEL", "claude-sonnet-5-5").strip(),
            use_langgraph=_flag("LAB_RADAR_LANGGRAPH", True),
            auto_seed=_flag("LAB_RADAR_AUTO_SEED", True),
            second_look=_int("LAB_RADAR_SECOND_LOOK", 3, low=0, high=12),
        )
        settings.ensure()
        return settings

    def ensure(self) -> None:
        for path in (self.state_dir, self.logs_dir, self.profiles_dir, self.data_dir):
            path.mkdir(parents=True, exist_ok=True)

    @property
    def data_dir(self) -> Path:
        return self.home / "data"

    @property
    def profiles_dir(self) -> Path:
        return self.home / "config" / "profiles"

    @property
    def state_dir(self) -> Path:
        return self.home / "state"

    @property
    def logs_dir(self) -> Path:
        return self.home / "logs"

    @property
    def web_dir(self) -> Path:
        local = self.home / "web"
        if local.exists():
            return local
        # A custom LAB_RADAR_HOME may hold only data/ and config/.
        return DEFAULT_HOME / "web"

    @property
    def bib_path(self) -> Path:
        """Where an approval writes its BibTeX: your references file, not a demo copy."""
        custom = os.environ.get("LAB_RADAR_BIB", "").strip()
        return Path(custom).expanduser() if custom else self.home / "references.bib"

    @property
    def demo_bib_path(self) -> Path:
        return self.state_dir / "references.demo.bib"

    @property
    def ics_path(self) -> Path:
        """Where an approved CFP deadline is written: a calendar file you can subscribe to."""
        custom = os.environ.get("LAB_RADAR_ICS", "").strip()
        return Path(custom).expanduser() if custom else self.home / "deadlines.ics"

    @property
    def demo_ics_path(self) -> Path:
        return self.state_dir / "deadlines.demo.ics"

    @property
    def trace_path(self) -> Path:
        return self.logs_dir / "traces.jsonl"

    def has_api_key(self) -> bool:
        return bool(os.environ.get("ANTHROPIC_API_KEY", "").strip())
