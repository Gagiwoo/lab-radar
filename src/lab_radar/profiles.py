"""Loading profiles, the reference library, and the replay fixtures.

Two sources of profiles:

* ``config/profiles/*.json`` — the hand-written presets (UAV RL, LLM Security),
* ``data/user_profiles.json`` + ``data/user_library.json`` — profiles a researcher
  created from their own papers at runtime. They survive a restart because they
  live in the data directory, next to the library they refer to.
"""

from __future__ import annotations

import json
import re
import secrets
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import keywords as keyword_tools
from . import textutil
from .config import Settings
from .models import Profile

USER_PROFILES = "user_profiles.json"
USER_LIBRARY = "user_library.json"

DEFAULT_ACT = 0.55
DEFAULT_HOLD = 0.38


def _read(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_profiles(settings: Settings) -> dict[str, Profile]:
    profiles: dict[str, Profile] = {}
    for path in sorted(settings.profiles_dir.glob("*.json")):
        raw = _read(path, {})
        profile = Profile.from_dict(raw)
        profiles[profile.id] = profile
    if not profiles:
        raise FileNotFoundError(f"No profiles found in {settings.profiles_dir}")
    return profiles


def _read_user_file(path: Path, default: Any) -> Any:
    """A user file that will not parse is set aside, not fatal.

    It is renamed to ``<name>.corrupt`` (kept for the researcher to recover) and the
    radar starts with the presets, instead of refusing to start at all.
    """
    try:
        return _read(path, default)
    except (json.JSONDecodeError, UnicodeDecodeError):
        path.replace(path.with_name(path.name + ".corrupt"))
        return default


def load_user_profiles(settings: Settings) -> tuple[dict[str, Profile], list[dict[str, Any]]]:
    raw = _read_user_file(settings.data_dir / USER_PROFILES, {"profiles": []})
    library = list(_read_user_file(settings.data_dir / USER_LIBRARY, {"items": []}).get("items", []))
    profiles: dict[str, Profile] = {}
    for entry in raw.get("profiles", []):
        try:
            profile = Profile.from_dict(entry)
        except (KeyError, TypeError, ValueError):
            continue
        profile.custom = True
        profiles[profile.id] = profile
    return profiles, library


def load_all_profiles(settings: Settings) -> tuple[dict[str, Profile], list[dict[str, Any]]]:
    profiles = load_profiles(settings)
    custom, library = load_user_profiles(settings)
    profiles.update(custom)
    return profiles, library


def load_library(settings: Settings) -> list[dict[str, Any]]:
    return list(_read(settings.data_dir / "library.json", {}).get("items", []))


def library_for(profile: Profile, library: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not profile.library_ids:
        return [item for item in library if item.get("profile_id") == profile.id]
    wanted = set(profile.library_ids)
    return [item for item in library if item.get("id") in wanted]


def load_scenarios(settings: Settings) -> dict[str, Any]:
    return _read(settings.data_dir / "scenarios.json", {"packs": {}, "scenarios": []})


def pack_for(profile_id: str, scenarios: dict[str, Any]) -> list[dict[str, Any]]:
    """The six replay scenes for a profile, in order, resolved to full records."""
    ids = scenarios.get("packs", {}).get(profile_id, [])
    by_id = {s["id"]: s for s in scenarios.get("scenarios", [])}
    return [by_id[sid] for sid in ids if sid in by_id]


# --------------------------------------------------------------- new profiles
def _slug(value: str) -> str:
    ascii_value = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode()
    slug = re.sub(r"[^a-z0-9]+", "-", ascii_value.lower()).strip("-")
    return slug[:24]


def new_profile_id(display_name: str) -> str:
    stem = _slug(display_name) or "profile"
    return f"{stem}-{secrets.token_hex(3)}"


def keywords_from_query(query: str) -> list[str]:
    """Pull the quoted phrases out of an arXiv query so they can seed concepts."""
    return [phrase.strip() for phrase in re.findall(r'"([^"]+)"', query or "") if phrase.strip()]


def normalize_papers(papers: list[dict[str, Any]], profile_id: str) -> list[dict[str, Any]]:
    """Deduplicate, clean and id the papers a researcher pasted."""
    items: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in papers:
        title = textutil.compact(str(raw.get("title", "")))
        abstract = textutil.compact(str(raw.get("abstract", "")))
        if not title and not abstract:
            continue
        key = (title or abstract)[:120].lower()
        if key in seen:
            continue
        seen.add(key)
        index = len(items) + 1
        year = str(raw.get("year") or "").strip()
        items.append(
            {
                "id": f"{profile_id}_p{index}",
                "profile_id": profile_id,
                "title": title or textutil.first_sentence(abstract, 120),
                "abstract": abstract,
                "authors": [textutil.compact(str(a)) for a in raw.get("authors", []) if str(a).strip()],
                "venue": textutil.compact(str(raw.get("venue", ""))),
                "year": year[:4],
                "doi": textutil.compact(str(raw.get("doi", ""))),
                "arxiv_id": textutil.compact(str(raw.get("arxiv_id", ""))),
                "url": textutil.compact(str(raw.get("url", ""))),
                "source": str(raw.get("source", "pasted")),
            }
        )
    return items


def build_profile(
    *,
    display_name: str,
    role: str = "",
    field: str = "",
    label: str | None = None,
    query: str = "",
    keywords: list[str] | None = None,
    papers: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Build a profile dict and its library from pasted papers, ids or keywords.

    Raises ValueError when there is nothing to derive a research line from.
    """
    display_name = textutil.compact(display_name)
    if not display_name:
        raise ValueError("a profile needs a name")

    profile_id = new_profile_id(display_name)
    library = normalize_papers(papers or [], profile_id)

    keyword_list = [textutil.compact(k) for k in (keywords or []) if k and textutil.compact(k)]
    for phrase in keywords_from_query(query):
        if phrase.lower() not in {k.lower() for k in keyword_list}:
            keyword_list.append(phrase)

    texts = [
        (item["title"] + ". " + item["abstract"]) if item["abstract"] else item["title"]
        for item in library
    ]
    if not texts and not keyword_list:
        raise ValueError("add at least one paper, arXiv id or keyword")

    titles = " . ".join(item["title"] for item in library if item["title"])
    concepts = keyword_tools.extract_concepts(texts, keyword_list, titles=titles)
    if not concepts:
        raise ValueError("no concept could be extracted; add an abstract or a keyword")

    tagline = keyword_tools.tagline(concepts)
    resolved_query = keyword_tools.build_query(concepts, extra=query)
    role_line = " · ".join(part for part in [field.strip(), role.strip()] if part)
    today = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d")

    profile = {
        "id": profile_id,
        "label": (textutil.compact(label) if label else display_name)[:40],
        "display_name": display_name,
        "role": role_line,
        "field": field.strip(),
        "tagline": tagline,
        "my_method": "",
        "my_constraint": "",
        "my_evaluation": "",
        "library_ids": [item["id"] for item in library],
        "query": resolved_query,
        "act_threshold": DEFAULT_ACT,
        "hold_floor": DEFAULT_HOLD,
        "min_core_concepts": 2 if len(concepts) >= 3 else 1,
        "min_top_weight": 0.85,
        "concepts": concepts,
        "exclusions": [],
        "venues": [],
        "axis_labels": {},
        "custom": True,
        "note": (
            f"Created from {len(library)} paper(s) and {len(keyword_list)} keyword(s) on {today}. "
            "Concepts and weights were extracted with TF-IDF from your own text; edit them freely."
        ),
    }
    return profile, library
