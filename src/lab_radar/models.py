"""Domain objects: a researcher profile, an incoming item, the evidence for a decision."""

from __future__ import annotations

import re

import hashlib
from dataclasses import dataclass, field
from typing import Any



@dataclass
class Concept:
    id: str
    label: str
    weight: float
    facets: list[list[str]]
    min_facets: int = 2

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Concept":
        return cls(
            id=raw["id"],
            label=raw.get("label", raw["id"]),
            weight=float(raw.get("weight", 0.5)),
            facets=[list(map(str, facet)) for facet in raw.get("facets", [])],
            min_facets=int(raw.get("min_facets", 2)),
        )


@dataclass
class Profile:
    id: str
    label: str
    display_name: str
    role: str
    tagline: str
    concepts: list[Concept]
    library_ids: list[str] = field(default_factory=list)
    exclusions: list[dict[str, Any]] = field(default_factory=list)
    venues: list[dict[str, Any]] = field(default_factory=list)
    query: str = ""
    act_threshold: float = 0.58
    hold_floor: float = 0.40
    min_core_concepts: int = 2
    min_top_weight: float = 0.85
    my_method: str = ""
    my_constraint: str = ""
    my_evaluation: str = ""
    axis_labels: dict[str, str] = field(default_factory=dict)
    note: str = ""
    custom: bool = False
    # What counts as a collision for this researcher: each entry is a set of concept
    # ids that must all be present. Empty means "the two strongest concepts together".
    # (Declared before ``field`` below, which shadows dataclasses.field in this class.)
    collides_when: list[list[str]] = field(default_factory=list)
    field: str = ""

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Profile":
        return cls(
            id=raw["id"],
            label=raw.get("label", raw["id"]),
            display_name=raw.get("display_name", ""),
            role=raw.get("role", ""),
            tagline=raw.get("tagline", ""),
            concepts=[Concept.from_dict(c) for c in raw.get("concepts", [])],
            library_ids=list(raw.get("library_ids", [])),
            exclusions=list(raw.get("exclusions", [])),
            venues=list(raw.get("venues", [])),
            query=raw.get("query", ""),
            act_threshold=float(raw.get("act_threshold", 0.58)),
            hold_floor=float(raw.get("hold_floor", 0.40)),
            min_core_concepts=int(raw.get("min_core_concepts", 2)),
            min_top_weight=float(raw.get("min_top_weight", 0.85)),
            my_method=raw.get("my_method", ""),
            my_constraint=raw.get("my_constraint", ""),
            my_evaluation=raw.get("my_evaluation", ""),
            axis_labels=dict(raw.get("axis_labels", {})),
            note=raw.get("note", ""),
            custom=bool(raw.get("custom", False)),
            field=raw.get("field", ""),
            collides_when=[list(map(str, group)) for group in raw.get("collides_when", []) if group],
        )

    def collision_sets(self) -> list[list[str]]:
        """The concept combinations that make a paper a collision, never empty."""
        known = {c.id for c in self.concepts}
        sets = [[cid for cid in group if cid in known] for group in self.collides_when]
        sets = [group for group in sets if group]
        if sets:
            return sets
        strongest = [c.id for c in sorted(self.concepts, key=lambda c: -c.weight)[:2]]
        return [strongest] if strongest else []

    def collision_labels(self) -> list[str]:
        names = {c.id: c.label for c in self.concepts}
        return [" + ".join(names.get(cid, cid) for cid in group) for group in self.collision_sets()]

    @property
    def top_weight_sum(self) -> float:
        weights = sorted((c.weight for c in self.concepts), reverse=True)[:3]
        return sum(weights)

    @property
    def denominator(self) -> float:
        # Headroom of 0.4 keeps a two-of-three match from reading as a perfect score.
        return self.top_weight_sum + 0.4

    def concept(self, concept_id: str) -> Concept | None:
        return next((c for c in self.concepts if c.id == concept_id), None)

    def public(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "display_name": self.display_name,
            "role": self.role,
            "tagline": self.tagline,
            "query": self.query,
            "act_threshold": self.act_threshold,
            "hold_floor": self.hold_floor,
            "concepts": [
                {"id": c.id, "label": c.label, "weight": c.weight} for c in self.concepts
            ],
            "my_method": self.my_method,
            "my_constraint": self.my_constraint,
            "my_evaluation": self.my_evaluation,
            "note": self.note,
            "custom": self.custom,
            "field": self.field,
            "collides_when": self.collision_labels(),
            "paper_count": len(self.library_ids),
        }


@dataclass
class Paper:
    arxiv_id: str
    title: str
    authors: list[str] = field(default_factory=list)
    abstract: str = ""
    published: str = ""
    updated: str = ""
    categories: list[str] = field(default_factory=list)
    comment: str = ""
    journal_ref: str = ""
    doi: str = ""
    url: str = ""

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Paper":
        return cls(
            arxiv_id=str(raw.get("arxiv_id", raw.get("id", ""))).strip(),
            title=str(raw.get("title", "")).strip(),
            authors=[str(a) for a in raw.get("authors", [])],
            abstract=str(raw.get("abstract", raw.get("summary", ""))).strip(),
            published=str(raw.get("published", ""))[:10],
            updated=str(raw.get("updated", ""))[:10],
            categories=[str(c) for c in raw.get("categories", [])],
            comment=str(raw.get("comment", "")),
            journal_ref=str(raw.get("journal_ref", "")),
            doi=str(raw.get("doi", "")),
            url=str(raw.get("url", "")),
        )

    def bibtex_author(self) -> str:
        if not self.authors:
            return "{Unknown}"
        return " and ".join(self.authors)


@dataclass
class CallForPapers:
    id: str
    venue: str
    title: str
    scope: str = ""
    sources: list[dict[str, Any]] = field(default_factory=list)
    claims: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "CallForPapers":
        return cls(
            id=str(raw.get("id", "")),
            venue=str(raw.get("venue", "")),
            title=str(raw.get("title", "")),
            scope=str(raw.get("scope", "")),
            sources=list(raw.get("sources", [])),
            claims=list(raw.get("claims", [])),
        )

    # Source fields that are not claims about the call itself.
    _NOT_CLAIMS = {"name", "url", "note", "source"}

    @property
    def derived_claims(self) -> list[dict[str, Any]]:
        """Claims computed from what each source says, not labelled by hand.

        Every field a source states (deadline, pages, …) becomes a claim with one
        value per source; hand-written ``claims`` are only used for fields no
        source states. Values are normalised before they are compared, so
        ``2027-01-08`` and ``8 Jan 2027`` are the same deadline.
        """
        fields: dict[str, list[dict[str, Any]]] = {}
        for index, source in enumerate(self.sources):
            for raw_key, value in source.items():
                key = canonical_field(raw_key)
                if key in self._NOT_CLAIMS or value in (None, ""):
                    continue
                fields.setdefault(key, []).append(
                    {"source": source.get("name") or f"source {index + 1}", "value": str(value)}
                )
        claims = [
            {
                "field": key,
                "values": [entry["value"] for entry in entries],
                "normalised": [normalise_claim(key, entry["value"]) for entry in entries],
                "sources": [entry["source"] for entry in entries],
            }
            for key, entries in fields.items()
        ]
        for claim in self.claims:
            if claim.get("field") not in fields:
                values = [str(v) for v in claim.get("values", [])]
                claims.append(
                    {
                        "field": claim.get("field"),
                        "values": values,
                        "normalised": [normalise_claim(str(claim.get("field")), v) for v in values],
                        "sources": [],
                    }
                )
        return claims

    @property
    def conflicts(self) -> list[dict[str, Any]]:
        # A deadline that is not one readable date on every source is not a
        # disagreement to report: deadline_check says what is wrong with it.
        return [
            c
            for c in self.derived_claims
            if len(set(c["normalised"])) > 1
            and not (c["field"] == "deadline" and not all(_is_iso(v) for v in c["normalised"]))
        ]

    def agreed(self, field_name: str) -> tuple[str | None, int]:
        """The single value every source gives for a field, and how many sources say it."""
        for claim in self.derived_claims:
            if claim["field"] == field_name and len(set(claim["normalised"])) == 1:
                return claim["normalised"][0], len(claim["sources"]) or len(claim["values"])
        return None, 0

    def deadline_check(self, today: str | None = None) -> dict[str, Any]:
        """The deadline every source agrees on, or why there is none to act on.

        Only a date this radar can read is a deadline: each source must state
        exactly one date, in a form it parses (not ``TBA``, not an ambiguous
        ``01/08/2027``), all sources must give the same day, and that day must not
        have passed. Anything else is a reason to hold, not a calendar entry.
        """
        from datetime import date as _date

        import re as _re

        import os as _os

        # LAB_RADAR_TODAY pins "today" for reproducible tests and recorded demos.
        today = today or _os.environ.get("LAB_RADAR_TODAY") or _date.today().isoformat()
        stated: list[tuple[str, str]] = []
        unlinked: list[str] = []
        unlinked_raw: list[tuple[str, str]] = []
        same_site: list[str] = []
        seen: set[str] = set()
        sites: set[str] = set()
        for index, source in enumerate(self.sources):
            raw = next(
                (str(v) for k, v in source.items() if canonical_field(k) == "deadline" and v not in (None, "")),
                None,
            )
            if raw is None:
                continue
            # The same page pasted twice is one source, not two that agree; a source
            # with no URL cannot be told apart from another, so it does not count.
            identity = source_identity(source)
            if not identity:
                unlinked.append(source.get("name") or f"source {index + 1}")
                unlinked_raw.append((source.get("name") or f"source {index + 1}", raw))
                continue
            site = source_site(source)
            if identity in seen or site in sites:
                same_site.append(source.get("name") or f"source {index + 1}")
                unlinked_raw.append((source.get("name") or f"source {index + 1}", raw))
                continue
            seen.add(identity)
            sites.add(site)
            stated.append((source.get("name") or f"source {index + 1}", raw))
        # Anywhere in the call or in any source's fields (a "note: CANCELLED" too).
        everything = " ".join(
            [self.title, self.scope] + [str(v) for source in self.sources for v in source.values() if v]
        ).lower()
        cancelled = _re.search(
            r"\b(cancell?ed|postponed|withdrawn|suspended|called off|will not (?:take place|be held)|"
            r"no longer (?:taking place|accepting)|deadline (?:has )?passed|submissions? (?:are |is )?closed)\b",
            everything,
        )
        if cancelled:
            return {"deadline": None, "sources": len(stated), "problem": f"the call says it is {cancelled.group(1)}"}
        if not stated:
            problem = (
                f"{', '.join(unlinked[:3])} {'gives' if len(unlinked) == 1 else 'give'} no page URL, "
                "so the radar cannot tell independent pages from one name typed twice"
                if unlinked else "no source states a deadline"
            )
            return {"deadline": None, "sources": 0, "problem": problem}
        days: list[str] = []
        for name, raw in stated:
            # The milestone a date belongs to is named in its own clause: "Camera ready:
            # 8 Jan 2027; paper submission closed" is a camera-ready date.
            clauses = [c for c in _re.split(r"[;\n]|,\s+(?=[a-z]+\s*:)", raw.lower()) if find_dates(c)]
            submission = [
                c for c in clauses
                if _re.search(r"\b(full paper|paper submission|submission deadline|paper deadline|submission)\b", c)
                and not _re.search(r"\b(abstract|registration|notification|camera[- ]ready|rebuttal)\b", c)
            ]
            if len(submission) == 1 and len(clauses) > 1:
                raw = submission[0]  # "Paper submission: 8 Jan; notification: 1 Mar" → 8 Jan
                clauses = submission
            for clause in clauses:
                if not find_dates(clause):
                    continue
                other = _re.search(r"\b(abstract|registration|notification|camera[- ]ready|rebuttal|workshop proposal)", clause)
                if other and not _re.search(r"\b(full paper|paper submission|submission deadline)\b", clause):
                    return {"deadline": None, "sources": len(stated),
                            "problem": f"{name} gives the {other.group(1)} date ({raw}), not the paper submission deadline"}
            # Words that make a stated date something other than this call's deadline.
            not_deadline = _re.search(
                r"\b(tentative|tbc|tbd|to be confirmed|expected|approximately|approx|no longer|"
                r"last year|previous(?:ly)?|formerly|was originally|takes place|will take place|"
                r"held on|will be held|conference dates?|event dates?|tutorials?|proposals?|"
                r"posters?|demos?|doctoral consortium|registration)\b",
                raw.lower(),
            )
            if not_deadline:
                return {"deadline": None, "sources": len(stated),
                        "problem": f"{name} says “{not_deadline.group(1)}” about its date ({raw}): "
                                   "not a firm paper deadline"}
            if _re.search(rf"\d{{1,2}}\s*(?:-|–|—|to|until)\s*\d{{1,2}}(?:st|nd|rd|th)?\s+{_MONTH_RE}"
                          rf"|{_MONTH_RE}\s+\d{{1,2}}\s*(?:-|–|—|to|until)\s*\d{{1,2}}\b", raw.lower()):
                return {"deadline": None, "sources": len(stated),
                        "problem": f"{name} gives a range ({raw}), not one deadline"}
            found = find_dates(raw)
            if len(found) > 1:
                return {"deadline": None, "sources": len(stated),
                        "problem": f"{name} states more than one date ({raw}) — which one is the submission deadline?"}
            if not found:
                return {"deadline": None, "sources": len(stated),
                        "problem": f"{name} gives “{raw}”, which is not a date this radar can read"}
            # Allow-list, not deny-list: besides the date itself, only words that say
            # "this is the paper deadline" (and a time or zone) may stand around it.
            # "NOT 8 Jan", "Submission opens 8 Jan", "around 8 Jan", "8 Jan (invited
            # papers only)" all leave words the radar does not know, so they hold.
            cancelled_here = _re.search(r"\b(cancell?ed|postponed|withdrawn|suspended|closed)\b", raw.lower())
            if cancelled_here:
                return {"deadline": None, "sources": len(stated),
                        "problem": f"{name} says “{cancelled_here.group(1)}” ({raw})"}
            unknown = _unknown_deadline_words(raw)
            if unknown:
                return {"deadline": None, "sources": len(stated),
                        "problem": f"{name} says “{' '.join(unknown[:4])}” next to its date ({raw}); "
                                   "only a plain submission deadline is read as one — check the page"}
            days.append(found[0])
        if len(set(days)) > 1:
            return {"deadline": None, "sources": len(stated), "problem": "sources disagree on the deadline"}
        if days[0] < today:
            return {"deadline": days[0], "sources": len(stated), "problem": f"the deadline {days[0]} has already passed"}
        if int(days[0][:4]) > int(today[:4]) + 3:
            return {"deadline": days[0], "sources": len(stated),
                    "problem": f"the deadline {days[0]} is more than three years away, which looks like a typo"}
        # Every other place a date can hide: an extra field ("full_paper_deadline",
        # "note: deadline moved to 15 Jan"), or the title and scope ("extended to …").
        for index, source in enumerate(self.sources):
            name = source.get("name") or f"source {index + 1}"
            for key, value in source.items():
                field = canonical_field(key)
                if field in {"deadline", "name", "url", "pages"} or value in (None, ""):
                    continue
                others = [d for d in find_dates(str(value)) if d != days[0]]
                if others:
                    return {"deadline": days[0], "sources": len(stated),
                            "problem": f"{name}'s “{key}” says {others[0]} (“{str(value)[:60]}”), "
                                       f"not only {days[0]}: which one is it?"}
        for clause in _re.split(r"[;.\n]", f"{self.title}. {self.scope}"):
            if _re.search(r"\b(deadline|due|extended|moved|postponed|submissions?|closes?)\b", clause.lower()):
                others = [d for d in find_dates(clause) if d != days[0]]
                if others:
                    return {"deadline": days[0], "sources": len(stated),
                            "problem": f"the call itself says “{clause.strip()[:70]}”, not {days[0]}"}
        for name, raw in unlinked_raw:
            # A source without a URL does not count towards agreement, but it can still
            # disagree: "TBA" on one of the pages you pasted is a reason to look.
            if find_dates(raw) != [days[0]] or _unknown_deadline_words(raw):
                return {"deadline": days[0], "sources": len(stated),
                        "problem": f"{name} (no URL, or a page of a site already counted) says “{raw}”, "
                                   f"not a plain {days[0]}"}
        return {"deadline": days[0], "sources": len(stated), "problem": None, "unlinked": unlinked,
                "same_site": same_site}

    def claims_fingerprint(self) -> str:
        # What each source says, not only the date it reads as: "abstract
        # registration: 8 Jan" and "8 Jan" are the same day but not the same claim.
        return "|".join(
            f"{c['field']}={','.join(sorted(set(c['normalised'])))}"
            f"~{','.join(sorted({' '.join(str(v).lower().split()) for v in c['values']}))}"
            for c in sorted(self.derived_claims, key=lambda c: str(c["field"]))
        )


_MONTHS = {
    m: i + 1
    for i, names in enumerate(
        [("jan", "january"), ("feb", "february"), ("mar", "march"), ("apr", "april"), ("may",),
         ("jun", "june"), ("jul", "july"), ("aug", "august"), ("sep", "sept", "september"),
         ("oct", "october"), ("nov", "november"), ("dec", "december")]
    )
    for m in names
}


def normalise_date(value: str) -> str | None:
    """ISO date for the forms CFP pages use; None if it is not a date we can read.

    Accepts 2027-01-08, 2027/01/08, 8 Jan 2027, 8 January 2027, January 8, 2027
    and Jan. 8th 2027. Slash dates such as 01/08/2027 are ambiguous and not guessed.
    """
    import re as _re

    text = value.strip().lower().replace(",", " ").replace(".", " ")
    iso = _re.fullmatch(r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})", text.strip())
    if iso:
        year, month, day = (int(x) for x in iso.groups())
    else:
        words = text.split()
        day = month = year = None
        for word in words:
            core = _re.sub(r"(st|nd|rd|th)$", "", word)
            if word in _MONTHS:
                month = _MONTHS[word]
            elif core.isdigit() and len(core) == 4:
                year = int(core)
            elif core.isdigit() and 1 <= int(core) <= 31 and day is None:
                day = int(core)
        if not (day and month and year):
            return None
    try:
        from datetime import date as _date

        return _date(year, month, day).isoformat()
    except ValueError:
        return None


_ISO_RE = r"(?<![\d.\-/])\d{4}[-/]\d{1,2}[-/]\d{1,2}(?![\d/])"
_MONTH_RE = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|"
    r"sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?"
)
_DATE_RE = (
    rf"{_ISO_RE}"
    rf"|(?<!\d)\d{{1,2}}(?:st|nd|rd|th)?\s+{_MONTH_RE},?\s+\d{{4}}(?!\d)"
    rf"|{_MONTH_RE}\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{4}}(?!\d)"
)


_DEADLINE_WORDS = frozenset(
    "deadline deadlines due submission submissions submit paper papers full regular long short "
    "main track research technical extended extension new firm hard strict date dates is are on by "
    "the a at of for to until before midnight noon anywhere earth aoe am pm utc gmt "
    "time timezone zone hrs h pst pdt est edt cst cdt cet cest bst ist kst jst aest aedt "
    "monday tuesday wednesday thursday friday saturday sunday mon tue tues wed thu thur thurs fri sat sun".split()
)


def _unknown_deadline_words(raw: str) -> list[str]:
    """Words around a stated deadline that are not on the deadline allow-list."""
    import unicodedata

    text = unicodedata.normalize("NFKC", raw or "")
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Cf").lower()
    text = re.sub(r"\bno\s+later\s+than\b", " ", text)  # the one "no" that is a deadline
    text = re.sub(_DATE_RE, " @ ", text)
    unknown: list[str] = []
    if re.search(r"[-−–]\s*@", text):
        unknown.append("-")  # "-8 Jan 2027": struck out, or a range end
    text = re.sub(r"(?:utc|gmt)\s*[+\-−]\s*\d{1,2}(?::?\d{2})?", " ", text)
    text = re.sub(r"\d{1,2}(?::\d{2})?\s*(?:am|pm)\b|\d{1,2}:\d{2}(?::\d{2})?", " ", text)
    # Any letters in any script ("не", "아님"), any number left over ("8/15 Jan",
    # "Deadline #2"), and any mark that is not plain punctuation ("*", "†", "≠", "?",
    # "~"): on a CFP page an asterisk usually means "tentative".
    for word in re.findall(r"[^\W\d_]+|\d+|[^\w\s@,:;.()\[\]\-–—/'\"]", text):
        if word not in _DEADLINE_WORDS and word not in unknown:
            unknown.append(word)
    return unknown


def find_dates(text: str) -> list[str]:
    """Every readable date in a string, as ISO days, in order (duplicates folded)."""
    import re as _re

    found: list[str] = []
    for match in _re.finditer(_DATE_RE, (text or "").lower()):
        day = normalise_date(match.group(0))
        if day and day not in found:
            found.append(day)
    return found


def normalise_claim(field_name: str, value: str) -> str:
    if "deadline" in field_name.lower() or "date" in field_name.lower():
        # The same reader as deadline_check: "8 Jan 2027 23:59 AoE" is 2027-01-08.
        found = find_dates(str(value))
        if len(found) == 1:
            return found[0]
    if field_name.lower() in {"pages", "page limit", "page_limit"}:
        lead = re.match(r"\s*(\d+)(?:\s*(?:-|–|—|to)\s*(\d+))?", str(value))
        if lead:  # "6 pages", "6", "6 (+refs)" are one limit; "6-8 pages" is another
            return lead.group(1) + (f"-{lead.group(2)}" if lead.group(2) else "")
    return " ".join(str(value).lower().split())


def _is_iso(value: str) -> bool:
    import re as _re

    return bool(_re.fullmatch(r"\d{4}-\d{2}-\d{2}", value or ""))


_FIELD_ALIASES = {
    "submission_deadline": "deadline", "submission deadline": "deadline",
    "paper_deadline": "deadline", "paper deadline": "deadline", "due": "deadline",
    "page_limit": "pages", "page limit": "pages",
}


def canonical_field(key: Any) -> str:
    """`Deadline`, `submission_deadline` and `deadline` are one field."""
    k = " ".join(str(key).strip().lower().split())
    return _FIELD_ALIASES.get(k, _FIELD_ALIASES.get(k.replace(" ", "_"), k))


_TWO_LEVEL_SUFFIXES = {
    "co.uk", "ac.uk", "org.uk", "ac.kr", "co.kr", "or.kr", "go.kr", "re.kr", "com.au", "edu.au",
    "ac.jp", "co.jp", "com.cn", "edu.cn", "ac.in", "co.in", "com.br", "ac.nz", "co.nz",
}
_TRACKING = re.compile(r"^(?:utm_.*|fbclid|gclid|mc_[a-z]+|ref|ref_src|source|share)$")


def _wrapped_url(url: str) -> str:
    """The URL a wrapper carries, or ""."""
    from urllib.parse import parse_qsl, unquote, urlparse

    parsed = urlparse(url)
    for _, value in parse_qsl(parsed.query):
        value = unquote(value).strip()
        if re.match(r"^https?://", value, re.I):
            return value
    path = unquote(parsed.path or "")
    embedded = re.search(r"/(https?:/{1,2}.+)$", path + (("?" + parsed.query) if parsed.query else ""), re.I)
    if embedded:
        inner = re.sub(r"^(https?):/(?!/)", r"\1://", embedded.group(1))
        return inner
    amp = re.match(r"^/[a-z]/(s/)?([a-z0-9.-]+\.[a-z]{2,})(/.*)?$", path, re.I)
    if amp and (parsed.hostname or "").endswith("cdn.ampproject.org"):
        return ("https://" if amp.group(1) else "http://") + amp.group(2) + (amp.group(3) or "/")
    return ""


_SHORTENERS = frozenset(
    "bit.ly tinyurl.com t.co goo.gl ow.ly is.gd buff.ly lnkd.in rebrand.ly cutt.ly shorturl.at "
    "tiny.cc rb.gy s.id t.ly v.gd bl.ink short.io qrco.de shorturl.com tr.im x.co lnk.to "
    "dub.sh shor.by bitly.com cutt.us urlz.fr t1p.de".split()
)


def source_site(source: dict[str, Any]) -> str:
    """The organisation behind a page: its registrable domain ("icuas.org" for
    "workshops.icuas.org"). Two pages of one site are one source, not two that agree."""
    identity = source_identity(source)
    host = identity.split("/", 1)[0].split(":", 1)[0]
    labels = host.split(".")
    if len(labels) >= 3 and ".".join(labels[-2:]) in _TWO_LEVEL_SUFFIXES:
        return ".".join(labels[-3:])
    return ".".join(labels[-2:])


def source_identity(source: dict[str, Any]) -> str:
    """One page is one source, identified by its URL: host (no www./m., no trailing dot,
    no default port), path (percent-decoded, dot segments resolved, no index file or
    trailing slash), and the query without tracking parameters. An archive copy is
    the page it archives. A source without a usable URL has no identity."""
    import posixpath
    from urllib.parse import parse_qsl, unquote, urlencode, urlparse

    url = str(source.get("url") or "").strip()
    archived = re.match(r"^https?://(?:web\.)?archive\.org/web/[^/]+/(.+)$", url, re.I)
    if archived:
        url = archived.group(1)
        if not re.match(r"^https?://", url, re.I):
            url = "https://" + url
    # Any wrapper that carries another URL inside it (Google Translate "?u=", a
    # Google redirect "?q=", "web.archive.org/save/…", an AMP cache "/c/s/host/…")
    # is the page it carries, unwrapped until nothing is left to unwrap.
    for _ in range(4):
        inner = _wrapped_url(url)
        if not inner or inner == url:
            break
        url = inner
    # Snapshot services with opaque ids name no page the radar can compare.
    if re.match(r"^https?://(?:www\.)?(?:ghostarchive\.org|archive\.(?:ph|today|is|li|md|vn)|"
                r"perma\.cc|webcitation\.org)/(?!newest/)(?![0-9]{8,14}/https?:)", url, re.I) and "://" not in url.split("://", 1)[1]:
        return ""
    # Reader proxies in front of a page are that page: "r.jina.ai/https://…", "12ft.io/…".
    proxied = re.match(r"^https?://(?:r\.jina\.ai|12ft\.io|archive\.org/proxy)/+(?:proxy\?q=)?(https?://.+)$", url, re.I)
    if proxied:
        url = proxied.group(1)
    # Other mirrors of one page are that page, not a second site that agrees.
    snapshot = re.match(r"^https?://archive\.(?:ph|today|is|li|md|vn)/(?:newest/|\d{8,14}/)?(https?://.+)$", url, re.I)
    if snapshot:
        url = snapshot.group(1)
    elif re.match(r"^https?://archive\.(?:ph|today|is|li|md|vn)/", url, re.I):
        return ""  # a short snapshot id names no page the radar can compare
    cached = re.match(r"^https?://webcache\.googleusercontent\.com/search\?q=cache:(?:[^:]+:)?(.+)$", url, re.I)
    if cached:
        url = unquote(cached.group(1))
        if not re.match(r"^https?://", url, re.I):
            url = "https://" + url
    if not re.match(r"^https?://", url, re.I):
        return ""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower().rstrip(".")
    if host.endswith(".translate.goog"):
        # Google Translate's proxy: "icuas-org.translate.goog" is icuas.org.
        host = host[: -len(".translate.goog")].replace("--", "\0").replace("-", ".").replace("\0", "-")
    if not host or "." not in host:
        return ""
    # A link shortener names no page, a non-ASCII or punycode host may be a homograph
    # ("іcuas.org" with a Cyrillic і), and "a.b" is not a real site: none counts.
    if host in _SHORTENERS or not host.isascii() or "xn--" in host:
        return ""
    if not re.fullmatch(r"[a-z]{2,63}", host.rsplit(".", 1)[-1]):
        return ""
    host = re.sub(r"^(?:www\d*|m|mobile)\.", "", host)
    try:
        port = parsed.port
    except ValueError:
        return ""
    if port and port not in (80, 443):
        host = f"{host}:{port}"
    path = posixpath.normpath("/" + re.sub(r"/+", "/", unquote(parsed.path or "/")).lower())
    path = re.sub(r"/(?:index|default)\.(?:html?|php|aspx?)$", "/", path).rstrip("/")
    query = urlencode(sorted((k, v) for k, v in parse_qsl(parsed.query) if not _TRACKING.match(k.lower())))
    return f"{host}{path}" + (f"?{query}" if query else "")


@dataclass
class Item:
    kind: str
    item_id: str
    title: str
    text: str
    paper: Paper | None = None
    cfp: CallForPapers | None = None
    provenance: str = ""
    url: str = ""

    @classmethod
    def from_event(cls, event: dict[str, Any]) -> "Item":
        kind = str(event.get("kind", "arxiv_new"))
        provenance = str(event.get("provenance", ""))
        if kind == "cfp_update":
            cfp = CallForPapers.from_dict(event["cfp"])
            return cls(
                kind=kind,
                item_id=cfp.id,
                title=cfp.title,
                text=cfp.scope,
                cfp=cfp,
                provenance=provenance,
            )
        paper = Paper.from_dict(event["paper"])
        return cls(
            kind=kind,
            item_id=paper.arxiv_id,
            title=paper.title,
            text=paper.abstract,
            paper=paper,
            provenance=provenance or ("arxiv" if paper.url else ""),
            url=paper.url,
        )

    @property
    def is_cfp(self) -> bool:
        return self.cfp is not None

    @property
    def scored_text(self) -> str:
        return f"{self.title}. {self.text}"

    @property
    def content_hash(self) -> str:
        # Whitespace is folded so a re-crawl with a double space is not a revision;
        # a CFP's claims (its deadline above all) are part of its content.
        title = " ".join(self.title.lower().split())
        text = " ".join(self.text.lower().split())
        claims = self.cfp.claims_fingerprint() if self.cfp else ""
        # Which pages a call cites, and who wrote a paper, are content too: pasting a
        # held call again with a second page URL, or a paper again with its authors,
        # is a revision to judge, not the same item still on hold.
        pages = (
            ",".join(sorted(source_identity(src) or "~" + str(src.get("name", "")).lower().strip()
                            for src in self.cfp.sources))
            if self.cfp else ""
        )
        authors = (
            ",".join(sorted(" ".join(a.lower().split()) for a in self.paper.authors))
            if self.paper and self.paper.authors else ""
        )
        extra = f"|{pages}" if pages else ""
        extra += f"|{authors}" if authors else ""
        return hashlib.sha1(f"{title}|{text}|{claims}{extra}".encode("utf-8")).hexdigest()[:16]

    def public(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "kind": self.kind,
            "id": self.item_id,
            "title": self.title,
            "provenance": self.provenance,
            "url": self.url,
            "content_hash": self.content_hash,
        }
        if self.paper:
            data.update(
                {
                    "arxiv_id": self.paper.arxiv_id,
                    "authors": self.paper.authors,
                    "published": self.paper.published,
                    "updated": self.paper.updated,
                    "categories": self.paper.categories,
                    "comment": self.paper.comment,
                    "abstract": self.paper.abstract,
                }
            )
        if self.cfp:
            data.update(
                {
                    "venue": self.cfp.venue,
                    "scope": self.cfp.scope,
                    "sources": self.cfp.sources,
                    "conflicts": self.cfp.conflicts,
                }
            )
        return data


@dataclass
class ConceptRow:
    id: str
    label: str
    weight: float
    coverage: float
    matched: list[str]
    facets_hit: list[int]
    facets_total: int

    def public(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "weight": self.weight,
            "coverage": self.coverage,
            "matched_terms": self.matched,
            "facets": f"{len(self.facets_hit)}/{self.facets_total}",
        }


@dataclass
class Signals:
    overlap: float = 0.0
    rows: list[ConceptRow] = field(default_factory=list)
    similarity: float = 0.0
    closest: dict[str, Any] | None = None
    novelty: float = 1.0
    excluded: list[dict[str, Any]] = field(default_factory=list)
    negative_hits: list[str] = field(default_factory=list)
    penalty: float = 1.0
    core_count: int = 0
    top_weight: float = 0.0
    concept: float = 0.0
    cosine: float = 0.0
    bigram: float = 0.0
    lexical: float = 0.0
    lexical_scaled: float = 0.0
    evidence: list[dict[str, Any]] = field(default_factory=list)
    phrases: list[str] = field(default_factory=list)

    @property
    def matched(self) -> list[ConceptRow]:
        return sorted(
            [r for r in self.rows if r.coverage > 0],
            key=lambda r: (r.weight * r.coverage, r.weight),
            reverse=True,
        )

    @property
    def has_signal(self) -> bool:
        return any(r.coverage > 0 for r in self.rows)

    def public(self) -> dict[str, Any]:
        return {
            "overlap": round(self.overlap, 3),
            "similarity": round(self.similarity, 3),
            "novelty": round(self.novelty, 3),
            "core_concepts": self.core_count,
            "top_weight": self.top_weight,
            "concept": round(self.concept, 3),
            "cosine": round(self.cosine, 3),
            "bigram": round(self.bigram, 3),
            "lexical": round(self.lexical, 3),
            "lexical_scaled": round(self.lexical_scaled, 3),
            "evidence_terms": self.evidence,
            "shared_phrases": self.phrases,
            "concepts": [r.public() for r in self.rows],
            "excluded": self.excluded,
            "negative_terms": self.negative_hits,
            "penalty": self.penalty,
            "closest": self.closest,
        }


@dataclass
class Judgement:
    headline: str
    rationale: str
    comparison: list[dict[str, str]]
    suggested_action: str = ""
    source: str = "heuristic"
    # A model judge's own call after reading: collides / related / unrelated.
    # The deterministic writer has none; only a model verdict can hold back an ACT.
    verdict: str | None = None
    verdict_reason: str = ""
    model: str | None = None
    tokens: int = 0
    citation_check: str = "n/a"
    # What the model path actually did, as opposed to what it was asked to do:
    # each read_paper / list_my_work call, every model round, and the tokens.
    llm_calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    tool_calls: list[dict[str, Any]] = field(default_factory=list)

    def public(self) -> dict[str, Any]:
        return {
            "headline": self.headline,
            "rationale": self.rationale,
            "comparison": self.comparison,
            "suggested_action": self.suggested_action,
            "source": self.source,
            "verdict": self.verdict,
            "verdict_reason": self.verdict_reason,
            "model": self.model,
            "tokens": self.tokens,
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "llm_calls": self.llm_calls,
            "tool_calls": self.tool_calls,
            "citation_check": self.citation_check,
        }
