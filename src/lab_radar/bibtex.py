"""BibTeX generation and parsing.

Generation writes the `.bib` draft for a delivered paper. Parsing is what lets a
researcher paste the bibliography they already have and turn it into a profile:
titles, authors, venues and abstracts out of a `.bib` file, no network needed.
"""

from __future__ import annotations

import re
from typing import Any

from .models import Paper

_SKIP_TYPES = {"comment", "string", "preamble"}


def _last_name(author: str) -> str:
    parts = [p for p in re.split(r"\s+", author.strip()) if p]
    if not parts:
        return "anon"
    if len(parts) == 1:
        return parts[0]
    # "Hojun Park" -> Park, "Park, Hojun" -> Park
    if "," in author:
        return parts[0].strip(",")
    return parts[-1]


def _slug(text: str, limit: int = 18) -> str:
    words = re.findall(r"[A-Za-z0-9]+", text)
    return "".join(w.capitalize() for w in words[:2])[:limit] or "Paper"


def citation_key(paper: Paper) -> str:
    author = _last_name(paper.authors[0]) if paper.authors else "anon"
    year = (paper.published or "")[:4] if (paper.published or "")[:4].isdigit() else "nd"
    return re.sub(r"[^A-Za-z0-9]", "", f"{author}{year}{_slug(paper.title)}")


_LATEX_SPECIAL = re.compile(r"(?<!\\)([&%#_$])")
_ARXIV_ID = re.compile(r"^(\d{4}\.\d{4,5}(v\d+)?|[a-z\-]+(\.[A-Z]{2})?/\d{7}(v\d+)?)$")


def latex_escape(text: str) -> str:
    """Make text safe inside a braced BibTeX field.

    - newlines and runs of whitespace fold to one space (a title cannot start a new entry);
    - inline math ``$…$`` is left as math, so ``$x_i$`` stays ``$x_i$``;
    - outside math, ``& % # _`` and a lone ``$`` are escaped;
    - braces are kept only if they balance; otherwise they are dropped, so one field
      can never close the entry early or leave the file unbalanced.
    """
    import unicodedata

    # Control and format characters (NUL, zero-width…) never reach the file.
    text = "".join(ch for ch in str(text or "") if unicodedata.category(ch) not in {"Cc", "Cf"} or ch in "\t\n\r")
    text = " ".join(text.split())
    if not _balanced(text):
        text = text.replace("{", "").replace("}", "")
    parts = re.split(r"(\$[^$]+\$)", text)
    out = []
    for part in parts:
        if len(part) > 2 and part.startswith("$") and part.endswith("$") and not _DANGEROUS.search(part):
            out.append(part)
        else:
            escaped = _LATEX_SPECIAL.sub(r"\\\1", _neutralise_commands(part))
            out.append(re.sub(r"(?<!\\)\^", r"\\^{}", escaped))  # "^" outside math is an error in LaTeX
    return "".join(out).replace("@", "{@}") if "@" in text else "".join(out)


# Commands a .bib field may carry: accents and the escaped specials. Anything else
# (\input, \write, \def, \catcode …) is metadata someone else wrote, and becomes text.
_ALLOWED_COMMAND = re.compile(
    r"\\(?:['\"`^~=.&%#_$]|(?:c|v|u|H|k|d|b|t|r|ss|o|O|l|L|aa|AA|ae|AE|oe|OE|i|j)(?![A-Za-z]))"
)
_DANGEROUS = re.compile(
    r"\\(?:input|include|write|immediate|openout|openin|read|def|edef|gdef|xdef|let|catcode|"
    r"csname|newcommand|renewcommand|providecommand|usepackage|special|loop|jobname|endinput)(?![A-Za-z])"
)


def _neutralise_commands(text: str) -> str:
    out, i = [], 0
    while i < len(text):
        if text[i] == "\\":
            allowed = _ALLOWED_COMMAND.match(text, i)
            if allowed:
                out.append(allowed.group(0))
                i = allowed.end()
                continue
            out.append("\\textbackslash{}")
            i += 1
            continue
        out.append(text[i])
        i += 1
    return "".join(out)


def _balanced(text: str) -> bool:
    depth = 0
    for char in text:
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def is_arxiv_id(identifier: str) -> bool:
    """True only for a real arXiv identifier, not a pasted or local id."""
    return bool(_ARXIV_ID.match((identifier or "").strip()))


def to_bibtex(paper: Paper, key: str | None = None) -> str:
    """A BibTeX entry for a paper. Only a real arXiv id gets eprint fields;
    a pasted paper is an ``@misc`` with no invented arXiv link."""
    arxiv = is_arxiv_id(paper.arxiv_id)
    fields: list[tuple[str, str]] = [
        ("title", "{" + latex_escape(paper.title.rstrip(".")) + "}"),
        ("author", latex_escape(paper.bibtex_author())),
    ]
    if (paper.published or "")[:4].isdigit():
        fields.append(("year", paper.published[:4]))  # no date given: no year invented
    if arxiv:
        fields.append(("eprint", paper.arxiv_id))
        fields.append(("archivePrefix", "arXiv"))
        if paper.categories:
            fields.append(("primaryClass", paper.categories[0]))
    if paper.journal_ref:
        fields.append(("journal", latex_escape(paper.journal_ref)))
    if paper.doi:
        fields.append(("doi", latex_escape(paper.doi)))
    if arxiv:
        fields.append(("url", f"https://arxiv.org/abs/{paper.arxiv_id}"))
    elif paper.url:
        fields.append(("url", " ".join(paper.url.split()).replace("{", "").replace("}", "")))
    if not arxiv and not paper.journal_ref:
        fields.append(("note", "Pasted into Lab-Radar; check the venue before citing"))

    entry_type = "article" if (arxiv or paper.journal_ref) else "misc"
    body = ",\n".join(f"  {name} = {{{value}}}" for name, value in fields)
    return f"@{entry_type}{{{key or citation_key(paper)},\n{body}\n}}\n"


def entry_index(text: str) -> dict[str, dict[str, str]]:
    """Key → normalised title, eprint and doi for every entry already in a .bib file."""
    index: dict[str, dict[str, str]] = {}
    for paper, key in _entries_with_keys(text or ""):
        index[key] = {
            "title": normalise_title(paper.get("title", "")),
            "eprint": re.sub(r"v\d+$", "", (paper.get("arxiv_id") or "").lower()),
            "doi": (paper.get("doi") or "").lower(),
        }
    return index


def _entries_with_keys(text: str) -> list[tuple[dict[str, Any], str]]:
    return [(paper, paper["key"]) for paper in parse_bibtex(text) if paper.get("key")]


def find_existing(paper_title: str, eprint: str, doi: str, index: dict[str, dict[str, str]]) -> str | None:
    """The key under which this paper is already in the file, whatever key it was given."""
    title = normalise_title(paper_title)
    eprint = re.sub(r"v\d+$", "", (eprint or "").lower())
    doi = (doi or "").lower()
    for key, info in index.items():
        if (eprint and info["eprint"] == eprint) or (doi and info["doi"] == doi):
            return key
    for key, info in index.items():
        # Two papers with the same title but different identifiers are two papers.
        if eprint and info["eprint"] and info["eprint"] != eprint:
            continue
        if doi and info["doi"] and info["doi"] != doi:
            continue
        if title and info["title"] == title:
            return key
    return None


def normalise_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", re.sub(r"\\(.)", r"\1", (title or "").lower())).strip()


def unique_key(key: str, title: str, existing: dict[str, str]) -> tuple[str, bool]:
    """Pick a key that does not clash with a different paper already in the file.

    Returns ``(key, already_present)``: the same title under the same key (or a
    suffixed one) is the same paper and is not written again.
    """
    wanted = normalise_title(title)
    candidates = [key] + [f"{key}{chr(code)}" for code in range(ord("a"), ord("z") + 1)]
    for candidate in candidates:
        if candidate not in existing:
            return candidate, False
        if existing[candidate] == wanted:
            return candidate, True
    return f"{key}{len(existing)}", False


# ------------------------------------------------------------------- parsing
def _split_fields(body: str) -> list[str]:
    """Split an entry body on commas that sit outside braces, quotes and parens."""
    parts: list[str] = []
    depth = 0
    quote = False
    current: list[str] = []
    for char in body:
        if char == '"' and depth == 0:
            quote = not quote
        elif char in "{(" and not quote:
            depth += 1
        elif char in "})" and not quote:
            depth = max(0, depth - 1)
        if char == "," and depth == 0 and not quote:
            parts.append("".join(current))
            current = []
            continue
        current.append(char)
    if current:
        parts.append("".join(current))
    return [part.strip() for part in parts if part.strip()]


def _strip_delimiters(value: str) -> str:
    value = value.strip().rstrip(",").strip()
    while len(value) >= 2 and (
        (value[0] == "{" and value[-1] == "}")
        or (value[0] == '"' and value[-1] == '"')
    ):
        value = value[1:-1].strip()
    value = value.replace("\\&", "&").replace("~", " ")
    value = re.sub(r"[{}]", "", value)
    return re.sub(r"\s+", " ", value).strip()


def _authors(raw: str) -> list[str]:
    authors: list[str] = []
    for part in re.split(r"\s+and\s+", raw):
        name = part.strip().strip("{}").strip()
        if not name:
            continue
        name = re.sub(r"[{}]", "", name)
        if "," in name:
            last, first = (piece.strip() for piece in name.split(",", 1))
            name = f"{first} {last}".strip()
        authors.append(re.sub(r"\s+", " ", name))
    return authors


def parse_bibtex(text: str) -> list[dict[str, Any]]:
    """Parse a `.bib` string into paper dicts (title, authors, abstract, venue, …).

    Entries without a title are dropped; @string, @comment and @preamble are
    skipped. Everything else is passed through as far as it is known.
    """
    text = text or ""
    papers: list[dict[str, Any]] = []
    position = 0
    while True:
        at = text.find("@", position)
        if at == -1:
            break
        head = re.match(r"@\s*([A-Za-z]+)\s*[{(]", text[at:])
        if not head:
            position = at + 1
            continue
        entry_type = head.group(1).lower()
        open_at = at + head.end() - 1
        opener = text[open_at]
        closer = "}" if opener == "{" else ")"
        depth = 0
        end = -1
        for index in range(open_at, len(text)):
            char = text[index]
            if char == opener:
                depth += 1
            elif char == closer:
                depth -= 1
                if depth == 0:
                    end = index
                    break
        if end == -1:
            break
        position = end + 1
        if entry_type in _SKIP_TYPES:
            continue
        body = text[open_at + 1 : end]
        first = body.find(",")
        if first == -1:
            continue
        fields: dict[str, str] = {}
        for chunk in _split_fields(body[first + 1 :]):
            if "=" not in chunk:
                continue
            name, value = chunk.split("=", 1)
            fields[name.strip().lower()] = _strip_delimiters(value)

        title = fields.get("title", "")
        if not title:
            continue
        eprint = fields.get("eprint", "")
        archive = fields.get("archiveprefix", fields.get("archive", "")).lower()
        arxiv_id = eprint if (eprint and (archive.startswith("arxiv") or re.match(r"^\d{4}\.\d{4,5}", eprint))) else ""
        papers.append(
            {
                "key": body[:first].strip(),
                "title": title,
                "authors": _authors(fields.get("author", "")),
                "abstract": fields.get("abstract", ""),
                "venue": fields.get("journal", fields.get("booktitle", fields.get("publisher", ""))),
                "year": fields.get("year", "")[:4],
                "doi": fields.get("doi", ""),
                "arxiv_id": arxiv_id,
                "url": fields.get("url", ""),
                "source": "bibtex",
            }
        )
    return papers
