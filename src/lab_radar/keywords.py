"""Key-concept extraction for a researcher's own papers.

The profile presets were written by hand: a person chose the concepts, their
weights and the facet phrases. Anyone else should not have to. This module turns
pasted papers (BibTeX, arXiv records, or a title and abstract) into the same
structure — concepts with weights and matchable facets — using TF-IDF over the
researcher's own corpus, so the vocabulary comes from their work rather than
from our guesses.

Rules that keep the result explainable:

* a candidate is a unigram or a phrase (two adjacent content terms);
* its score is its TF-IDF mass in the researcher's corpus, with a phrase
  preferred over its parts and a term that recurs across papers boosted;
* the top ``limit`` candidates become concepts, weighted 1.0 down to 0.5, each
  matchable by its own phrase (a one-facet concept).
"""

from __future__ import annotations

import math
import re
from collections import Counter

from . import textutil

PHRASE_BONUS = 1.15      # a two-word phrase carries more of the specific meaning
RECURRENCE_BONUS = 0.35  # a term that appears in several of your papers is a concept

# Words that say how a paper is written, not what it is about. They are dropped
# as single concepts but may still appear inside a phrase ("turn rate").
_VERB_START = {
    "increase", "increases", "reduce", "reduces", "show", "shows", "find", "finds", "use",
    "uses", "propose", "proposes", "present", "presents", "estimate", "estimates", "measure",
    "measures", "compare", "compares", "report", "reports", "study", "studies", "develop",
    "develops", "train", "trains", "test", "tests", "collect", "collects", "apply", "applies",
    "achieve", "achieves", "improve", "improves", "cut", "cuts", "gain", "gains", "drop",
    "drops", "provide", "provides", "describe", "describes", "examine", "examines", "obtain",
    "obtains", "allow", "allows", "require", "requires", "yield", "yields",
}

_LEADING_STOP = {
    "against", "from", "with", "into", "between", "using", "based", "via", "during",
    "among", "across", "within", "without", "toward", "towards", "per", "than", "while",
    "where", "when", "which", "this", "these", "those", "such", "both", "each", "every",
    "under", "over", "after", "before", "because", "however", "also", "only", "not",
}

_GENERIC = {
    "policy", "fixed", "model", "models", "data", "result", "results", "value", "values",
    "case", "cases", "set", "sets", "rate", "rates", "level", "levels", "high", "low",
    "large", "small", "different", "similar", "single", "multiple", "general", "specific",
    "type", "types", "number", "part", "time", "times", "year", "years", "table", "figure",
    "section", "state", "states", "paper", "study", "work", "works", "effect", "effects",
    "factor", "factors", "group", "groups", "test", "tests", "point", "points", "term",
    "terms", "order", "change", "changes", "increase", "decrease", "difference", "quality",
}


def _counts(texts: list[str]) -> tuple[Counter[str], Counter[str]]:
    """Term frequency and document frequency for unigrams and phrases."""
    tf: Counter[str] = Counter()
    df: Counter[str] = Counter()
    for text in texts:
        unigrams = textutil.content_terms(text)
        bigrams = textutil.sentence_ngrams(text, 2)
        trigrams = textutil.sentence_ngrams(text, 3)
        tf.update(unigrams)
        tf.update(bigrams)
        tf.update(trigrams)
        df.update(set(unigrams))
        df.update(set(bigrams) | set(trigrams))
    return tf, df


def _slug(label: str, taken: set[str]) -> str:
    base = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")[:28] or "concept"
    candidate, index = base, 2
    while candidate in taken:
        candidate = f"{base}_{index}"
        index += 1
    taken.add(candidate)
    return candidate


def _title_case(phrase: str, surface: dict[str, str] | None = None) -> str:
    """'electronic health' -> 'Electronic health', but ICU stays ICU."""
    small = {"a", "an", "and", "as", "at", "by", "for", "in", "of", "on", "or", "the", "to", "vs"}
    surface = surface or {}
    words = phrase.split()
    return " ".join(
        surface.get(word, word[:1].upper() + word[1:]) if not (word in small and index) else word
        for index, word in enumerate(words)
    )


def _contained(phrase: str, chosen: list[str]) -> bool:
    terms = set(phrase.split())
    for other in chosen:
        other_terms = set(other.split())
        if terms <= other_terms and len(other_terms) > len(terms):
            return True
    return False


def _surface_forms(texts: list[str]) -> dict[str, str]:
    """Keep the field's own casing for acronyms: ICU, AUROC, LLM."""
    surface: dict[str, str] = {}
    for text in texts:
        for match in re.finditer(r"[A-Za-z][A-Za-z0-9\-]{1,}", text or ""):
            token = match.group(0)
            if len(token) > 1 and token.isupper():
                surface.setdefault(token.lower(), token)
    return surface


def extract_concepts(
    texts: list[str],
    keywords: list[str] | None = None,
    limit: int = 6,
    titles: str = "",
) -> list[dict]:
    """Turn a researcher's own writing into weighted, matchable concepts."""
    texts = [t for t in texts if t and t.strip()]
    chosen: list[str] = []
    concepts: list[dict] = []
    taken_ids: set[str] = set()

    # Explicit keywords come first: the researcher said these matter.
    surface = _surface_forms(texts)
    for keyword in [textutil.compact(k) for k in (keywords or []) if k and k.strip()]:
        if any(keyword.lower() == c["facets"][0][0] for c in concepts):
            continue
        concepts.append(
            {
                "id": _slug(keyword, taken_ids),
                "label": _title_case(keyword),
                "weight": 1.0,
                "facets": [[keyword]],
                "min_facets": 1,
                "source": "keyword",
            }
        )
        chosen.append(keyword.lower())

    if not texts:
        return concepts[:limit]

    documents = [textutil.content_terms(text) for text in texts]
    _, idf = textutil.tfidf(documents)
    tf, df = _counts(texts)
    doc_count = len(documents) or 1
    title_terms = (
        set(textutil.content_terms(titles))
        | set(textutil.sentence_ngrams(titles, 2))
        | set(textutil.sentence_ngrams(titles, 3))
    )

    # Candidates are unigrams that appear at least twice somewhere, or phrases.
    scores: dict[str, float] = {}
    for candidate, freq in tf.items():
        parts = candidate.split()
        if len(parts) > 1 and candidate not in df:
            continue
        if parts[0] in _VERB_START or parts[0] in _LEADING_STOP:
            continue
        if len(parts) > 1 and parts[-1] in _LEADING_STOP:
            continue
        if len(parts) == 1 and (candidate in _GENERIC or (freq < 2 and len(texts) > 1)):
            continue
        # A three-word phrase must earn its place: it recurs or it is in your title.
        if len(parts) == 3 and freq < 2 and candidate not in title_terms:
            continue
        if any(part not in idf for part in parts):
            continue
        idf_mass = sum(idf[part] for part in parts) / len(parts)
        recurrence = 1.0 + RECURRENCE_BONUS * (df[candidate] - 1) / max(doc_count - 1, 1)
        phrase = 1.0 if len(parts) == 1 else PHRASE_BONUS ** (len(parts) - 1)
        score = (1.0 + math.log(freq)) * idf_mass * phrase * recurrence
        if candidate in title_terms:
            score *= 2.0  # a term in your title names your topic
        scores[candidate] = score

    ordered = sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))
    top = ordered[0][1] if ordered else 1.0

    for candidate, score in ordered:
        if len(concepts) >= limit:
            break
        if _contained(candidate, chosen):
            continue
        if any(candidate in textutil.normalize(c["facets"][0][0]) for c in concepts):
            continue
        weight = max(0.5, round(0.5 + 0.5 * (score / top), 2))
        concepts.append(
            {
                "id": _slug(candidate, taken_ids),
                "label": _title_case(candidate, surface),
                "weight": weight,
                "facets": [[candidate]],
                "min_facets": 1,
                "source": "tfidf",
            }
        )
        chosen.append(candidate)

    return concepts[:limit]


def build_query(concepts: list[dict], extra: str = "") -> str:
    """An arXiv query from the concepts: the strongest term AND one of the next two."""
    if extra.strip():
        return extra.strip()
    phrases = [
        textutil.compact(c["facets"][0][0])
        for c in concepts
        if c.get("facets") and c["facets"][0]
    ]
    if not phrases:
        return ""
    head = phrases[0]
    rest = [p for p in phrases[1:3] if p]
    query = f'all:"{head}"'
    if rest:
        query += " AND (" + " OR ".join(f'all:"{p}"' for p in rest) + ")"
    return query


def tagline(concepts: list[dict], limit: int = 3) -> str:
    return " · ".join(c["label"] for c in concepts[:limit])
