"""Overlap, novelty and duplicate scoring.

Two independent signals are combined, and both are printed with every decision:

1. **Concept coverage** — how much of the researcher's stated research line the
   text touches. This is the profile's own vocabulary (hand-written for the
   presets, extracted from the researcher's papers for a new profile).
2. **Lexical similarity** — TF-IDF cosine against the researcher's own corpus
   plus bigram overlap. This has no per-domain vocabulary at all: the weights
   come from the corpus itself, so the same number is reproducible for a
   medical, economic, NLP or robotics abstract.

The blend is reported in parts (``concept``, ``cosine``, ``bigram``, ``lexical``)
so anyone can recompute the total with the constants below:

    lexical = 0.55 * cosine + 0.45 * bigram
    overlap = min(0.94, (0.70 * concept + 0.30 * min(1, lexical / 0.20)) * penalty)

``LEXICAL_FULL`` is the calibration: across the bundled fixtures, item pairs from
the same research line score 0.05–0.08 blended lexical overlap against the real UAV
bibliography and 0.09–0.24 against the synthetic LLM demo library, while pairs
from a different field score under 0.03, so 0.20 is where "the same conversation"
saturates. It is a text statistic, not a per-domain word list. A corpus that shares
less wording — a real bibliography does — is calibrated through the profile's own
``act_threshold`` (0.50 for the UAV preset, 0.55 for LLM Security), not by editing
this constant. No model is called.
"""

from __future__ import annotations

from typing import Any

from . import textutil
from .models import ConceptRow, Item, Profile, Signals

DUP_SIMILARITY = 0.86
NEAR_DUP_SIMILARITY = 0.62

CONCEPT_WEIGHT = 0.70
LEXICAL_WEIGHT = 0.30
LEXICAL_FULL = 0.20
COSINE_SHARE = 0.55
BIGRAM_SHARE = 0.45

MAX_OVERLAP = 0.94
EVIDENCE_TERMS = 6
EVIDENCE_PHRASES = 3


def _row(concept, text: str, weight: float) -> ConceptRow:
    matched: list[str] = []
    facets_hit: list[int] = []
    for index, facet in enumerate(concept.facets):
        hits = textutil.contains_any(text, facet)
        if hits:
            facets_hit.append(index)
            matched.extend(hits[:3])
    if not facets_hit:
        coverage = 0.0
    elif len(facets_hit) == len(concept.facets):
        coverage = 1.0
    elif len(facets_hit) >= concept.min_facets:
        coverage = 0.6
    else:
        coverage = 0.0
    return ConceptRow(
        id=concept.id,
        label=concept.label,
        weight=weight,
        coverage=coverage,
        matched=matched,
        facets_hit=facets_hit,
        facets_total=len(concept.facets),
    )


def reference_texts(profile: Profile, library: list[dict[str, Any]]) -> list[str]:
    """What the lexical signal compares against: your papers, else your concepts."""
    texts = [
        f"{item.get('title', '')}. {item.get('abstract', '')}".strip()
        for item in library
        if item.get("title") or item.get("abstract")
    ]
    if texts:
        return texts
    return [
        " ".join([concept.label] + [term for facet in concept.facets for term in facet])
        for concept in profile.concepts
    ]


def _evidence(
    item_terms: list[str],
    reference_terms: list[str],
    item_phrases: set[str],
    reference_phrases: set[str],
    idf: dict[str, float],
) -> tuple[list[dict[str, Any]], list[str]]:
    """The shared terms that carry the similarity, ranked by TF-IDF weight."""
    item_weights = textutil.term_weights(item_terms, idf)
    reference_weights = textutil.term_weights(reference_terms, idf)
    shared = set(item_weights) & set(reference_weights)
    ranked = sorted(
        shared,
        key=lambda term: -(min(item_weights[term], reference_weights[term]) * idf.get(term, 1.0)),
    )
    terms = [
        {
            "term": term,
            "idf": round(idf.get(term, 1.0), 2),
            "here": round(item_weights[term], 2),
            "in_yours": round(reference_weights[term], 2),
        }
        for term in ranked[:EVIDENCE_TERMS]
    ]
    phrases = sorted(item_phrases & reference_phrases)[:EVIDENCE_PHRASES]
    return terms, phrases


def compute(
    profile: Profile,
    item: Item,
    library: list[dict[str, Any]],
    preferences: dict[str, Any] | None = None,
) -> Signals:
    preferences = preferences or {}
    overrides = {
        str(k): float(v) for k, v in (preferences.get("weights") or {}).items()
    }
    negative_terms = [str(t) for t in (preferences.get("negative_terms") or [])]

    # Concepts are matched on what the paper claims to do, not on what it disclaims.
    text = textutil.normalize(textutil.strip_disclaimers(item.scored_text))
    rows = [
        _row(concept, text, overrides.get(concept.id, concept.weight))
        for concept in profile.concepts
    ]

    numerator = sum(r.weight * r.coverage for r in rows)
    penalty = 1.0
    negative_hits = textutil.contains_any(text, negative_terms) if negative_terms else []
    if negative_hits:
        # Each distinct rejected topic the paper repeats quiets it a little more.
        penalty = 0.85 ** min(len(negative_hits), 3)
    concept_score = min(1.0, numerator / profile.denominator if profile.denominator else 0.0)

    # ---------------------------------------------------------- lexical block
    refs = reference_texts(profile, library)
    item_terms = textutil.content_terms(item.scored_text)
    item_phrases = textutil.bigrams(item.scored_text)
    reference_docs = [textutil.content_terms(reference) for reference in refs]
    reference_terms = [term for doc in reference_docs for term in doc]
    reference_phrases = set().union(*[textutil.bigrams(r) for r in refs]) if refs else set()

    corpus = [[term for doc in reference_docs for term in doc]] + reference_docs + [item_terms]
    vectors, idf = textutil.tfidf(corpus)
    item_vector = vectors[-1]
    cosine = textutil.cosine(vectors[0], item_vector) if refs else 0.0
    bigram = textutil.dice(item_phrases, reference_phrases) if refs else 0.0
    lexical = COSINE_SHARE * cosine + BIGRAM_SHARE * bigram
    lexical_scaled = min(1.0, lexical / LEXICAL_FULL) if LEXICAL_FULL else 0.0

    overlap = min(
        MAX_OVERLAP,
        (CONCEPT_WEIGHT * concept_score + LEXICAL_WEIGHT * lexical_scaled) * penalty,
    )

    excluded = [
        {"id": rule.get("id", ""), "label": rule.get("label", ""), "terms": hits}
        for rule in profile.exclusions
        if (hits := textutil.contains_any(text, list(rule.get("terms", []))))
    ]

    # -------------------------------------------------- per-paper similarity
    closest = None
    similarity = 0.0
    for index, candidate in enumerate(library):
        candidate_phrases = textutil.bigrams(
            f"{candidate.get('title', '')} {candidate.get('abstract', '')}"
        )
        paper_cosine = textutil.cosine(vectors[1 + index], item_vector)
        paper_bigram = textutil.dice(item_phrases, candidate_phrases)
        score = COSINE_SHARE * paper_cosine + BIGRAM_SHARE * paper_bigram
        if score > similarity:
            similarity = score
            closest = {
                "id": candidate.get("id"),
                "title": candidate.get("title"),
                "venue": candidate.get("venue"),
                "year": candidate.get("year"),
                "authors": list(candidate.get("authors") or []),
                "similarity": round(score, 3),
            }

    evidence, phrases = _evidence(
        item_terms, reference_terms, item_phrases, reference_phrases, idf
    )

    covered = [r for r in rows if r.coverage > 0]
    core_count = sum(1 for r in covered if r.weight >= 0.7 and r.coverage >= 0.6)
    top_weight = max((r.weight for r in covered), default=0.0)

    return Signals(
        overlap=round(overlap, 4),
        rows=rows,
        similarity=round(similarity, 4),
        closest=closest,
        novelty=round(1 - similarity, 4),
        excluded=excluded,
        negative_hits=negative_hits,
        penalty=penalty,
        core_count=core_count,
        top_weight=top_weight,
        concept=round(concept_score, 4),
        cosine=round(cosine, 4),
        bigram=round(bigram, 4),
        lexical=round(lexical, 4),
        lexical_scaled=round(lexical_scaled, 4),
        evidence=evidence,
        phrases=phrases,
    )


def preview(profile: Profile, signals: Signals, cfp_conflict: bool = False) -> str:
    """Decision preview without side effects (used for the cross-profile chip)."""
    if cfp_conflict:
        return "HOLD"
    if not signals.has_signal:
        return "SILENT"
    if signals.similarity >= DUP_SIMILARITY:
        return "SILENT_DUPLICATE"
    if (
        signals.overlap >= profile.act_threshold
        and signals.core_count >= profile.min_core_concepts
        and signals.top_weight >= profile.min_top_weight
    ):
        return "ACT"
    if signals.overlap >= profile.hold_floor:
        return "HOLD"
    return "SILENT"
