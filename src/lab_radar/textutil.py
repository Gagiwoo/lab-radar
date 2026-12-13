"""Text matching, sentence helpers and the TF-IDF building blocks.

Two jobs live here:

* phrase matching for the profile's concept facets (still explainable to the phrase),
* the corpus-level statistics — term counts, bigrams, IDF, cosine — that make the
  overlap score reproducible for any domain, with no hand-written synonym list.

Nothing here knows about UAVs, security, medicine or economics.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from functools import lru_cache

_DASHES = {"\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-", "\u2212": "-"}


_DISCLAIMER = re.compile(
    r"\b(?:(?:we|this (?:paper|work|study|article))\s+(?:do|does|did)\s+not\s+"
    r"(?:study|address|consider|treat|model|cover|tackle|handle)"
    r"|we\s+(?:ignore|neglect|leave\s+out|set\s+aside)"
    r"|(?:is|are)\s+(?:not|never)\s+(?:studied|addressed|considered|modelled|modeled|treated)"
    r"|(?:out of|beyond) (?:the |our )?scope(?: of this (?:paper|work))?"
    r"|without\s+considering"
    r"|(?:has|have)\s+nothing\s+to\s+do\s+with"
    r"|(?:is|are)\s+not\s+(?:about|concerned\s+with))\b"
    # Up to where the paper says what it does instead: "we set aside wind and study
    # multi-UAV planning" keeps "study multi-UAV planning".
    r".*?(?=[.;]|,?\s+(?:and|but|while|whereas|instead)\s+(?:we\s+|instead\s+|rather\s+)?"
    r"(?:study|studies|focus|focuses|address|addresses|propose|proposes|present|presents|"
    r"consider|considers|develop|develops|introduce|introduces|design|designs|tackle|tackles|"
    r"solve|solves|plan|plans|model|models)\b|,\s*(?:and\s+)?(?:we|instead|rather)\b|\s+but\b|\s+instead\b|$)",
    re.IGNORECASE | re.DOTALL,
)


def strip_disclaimers(text: str) -> str:
    """Drop the part of a sentence that says what a paper does *not* do.

    "We do not study multi-UAV path planning" is not evidence of multi-UAV path
    planning: the clause from the disclaimer to the end of the sentence is removed
    before concepts are matched.
    """
    text = _CONTRAST.sub(" ", text or "")
    return _DISCLAIMER.sub(" ", text)


# "Unlike prior work on multi-UAV planning, we …": the clause names someone else's
# topic, up to the comma; what follows the comma is still what this paper does.
_CONTRAST = re.compile(
    r"\b(?:(?:unlike|in contrast to|contrary to|as opposed to|compared with|compared to)\s+"
    r"(?:the\s+)?(?:prior|previous|existing|earlier|related|classical|conventional|most)"
    # Someone else's topic, named as an influence: "Inspired by multi-UAV path planning, …"
    r"|(?:inspired|motivated|informed)\s+by|borrowing\s+(?:ideas\s+)?from|in\s+the\s+spirit\s+of"
    r"|analogous\s+to|similar\s+to\s+(?:work|research|methods?)\s+(?:on|in))\b[^,.;]*",
    re.IGNORECASE,
)


def _visible(text: str) -> str:
    """Text as a reader sees it: NFKC (full-width letters, ligatures), without soft
    hyphens, zero-width and other format characters, and without LaTeX command names
    (a PDF or .tex paste: "multi\u00adUAV", "\\emph{turn-rate}")."""
    import unicodedata

    text = unicodedata.normalize("NFKC", text or "")
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Cf")
    return re.sub(r"\\(?:[a-zA-Z]+\*?|[,;:!])", " ", text)


def clean_pasted(text: str) -> str:
    """A pasted or fetched abstract as a reader sees it: format characters gone,
    "\\emph{turn-rate}" → "turn-rate", inline math dollars dropped."""
    import unicodedata

    text = unicodedata.normalize("NFKC", text or "")
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Cf")
    text = re.sub(r"\\(?:leq?|leqslant)(?![a-zA-Z])", "≤", text)
    text = re.sub(r"\\(?:geq?|geqslant)(?![a-zA-Z])", "≥", text)
    text = re.sub(r"\\(?:pm)(?![a-zA-Z])", "±", text).replace("\\%", "%")
    for _ in range(3):
        text = re.sub(r"\\[a-zA-Z]+\*?\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"\\(?:[a-zA-Z]+\*?|[,;:!])", " ", text).replace("$", " ")
    return re.sub(r"[ \t]+", " ", text).strip()


def normalize(text: str) -> str:
    text = _visible(text)
    for bad, good in _DASHES.items():
        text = text.replace(bad, good)
    text = text.lower().replace("\u00b0", " deg ")
    text = re.sub(r"[^a-z0-9\-\s\.]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


@lru_cache(maxsize=4096)
def _phrase_re(phrase: str) -> re.Pattern[str]:
    words = [re.escape(w) for w in normalize(phrase).split()]
    if words:
        # tolerate inflections on the final word: "sandbox" matches "sandboxed",
        # "uav fleet" matches "uav fleets", "enforce" matches "enforcing"
        last = normalize(phrase).split()[-1]
        if last.endswith("s"):
            forms = [last]
        elif last.endswith("e") and len(last) > 3:
            forms = [last, last + "s", last + "d", last[:-1] + "ing"]
        else:
            forms = [last, last + "s", last + "es", last + "ed", last + "ing"]
        words[-1] = "(?:" + "|".join(re.escape(form) for form in forms) + ")"
    body = r"[\s\-]+".join(words)
    return re.compile(r"(?<![a-z0-9])" + body + r"(?![a-z0-9])")


def contains(normalized_text: str, phrase: str) -> bool:
    if not phrase.strip():
        return False
    return bool(_phrase_re(phrase).search(normalized_text))


def contains_any(normalized_text: str, phrases: list[str]) -> list[str]:
    return [p for p in phrases if contains(normalized_text, p)]


# --------------------------------------------------------------- vocabulary
# Function words plus the filler that appears in every abstract in every field:
# keeping them out of the vectors is what makes the cosine comparable across
# disciplines instead of rewarding "we propose a novel method".
_STOP = set(
    """a an and are as at be been being between both by can could do does for from had has have
    how if in into is it its less may more most much no not of on one only or other our out over
    per same should so some such than that the their them then there these they this those thus to
    two under up use used uses using via was we were what when where which while who will with
    within without would also all any each new study studies paper papers article articles
    result results show shows showed shown based approach approaches method methods way
    propose proposes proposed present presents presented introduce introduces introduced
    describe describes described report reports reported investigate investigates investigated
    examine examines examined analyze analyzes analysed analyzed analysis discuss discusses
    consider considers provide provides provides demonstrate demonstrates demonstrated
    achieve achieves achieved obtain obtains obtained find finds found given however thus
    therefore moreover furthermore additionally finally first second third""".split()
)

def _stem(word: str) -> str:
    """Plural folding only: enough to join 'constraint/constraints' without
    the false friends a full stemmer introduces ('process' -> 'proces')."""
    if len(word) <= 4:
        return word
    if word.endswith("ies") and len(word) > 5:
        return word[:-3] + "y"
    if word.endswith("sses"):
        return word[:-2]
    if word.endswith("ses") and not word.endswith("sses"):
        return word[:-2]
    if word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def _soft_fold(word: str) -> str:
    """Gentle fold for phrases: keep the word readable ("increase", "policy")."""
    if len(word) <= 4:
        return word
    if word.endswith("ies") and len(word) > 5:
        return word[:-3] + "y"
    if word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def surface_terms(text: str) -> list[str]:
    """Content words with a gentle plural fold, for phrases that read naturally."""
    out: list[str] = []
    for raw in re.findall(r"[a-z][a-z0-9\-]{1,}", normalize(text)):
        if raw in _STOP or len(raw) < 3:
            continue
        out.append(_soft_fold(raw))
    return out


def content_terms(text: str) -> list[str]:
    """Ordered content unigrams: lowercase, stop-words out, plurals folded."""
    out: list[str] = []
    for raw in re.findall(r"[a-z][a-z0-9\-]{1,}", normalize(text)):
        if raw in _STOP or len(raw) < 3:
            continue
        out.append(_stem(raw))
    return out


def tokens(text: str) -> set[str]:
    return set(content_terms(text))


_ABBREV = (
    "e.g", "i.e", "et al", "vs", "fig", "figs", "eq", "eqs", "ref", "refs", "al", "no",
    "vol", "pp", "cf", "dr", "prof", "st", "sec", "approx", "resp", "etc", "inc", "ltd",
    "u.s", "u.k", "tab", "suppl", "ca", "c.f",
)

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")


def sentences(text: str) -> list[str]:
    """Split on sentence ends, keeping 'e.g.' and 'et al.' inside a sentence."""
    parts = [p.strip() for p in _SENT_SPLIT.split(text.strip()) if p.strip()]
    merged: list[str] = []
    for part in parts:
        if merged and re.search(
            r"\b(" + "|".join(re.escape(a) for a in _ABBREV) + r")\.$", merged[-1], re.I
        ):
            merged[-1] = merged[-1] + " " + part
        else:
            merged.append(part)
    return merged


def best_sentence(text: str, cues: list[str], must: list[str] | None = None) -> str:
    """Return the sentence that best matches the cue words, verbatim."""
    scored: list[tuple[int, str]] = []
    for sentence in sentences(text):
        s_norm = normalize(sentence)
        score = sum(1 for cue in cues if contains(s_norm, cue))
        if must and not all(contains(s_norm, m) for m in must):
            continue
        if score:
            scored.append((score, sentence))
    if not scored:
        return ""
    scored.sort(key=lambda pair: (-pair[0], -len(pair[1])))
    return _shorten(scored[0][1], 260)


def _shorten(text: str, limit: int) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= limit:
        return text
    cut = text.rfind(" ", 0, limit)
    return text[: cut if cut > 0 else limit].rstrip() + "…"


def compact(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def first_sentence(text: str, limit: int = 200) -> str:
    parts = sentences(text)
    return _shorten(parts[0], limit) if parts else ""


def extract_numbers(text: str, units: list[str]) -> list[str]:
    """Find '8 UAVs', '41 %', 'four frameworks' style spans."""
    found: list[str] = []
    for unit in units:
        pattern = re.compile(r"(\d+(?:\.\d+)?)\s*(?:%|percent)?\s*" + unit, re.IGNORECASE)
        for match in pattern.finditer(text):
            span = compact(match.group(0))
            if span not in found:
                found.append(span)
    return found


# Words that may sit between a quantity and the phrase that gives it meaning:
# 'reduces mission completion time **by** 12 %'.
_LEAD_CONNECTORS = {
    "by", "in", "to", "of", "for", "at", "from", "against", "than", "over", "under",
    "with", "into", "on", "per", "across", "between", "within", "after",
}


def _phrase_before(text: str, position: int, words: int) -> str:
    """The noun phrase in front of a quantity, keeping its original wording.

    'it reduces mission completion time by 12 %' -> 'mission completion time by'
    """
    window = text[max(0, position - 120) : position]
    cuts = [window.rfind(mark) for mark in ".;:!?()[]\n"]
    cut = max(cuts) if cuts else -1
    if cut >= 0:
        window = window[cut + 1 :]
    tokens = list(re.finditer(r"[A-Za-z][A-Za-z0-9\-]*", window))
    index = len(tokens) - 1
    connector = ""
    if index >= 0 and tokens[index].group(0).lower() in _LEAD_CONNECTORS:
        connector = tokens[index].group(0)
        index -= 1
    picked: list[str] = []
    while index >= 0 and len(picked) < words:
        token = tokens[index].group(0)
        low = token.lower()
        if low in _STOP or low in _LEAD_CONNECTORS:
            break
        picked.append(token)
        index -= 1
    if not picked:
        return ""
    phrase = " ".join(reversed(picked))
    return f"{phrase} {connector}" if connector else phrase


def _phrase_after(text: str, position: int, words: int) -> str:
    """The words that give a bare percentage its meaning: '7 % shorter makespan'."""
    window = text[position : position + 80]
    picked: list[str] = []
    for match in re.finditer(r"[A-Za-z][A-Za-z0-9\-]*", window):
        token = match.group(0)
        if token.lower() in _STOP or token.lower() in _LEAD_CONNECTORS:
            break
        picked.append(token)
        if len(picked) >= words:
            break
    return " ".join(picked)


def numeric_spans(text: str, limit: int = 3) -> list[str]:
    """Quantity, the word it counts, and the phrase that gives it meaning.

    '12 %' alone says nothing, and lowercasing turns 'UAVs' into 'uavs'; so the
    span keeps the abstract's own casing and carries its context:
    'mission completion time by 12 %', '8 fixed-wing UAVs', '7 % shorter makespan'.
    The unit is whatever noun follows the number, so this works for patients,
    firms, households, cases or seeds without a per-domain list.
    """
    found: list[str] = []
    # Keep the percent sign: normalise() strips it, and the sign is the metric.
    soft = text
    for bad, good in _DASHES.items():
        soft = soft.replace(bad, good)
    soft = re.sub(r"[ \t]+", " ", soft)
    for match in re.finditer(
        r"(\d[\d,]*(?:\.\d+)?)\s*"
        r"(%|percent\b|[A-Za-z][A-Za-z0-9\-/]*(?:\s+[A-Za-z][A-Za-z0-9\-/]*){0,2})?",
        soft,
    ):
        number = match.group(1)
        raw = (match.group(2) or "").strip()
        words: list[str] = []
        tail_words: list[str] = []
        for word in raw.split():
            low = word.lower()
            # A stop word, a preposition or an ordinal suffix ('12th') is not a unit.
            if low in _STOP or low in _LEAD_CONNECTORS or low in {"th", "st", "nd", "rd"}:
                break
            words.append(word)
            if len(words) >= 3:
                break
        unit = " ".join(words)
        if words and words[0].lower() in {"percent", "pct"}:
            unit = "%"
            tail_words = words[1:]
        elif words and words[0].lower() in {"percentage", "percentage-point", "pp"}:
            # '1.8 percentage points' is not '1.8 %' and must not be rewritten as it.
            unit = "percentage points" if any(w.lower().startswith("point") for w in words) else "percentage"
        if unit and unit != "%":
            # The unit already carries its own meaning: '8 fixed-wing UAVs'.
            span = f"{number} {unit}"
        else:
            # A bare number needs the phrase that gives it meaning.
            lead = _phrase_before(soft, match.start(), words=3)
            span = f"{lead} {number}" if lead else number
            if unit == "%":
                span = f"{span} %"
                tail = " ".join(tail_words)
                if not tail:
                    tail = _phrase_after(soft, match.end(), words=2)
                if tail and tail.split()[0].lower() not in {
                    word.lower() for word in span.split()
                }:
                    span = f"{span} {tail}"
        span = re.sub(r"\s+", " ", span).strip(" ,.;")
        if len(span) > 60 or not re.search(r"\d", span):
            continue
        if span not in found:
            found.append(span)
    return found[:limit]


# ------------------------------------------------------------------- n-grams
def sentence_ngrams(text: str, size: int = 2) -> list[str]:
    """Adjacent content n-grams only: 'logistic regression' is a phrase,
    'AUROC against' (with 'of 0.87' removed) is not."""
    out: list[str] = []
    for sentence in sentences(text):
        words = [
            word
            for word in re.findall(r"[a-z0-9][a-z0-9\-]*", normalize(sentence))
            if word not in _STOP and len(word) >= 3 and not word.isdigit()
        ]
        # Adjacency in the raw sentence, not in the filtered list.
        raw = re.findall(r"[a-z0-9][a-z0-9\-]*", normalize(sentence))
        for index in range(len(raw) - size + 1):
            window = raw[index : index + size]
            if any(word in _STOP or len(word) < 3 or word.isdigit() for word in window):
                continue
            out.append(" ".join(_soft_fold(word) for word in window))
    return out


def sentence_bigrams(text: str) -> list[str]:
    return sentence_ngrams(text, 2)


def bigrams(text: str) -> set[str]:
    return set(sentence_bigrams(text))


def dice(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return 2 * len(left & right) / (len(left) + len(right))


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


# ---------------------------------------------------------------------- tf-idf
def tfidf(documents: list[list[str]]) -> tuple[list[dict[str, float]], dict[str, float]]:
    """Sublinear TF × smoothed IDF, L2-normalised.

    ``idf`` is smoothed (log((N+1)/(df+1)) + 1) so a three-document private corpus
    still gives a term that appears in only one document its full weight.
    """
    count = len(documents) or 1
    df: Counter[str] = Counter()
    for terms in documents:
        df.update(set(terms))
    idf = {term: math.log((count + 1) / (freq + 1)) + 1.0 for term, freq in df.items()}

    vectors: list[dict[str, float]] = []
    for terms in documents:
        weights: dict[str, float] = {}
        for term, freq in Counter(terms).items():
            weights[term] = (1.0 + math.log(freq)) * idf.get(term, 1.0)
        norm = math.sqrt(sum(value * value for value in weights.values())) or 1.0
        vectors.append({term: value / norm for term, value in weights.items()})
    return vectors, idf


def cosine(left: dict[str, float], right: dict[str, float]) -> float:
    if not left or not right:
        return 0.0
    if len(right) < len(left):
        left, right = right, left
    return sum(value * right.get(term, 0.0) for term, value in left.items())


def term_weights(terms: list[str], idf: dict[str, float]) -> dict[str, float]:
    """Sublinear TF × IDF without normalisation — used to rank evidence terms."""
    return {
        term: (1.0 + math.log(freq)) * idf.get(term, 1.0)
        for term, freq in Counter(terms).items()
    }
