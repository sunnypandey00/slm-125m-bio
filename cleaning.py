from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from config import CLEAN

# Biomedical boilerplate patterns
_BOILERPLATE_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        r"^\s*page\s+\d+\s+of\s+\d+\s*$",
        r"^\s*all\s+rights\s+reserved.*$",
        r"^\s*copyright\s*[\(\u00a9c].*$",
        r"^\s*doi\s*:\s*10\.\S+\s*$",
        r"^\s*pmid\s*:\s*\d+.*$",
        r"^\s*pmcid\s*:\s*pmc\d+.*$",
        r"^\s*table\s+of\s+contents\s*$",
        r"^\s*conflict(s)?\s+of\s+interest\s*:\s*none.*$",
        r"^\s*funding\s*:\s*(none|not\s+applicable).*$",
        r"^\s*publisher'?s\s+note\s*:.*$",
        r"^\s*how\s+to\s+cite\s+this\s+article.*$",
        r"^\s*supplementary\s+(material|information|data)\s*$",
        r"^\s*abbreviations\s*:?\s*$",
    )
)

_WHITESPACE = re.compile(r"\s+")
_ALNUM = re.compile(r"[A-Za-z0-9]")
# PMC markup patterns
_PMC_REF_LINK = re.compile(r"\[([^\]]+)\]\(#[^)]+\)(?:\{[^}]*\})?")
_PMC_CITE_GROUP = re.compile(r"\\?\[@[^\]\)]+\\?\]")
_PMC_ATTR = re.compile(r"\{(?:ref-type|#|id)[^}]*\}")
_EMPTY_BRACKETS = re.compile(r"\(\s*(?:;\s*)*\)|\\?\[\s*(?:[,;]\s*)*\\?\]")
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([.,;:])")


def strip_markup(text: str) -> str:
    # Strip PMC markup
    text = _PMC_REF_LINK.sub(r"\1", text)
    text = _PMC_CITE_GROUP.sub("", text)
    text = _PMC_ATTR.sub("", text)
    text = _EMPTY_BRACKETS.sub("", text)
    text = _SPACE_BEFORE_PUNCT.sub(r"\1", text)
    return text


@dataclass(frozen=True)
class CleanResult:
    kept: bool
    text: str
    reason: str
    raw_chars: int
    clean_chars: int
    boilerplate_lines: int = 0


def _nonalnum_ratio(line: str) -> float:
    # Compute symbol ratio
    if not line:
        return 1.0
    alnum = sum(1 for c in line if _ALNUM.match(c))
    return 1.0 - alnum / len(line)


def filter_lines(text: str) -> str:
    # Filter noisy lines
    out: list[str] = []
    for raw in text.splitlines():
        line = _WHITESPACE.sub(" ", raw).strip()
        if len(line) < CLEAN.min_line_chars:
            continue
        if _nonalnum_ratio(line) > CLEAN.max_nonalnum_ratio:
            continue
        out.append(line)
    return "\n".join(out)


def strip_boilerplate(text: str) -> tuple[str, int]:
    # Strip boilerplate lines
    kept_lines: list[str] = []
    removed = 0
    for line in text.splitlines():
        if any(p.match(line) for p in _BOILERPLATE_PATTERNS):
            removed += 1
        else:
            kept_lines.append(line)
    return "\n".join(kept_lines), removed


def is_repetitive(text: str) -> bool:
    # Check ngram repetition
    words = text.split()
    n = CLEAN.ngram_n
    if len(words) < n * 2:
        return False
    grams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    if not grams:
        return False
    counts = Counter(grams)
    top = sum(c for _, c in counts.most_common(CLEAN.repetition_top_k))
    return top / len(grams) > CLEAN.max_repetition_ratio


def _ascii_ratio(text: str) -> float:
    # Compute ascii ratio
    if not text:
        return 0.0
    return sum(1 for c in text if ord(c) < 128) / len(text)


def is_english(text: str) -> bool:
    # Detect English text
    sample = text[: CLEAN.lang_sample_chars]
    ratio = _ascii_ratio(sample)
    if ratio >= CLEAN.ascii_fast_pass:
        return True
    if ratio < CLEAN.ascii_fast_drop:
        return False
    try:
        from langdetect import DetectorFactory, detect

        DetectorFactory.seed = 0
        return detect(sample) == "en"
    except Exception:
        return ratio > 0.92


def clean_document(text: str) -> CleanResult:
    # Run cleaning chain
    raw_chars = len(text)
    step0 = strip_markup(text)
    step1 = filter_lines(step0)
    step2, bp_removed = strip_boilerplate(step1)
    if len(step2) < CLEAN.min_doc_chars:
        return CleanResult(False, "", "too_short", raw_chars, len(step2), bp_removed)
    if is_repetitive(step2):
        return CleanResult(False, "", "repetitive", raw_chars, len(step2), bp_removed)
    if not is_english(step2):
        return CleanResult(False, "", "non_english", raw_chars, len(step2), bp_removed)
    return CleanResult(True, step2, "kept", raw_chars, len(step2), bp_removed)
