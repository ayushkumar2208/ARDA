from __future__ import annotations

import html
import re
from typing import Any


_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")

# Protect decimals (0.7983), abbreviations (U.S., et al., Fig. 2, Dr.), and URLs/DOIs
_ABBREVIATIONS = (
    "U.S.",
    "U.K.",
    "E.U.",
    "et al.",
    "e.g.",
    "i.e.",
    "vs.",
    "Fig.",
    "Figs.",
    "Eq.",
    "Ref.",
    "Vol.",
    "No.",
    "Dr.",
    "Prof.",
    "Mr.",
    "Ms.",
    "Inc.",
    "Ltd.",
    "approx.",
)

_FALSE_POSITIVE_PATTERNS = (
    re.compile(r"\bfuture looks bright\b", re.IGNORECASE),
    re.compile(r"\bachieved competitive performance\b", re.IGNORECASE),
    re.compile(r"\boutperform(s|ed)?\b.*\b(baseline|existing|prior|sota|state-of-the-art)\b", re.IGNORECASE),
    re.compile(r"\bwe evaluated (our|the) (model|method|approach|framework)\b", re.IGNORECASE),
    re.compile(r"\bevaluated the proposed\b", re.IGNORECASE),
    re.compile(r"\bwe propose\b.*\b(architecture|network|framework|model)\b", re.IGNORECASE),
    re.compile(r"\bpromising (results|direction|avenue|tool)\b", re.IGNORECASE),
    re.compile(r"\bdemonstrates? (strong|high|superior|accurate)\b", re.IGNORECASE),
)

_EXPLICIT_LIMITATION_SIGNALS = (
    "limitation",
    "limitations",
    "lack of",
    "lacks",
    "scarcity",
    "insufficient",
    "shortcoming",
    "drawback",
    "bottleneck",
    "poor generalization",
    "poor generalisation",
    "fails to",
    "unable to",
    "remains challenging",
    "remains unclear",
    "unresolved",
    "underexplored",
    "small sample",
    "limited dataset",
    "not validated",
    "high computational cost",
    "bias",
    "overfitting",
)


def sanitize_academic_text(value: Any) -> str:
    """
    Strip JATS/XML/HTML tags, unescape HTML entities, and normalize whitespace
    at provider ingestion time so raw markup never leaks into state or reports.
    """
    if value is None:
        return ""
    text = str(value)
    if not text:
        return ""
    text = html.unescape(text)
    text = _TAG_RE.sub(" ", text)
    text = _WS_RE.sub(" ", text).strip()
    return text


def split_sentences_safe(text: str) -> list[str]:
    """
    Split academic prose into sentences while preserving decimals (0.7983),
    abbreviations (U.S., et al., Fig. 2), initials, DOIs, and URLs.
    """
    cleaned = sanitize_academic_text(text)
    if not cleaned:
        return []

    sentinel = "<DOT>"
    protected = cleaned

    # Protect URLs and DOIs
    protected = re.sub(
        r"(https?://\S+|10\.\d{4,9}/\S+)",
        lambda m: m.group(0).replace(".", sentinel),
        protected,
    )

    # Protect decimals and version numbers (e.g., 0.7983, v1.2)
    protected = re.sub(r"(?<=\d)\.(?=\d)", sentinel, protected)

    # Protect common academic & geographic abbreviations
    for abbr in _ABBREVIATIONS:
        escaped = re.escape(abbr)
        protected = re.sub(
            escaped,
            abbr.replace(".", sentinel),
            protected,
            flags=re.IGNORECASE,
        )

    # Protect single-letter initials like "J. Smith"
    protected = re.sub(r"\b([A-Z])\.(?=\s+[A-Z])", rf"\1{sentinel}", protected)

    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\[(])", protected)
    return [p.replace(sentinel, ".").strip() for p in parts if p.replace(sentinel, ".").strip()]


def is_false_positive_limitation(sentence: str) -> bool:
    """
    Return True if a sentence is a positive/promotional/result statement
    rather than a genuine research limitation or unresolved problem.
    """
    s = sanitize_academic_text(sentence)
    if not s or len(s) < 20:
        return True

    lowered = s.lower()
    has_explicit_signal = any(sig in lowered for sig in _EXPLICIT_LIMITATION_SIGNALS)
    if any(pat.search(s) for pat in _FALSE_POSITIVE_PATTERNS) and not has_explicit_signal:
        return True

    return False
