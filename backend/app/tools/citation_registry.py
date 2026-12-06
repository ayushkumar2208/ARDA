from __future__ import annotations

import re
from typing import Any

from app.state import LiteraturePaper


def _clean(value: Any) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def _format_authors(authors: list[str] | None) -> str:
    if not authors:
        return "Unknown Authors"
    cleaned = [_clean(a) for a in authors if _clean(a)]
    if not cleaned:
        return "Unknown Authors"
    if len(cleaned) <= 3:
        return ", ".join(cleaned)
    return f"{cleaned[0]}, {cleaned[1]}, et al."


def build_citation_registry(
    papers: list[LiteraturePaper],
) -> tuple[list[LiteraturePaper], list[dict[str, Any]]]:
    """
    Assign stable source_id ('paper_001', ...) and citation_number (1, 2, ...)
    to every retrieved paper using ONLY real metadata.

    Returns (updated_papers, registry).
    """
    registry: list[dict[str, Any]] = []
    updated_papers: list[LiteraturePaper] = []

    for idx, paper in enumerate(papers, start=1):
        source_id = f"paper_{idx:03d}"
        p = dict(paper)
        p["source_id"] = source_id
        p["citation_number"] = idx

        doi = _clean(p.get("doi"))
        url = _clean(p.get("url"))
        pdf_url = _clean(p.get("pdf_url"))
        if not url and doi:
            url = f"https://doi.org/{doi}"
            p["url"] = url

        entry = {
            "source_id": source_id,
            "citation_number": idx,
            "paper_id": _clean(p.get("paper_id")),
            "title": _clean(p.get("title")) or "Untitled Work",
            "authors": p.get("authors") or [],
            "authors_formatted": _format_authors(p.get("authors")),
            "year": p.get("publication_year"),
            "venue": _clean(p.get("venue")),
            "doi": doi or "DOI unavailable",
            "url": url,
            "pdf_url": pdf_url,
            "provider": _clean(p.get("source")) or "unknown",
            "citation_count": p.get("citation_count"),
            "open_access": p.get("open_access"),
        }
        registry.append(entry)
        updated_papers.append(p)  # type: ignore[arg-type]

    return updated_papers, registry


def format_citation_numbers(
    source_ids: list[str] | None,
    registry: list[dict[str, Any]],
) -> str:
    """
    Convert a list of source_ids (e.g. ['paper_001', 'paper_004']) into
    academic bracket citations '[1], [4]'.
    """
    if not source_ids or not registry:
        return ""

    lookup = {
        entry["source_id"]: entry["citation_number"]
        for entry in registry
        if entry.get("source_id") and entry.get("citation_number")
    }
    nums: list[int] = []
    for sid in source_ids:
        n = lookup.get(str(sid).strip())
        if n is not None and n not in nums:
            nums.append(n)
    if not nums:
        return ""
    return ", ".join(f"[{n}]" for n in sorted(nums))


def resolve_inline_source_ids(
    text: str,
    registry: list[dict[str, Any]],
) -> str:
    """
    Replace any '[paper_001]' or '(paper_001)' tokens in synthesized text
    with canonical '[1]' citations.
    """
    if not text or not registry:
        return text

    lookup = {
        entry["source_id"]: str(entry["citation_number"])
        for entry in registry
        if entry.get("source_id") and entry.get("citation_number")
    }

    def _repl(match: re.Match[str]) -> str:
        sid = match.group(1)
        num = lookup.get(sid)
        return f"[{num}]" if num else ""

    cleaned = re.sub(r"[\[\(](paper_\d{3})[\]\)]", _repl, text)
    cleaned = re.sub(r"\b(paper_\d{3})\b", lambda m: f"[{lookup[m.group(1)]}]" if m.group(1) in lookup else m.group(1), cleaned)
    return cleaned


def format_reference_line(entry: dict[str, Any]) -> str:
    """
    Format a single academic reference strictly from registry metadata.
    Never invents missing fields.
    """
    num = entry.get("citation_number", "")
    authors = entry.get("authors_formatted") or _format_authors(entry.get("authors"))
    year = entry.get("year")
    year_str = f"({year})" if year else "(n.d.)"
    title = entry.get("title") or "Untitled Work"
    venue = entry.get("venue")
    doi = entry.get("doi") or "DOI unavailable"
    url = entry.get("url") or entry.get("pdf_url") or ""
    provider = entry.get("provider") or "unknown"

    parts = [f"[{num}] {authors} {year_str}. {title}."]
    if venue:
        parts.append(f"{venue}.")
    if doi and doi != "DOI unavailable":
        parts.append(f"DOI: {doi}.")
    else:
        parts.append("DOI unavailable.")
    if url:
        parts.append(f"URL: {url}")
    parts.append(f"[Source: {provider}]")
    return " ".join(parts)
