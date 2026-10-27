from __future__ import annotations

import logging
import re
import time
from typing import Any

import requests

from app.config import (
    CROSSREF_MAILTO,
    LITERATURE_SEARCH_MODE,
    MAX_LITERATURE_RESULTS,
    SEMANTIC_SCHOLAR_API_KEY,
)
from app.state import LiteraturePaper


logger = logging.getLogger(__name__)


# ============================================================
# API CONFIGURATION
# ============================================================

SEMANTIC_SCHOLAR_URL = (
    "https://api.semanticscholar.org/graph/v1/paper/search"
)

CROSSREF_URL = "https://api.crossref.org/works"

DEFAULT_TIMEOUT = 20

MAX_RETRIES = 3

RETRY_DELAY = 1.5


# ============================================================
# HTTP SESSION
# ============================================================

_SESSION = requests.Session()

_SESSION.headers.update(
    {
        "User-Agent": (
            "ARDA-Autonomous-Research-Agent/1.0 "
            "(research literature retrieval)"
        ),
        "Accept": "application/json",
    }
)


# ============================================================
# TEXT UTILITIES
# ============================================================


def _normalize_text(value: Any) -> str:
    """
    Convert an arbitrary value into a clean string.
    """
    if value is None:
        return ""

    if isinstance(value, str):
        return re.sub(r"\s+", " ", value).strip()

    return str(value).strip()


def _normalize_title(title: str) -> str:
    """
    Normalize a paper title for duplicate detection.
    """
    title = _normalize_text(title).lower()

    title = re.sub(
        r"[^a-z0-9\s]",
        " ",
        title,
    )

    title = re.sub(
        r"\s+",
        " ",
        title,
    )

    return title.strip()


def _normalize_doi(doi: str) -> str:
    """
    Normalize DOI values.
    """
    doi = _normalize_text(doi).lower()

    doi = doi.replace(
        "https://doi.org/",
        "",
    )

    doi = doi.replace(
        "http://doi.org/",
        "",
    )

    doi = doi.replace(
        "doi:",
        "",
    )

    return doi.strip()


def _tokenize(text: str) -> set[str]:
    """
    Tokenize text for lightweight relevance estimation.
    """
    text = _normalize_text(text).lower()

    return {
        token
        for token in re.findall(
            r"[a-z0-9]+",
            text,
        )
        if len(token) > 2
    }


def _calculate_text_relevance(
    query: str,
    title: str,
    abstract: str,
) -> float:
    """
    Calculate a lightweight lexical relevance score.

    This is not intended to replace embedding similarity.
    It provides a consistent score for sources that do not
    return their own relevance score.
    """
    query_tokens = _tokenize(query)

    if not query_tokens:
        return 0.0

    title_tokens = _tokenize(title)
    abstract_tokens = _tokenize(abstract)

    title_overlap = len(
        query_tokens.intersection(title_tokens)
    )

    abstract_overlap = len(
        query_tokens.intersection(abstract_tokens)
    )

    title_score = title_overlap / len(query_tokens)

    abstract_score = abstract_overlap / len(query_tokens)

    score = (
        title_score * 0.70
        + abstract_score * 0.30
    )

    return round(
        min(score, 1.0),
        4,
    )


# ============================================================
# HTTP HELPERS
# ============================================================


def _get(
    url: str,
    *,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    """
    Perform a GET request with retries.
    """
    last_error: Exception | None = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = _SESSION.get(
                url,
                params=params,
                headers=headers,
                timeout=DEFAULT_TIMEOUT,
            )

            response.raise_for_status()

            return response.json()

        except requests.RequestException as exc:
            last_error = exc

            logger.warning(
                "Literature API request failed "
                "(attempt %s/%s): %s",
                attempt,
                MAX_RETRIES,
                exc,
            )

            if attempt < MAX_RETRIES:
                time.sleep(
                    RETRY_DELAY * attempt
                )

        except ValueError as exc:
            last_error = exc

            logger.error(
                "Invalid JSON response from literature API: %s",
                exc,
            )

            break

    if last_error is not None:
        raise RuntimeError(
            f"Literature API request failed: {last_error}"
        )

    raise RuntimeError(
        "Literature API request failed unexpectedly."
    )


# ============================================================
# AUTHOR PARSING
# ============================================================


def _parse_semantic_scholar_authors(
    authors: Any,
) -> list[str]:
    """
    Convert Semantic Scholar author objects into names.
    """
    if not isinstance(authors, list):
        return []

    result: list[str] = []

    for author in authors:
        if not isinstance(author, dict):
            continue

        name = _normalize_text(
            author.get("name")
        )

        if name:
            result.append(name)

    return result


def _parse_crossref_authors(
    authors: Any,
) -> list[str]:
    """
    Convert Crossref author objects into readable names.
    """
    if not isinstance(authors, list):
        return []

    result: list[str] = []

    for author in authors:
        if not isinstance(author, dict):
            continue

        given = _normalize_text(
            author.get("given")
        )

        family = _normalize_text(
            author.get("family")
        )

        name = " ".join(
            part
            for part in [given, family]
            if part
        )

        if name:
            result.append(name)

    return result


# ============================================================
# SEMANTIC SCHOLAR
# ============================================================


def search_semantic_scholar(
    query: str,
    *,
    limit: int | None = None,
) -> list[LiteraturePaper]:
    """
    Search Semantic Scholar for academic papers.

    Semantic Scholar provides:
    - paper metadata
    - abstracts
    - authors
    - publication year
    - DOI
    - citation count
    - URLs
    """
    query = _normalize_text(query)

    if not query:
        return []

    limit = min(
        limit or MAX_LITERATURE_RESULTS,
        100,
    )

    fields = ",".join(
        [
            "paperId",
            "title",
            "authors",
            "abstract",
            "year",
            "venue",
            "url",
            "externalIds",
            "citationCount",
            "fieldsOfStudy",
        ]
    )

    params = {
        "query": query,
        "limit": limit,
        "fields": fields,
    }

    headers: dict[str, str] = {}

    if SEMANTIC_SCHOLAR_API_KEY:
        headers["x-api-key"] = (
            SEMANTIC_SCHOLAR_API_KEY
        )

    try:
        payload = _get(
            SEMANTIC_SCHOLAR_URL,
            params=params,
            headers=headers,
        )

    except Exception as exc:
        logger.error(
            "Semantic Scholar search failed: %s",
            exc,
        )

        return []

    results = payload.get(
        "data",
        [],
    )

    if not isinstance(results, list):
        return []

    papers: list[LiteraturePaper] = []

    for index, item in enumerate(results):
        if not isinstance(item, dict):
            continue

        title = _normalize_text(
            item.get("title")
        )

        if not title:
            continue

        abstract = _normalize_text(
            item.get("abstract")
        )

        authors = _parse_semantic_scholar_authors(
            item.get("authors")
        )

        external_ids = item.get(
            "externalIds",
            {},
        )

        if not isinstance(external_ids, dict):
            external_ids = {}

        doi = _normalize_doi(
            _normalize_text(
                external_ids.get("DOI")
            )
        )

        paper_id = _normalize_text(
            item.get("paperId")
        )

        url = _normalize_text(
            item.get("url")
        )

        if not url and paper_id:
            url = (
                "https://www.semanticscholar.org/"
                f"paper/{paper_id}"
            )

        year = item.get("year")

        try:
            publication_year = (
                int(year)
                if year is not None
                else None
            )
        except (TypeError, ValueError):
            publication_year = None

        citation_count = item.get(
            "citationCount"
        )

        try:
            citation_count = (
                int(citation_count)
                if citation_count is not None
                else None
            )
        except (TypeError, ValueError):
            citation_count = None

        relevance_score = (
            1.0
            - (
                index
                / max(len(results), 1)
            )
        )

        relevance_score = round(
            max(
                0.0,
                min(
                    relevance_score,
                    1.0,
                ),
            ),
            4,
        )

        fields_of_study = item.get(
            "fieldsOfStudy",
            [],
        )

        keywords: list[str] = []

        if isinstance(
            fields_of_study,
            list,
        ):
            keywords = [
                _normalize_text(field)
                for field in fields_of_study
                if _normalize_text(field)
            ]

        paper = LiteraturePaper(
            paper_id=paper_id,
            title=title,
            authors=authors,
            abstract=abstract,
            publication_year=publication_year,
            venue=_normalize_text(
                item.get("venue")
            ),
            url=url,
            doi=doi,
            source="semantic_scholar",
            relevance_score=relevance_score,
            citation_count=citation_count,
            keywords=keywords,
        )

        papers.append(paper)

    return papers


# ============================================================
# CROSSREF
# ============================================================


def search_crossref(
    query: str,
    *,
    limit: int | None = None,
) -> list[LiteraturePaper]:
    """
    Search Crossref for scholarly publication metadata.
    """
    query = _normalize_text(query)

    if not query:
        return []

    limit = min(
        limit or MAX_LITERATURE_RESULTS,
        100,
    )

    params: dict[str, Any] = {
        "query.bibliographic": query,
        "rows": limit,
        "select": (
            "DOI,title,author,abstract,"
            "published,container-title,"
            "URL,type,publisher"
        ),
    }

    if CROSSREF_MAILTO:
        params["mailto"] = CROSSREF_MAILTO

    try:
        payload = _get(
            CROSSREF_URL,
            params=params,
        )

    except Exception as exc:
        logger.error(
            "Crossref search failed: %s",
            exc,
        )

        return []

    message = payload.get(
        "message",
        {},
    )

    if not isinstance(message, dict):
        return []

    items = message.get(
        "items",
        [],
    )

    if not isinstance(items, list):
        return []

    papers: list[LiteraturePaper] = []

    for item in items:
        if not isinstance(item, dict):
            continue

        raw_title = item.get(
            "title",
            [],
        )

        title = ""

        if isinstance(
            raw_title,
            list,
        ) and raw_title:
            title = _normalize_text(
                raw_title[0]
            )
        elif isinstance(
            raw_title,
            str,
        ):
            title = _normalize_text(
                raw_title
            )

        if not title:
            continue

        abstract = _normalize_text(
            item.get("abstract")
        )

        authors = _parse_crossref_authors(
            item.get("author")
        )

        doi = _normalize_doi(
            _normalize_text(
                item.get("DOI")
            )
        )

        url = _normalize_text(
            item.get("URL")
        )

        if not url and doi:
            url = (
                f"https://doi.org/{doi}"
            )

        published = item.get(
            "published",
            {},
        )

        publication_year: int | None = None

        if isinstance(
            published,
            dict,
        ):
            date_parts = published.get(
                "date-parts",
                [],
            )

            if (
                isinstance(
                    date_parts,
                    list,
                )
                and date_parts
                and isinstance(
                    date_parts[0],
                    list,
                )
                and date_parts[0]
            ):
                try:
                    publication_year = int(
                        date_parts[0][0]
                    )
                except (
                    TypeError,
                    ValueError,
                ):
                    publication_year = None

        container_title = item.get(
            "container-title",
            [],
        )

        venue = ""

        if isinstance(
            container_title,
            list,
        ) and container_title:
            venue = _normalize_text(
                container_title[0]
            )

        relevance_score = (
            _calculate_text_relevance(
                query=query,
                title=title,
                abstract=abstract,
            )
        )

        paper_id = (
            f"crossref:{doi}"
            if doi
            else f"crossref:{_normalize_title(title)}"
        )

        paper = LiteraturePaper(
            paper_id=paper_id,
            title=title,
            authors=authors,
            abstract=abstract,
            publication_year=publication_year,
            venue=venue,
            url=url,
            doi=doi,
            source="crossref",
            relevance_score=relevance_score,
            citation_count=None,
            keywords=[],
        )

        papers.append(paper)

    return papers


# ============================================================
# DEDUPLICATION
# ============================================================


def _paper_identity(
    paper: LiteraturePaper,
) -> str:
    """
    Generate a stable identity for duplicate detection.
    """
    doi = _normalize_doi(
        paper.get("doi", "")
    )

    if doi:
        return f"doi:{doi}"

    paper_id = _normalize_text(
        paper.get("paper_id", "")
    )

    if paper_id:
        return f"id:{paper_id.lower()}"

    title = _normalize_title(
        paper.get("title", "")
    )

    return f"title:{title}"


def deduplicate_papers(
    papers: list[LiteraturePaper],
) -> list[LiteraturePaper]:
    """
    Remove duplicate papers while preserving the
    highest-quality record.
    """
    unique: dict[str, LiteraturePaper] = {}

    for paper in papers:
        identity = _paper_identity(
            paper
        )

        if identity not in unique:
            unique[identity] = paper
            continue

        existing = unique[identity]

        existing_score = existing.get(
            "relevance_score",
            0.0,
        )

        current_score = paper.get(
            "relevance_score",
            0.0,
        )

        if current_score > existing_score:
            unique[identity] = paper
            continue

        # Prefer records containing an abstract.
        if (
            not existing.get("abstract")
            and paper.get("abstract")
        ):
            unique[identity] = paper
            continue

        # Prefer DOI-bearing records.
        if (
            not existing.get("doi")
            and paper.get("doi")
        ):
            unique[identity] = paper

    return list(unique.values())


# ============================================================
# PAPER MERGING
# ============================================================


def _merge_paper_metadata(
    papers: list[LiteraturePaper],
) -> list[LiteraturePaper]:
    """
    Merge complementary metadata between duplicate records.
    """
    merged: dict[str, LiteraturePaper] = {}

    for paper in papers:
        identity = _paper_identity(
            paper
        )

        if identity not in merged:
            merged[identity] = dict(
                paper
            )
            continue

        current = merged[identity]

        if (
            not current.get("abstract")
            and paper.get("abstract")
        ):
            current["abstract"] = paper[
                "abstract"
            ]

        if (
            not current.get("doi")
            and paper.get("doi")
        ):
            current["doi"] = paper["doi"]

        if (
            not current.get("url")
            and paper.get("url")
        ):
            current["url"] = paper["url"]

        if (
            not current.get("venue")
            and paper.get("venue")
        ):
            current["venue"] = paper["venue"]

        if (
            not current.get("authors")
            and paper.get("authors")
        ):
            current["authors"] = paper[
                "authors"
            ]

        current_keywords = set(
            current.get(
                "keywords",
                [],
            )
        )

        paper_keywords = set(
            paper.get(
                "keywords",
                [],
            )
        )

        current["keywords"] = sorted(
            current_keywords.union(
                paper_keywords
            )
        )

        existing_score = current.get(
            "relevance_score",
            0.0,
        )

        new_score = paper.get(
            "relevance_score",
            0.0,
        )

        if new_score > existing_score:
            current["relevance_score"] = (
                new_score
            )

    return list(
        merged.values()
    )


# ============================================================
# RESULT RANKING
# ============================================================


def rank_papers(
    query: str,
    papers: list[LiteraturePaper],
) -> list[LiteraturePaper]:
    """
    Rank papers using relevance, metadata quality,
    and citation information.
    """
    query_tokens = _tokenize(query)

    def ranking_score(
        paper: LiteraturePaper,
    ) -> float:
        title = paper.get(
            "title",
            "",
        )

        abstract = paper.get(
            "abstract",
            "",
        )

        lexical_score = (
            _calculate_text_relevance(
                query=query,
                title=title,
                abstract=abstract,
            )
        )

        provider_score = float(
            paper.get(
                "relevance_score",
                0.0,
            )
        )

        citation_count = paper.get(
            "citation_count"
        )

        citation_score = 0.0

        if citation_count is not None:
            try:
                citation_score = min(
                    float(citation_count)
                    / 1000.0,
                    1.0,
                )
            except (
                TypeError,
                ValueError,
            ):
                citation_score = 0.0

        metadata_score = 0.0

        if abstract:
            metadata_score += 0.10

        if paper.get("doi"):
            metadata_score += 0.05

        if paper.get("authors"):
            metadata_score += 0.05

        score = (
            lexical_score * 0.45
            + provider_score * 0.40
            + citation_score * 0.05
            + metadata_score
        )

        return score

    ranked = sorted(
        papers,
        key=ranking_score,
        reverse=True,
    )

    for paper in ranked:
        paper["relevance_score"] = round(
            ranking_score(paper),
            4,
        )

    return ranked


# ============================================================
# MAIN SEARCH FUNCTION
# ============================================================


def search_literature(
    query: str,
    *,
    limit: int | None = None,
    mode: str | None = None,
) -> list[LiteraturePaper]:
    """
    Main ARDA literature-search interface.

    Supported modes:

        semantic_scholar
        crossref
        hybrid

    Hybrid mode searches multiple academic sources,
    merges metadata, removes duplicates, ranks results,
    and returns the requested number of papers.
    """
    query = _normalize_text(query)

    if not query:
        raise ValueError(
            "Literature search query cannot be empty."
        )

    requested_limit = min(
        limit or MAX_LITERATURE_RESULTS,
        MAX_LITERATURE_RESULTS,
    )

    search_mode = (
        mode
        or LITERATURE_SEARCH_MODE
    ).strip().lower()

    if search_mode not in {
        "semantic_scholar",
        "crossref",
        "hybrid",
    }:
        raise ValueError(
            "Unsupported literature search mode: "
            f"{search_mode}. "
            "Expected one of: "
            "semantic_scholar, crossref, hybrid."
        )

    papers: list[LiteraturePaper] = []

    # --------------------------------------------------------
    # SEMANTIC SCHOLAR
    # --------------------------------------------------------

    if search_mode in {
        "semantic_scholar",
        "hybrid",
    }:
        semantic_limit = requested_limit

        semantic_results = (
            search_semantic_scholar(
                query,
                limit=semantic_limit,
            )
        )

        papers.extend(
            semantic_results
        )

    # --------------------------------------------------------
    # CROSSREF
    # --------------------------------------------------------

    if search_mode in {
        "crossref",
        "hybrid",
    }:
        crossref_limit = requested_limit

        crossref_results = (
            search_crossref(
                query,
                limit=crossref_limit,
            )
        )

        papers.extend(
            crossref_results
        )

    if not papers:
        logger.warning(
            "No literature results found for query: %s",
            query,
        )

        return []

    # --------------------------------------------------------
    # MERGE + DEDUPLICATE
    # --------------------------------------------------------

    papers = deduplicate_papers(
        papers
    )

    papers = _merge_paper_metadata(
        papers
    )

    # --------------------------------------------------------
    # RANK
    # --------------------------------------------------------

    papers = rank_papers(
        query,
        papers,
    )

    # --------------------------------------------------------
    # FINAL LIMIT
    # --------------------------------------------------------

    return papers[
        :requested_limit
    ]


# ============================================================
# SEARCH BY MULTIPLE QUERIES
# ============================================================


def search_multiple_queries(
    queries: list[str],
    *,
    limit_per_query: int | None = None,
    mode: str | None = None,
) -> list[LiteraturePaper]:
    """
    Execute literature searches for multiple queries and
    return one deduplicated ranked collection.

    Useful when the Research Agent decomposes a broad
    research problem into multiple literature questions.
    """
    if not queries:
        return []

    all_papers: list[LiteraturePaper] = []

    for query in queries:
        cleaned_query = _normalize_text(
            query
        )

        if not cleaned_query:
            continue

        try:
            results = search_literature(
                cleaned_query,
                limit=limit_per_query,
                mode=mode,
            )

            all_papers.extend(
                results
            )

        except Exception as exc:
            logger.error(
                "Literature search failed "
                "for query '%s': %s",
                cleaned_query,
                exc,
            )

    if not all_papers:
        return []

    all_papers = deduplicate_papers(
        all_papers
    )

    all_papers = _merge_paper_metadata(
        all_papers
    )

    all_papers = rank_papers(
        " ".join(
            _normalize_text(query)
            for query in queries
        ),
        all_papers,
    )

    max_results = (
        MAX_LITERATURE_RESULTS
    )

    return all_papers[
        :max_results
    ]


# ============================================================
# PAPER SERIALIZATION
# ============================================================


def paper_to_dict(
    paper: LiteraturePaper,
) -> dict[str, Any]:
    """
    Convert a LiteraturePaper TypedDict into a normal
    serializable dictionary.
    """
    return {
        "paper_id": paper.get(
            "paper_id",
            "",
        ),
        "title": paper.get(
            "title",
            "",
        ),
        "authors": paper.get(
            "authors",
            [],
        ),
        "abstract": paper.get(
            "abstract",
            "",
        ),
        "publication_year": paper.get(
            "publication_year"
        ),
        "venue": paper.get(
            "venue",
            "",
        ),
        "url": paper.get(
            "url",
            "",
        ),
        "doi": paper.get(
            "doi",
            "",
        ),
        "source": paper.get(
            "source",
            "",
        ),
        "relevance_score": paper.get(
            "relevance_score",
            0.0,
        ),
        "citation_count": paper.get(
            "citation_count"
        ),
        "keywords": paper.get(
            "keywords",
            [],
        ),
    }


# ============================================================
# SEARCH SUMMARY
# ============================================================


def build_search_summary(
    query: str,
    papers: list[LiteraturePaper],
) -> dict[str, Any]:
    """
    Build structured metadata describing a literature search.

    This can later be stored inside ResearchState.metadata.
    """
    sources: dict[str, int] = {}

    years: list[int] = []

    for paper in papers:
        source = _normalize_text(
            paper.get(
                "source",
                "unknown",
            )
        )

        sources[source] = (
            sources.get(source, 0)
            + 1
        )

        year = paper.get(
            "publication_year"
        )

        if isinstance(
            year,
            int,
        ):
            years.append(year)

    return {
        "query": query,
        "result_count": len(papers),
        "sources": sources,
        "year_range": (
            {
                "min": min(years),
                "max": max(years),
            }
            if years
            else None
        ),
        "average_relevance": (
            round(
                sum(
                    float(
                        paper.get(
                            "relevance_score",
                            0.0,
                        )
                    )
                    for paper in papers
                )
                / len(papers),
                4,
            )
            if papers
            else 0.0
        ),
    }