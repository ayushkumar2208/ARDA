from __future__ import annotations

import logging
import re
import time
import xml.etree.ElementTree as ET
from typing import Any

import requests

from app.config import (
    CROSSREF_MAILTO,
    LITERATURE_SEARCH_MODE,
    MAX_LITERATURE_RESULTS,
    SEMANTIC_SCHOLAR_API_KEY,
)
from app.state import LiteraturePaper
from app.tools.text_sanitizer import sanitize_academic_text


logger = logging.getLogger(__name__)


# ============================================================
# API CONFIGURATION
# ============================================================

SEMANTIC_SCHOLAR_URL = (
    "https://api.semanticscholar.org/graph/v1/paper/search"
)

CROSSREF_URL = "https://api.crossref.org/works"

OPENALEX_URL = "https://api.openalex.org/works"

ARXIV_URL = "https://export.arxiv.org/api/query"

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
    Convert an arbitrary value into a clean, tag-free string.
    """
    if value is None:
        return ""

    if isinstance(value, str):
        return sanitize_academic_text(value)

    return sanitize_academic_text(str(value))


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


def _request_with_retries(
    url: str,
    *,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> requests.Response:
    """
    Perform a GET request with retries and return the raw Response.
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

            return response

        except requests.RequestException as exc:
            last_error = exc
            status_code = getattr(getattr(exc, "response", None), "status_code", None)

            logger.warning(
                "Literature API request failed "
                "(attempt %s/%s): %s",
                attempt,
                MAX_RETRIES,
                exc,
            )

            if status_code == 429:
                break

            if attempt < MAX_RETRIES:
                time.sleep(
                    RETRY_DELAY * attempt
                )

    if last_error is not None:
        raise RuntimeError(
            f"Literature API request failed: {last_error}"
        )

    raise RuntimeError(
        "Literature API request failed unexpectedly."
    )


def _get(
    url: str,
    *,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    """
    Perform a GET request with retries and parse JSON.
    """
    response = _request_with_retries(
        url,
        params=params,
        headers=headers,
    )

    try:
        return response.json()
    except ValueError as exc:
        logger.error(
            "Invalid JSON response from literature API: %s",
            exc,
        )
        raise RuntimeError(
            f"Literature API returned invalid JSON: {exc}"
        ) from exc


def _get_text(
    url: str,
    *,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> str:
    """
    Perform a GET request with retries and return response text.
    """
    response = _request_with_retries(
        url,
        params=params,
        headers=headers,
    )

    return response.text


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
# OPENALEX
# ============================================================


def _reconstruct_openalex_abstract(
    inverted_index: Any,
) -> str:
    """
    Reconstruct plain abstract text from OpenAlex's
    abstract_inverted_index mapping.
    """
    if not isinstance(inverted_index, dict) or not inverted_index:
        return ""

    positions: dict[int, str] = {}

    for word, indices in inverted_index.items():
        if not isinstance(indices, list):
            continue

        for idx in indices:
            if isinstance(idx, int):
                positions[idx] = str(word)

    if not positions:
        return ""

    return _normalize_text(
        " ".join(positions[i] for i in sorted(positions))
    )


def _parse_openalex_authors(
    authorships: Any,
) -> list[str]:
    """
    Convert OpenAlex authorship objects into author names.
    """
    if not isinstance(authorships, list):
        return []

    result: list[str] = []

    for authorship in authorships:
        if not isinstance(authorship, dict):
            continue

        author = authorship.get("author")

        if not isinstance(author, dict):
            continue

        name = _normalize_text(author.get("display_name"))

        if name:
            result.append(name)

    return result


def search_openalex(
    query: str,
    *,
    limit: int | None = None,
) -> list[LiteraturePaper]:
    """
    Search OpenAlex for scholarly works.
    """
    query = _normalize_text(query)

    if not query:
        return []

    limit = min(
        limit or MAX_LITERATURE_RESULTS,
        100,
    )

    params: dict[str, Any] = {
        "search": query,
        "per-page": limit,
        "select": (
            "id,doi,title,authorships,"
            "abstract_inverted_index,publication_year,"
            "primary_location,cited_by_count,"
            "concepts,open_access"
        ),
    }

    if CROSSREF_MAILTO:
        params["mailto"] = CROSSREF_MAILTO

    try:
        payload = _get(
            OPENALEX_URL,
            params=params,
        )
    except Exception as exc:
        logger.error(
            "OpenAlex search failed: %s",
            exc,
        )
        return []

    results = payload.get("results", [])

    if not isinstance(results, list):
        return []

    papers: list[LiteraturePaper] = []

    for index, item in enumerate(results):
        if not isinstance(item, dict):
            continue

        title = _normalize_text(item.get("title"))

        if not title:
            continue

        abstract = _reconstruct_openalex_abstract(
            item.get("abstract_inverted_index")
        )

        authors = _parse_openalex_authors(
            item.get("authorships")
        )

        doi = _normalize_doi(
            _normalize_text(item.get("doi"))
        )

        raw_id = _normalize_text(item.get("id"))
        short_id = raw_id.rsplit("/", 1)[-1] if raw_id else ""
        paper_id = (
            f"openalex:{short_id}"
            if short_id
            else f"openalex:{_normalize_title(title)}"
        )

        open_access = item.get("open_access") or {}
        primary_location = item.get("primary_location") or {}

        oa_url = ""
        is_oa: bool | None = None
        if isinstance(open_access, dict):
            oa_url = _normalize_text(open_access.get("oa_url"))
            if "is_oa" in open_access:
                is_oa = bool(open_access.get("is_oa"))

        pdf_url = ""
        landing_url = ""
        if isinstance(primary_location, dict):
            pdf_url = _normalize_text(primary_location.get("pdf_url"))
            landing_url = _normalize_text(
                primary_location.get("landing_page_url")
            )

        if not pdf_url and oa_url.lower().endswith(".pdf"):
            pdf_url = oa_url

        url = oa_url or landing_url or raw_id or (f"https://doi.org/{doi}" if doi else "")

        venue = ""
        if isinstance(primary_location, dict):
            source_obj = primary_location.get("source")
            if isinstance(source_obj, dict):
                venue = _normalize_text(
                    source_obj.get("display_name")
                )

        year = item.get("publication_year")
        try:
            publication_year = (
                int(year) if year is not None else None
            )
        except (TypeError, ValueError):
            publication_year = None

        cited_by_count = item.get("cited_by_count")
        try:
            citation_count = (
                int(cited_by_count)
                if cited_by_count is not None
                else None
            )
        except (TypeError, ValueError):
            citation_count = None

        concepts = item.get("concepts", [])
        keywords: list[str] = []
        if isinstance(concepts, list):
            for concept in concepts[:5]:
                if isinstance(concept, dict):
                    name = _normalize_text(
                        concept.get("display_name")
                    )
                    if name:
                        keywords.append(name)

        relevance_score = round(
            max(
                0.0,
                min(
                    1.0 - (index / max(len(results), 1)),
                    1.0,
                ),
            ),
            4,
        )

        papers.append(
            LiteraturePaper(
                paper_id=paper_id,
                title=title,
                authors=authors,
                abstract=abstract,
                publication_year=publication_year,
                venue=venue,
                url=url,
                pdf_url=pdf_url,
                doi=doi,
                source="openalex",
                open_access=is_oa,
                relevance_score=relevance_score,
                citation_count=citation_count,
                keywords=keywords,
            )
        )

    return papers


# ============================================================
# ARXIV
# ============================================================


_ARXIV_ATOM_NS = "{http://www.w3.org/2005/Atom}"
_ARXIV_EXT_NS = "{http://arxiv.org/schemas/atom}"


def _build_arxiv_search_query(query: str) -> str:
    """
    Format a free-text query for the arXiv API so multi-word
    queries require matching terms across fields.
    """
    terms = re.findall(r"[a-zA-Z0-9\-]+", query)

    if not terms:
        return f"all:{query}"

    return " AND ".join(f"all:{term}" for term in terms[:8])


def search_arxiv(
    query: str,
    *,
    limit: int | None = None,
) -> list[LiteraturePaper]:
    """
    Search arXiv for preprints and academic papers.
    """
    query = _normalize_text(query)

    if not query:
        return []

    limit = min(
        limit or MAX_LITERATURE_RESULTS,
        100,
    )

    params: dict[str, Any] = {
        "search_query": _build_arxiv_search_query(query),
        "start": 0,
        "max_results": limit,
        "sortBy": "relevance",
        "sortOrder": "descending",
    }

    try:
        xml_text = _get_text(
            ARXIV_URL,
            params=params,
            headers={"Accept": "application/atom+xml"},
        )
        root = ET.fromstring(xml_text)
    except Exception as exc:
        logger.error(
            "arXiv search failed: %s",
            exc,
        )
        return []

    entries = root.findall(f"{_ARXIV_ATOM_NS}entry")

    if not entries:
        return []

    papers: list[LiteraturePaper] = []

    for index, entry in enumerate(entries):
        title_el = entry.find(f"{_ARXIV_ATOM_NS}title")
        title = _normalize_text(
            title_el.text if title_el is not None else ""
        )

        if not title:
            continue

        summary_el = entry.find(f"{_ARXIV_ATOM_NS}summary")
        abstract = _normalize_text(
            summary_el.text if summary_el is not None else ""
        )

        authors: list[str] = []
        for author_el in entry.findall(f"{_ARXIV_ATOM_NS}author"):
            name_el = author_el.find(f"{_ARXIV_ATOM_NS}name")
            name = _normalize_text(
                name_el.text if name_el is not None else ""
            )
            if name:
                authors.append(name)

        id_el = entry.find(f"{_ARXIV_ATOM_NS}id")
        raw_url = _normalize_text(
            id_el.text if id_el is not None else ""
        )

        arxiv_id = (
            raw_url.split("/abs/")[-1]
            if "/abs/" in raw_url
            else raw_url.rsplit("/", 1)[-1]
        )

        paper_id = (
            f"arxiv:{arxiv_id}"
            if arxiv_id
            else f"arxiv:{_normalize_title(title)}"
        )

        published_el = entry.find(f"{_ARXIV_ATOM_NS}published")
        published_text = _normalize_text(
            published_el.text if published_el is not None else ""
        )
        publication_year: int | None = None
        if len(published_text) >= 4:
            try:
                publication_year = int(published_text[:4])
            except ValueError:
                publication_year = None

        doi_el = entry.find(f"{_ARXIV_EXT_NS}doi")
        doi = _normalize_doi(
            _normalize_text(
                doi_el.text if doi_el is not None else ""
            )
        )

        journal_el = entry.find(f"{_ARXIV_EXT_NS}journal_ref")
        venue = _normalize_text(
            journal_el.text if journal_el is not None else ""
        ) or "arXiv"

        keywords = [
            _normalize_text(cat.attrib.get("term"))
            for cat in entry.findall(f"{_ARXIV_ATOM_NS}category")
            if _normalize_text(cat.attrib.get("term"))
        ]

        relevance_score = round(
            max(
                0.0,
                min(
                    1.0 - (index / max(len(entries), 1)),
                    1.0,
                ),
            ),
            4,
        )

        pdf_url = ""
        for link_el in entry.findall(f"{_ARXIV_ATOM_NS}link"):
            if link_el.attrib.get("title") == "pdf":
                pdf_url = _normalize_text(link_el.attrib.get("href"))
                break
        if not pdf_url and arxiv_id:
            pdf_url = f"https://arxiv.org/pdf/{arxiv_id}"

        papers.append(
            LiteraturePaper(
                paper_id=paper_id,
                title=title,
                authors=authors,
                abstract=abstract,
                publication_year=publication_year,
                venue=venue,
                url=raw_url,
                pdf_url=pdf_url,
                doi=doi,
                source="arxiv",
                open_access=True,
                relevance_score=relevance_score,
                citation_count=None,
                keywords=keywords,
            )
        )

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

        openalex
        arxiv
        semantic_scholar
        crossref
        hybrid

    Hybrid mode searches multiple academic sources (OpenAlex,
    arXiv, Semantic Scholar, and Crossref), merges metadata,
    removes duplicates, ranks results, and returns the
    requested number of papers.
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

    valid_modes = {
        "openalex",
        "arxiv",
        "semantic_scholar",
        "crossref",
        "hybrid",
    }

    if search_mode not in valid_modes:
        raise ValueError(
            "Unsupported literature search mode: "
            f"{search_mode}. "
            "Expected one of: "
            "openalex, arxiv, semantic_scholar, crossref, hybrid."
        )

    papers: list[LiteraturePaper] = []

    providers = (
        [
            ("openalex", search_openalex),
            ("arxiv", search_arxiv),
            ("semantic_scholar", search_semantic_scholar),
            ("crossref", search_crossref),
        ]
        if search_mode == "hybrid"
        else [
            (
                search_mode,
                {
                    "openalex": search_openalex,
                    "arxiv": search_arxiv,
                    "semantic_scholar": search_semantic_scholar,
                    "crossref": search_crossref,
                }[search_mode],
            )
        ]
    )

    for _provider_name, provider_fn in providers:
        papers.extend(
            provider_fn(
                query,
                limit=requested_limit,
            )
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


def search_literature_corpus(
    queries: list[str],
    *,
    primary_query: str = "",
    limit_per_query: int = 8,
    max_selected: int = 30,
    year_min: int | None = None,
    year_max: int | None = None,
    mode: str | None = None,
    progress_cb: Any = None,
) -> tuple[list[LiteraturePaper], dict[str, Any]]:
    """
    Staged Deep Research retrieval funnel across all providers:
        queries -> discovered -> deduplicated + merged -> timeline filtered
        -> ranked -> selected corpus.
    Returns (selected_papers, retrieval_stats).
    """
    if not queries:
        return [], {
            "query_count": 0,
            "discovered_count": 0,
            "unique_count": 0,
            "filtered_count": 0,
            "selected_count": 0,
            "provider_counts": {},
        }

    search_mode = (mode or LITERATURE_SEARCH_MODE).strip().lower()
    all_papers: list[LiteraturePaper] = []
    provider_counts: dict[str, int] = {}

    for idx, q in enumerate(queries, start=1):
        cleaned = _normalize_text(q)
        if not cleaned:
            continue
        if callable(progress_cb):
            progress_cb(
                f"Searching academic providers ({idx}/{len(queries)}): {cleaned}",
                {"query_index": idx, "total_queries": len(queries), "query": cleaned},
            )
        try:
            results = search_literature(
                cleaned,
                limit=limit_per_query,
                mode=search_mode,
            )
            for p in results:
                src = _normalize_text(p.get("source")) or "unknown"
                provider_counts[src] = provider_counts.get(src, 0) + 1
            all_papers.extend(results)
        except Exception as exc:
            logger.warning("Corpus query failed for '%s': %s", cleaned, exc)

    discovered_count = len(all_papers)
    if not all_papers:
        return [], {
            "query_count": len(queries),
            "discovered_count": 0,
            "unique_count": 0,
            "filtered_count": 0,
            "selected_count": 0,
            "provider_counts": provider_counts,
        }

    deduped = deduplicate_papers(all_papers)
    merged = _merge_paper_metadata(deduped)
    unique_count = len(merged)

    if year_min is not None or year_max is not None:
        filtered: list[LiteraturePaper] = []
        for p in merged:
            y = p.get("publication_year")
            if y is None:
                filtered.append(p)
                continue
            if year_min is not None and y < year_min:
                continue
            if year_max is not None and y > year_max:
                continue
            filtered.append(p)
        if filtered:
            merged = filtered

    filtered_count = len(merged)
    rank_query = _normalize_text(primary_query) or " ".join(
        _normalize_text(q) for q in queries[:4]
    )
    ranked = rank_papers(rank_query, merged)
    selected = ranked[:max_selected]

    stats = {
        "query_count": len(queries),
        "discovered_count": discovered_count,
        "unique_count": unique_count,
        "filtered_count": filtered_count,
        "selected_count": len(selected),
        "provider_counts": provider_counts,
    }
    return selected, stats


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