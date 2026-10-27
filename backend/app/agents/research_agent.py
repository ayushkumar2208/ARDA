from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

from app.state import (
    LiteraturePaper,
    ResearchState,
    add_error,
    mark_agent_completed,
    mark_agent_started,
)
from app.tools.literature_search import (
    build_search_summary,
    search_literature,
    search_multiple_queries,
)


logger = logging.getLogger(__name__)


AGENT_NAME = "research_agent"


# ============================================================
# TIME
# ============================================================


def _utc_now() -> str:
    """
    Return the current UTC timestamp in ISO-8601 format.
    """
    return datetime.now(
        timezone.utc
    ).isoformat()


# ============================================================
# TEXT UTILITIES
# ============================================================


def _clean_text(
    value: Any,
) -> str:
    """
    Normalize text values.
    """
    if value is None:
        return ""

    return " ".join(
        str(value).split()
    ).strip()


def _build_research_queries(
    state: ResearchState,
) -> list[str]:
    """
    Build literature-search queries from the research state.

    The primary research query is always retained.
    Additional queries are generated from the domain,
    objective, and constraints when available.
    """
    queries: list[str] = []

    research_query = _clean_text(
        state.get(
            "research_query",
            "",
        )
    )

    domain = _clean_text(
        state.get(
            "domain",
            "",
        )
    )

    objective = _clean_text(
        state.get(
            "objective",
            "",
        )
    )

    constraints = [
        _clean_text(item)
        for item in state.get(
            "constraints",
            [],
        )
        if _clean_text(item)
    ]

    if research_query:
        queries.append(
            research_query
        )

    if (
        research_query
        and domain
        and domain.lower()
        not in research_query.lower()
    ):
        queries.append(
            f"{research_query} {domain}"
        )

    if objective:
        if research_query:
            queries.append(
                f"{research_query} {objective}"
            )
        else:
            queries.append(
                objective
            )

    for constraint in constraints:
        if research_query:
            queries.append(
                f"{research_query} {constraint}"
            )

    # Remove duplicates while preserving order.
    unique_queries: list[str] = []

    seen: set[str] = set()

    for query in queries:
        normalized = query.lower().strip()

        if not normalized:
            continue

        if normalized in seen:
            continue

        seen.add(normalized)
        unique_queries.append(query)

    return unique_queries


# ============================================================
# PAPER UTILITIES
# ============================================================


def _paper_key(
    paper: LiteraturePaper,
) -> str:
    """
    Create a stable identity for a paper.
    """
    doi = _clean_text(
        paper.get(
            "doi",
            "",
        )
    ).lower()

    if doi:
        return f"doi:{doi}"

    paper_id = _clean_text(
        paper.get(
            "paper_id",
            "",
        )
    ).lower()

    if paper_id:
        return f"id:{paper_id}"

    title = _clean_text(
        paper.get(
            "title",
            "",
        )
    ).lower()

    return f"title:{title}"


def _deduplicate_papers(
    papers: list[LiteraturePaper],
) -> list[LiteraturePaper]:
    """
    Deduplicate papers while preserving their order.
    """
    unique: dict[
        str,
        LiteraturePaper,
    ] = {}

    for paper in papers:
        key = _paper_key(
            paper
        )

        if key not in unique:
            unique[key] = paper
            continue

        existing = unique[key]

        existing_abstract = _clean_text(
            existing.get(
                "abstract",
                "",
            )
        )

        current_abstract = _clean_text(
            paper.get(
                "abstract",
                "",
            )
        )

        if (
            not existing_abstract
            and current_abstract
        ):
            existing["abstract"] = (
                current_abstract
            )

        if (
            not existing.get("doi")
            and paper.get("doi")
        ):
            existing["doi"] = paper[
                "doi"
            ]

        if (
            not existing.get("url")
            and paper.get("url")
        ):
            existing["url"] = paper[
                "url"
            ]

    return list(
        unique.values()
    )


# ============================================================
# RESEARCH LANDSCAPE
# ============================================================


def _build_research_landscape(
    papers: list[LiteraturePaper],
) -> str:
    """
    Build a structured textual representation of the
    retrieved research landscape.

    This is intentionally factual and metadata-oriented.
    The Analysis Agent will perform deeper interpretation.
    """
    if not papers:
        return (
            "No relevant literature was retrieved."
        )

    lines: list[str] = []

    lines.append(
        "Retrieved Research Literature"
    )

    lines.append(
        "================================"
    )

    for index, paper in enumerate(
        papers,
        start=1,
    ):
        title = _clean_text(
            paper.get(
                "title",
                "Untitled",
            )
        )

        authors = paper.get(
            "authors",
            [],
        )

        if isinstance(
            authors,
            list,
        ):
            author_text = ", ".join(
                _clean_text(author)
                for author in authors[:5]
                if _clean_text(author)
            )
        else:
            author_text = ""

        year = paper.get(
            "publication_year"
        )

        venue = _clean_text(
            paper.get(
                "venue",
                "",
            )
        )

        source = _clean_text(
            paper.get(
                "source",
                "",
            )
        )

        abstract = _clean_text(
            paper.get(
                "abstract",
                "",
            )
        )

        relevance = paper.get(
            "relevance_score",
            0.0,
        )

        lines.append(
            f"\n{index}. {title}"
        )

        if author_text:
            lines.append(
                f"Authors: {author_text}"
            )

        if year:
            lines.append(
                f"Year: {year}"
            )

        if venue:
            lines.append(
                f"Venue: {venue}"
            )

        if source:
            lines.append(
                f"Source: {source}"
            )

        lines.append(
            f"Relevance: {relevance}"
        )

        if abstract:
            lines.append(
                f"Abstract: {abstract}"
            )

    return "\n".join(
        lines
    )


# ============================================================
# SOURCE COLLECTION
# ============================================================


def _collect_sources(
    papers: list[LiteraturePaper],
) -> list[str]:
    """
    Collect unique literature URLs/DOIs.
    """
    sources: list[str] = []

    seen: set[str] = set()

    for paper in papers:
        url = _clean_text(
            paper.get(
                "url",
                "",
            )
        )

        doi = _clean_text(
            paper.get(
                "doi",
                "",
            )
        )

        source = url

        if not source and doi:
            source = (
                f"https://doi.org/{doi}"
            )

        if not source:
            continue

        if source in seen:
            continue

        seen.add(source)
        sources.append(source)

    return sources


# ============================================================
# QUERY VALIDATION
# ============================================================


def _validate_research_query(
    state: ResearchState,
) -> str:
    """
    Validate and return the research query.
    """
    query = _clean_text(
        state.get(
            "research_query",
            "",
        )
    )

    if not query:
        raise ValueError(
            "Research query is required."
        )

    if len(query) < 3:
        raise ValueError(
            "Research query is too short."
        )

    return query


# ============================================================
# MAIN RESEARCH AGENT
# ============================================================


def run_research_agent(
    state: ResearchState,
) -> ResearchState:
    """
    Execute ARDA's Research Agent.

    Responsibilities:

    1. Validate the research problem.
    2. Build literature-search queries.
    3. Search academic literature.
    4. Deduplicate retrieved papers.
    5. Store literature metadata in ResearchState.
    6. Build the initial research landscape.
    7. Record literature-search metadata.
    8. Mark the Research Agent as completed.

    The Research Agent retrieves evidence.
    It does not perform final gap identification,
    hypothesis generation, experiment design, or evaluation.
    Those responsibilities belong to later ARDA agents.
    """
    state = mark_agent_started(
        state,
        AGENT_NAME,
    )

    state["status"] = "researching"
    state["updated_at"] = _utc_now()

    try:
        # ----------------------------------------------------
        # VALIDATE QUERY
        # ----------------------------------------------------

        research_query = (
            _validate_research_query(
                state
            )
        )

        # ----------------------------------------------------
        # BUILD SEARCH QUERIES
        # ----------------------------------------------------

        queries = _build_research_queries(
            state
        )

        if not queries:
            raise ValueError(
                "Unable to construct literature-search queries."
            )

        # ----------------------------------------------------
        # STORE PRIMARY LITERATURE QUERY
        # ----------------------------------------------------

        state["literature_query"] = (
            research_query
        )

        # ----------------------------------------------------
        # SEARCH LITERATURE
        # ----------------------------------------------------

        max_iterations = state.get(
            "max_iterations",
            3,
        )

        # Literature retrieval is independent of
        # research refinement iterations. The iteration
        # value is not used to limit the search itself.
        _ = max_iterations

        if len(queries) == 1:
            papers = search_literature(
                queries[0]
            )
        else:
            papers = search_multiple_queries(
                queries
            )

        # ----------------------------------------------------
        # VALIDATE SEARCH RESULT
        # ----------------------------------------------------

        papers = _deduplicate_papers(
            papers
        )

        if not papers:
            warning = (
                "No literature was retrieved "
                f"for research query: {research_query}"
            )

            warnings = state.get(
                "warnings",
                [],
            )

            warnings.append(
                warning
            )

            state["warnings"] = warnings

            state[
                "literature_search_completed"
            ] = True

            state[
                "literature_papers"
            ] = []

            state[
                "literature_sources"
            ] = []

            state[
                "research_landscape"
            ] = (
                "No relevant literature "
                "was retrieved."
            )

            state[
                "updated_at"
            ] = _utc_now()

            return mark_agent_completed(
                state,
                AGENT_NAME,
            )

        # ----------------------------------------------------
        # STORE PAPERS
        # ----------------------------------------------------

        state[
            "literature_papers"
        ] = papers

        state[
            "literature_sources"
        ] = _collect_sources(
            papers
        )

        state[
            "literature_search_completed"
        ] = True

        # ----------------------------------------------------
        # BUILD RESEARCH LANDSCAPE
        # ----------------------------------------------------

        state[
            "research_landscape"
        ] = _build_research_landscape(
            papers
        )

        # ----------------------------------------------------
        # STORE SEARCH METADATA
        # ----------------------------------------------------

        search_summary = (
            build_search_summary(
                research_query,
                papers,
            )
        )

        metadata = state.get(
            "metadata",
            {},
        )

        metadata[
            "literature_search"
        ] = search_summary

        metadata[
            "literature_queries"
        ] = queries

        state["metadata"] = metadata

        # ----------------------------------------------------
        # STORE TOP-LEVEL FINDINGS
        # ----------------------------------------------------

        source_counts = (
            search_summary.get(
                "sources",
                {},
            )
        )

        if source_counts:
            state[
                "common_methods"
            ] = [
                (
                    "Literature sources used: "
                    + ", ".join(
                        source_counts.keys()
                    )
                )
            ]

        # ----------------------------------------------------
        # COMPLETE
        # ----------------------------------------------------

        state["updated_at"] = _utc_now()

        return mark_agent_completed(
            state,
            AGENT_NAME,
        )

    except Exception as exc:
        logger.exception(
            "Research Agent failed."
        )

        state["updated_at"] = _utc_now()

        return add_error(
            state,
            (
                f"{AGENT_NAME} failed: "
                f"{type(exc).__name__}: {exc}"
            ),
        )


# ============================================================
# ASYNC ENTRY POINT
# ============================================================


async def arun_research_agent(
    state: ResearchState,
) -> ResearchState:
    """
    Async-compatible entry point for LangGraph/FastAPI.

    The underlying literature APIs are currently accessed
    through the synchronous search implementation. This
    wrapper provides a stable async interface for the
    application layer.
    """
    return run_research_agent(
        state
    )


# ============================================================
# LANGGRAPH NODE
# ============================================================


def research_agent_node(
    state: ResearchState,
) -> ResearchState:
    """
    LangGraph-compatible node function.

    LangGraph can directly use this function in the graph:

        graph.add_node(
            "research",
            research_agent_node,
        )
    """
    return run_research_agent(
        state
    )