from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from typing import Any

from app.state import (
    LiteraturePaper,
    ResearchState,
    add_error,
    append_progress_event,
    mark_agent_completed,
    mark_agent_started,
)
from app.tools.citation_registry import build_citation_registry
from app.tools.gemini_client import generate_json, is_gemini_configured
from app.tools.literature_search import (
    build_search_summary,
    search_literature,
    search_literature_corpus,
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


def _parse_timeline(timeline: str) -> tuple[int | None, int | None]:
    """Extract optional (year_min, year_max) from a timeline string like '2020-2026'."""
    years = [int(y) for y in re.findall(r"\b(19\d{2}|20\d{2})\b", timeline or "")]
    if not years:
        return None, None
    if len(years) == 1:
        return years[0], None
    return min(years), max(years)


def _count_regional_papers(
    papers: list[LiteraturePaper],
    region: str = "India",
) -> int:
    """Count papers whose title, abstract, or venue mentions the target region."""
    needle = _clean_text(region).lower()
    if not needle:
        return 0
    variants = {needle}
    if needle == "india":
        variants.add("indian")
    count = 0
    for p in papers:
        blob = " ".join(
            [
                _clean_text(p.get("title")),
                _clean_text(p.get("abstract")),
                _clean_text(p.get("venue")),
            ]
        ).lower()
        if any(v in blob for v in variants):
            count += 1
    return count


def _plan_deep_research(
    state: ResearchState,
    research_query: str,
) -> dict[str, Any]:
    """
    Stage 1 & 2: Research Understanding + Dynamic Research Planning via Gemini.
    Generates 8-12 topic-specific academic queries plus 2-3 regional queries.
    """
    domain = _clean_text(state.get("domain", ""))
    objective = _clean_text(state.get("objective", ""))
    timeline = _clean_text(state.get("timeline", ""))
    regional_focus = _clean_text(state.get("regional_focus", "India")) or "India"
    constraints = [
        _clean_text(c)
        for c in (state.get("constraints") or [])
        if _clean_text(c)
    ]

    fallback_queries = _build_research_queries(state)
    for suffix in (
        "systematic review",
        "recent advances",
        "methods benchmark",
        "challenges limitations",
        "datasets evaluation",
    ):
        cand = f"{research_query} {suffix}".strip()
        if cand.lower() not in {q.lower() for q in fallback_queries}:
            fallback_queries.append(cand)

    fallback_regional = [
        f"{research_query} {regional_focus}",
        f"{research_query} {regional_focus} study",
    ]

    if not is_gemini_configured():
        return {
            "topic_classification": "exploratory",
            "complexity": "moderate",
            "inferred_domain": domain or "General Research",
            "research_angles": ["survey", "methods", "benchmarks", "limitations", regional_focus],
            "academic_queries": fallback_queries[:10],
            "regional_queries": fallback_regional,
            "planning_rationale": "Fallback heuristic query plan (Gemini API key not configured).",
        }

    prompt = f"""
You are ARDA's Research Planning Module.
Analyze the following research request and design a structured academic search plan.

Research Topic: {research_query}
User-specified Domain: {domain or "Not specified"}
Objective: {objective or "Comprehensive academic investigation"}
Timeline: {timeline or "Not restricted"}
Constraints: {", ".join(constraints) if constraints else "None"}
Regional Focus: {regional_focus}

Instructions:
1. Classify the inquiry type: one of ["broad", "narrow", "exploratory", "comparative", "methodological", "experimental"].
2. Estimate topic complexity: one of ["focused", "moderate", "broad_interdisciplinary"].
3. Infer the primary academic domain if not specified.
4. Identify 6-10 distinct, domain-appropriate research angles for THIS specific topic (do NOT use generic boilerplate).
5. Generate 8-12 concise, high-signal academic search queries (2-6 words each, suitable for OpenAlex, arXiv, Semantic Scholar, and Crossref) covering those angles.
6. Generate 2-3 concise {regional_focus}-specific academic search queries relevant to this topic.

Return ONLY valid JSON with this exact schema:
{{
  "topic_classification": "exploratory",
  "complexity": "moderate",
  "inferred_domain": "...",
  "research_angles": ["..."],
  "academic_queries": ["..."],
  "regional_queries": ["..."],
  "planning_rationale": "..."
}}
""".strip()

    plan = generate_json(prompt, temperature=0.2, default={})
    if not isinstance(plan, dict) or not plan.get("academic_queries"):
        return {
            "topic_classification": "exploratory",
            "complexity": "moderate",
            "inferred_domain": domain or "General Research",
            "research_angles": ["overview", "methods", "benchmarks", "limitations", regional_focus],
            "academic_queries": fallback_queries[:10],
            "regional_queries": fallback_regional,
            "planning_rationale": "Fallback heuristic query plan (Gemini returned invalid plan).",
        }

    academic_queries = [
        _clean_text(q) for q in (plan.get("academic_queries") or []) if _clean_text(q)
    ]
    if research_query.lower() not in {q.lower() for q in academic_queries}:
        academic_queries.insert(0, research_query)

    regional_queries = [
        _clean_text(q) for q in (plan.get("regional_queries") or []) if _clean_text(q)
    ] or fallback_regional

    return {
        "topic_classification": _clean_text(plan.get("topic_classification")) or "exploratory",
        "complexity": _clean_text(plan.get("complexity")) or "moderate",
        "inferred_domain": _clean_text(plan.get("inferred_domain")) or domain or "General Research",
        "research_angles": [
            _clean_text(a) for a in (plan.get("research_angles") or []) if _clean_text(a)
        ],
        "academic_queries": academic_queries[:12],
        "regional_queries": regional_queries[:3],
        "planning_rationale": _clean_text(plan.get("planning_rationale")),
    }


def run_research_agent(
    state: ResearchState,
) -> ResearchState:
    """
    Execute ARDA's Research Agent.
    Supports both 'quick' mode and full multi-stage 'deep' mode.
    """
    state = mark_agent_started(
        state,
        AGENT_NAME,
    )

    state["status"] = "researching"
    state["updated_at"] = _utc_now()

    try:
        research_query = _validate_research_query(state)
        research_mode = (_clean_text(state.get("research_mode")) or "deep").lower()
        regional_focus = _clean_text(state.get("regional_focus")) or "India"
        timeline = _clean_text(state.get("timeline"))
        year_min, year_max = _parse_timeline(timeline)

        state["literature_query"] = research_query

        if research_mode == "quick":
            append_progress_event(
                state,
                "literature_search",
                f"Quick Search: querying academic providers for '{research_query}'...",
            )
            queries = [research_query]
            papers = search_literature(research_query, limit=12)
            retrieval_stats = {
                "query_count": 1,
                "discovered_count": len(papers),
                "unique_count": len(papers),
                "filtered_count": len(papers),
                "selected_count": len(papers),
                "provider_counts": {},
            }
            for p in papers:
                src = _clean_text(p.get("source")) or "unknown"
                retrieval_stats["provider_counts"][src] = (
                    retrieval_stats["provider_counts"].get(src, 0) + 1
                )
        else:
            append_progress_event(
                state,
                "research_planning",
                "Analysing research scope and generating targeted academic search strategy...",
            )
            plan = _plan_deep_research(state, research_query)
            state["research_plan"] = plan
            if not _clean_text(state.get("domain")) and plan.get("inferred_domain"):
                state["domain"] = plan["inferred_domain"]

            academic_queries = list(plan.get("academic_queries") or [research_query])
            regional_queries = list(plan.get("regional_queries") or [])
            queries = []
            seen_q: set[str] = set()
            for q in academic_queries + regional_queries:
                qn = q.lower().strip()
                if qn and qn not in seen_q:
                    seen_q.add(qn)
                    queries.append(q)

            append_progress_event(
                state,
                "research_planning",
                f"Research plan created: {len(queries)} academic queries generated.",
                {"query_count": len(queries), "queries": queries},
            )

            def _progress_cb(msg: str, details: dict[str, Any]) -> None:
                append_progress_event(state, "literature_search", msg, details)

            papers, retrieval_stats = search_literature_corpus(
                queries,
                primary_query=research_query,
                limit_per_query=6,
                max_selected=30,
                year_min=year_min,
                year_max=year_max,
                progress_cb=_progress_cb,
            )

            # Focused regional fallback if regional coverage is low
            regional_hits = _count_regional_papers(papers, regional_focus)
            if regional_hits < 2 and regional_focus:
                append_progress_event(
                    state,
                    "regional_search",
                    f"Low {regional_focus}-specific coverage ({regional_hits} papers); running focused regional search...",
                )
                extra_regional = [
                    f"{research_query} {regional_focus}",
                    f"{research_query} Indian",
                ]
                reg_papers, reg_stats = search_literature_corpus(
                    extra_regional,
                    primary_query=f"{research_query} {regional_focus}",
                    limit_per_query=5,
                    max_selected=8,
                    year_min=year_min,
                    year_max=year_max,
                )
                if reg_papers:
                    papers = _deduplicate_papers(papers + reg_papers)[:32]
                    retrieval_stats["discovered_count"] += reg_stats.get("discovered_count", 0)
                    retrieval_stats["unique_count"] = len(papers)
                    retrieval_stats["selected_count"] = len(papers)

        papers = _deduplicate_papers(papers)

        if not papers:
            warning = f"No literature was retrieved for research query: {research_query}"
            warnings = list(state.get("warnings", []) or [])
            warnings.append(warning)
            state["warnings"] = warnings
            state["literature_search_completed"] = True
            state["literature_papers"] = []
            state["literature_sources"] = []
            state["citation_registry"] = []
            state["retrieval_stats"] = retrieval_stats
            state["research_landscape"] = "No relevant literature was retrieved."
            state["updated_at"] = _utc_now()
            append_progress_event(state, "literature_search", warning)
            return mark_agent_completed(state, AGENT_NAME)

        # Build central citation registry (paper_001 -> [1])
        papers, registry = build_citation_registry(papers)
        state["literature_papers"] = papers
        state["citation_registry"] = registry
        state["literature_sources"] = _collect_sources(papers)
        state["literature_search_completed"] = True
        state["retrieval_stats"] = retrieval_stats

        append_progress_event(
            state,
            "literature_complete",
            (
                f"{retrieval_stats.get('discovered_count', len(papers))} candidate papers discovered, "
                f"{retrieval_stats.get('unique_count', len(papers))} unique, "
                f"{len(papers)} selected."
            ),
            retrieval_stats,
        )

        state["research_landscape"] = _build_research_landscape(papers)

        search_summary = build_search_summary(research_query, papers)
        metadata = dict(state.get("metadata", {}) or {})
        metadata["literature_search"] = search_summary
        metadata["literature_queries"] = queries
        metadata["retrieval_stats"] = retrieval_stats
        state["metadata"] = metadata

        source_counts = search_summary.get("sources", {})
        if source_counts:
            state["common_methods"] = [
                "Literature sources used: " + ", ".join(source_counts.keys())
            ]

        state["updated_at"] = _utc_now()
        return mark_agent_completed(state, AGENT_NAME)

    except Exception as exc:
        logger.exception("Research Agent failed.")
        state["updated_at"] = _utc_now()
        return add_error(
            state,
            f"{AGENT_NAME} failed: {type(exc).__name__}: {exc}",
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