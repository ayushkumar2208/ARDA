from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

from app.state import (
    ResearchGap,
    ResearchState,
    add_error,
    mark_agent_completed,
    mark_agent_started,
)


logger = logging.getLogger(__name__)


AGENT_NAME = "gap_agent"


# ============================================================
# TIME
# ============================================================


def _utc_now() -> str:
    return datetime.now(
        timezone.utc
    ).isoformat()


# ============================================================
# TEXT UTILITIES
# ============================================================


def _clean_text(
    value: Any,
) -> str:
    if value is None:
        return ""

    return " ".join(
        str(value).split()
    ).strip()


def _normalize_for_comparison(
    value: str,
) -> str:
    return " ".join(
        _clean_text(value)
        .lower()
        .split()
    )


def _truncate(
    text: str,
    maximum: int = 800,
) -> str:
    text = _clean_text(text)

    if len(text) <= maximum:
        return text

    return (
        text[: maximum - 3]
        + "..."
    )


# ============================================================
# GAP ID
# ============================================================


def _generate_gap_id(
    index: int,
) -> str:
    return f"gap-{index:03d}"


# ============================================================
# GAP CANDIDATE DETECTION
# ============================================================


def _build_gap_from_limitation(
    limitation: str,
    index: int,
    state: ResearchState,
) -> ResearchGap:
    """
    Convert an explicit literature limitation into a
    candidate research gap.

    This stage deliberately calls these "candidate gaps".
    Final novelty verification belongs to the research
    workflow and should be evidence-backed.
    """
    research_query = _clean_text(
        state.get(
            "research_query",
            "",
        )
    )

    limitation = _clean_text(
        limitation
    )

    description = (
        "The retrieved literature contains an "
        "explicitly reported limitation or unresolved "
        f"issue: {limitation}"
    )

    title = (
        "Addressing an unresolved limitation "
        f"in {research_query}"
        if research_query
        else "Addressing an unresolved limitation"
    )

    novelty_reasoning = (
        "This is a candidate gap because the retrieved "
        "literature explicitly reports a limitation, "
        "challenge, or unresolved issue. Additional "
        "literature verification is required before "
        "treating it as a novel research contribution."
    )

    return ResearchGap(
        gap_id=_generate_gap_id(
            index
        ),
        title=_truncate(
            title,
            300,
        ),
        description=_truncate(
            description,
            1000,
        ),
        supporting_evidence=[
            limitation
        ],
        affected_area=_clean_text(
            state.get(
                "domain",
                "",
            )
        ),
        novelty_reasoning=novelty_reasoning,
        confidence=0.60,
    )


# ============================================================
# METHOD-BASED GAPS
# ============================================================


def _build_method_gap(
    state: ResearchState,
    methods: list[str],
    index: int,
) -> ResearchGap | None:
    """
    Generate a candidate methodological gap when the
    literature analysis contains methods but no explicit
    limitation statements.

    This is a candidate only; it is not a claim that the
    method has never been studied.
    """
    if not methods:
        return None

    research_query = _clean_text(
        state.get(
            "research_query",
            "",
        )
    )

    method_text = ", ".join(
        methods[:8]
    )

    title = (
        "Methodological comparison or "
        "extension opportunity"
    )

    description = (
        "The retrieved literature uses the following "
        "methods: "
        f"{method_text}. "
        "A candidate research opportunity is to "
        "systematically compare, extend, or evaluate "
        "these approaches under the stated research "
        "objective."
    )

    if research_query:
        description += (
            f" The opportunity is considered in the "
            f"context of: {research_query}."
        )

    return ResearchGap(
        gap_id=_generate_gap_id(
            index
        ),
        title=title,
        description=_truncate(
            description,
            1200,
        ),
        supporting_evidence=[
            (
                "Observed methods: "
                + method_text
            )
        ],
        affected_area=_clean_text(
            state.get(
                "domain",
                "",
            )
        ),
        novelty_reasoning=(
            "The literature analysis shows the "
            "presence of multiple methods, but this "
            "alone does not establish novelty. "
            "Further source-level verification is "
            "required."
        ),
        confidence=0.40,
    )


# ============================================================
# GAP DEDUPLICATION
# ============================================================


def _deduplicate_gaps(
    gaps: list[ResearchGap],
) -> list[ResearchGap]:
    """
    Remove substantially duplicated candidate gaps.
    """
    unique: list[ResearchGap] = []

    seen: set[str] = set()

    for gap in gaps:
        title = _normalize_for_comparison(
            gap.get(
                "title",
                "",
            )
        )

        description = _normalize_for_comparison(
            gap.get(
                "description",
                "",
            )
        )

        key = (
            title
            + "|"
            + description[:300]
        )

        if key in seen:
            continue

        seen.add(key)

        unique.append(
            gap
        )

    return unique


# ============================================================
# GAP CONFIDENCE
# ============================================================


def _calculate_gap_confidence(
    gap: ResearchGap,
) -> float:
    """
    Calculate a transparent candidate-gap confidence
    based on available supporting information.

    This is not a statistical probability and must not be
    interpreted as proof of novelty.
    """
    score = 0.0

    description = _clean_text(
        gap.get(
            "description",
            "",
        )
    )

    evidence = gap.get(
        "supporting_evidence",
        [],
    )

    reasoning = _clean_text(
        gap.get(
            "novelty_reasoning",
            "",
        )
    )

    if description:
        score += 0.30

    if evidence:
        score += 0.40

    if reasoning:
        score += 0.30

    return round(
        min(
            score,
            1.0,
        ),
        2,
    )


# ============================================================
# GAP RANKING
# ============================================================


def _rank_gaps(
    gaps: list[ResearchGap],
) -> list[ResearchGap]:
    """
    Rank candidate gaps by evidence support and confidence.

    This ranking is an internal processing order, not a
    judgment about scientific importance.
    """
    for gap in gaps:
        gap[
            "confidence"
        ] = _calculate_gap_confidence(
            gap
        )

    return sorted(
        gaps,
        key=lambda gap: (
            float(
                gap.get(
                    "confidence",
                    0.0,
                )
            ),
            len(
                gap.get(
                    "supporting_evidence",
                    [],
                )
            ),
        ),
        reverse=True,
    )


# ============================================================
# SELECT CANDIDATE GAP
# ============================================================


def _select_candidate_gap(
    gaps: list[ResearchGap],
) -> ResearchGap | None:
    """
    Select the first evidence-supported candidate for the
    downstream hypothesis stage.

    The selected gap remains explicitly a candidate gap.
    """
    if not gaps:
        return None

    return gaps[0]


# ============================================================
# GAP ANALYSIS SUMMARY
# ============================================================


def _build_gap_summary(
    state: ResearchState,
    gaps: list[ResearchGap],
) -> str:
    """
    Build a structured summary of candidate research gaps.
    """
    query = _clean_text(
        state.get(
            "research_query",
            "",
        )
    )

    lines: list[str] = []

    lines.append(
        "Candidate Research Gap Analysis"
    )

    lines.append(
        "================================"
    )

    lines.append(
        f"Research Query: {query}"
    )

    lines.append(
        f"Candidate Gaps Identified: {len(gaps)}"
    )

    lines.append("")

    if not gaps:
        lines.append(
            "No candidate research gaps were identified "
            "from the available analysis."
        )

        return "\n".join(
            lines
        )

    for index, gap in enumerate(
        gaps,
        start=1,
    ):
        title = _clean_text(
            gap.get(
                "title",
                "",
            )
        )

        description = _clean_text(
            gap.get(
                "description",
                "",
            )
        )

        confidence = gap.get(
            "confidence",
            0.0,
        )

        evidence = gap.get(
            "supporting_evidence",
            [],
        )

        lines.append(
            f"{index}. {title}"
        )

        lines.append(
            f"Description: {description}"
        )

        lines.append(
            f"Candidate Confidence: {confidence}"
        )

        if evidence:
            lines.append(
                "Supporting Evidence:"
            )

            for item in evidence:
                lines.append(
                    f"- {_clean_text(item)}"
                )

        lines.append(
            "Novelty Note: "
            + _clean_text(
                gap.get(
                    "novelty_reasoning",
                    "",
                )
            )
        )

        lines.append("")

    return "\n".join(
        lines
    )


# ============================================================
# MAIN GAP AGENT
# ============================================================


def run_gap_agent(
    state: ResearchState,
) -> ResearchState:
    """
    Execute ARDA's Gap Identification Agent.

    Responsibilities:

    1. Consume the output of the Analysis Agent.
    2. Examine explicit literature limitations.
    3. Construct candidate research gaps.
    4. Optionally identify methodological opportunities.
    5. Deduplicate candidates.
    6. Attach supporting evidence.
    7. Select a candidate gap for downstream processing.

    Important:
    A candidate gap is NOT automatically considered a novel
    research contribution. Novelty requires evidence-based
    verification against the relevant literature.
    """
    state = mark_agent_started(
        state,
        AGENT_NAME,
    )

    state["status"] = "identifying_gap"
    state["updated_at"] = _utc_now()

    try:
        # ----------------------------------------------------
        # VALIDATE ANALYSIS INPUT
        # ----------------------------------------------------

        evidence = state.get(
            "retrieved_evidence",
            [],
        )

        if not evidence:
            raise ValueError(
                "Gap Agent requires retrieved evidence."
            )

        # ----------------------------------------------------
        # READ ANALYSIS
        # ----------------------------------------------------

        limitations = [
            _clean_text(item)
            for item in state.get(
                "limitations_found",
                [],
            )
            if _clean_text(item)
        ]

        methods = [
            _clean_text(item)
            for item in state.get(
                "common_methods",
                [],
            )
            if _clean_text(item)
        ]

        unresolved = [
            _clean_text(item)
            for item in state.get(
                "unresolved_problems",
                [],
            )
            if _clean_text(item)
        ]

        # ----------------------------------------------------
        # BUILD CANDIDATE GAPS
        # ----------------------------------------------------

        gaps: list[ResearchGap] = []

        gap_index = 1

        # Explicit literature limitations are the strongest
        # input available to this implementation.
        for limitation in limitations:
            gap = _build_gap_from_limitation(
                limitation=limitation,
                index=gap_index,
                state=state,
            )

            gaps.append(
                gap
            )

            gap_index += 1

        # Unresolved problems may contain additional
        # information not represented in limitations_found.
        for problem in unresolved:
            normalized_problem = (
                _normalize_for_comparison(
                    problem
                )
            )

            already_present = any(
                normalized_problem
                in _normalize_for_comparison(
                    evidence_text
                )
                or _normalize_for_comparison(
                    evidence_text
                )
                in normalized_problem
                for gap in gaps
                for evidence_text in gap.get(
                    "supporting_evidence",
                    [],
                )
            )

            if already_present:
                continue

            gap = _build_gap_from_limitation(
                limitation=problem,
                index=gap_index,
                state=state,
            )

            gaps.append(
                gap
            )

            gap_index += 1

        # If no explicit limitations exist, create one
        # methodological opportunity rather than inventing
        # a claim of novelty.
        if not gaps:
            method_gap = _build_method_gap(
                state=state,
                methods=methods,
                index=gap_index,
            )

            if method_gap is not None:
                gaps.append(
                    method_gap
                )

        # ----------------------------------------------------
        # DEDUPLICATE
        # ----------------------------------------------------

        gaps = _deduplicate_gaps(
            gaps
        )

        # ----------------------------------------------------
        # RANK FOR PROCESSING
        # ----------------------------------------------------

        gaps = _rank_gaps(
            gaps
        )

        # ----------------------------------------------------
        # STORE CANDIDATE GAPS
        # ----------------------------------------------------

        state[
            "candidate_gaps"
        ] = gaps

        # ----------------------------------------------------
        # SELECT CANDIDATE
        # ----------------------------------------------------

        selected_gap = (
            _select_candidate_gap(
                gaps
            )
        )

        state[
            "selected_gap"
        ] = selected_gap

        # ----------------------------------------------------
        # STORE GAP SUMMARY
        # ----------------------------------------------------

        state[
            "evidence_summary"
        ] = (
            state.get(
                "evidence_summary",
                "",
            )
            + "\n\n"
            + _build_gap_summary(
                state,
                gaps,
            )
        ).strip()

        # ----------------------------------------------------
        # METADATA
        # ----------------------------------------------------

        metadata = state.get(
            "metadata",
            {},
        )

        metadata[
            "gap_analysis"
        ] = {
            "candidate_gap_count": len(
                gaps
            ),
            "selected_gap_id": (
                selected_gap.get(
                    "gap_id"
                )
                if selected_gap
                else None
            ),
            "has_explicit_limitations": bool(
                limitations
            ),
            "has_methodological_candidate": (
                any(
                    gap.get(
                        "title"
                    )
                    == (
                        "Methodological comparison "
                        "or extension opportunity"
                    )
                    for gap in gaps
                )
            ),
        }

        state[
            "metadata"
        ] = metadata

        # ----------------------------------------------------
        # WARNING WHEN NO GAP FOUND
        # ----------------------------------------------------

        if not gaps:
            warnings = state.get(
                "warnings",
                [],
            )

            warnings.append(
                "No candidate research gap could be "
                "constructed from the retrieved evidence."
            )

            state[
                "warnings"
            ] = warnings

        # ----------------------------------------------------
        # COMPLETE
        # ----------------------------------------------------

        state[
            "updated_at"
        ] = _utc_now()

        return mark_agent_completed(
            state,
            AGENT_NAME,
        )

    except Exception as exc:
        logger.exception(
            "Gap Agent failed."
        )

        state[
            "updated_at"
        ] = _utc_now()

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


async def arun_gap_agent(
    state: ResearchState,
) -> ResearchState:
    """
    Async-compatible Gap Agent entry point.
    """
    return run_gap_agent(
        state
    )


# ============================================================
# LANGGRAPH NODE
# ============================================================


def gap_agent_node(
    state: ResearchState,
) -> ResearchState:
    """
    LangGraph-compatible node.
    """
    return run_gap_agent(
        state
    )