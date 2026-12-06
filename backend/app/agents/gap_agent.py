from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

from app.state import (
    ResearchGap,
    ResearchState,
    add_error,
    append_progress_event,
    mark_agent_completed,
    mark_agent_started,
)
from app.tools.gemini_client import generate_json, is_gemini_configured
from app.tools.text_sanitizer import is_false_positive_limitation, sanitize_academic_text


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
    return sanitize_academic_text(value)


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
    Calculate a transparent heuristic Evidence Support Confidence (0.50-0.92).

    Factors:
    - Number of independent supporting papers
    - Explicitness of why_gap_exists / unresolved_problem
    - Presence of a concrete research_opportunity

    This is NOT a calibrated statistical probability or proof of novelty.
    """
    source_ids = [
        _clean_text(s)
        for s in (gap.get("supporting_source_ids") or [])  # type: ignore[arg-type]
        if _clean_text(s)
    ]
    evidence = [
        _clean_text(e)
        for e in (gap.get("supporting_evidence") or [])
        if _clean_text(e)
    ]
    support_count = max(len(set(source_ids)), len(set(evidence)))

    if support_count >= 4:
        base = 0.84
    elif support_count == 3:
        base = 0.77
    elif support_count == 2:
        base = 0.69
    elif support_count == 1:
        base = 0.56
    else:
        base = 0.48

    if _clean_text(gap.get("why_gap_exists")) or _clean_text(gap.get("unresolved_problem")):
        base += 0.04
    if _clean_text(gap.get("research_opportunity")):
        base += 0.03

    # Blend gently if Gemini supplied a prior confidence in [0.50, 0.92]
    prior = gap.get("confidence")
    if isinstance(prior, (int, float)) and 0.45 <= float(prior) <= 0.95:
        base = base * 0.65 + float(prior) * 0.35

    return round(max(0.45, min(base, 0.92)), 2)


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


def _generate_deep_gaps_llm(
    state: ResearchState,
) -> list[ResearchGap]:
    """
    Use Gemini + structured_evidence + landscape_analysis to produce
    concrete, evidence-backed research gaps.
    """
    structured = state.get("structured_evidence") or []
    landscape = state.get("landscape_analysis") or {}
    india_ls = state.get("india_research_landscape") or {}

    ev_lines = []
    for ev in structured[:20]:
        sid = ev.get("source_id", "")
        ev_lines.append(
            f"[{sid}] {ev.get('title', '')} | Finding: {ev.get('important_findings', '')} | "
            f"Limitation: {ev.get('limitations', '')} | Future: {ev.get('future_work', '')}"
        )

    prompt = f"""
You are ARDA's Research Gap Discovery Agent.
Topic: {_clean_text(state.get("research_query"))}
Domain: {_clean_text(state.get("domain"))}
Objective: {_clean_text(state.get("objective"))}

Existing Research Summary:
{_clean_text(landscape.get("what_already_exists") or state.get("research_landscape"))}

Regional ({state.get("regional_focus") or "India"}) Summary:
{_clean_text(india_ls.get("summary"))}

Structured Evidence:
{chr(10).join(ev_lines)}

Identify 3 to 5 specific, evidence-backed research gaps.
Avoid vague statements like "More research is required."
Every gap must cite supporting [paper_XXX] IDs from the evidence above.

Return ONLY a JSON array of objects with exact keys:
[
  {{
    "title": "...",
    "existing_research": "What has already been attempted [paper_XXX].",
    "evidence_summary": "Specific findings/limitations from retrieved papers [paper_XXX].",
    "unresolved_problem": "Exactly what remains unknown or weak.",
    "why_gap_exists": "e.g., limited datasets, methodological limitations, lack of regional studies, poor generalization, missing comparisons.",
    "research_opportunity": "...",
    "potential_impact": "High/Medium/Low with brief justification.",
    "feasibility": "High/Medium/Low with brief justification.",
    "confidence": 0.8,
    "supporting_source_ids": ["paper_001"]
  }}
]
""".strip()

    parsed = generate_json(prompt, temperature=0.2, default=[])
    if isinstance(parsed, dict) and isinstance(parsed.get("gaps"), list):
        parsed = parsed["gaps"]
    if not isinstance(parsed, list):
        return []

    gaps: list[ResearchGap] = []
    for idx, item in enumerate(parsed[:5], start=1):
        if not isinstance(item, dict) or not _clean_text(item.get("title")):
            continue
        source_ids = [
            _clean_text(s) for s in (item.get("supporting_source_ids") or []) if _clean_text(s)
        ]
        try:
            conf = max(0.2, min(float(item.get("confidence", 0.7)), 0.95))
        except (TypeError, ValueError):
            conf = 0.7

        unresolved = _clean_text(item.get("unresolved_problem"))
        existing = _clean_text(item.get("existing_research"))
        why = _clean_text(item.get("why_gap_exists"))
        opportunity = _clean_text(item.get("research_opportunity"))

        gap = ResearchGap(
            gap_id=_generate_gap_id(idx),
            title=_clean_text(item.get("title")),
            description=f"{existing} Unresolved: {unresolved} Why it exists: {why}".strip(),
            supporting_evidence=[_clean_text(item.get("evidence_summary"))] if _clean_text(item.get("evidence_summary")) else [],
            affected_area=_clean_text(state.get("domain")) or "Research domain",
            novelty_reasoning=f"Potential opportunity: {opportunity}",
            confidence=round(conf, 4),
        )
        # Attach extended structured fields
        gap["existing_research"] = existing  # type: ignore[typeddict-unknown-key]
        gap["evidence_summary"] = _clean_text(item.get("evidence_summary"))  # type: ignore[typeddict-unknown-key]
        gap["unresolved_problem"] = unresolved  # type: ignore[typeddict-unknown-key]
        gap["why_gap_exists"] = why  # type: ignore[typeddict-unknown-key]
        gap["research_opportunity"] = opportunity  # type: ignore[typeddict-unknown-key]
        gap["potential_impact"] = _clean_text(item.get("potential_impact"))  # type: ignore[typeddict-unknown-key]
        gap["feasibility"] = _clean_text(item.get("feasibility"))  # type: ignore[typeddict-unknown-key]
        gap["supporting_source_ids"] = source_ids  # type: ignore[typeddict-unknown-key]
        gaps.append(gap)

    return gaps


def _generate_and_rank_candidates_llm(
    state: ResearchState,
    gaps: list[ResearchGap],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any] | None]:
    """
    Propose 3-5 candidate research directions from the identified gaps,
    score them with transparent heuristic ARDA decision scores, and select
    the highest-priority candidate.
    """
    if not gaps or not is_gemini_configured():
        return [], [], None

    gap_blocks = []
    for g in gaps:
        gap_blocks.append(
            f"{g.get('gap_id')}: {g.get('title')} | Unresolved: {g.get('unresolved_problem', g.get('description'))} | "
            f"Sources: {', '.join(g.get('supporting_source_ids', []))}"
        )

    prompt = f"""
You are ARDA's Research Direction & Decision Agent.
Topic: {_clean_text(state.get("research_query"))}
Objective: {_clean_text(state.get("objective"))}
Constraints: {", ".join(state.get("constraints") or []) or "None"}

Identified Research Gaps:
{chr(10).join(gap_blocks)}

Propose 3 to 5 concrete candidate research directions addressing these gaps.
Use cautious academic phrasing ("candidate research direction", "potential research opportunity", "underexplored direction") — do NOT claim unverified novelty.
Score each candidate on a 1-10 integer scale for transparent heuristic decision ranking.

Return ONLY a JSON array:
[
  {{
    "title": "...",
    "research_problem": "...",
    "supporting_gap_id": "gap_01",
    "supporting_gap_title": "...",
    "research_question": "...",
    "existing_work": "...",
    "unresolved_aspect": "...",
    "proposed_approach": "...",
    "possible_methodology": "...",
    "required_resources": "...",
    "feasibility": "High/Medium/Low",
    "potential_contribution": "...",
    "limitations_risks": "...",
    "supporting_source_ids": ["paper_001"],
    "scores": {{
      "evidence_gap": 8,
      "evidence_support": 8,
      "objective_relevance": 9,
      "potential_impact": 8,
      "feasibility": 7,
      "data_availability": 7,
      "estimated_novelty": 7
    }}
  }}
]
""".strip()

    parsed = generate_json(prompt, temperature=0.25, default=[])
    if isinstance(parsed, dict) and isinstance(parsed.get("candidates"), list):
        parsed = parsed["candidates"]
    if not isinstance(parsed, list) or not parsed:
        return [], [], None

    weights = {
        "evidence_gap": 0.20,
        "evidence_support": 0.18,
        "objective_relevance": 0.18,
        "potential_impact": 0.16,
        "feasibility": 0.12,
        "data_availability": 0.08,
        "estimated_novelty": 0.08,
    }

    candidates: list[dict[str, Any]] = []
    ranking: list[dict[str, Any]] = []

    for idx, item in enumerate(parsed[:5], start=1):
        if not isinstance(item, dict) or not _clean_text(item.get("title")):
            continue
        cid = f"cand_{idx:02d}"
        raw_scores = item.get("scores") if isinstance(item.get("scores"), dict) else {}
        clean_scores: dict[str, int] = {}
        weighted = 0.0
        for factor, w in weights.items():
            try:
                val = max(1, min(10, int(round(float(raw_scores.get(factor, 6))))))
            except (TypeError, ValueError):
                val = 6
            clean_scores[factor] = val
            weighted += val * w

        overall = round(weighted, 2)
        cand = {
            "candidate_id": cid,
            "title": _clean_text(item.get("title")),
            "research_problem": _clean_text(item.get("research_problem")),
            "supporting_gap_id": _clean_text(item.get("supporting_gap_id")),
            "supporting_gap_title": _clean_text(item.get("supporting_gap_title")),
            "research_question": _clean_text(item.get("research_question")),
            "existing_work": _clean_text(item.get("existing_work")),
            "unresolved_aspect": _clean_text(item.get("unresolved_aspect")),
            "proposed_approach": _clean_text(item.get("proposed_approach")),
            "possible_methodology": _clean_text(item.get("possible_methodology")),
            "required_resources": _clean_text(item.get("required_resources")),
            "feasibility": _clean_text(item.get("feasibility")),
            "potential_contribution": _clean_text(item.get("potential_contribution")),
            "limitations_risks": _clean_text(item.get("limitations_risks")),
            "supporting_source_ids": [
                _clean_text(s) for s in (item.get("supporting_source_ids") or []) if _clean_text(s)
            ],
            "heuristic_scores": clean_scores,
            "overall_priority_score": overall,
        }
        candidates.append(cand)
        ranking.append(
            {
                "candidate_id": cid,
                "title": cand["title"],
                "scores": clean_scores,
                "overall_priority_score": overall,
                "score_note": "Heuristic ARDA decision score (1-10), not a scientifically validated metric.",
            }
        )

    ranking.sort(key=lambda r: r["overall_priority_score"], reverse=True)
    candidates.sort(key=lambda c: c["overall_priority_score"], reverse=True)

    selected = candidates[0] if candidates else None
    if selected:
        s = selected["heuristic_scores"]
        selected["selection_rationale"] = (
            f"Selected '{selected['title']}' with highest heuristic ARDA priority score "
            f"({selected['overall_priority_score']}/10), driven by evidence gap ({s['evidence_gap']}/10), "
            f"evidence support ({s['evidence_support']}/10), objective relevance ({s['objective_relevance']}/10), "
            f"and feasibility ({s['feasibility']}/10)."
        )

    return candidates, ranking, selected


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

        research_mode = (_clean_text(state.get("research_mode")) or "deep").lower()
        gaps: list[ResearchGap] = []

        if is_gemini_configured():
            append_progress_event(
                state,
                "gap_identification",
                "Synthesizing clustered, evidence-backed research gaps...",
            )
            gaps = _generate_deep_gaps_llm(state)

        gap_index = len(gaps) + 1

        if not gaps:
            # Conservative fallback: filter false positives, deduplicate, and cap at 5
            warnings = list(state.get("warnings", []) or [])
            if is_gemini_configured():
                warnings.append(
                    "Automated gap synthesis was unavailable; conservative evidence extraction was used."
                )
                state["warnings"] = warnings

            for limitation in limitations:
                if is_false_positive_limitation(limitation):
                    continue
                gap = _build_gap_from_limitation(
                    limitation=limitation,
                    index=gap_index,
                    state=state,
                )
                # Replace generic title with a concise topic-derived phrase
                snippet = limitation.split(":", 1)[-1].strip()
                words = [w for w in snippet.split() if len(w) > 2][:7]
                if words:
                    gap["title"] = _truncate(" ".join(words).rstrip(".,;:") + " (Conservative Extraction)", 110)
                gaps.append(gap)
                gap_index += 1
                if len(gaps) >= 5:
                    break

            if len(gaps) < 5:
                for problem in unresolved:
                    if is_false_positive_limitation(problem):
                        continue
                    normalized_problem = _normalize_for_comparison(problem)
                    already_present = any(
                        normalized_problem in _normalize_for_comparison(evidence_text)
                        or _normalize_for_comparison(evidence_text) in normalized_problem
                        for gap in gaps
                        for evidence_text in gap.get("supporting_evidence", [])
                    )
                    if already_present:
                        continue
                    gap = _build_gap_from_limitation(
                        limitation=problem,
                        index=gap_index,
                        state=state,
                    )
                    snippet = problem.split(":", 1)[-1].strip()
                    words = [w for w in snippet.split() if len(w) > 2][:7]
                    if words:
                        gap["title"] = _truncate(" ".join(words).rstrip(".,;:") + " (Conservative Extraction)", 110)
                    gaps.append(gap)
                    gap_index += 1
                    if len(gaps) >= 5:
                        break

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

        # ----------------------------------------------------
        # CANDIDATE DIRECTIONS & RANKING (DEEP RESEARCH)
        # ----------------------------------------------------
        if research_mode != "quick" and is_gemini_configured() and gaps:
            append_progress_event(
                state,
                "candidate_generation",
                f"Identified {len(gaps)} gaps; generating and ranking candidate research directions...",
                {"gap_count": len(gaps)},
            )
            candidates, ranking, selected_cand = _generate_and_rank_candidates_llm(
                state, gaps
            )
            if candidates:
                state["candidate_directions"] = candidates
                state["candidate_ranking"] = ranking
                state["selected_candidate"] = selected_cand
                append_progress_event(
                    state,
                    "candidate_selected",
                    (
                        f"Selected candidate: {selected_cand['title']} "
                        f"(Priority {selected_cand['overall_priority_score']}/10)"
                        if selected_cand
                        else f"Generated {len(candidates)} candidate directions."
                    ),
                    {
                        "candidate_count": len(candidates),
                        "selected_candidate": selected_cand["title"] if selected_cand else "",
                    },
                )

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