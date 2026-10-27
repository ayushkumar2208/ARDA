from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

from app.state import (
    EvidenceItem,
    ResearchState,
    add_error,
    mark_agent_completed,
    mark_agent_started,
)


logger = logging.getLogger(__name__)


AGENT_NAME = "analysis_agent"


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


def _truncate(
    text: str,
    maximum: int = 1500,
) -> str:
    text = _clean_text(text)

    if len(text) <= maximum:
        return text

    return (
        text[: maximum - 3]
        + "..."
    )


# ============================================================
# EVIDENCE EXTRACTION
# ============================================================


def _build_evidence_items(
    state: ResearchState,
) -> list[EvidenceItem]:
    """
    Convert retrieved literature into normalized evidence
    records for downstream ARDA agents.
    """
    papers = state.get(
        "literature_papers",
        [],
    )

    evidence: list[EvidenceItem] = []

    for index, paper in enumerate(
        papers,
        start=1,
    ):
        paper_id = _clean_text(
            paper.get(
                "paper_id",
                "",
            )
        )

        title = _clean_text(
            paper.get(
                "title",
                "",
            )
        )

        abstract = _clean_text(
            paper.get(
                "abstract",
                "",
            )
        )

        source = _clean_text(
            paper.get(
                "url",
                "",
            )
        )

        if not source:
            source = _clean_text(
                paper.get(
                    "doi",
                    "",
                )
            )

        if not source:
            source = _clean_text(
                paper.get(
                    "source",
                    "",
                )
            )

        if not abstract:
            continue

        evidence.append(
            EvidenceItem(
                evidence_id=(
                    f"evidence-{index}"
                ),
                paper_id=paper_id,
                paper_title=title,
                text=abstract,
                source=source,
                section="abstract",
                page=None,
                relevance_score=float(
                    paper.get(
                        "relevance_score",
                        0.0,
                    )
                ),
                evidence_type="abstract",
                metadata={
                    "publication_year": (
                        paper.get(
                            "publication_year"
                        )
                    ),
                    "venue": _clean_text(
                        paper.get(
                            "venue",
                            "",
                        )
                    ),
                    "citation_count": (
                        paper.get(
                            "citation_count"
                        )
                    ),
                },
            )
        )

    return evidence


# ============================================================
# KEY FINDING EXTRACTION
# ============================================================


def _extract_key_findings(
    evidence: list[EvidenceItem],
) -> list[str]:
    """
    Extract concise factual findings from retrieved abstracts.

    This stage does not claim novelty or identify research gaps.
    """
    findings: list[str] = []

    for item in evidence:
        title = _clean_text(
            item.get(
                "paper_title",
                "",
            )
        )

        text = _clean_text(
            item.get(
                "text",
                "",
            )
        )

        if not text:
            continue

        finding = text

        if title:
            finding = (
                f"{title}: {text}"
            )

        finding = _truncate(
            finding,
            500,
        )

        if finding not in findings:
            findings.append(
                finding
            )

    return findings


# ============================================================
# METHOD EXTRACTION
# ============================================================


def _extract_methods(
    state: ResearchState,
) -> list[str]:
    """
    Build a lightweight list of methods explicitly represented
    in retrieved literature metadata/abstracts.

    This is intentionally heuristic. A later LLM-based
    analysis stage can replace or enrich it.
    """
    papers = state.get(
        "literature_papers",
        [],
    )

    method_keywords = [
        "machine learning",
        "deep learning",
        "transformer",
        "neural network",
        "convolutional neural network",
        "recurrent neural network",
        "reinforcement learning",
        "transfer learning",
        "fine-tuning",
        "fine tuning",
        "retrieval augmented generation",
        "rag",
        "classification",
        "regression",
        "clustering",
        "generative model",
        "large language model",
        "language model",
        "ensemble",
        "random forest",
        "support vector machine",
        "gradient boosting",
        "attention mechanism",
    ]

    discovered: set[str] = set()

    for paper in papers:
        text = " ".join(
            [
                _clean_text(
                    paper.get(
                        "title",
                        "",
                    )
                ),
                _clean_text(
                    paper.get(
                        "abstract",
                        "",
                    )
                ),
            ]
        ).lower()

        for keyword in method_keywords:
            if keyword in text:
                discovered.add(
                    keyword
                )

    return sorted(
        discovered
    )


# ============================================================
# LIMITATION EXTRACTION
# ============================================================


def _extract_limitations(
    state: ResearchState,
) -> list[str]:
    """
    Identify explicit limitation-related statements from
    retrieved abstracts.

    These are candidate limitations, not final research gaps.
    """
    papers = state.get(
        "literature_papers",
        [],
    )

    limitation_terms = [
        "limitation",
        "limitations",
        "challenge",
        "challenges",
        "future work",
        "future research",
        "however",
        "despite",
        "remains difficult",
        "remains challenging",
        "lack of",
        "limited",
        "scarcity",
        "shortcoming",
    ]

    limitations: list[str] = []

    for paper in papers:
        title = _clean_text(
            paper.get(
                "title",
                "",
            )
        )

        abstract = _clean_text(
            paper.get(
                "abstract",
                "",
            )
        )

        if not abstract:
            continue

        sentences = [
            sentence.strip()
            for sentence in abstract.split(
                "."
            )
            if sentence.strip()
        ]

        for sentence in sentences:
            lowered = sentence.lower()

            if any(
                term in lowered
                for term in limitation_terms
            ):
                text = _truncate(
                    sentence,
                    400,
                )

                if title:
                    text = (
                        f"{title}: {text}"
                    )

                if text not in limitations:
                    limitations.append(
                        text
                    )

    return limitations


# ============================================================
# RESEARCH LANDSCAPE
# ============================================================


def _build_analysis_summary(
    state: ResearchState,
    evidence: list[EvidenceItem],
    findings: list[str],
    methods: list[str],
    limitations: list[str],
) -> str:
    """
    Build the structured analysis passed to later agents.
    """
    query = _clean_text(
        state.get(
            "research_query",
            "",
        )
    )

    lines: list[str] = []

    lines.append(
        "Research Analysis"
    )

    lines.append(
        "================="
    )

    lines.append(
        f"Research Query: {query}"
    )

    lines.append(
        f"Literature Records: {len(evidence)}"
    )

    lines.append("")

    lines.append(
        "Key Findings:"
    )

    if findings:
        for index, finding in enumerate(
            findings,
            start=1,
        ):
            lines.append(
                f"{index}. {finding}"
            )
    else:
        lines.append(
            "No explicit findings were extracted."
        )

    lines.append("")

    lines.append(
        "Observed Methods:"
    )

    if methods:
        for method in methods:
            lines.append(
                f"- {method}"
            )
    else:
        lines.append(
            "No methods were identified using metadata/abstract analysis."
        )

    lines.append("")

    lines.append(
        "Candidate Limitations:"
    )

    if limitations:
        for limitation in limitations:
            lines.append(
                f"- {limitation}"
            )
    else:
        lines.append(
            "No explicit limitation statements were identified."
        )

    return "\n".join(
        lines
    )


# ============================================================
# EVIDENCE QUALITY
# ============================================================


def _calculate_evidence_quality(
    evidence: list[EvidenceItem],
) -> float:
    """
    Calculate a transparent metadata-based evidence quality
    indicator.

    This is not a scientific validity score. It measures
    completeness of retrieved metadata.
    """
    if not evidence:
        return 0.0

    scores: list[float] = []

    for item in evidence:
        score = 0.0

        if item.get(
            "paper_id"
        ):
            score += 0.15

        if item.get(
            "paper_title"
        ):
            score += 0.20

        if item.get(
            "text"
        ):
            score += 0.30

        if item.get(
            "source"
        ):
            score += 0.15

        if item.get(
            "relevance_score"
        ):
            score += 0.20

        scores.append(
            score
        )

    return round(
        sum(scores)
        / len(scores),
        4,
    )


# ============================================================
# MAIN ANALYSIS AGENT
# ============================================================


def run_analysis_agent(
    state: ResearchState,
) -> ResearchState:
    """
    Execute ARDA's Analysis Agent.

    Responsibilities:

    1. Consume literature retrieved by Research Agent.
    2. Normalize retrieved abstracts as evidence.
    3. Extract key findings.
    4. Identify observed research methods.
    5. Extract explicit candidate limitations.
    6. Calculate evidence metadata quality.
    7. Produce a structured research analysis.

    This agent does NOT:
    - select a research gap,
    - generate a hypothesis,
    - design an experiment,
    - execute an experiment.

    Those responsibilities belong to later agents.
    """
    state = mark_agent_started(
        state,
        AGENT_NAME,
    )

    state["status"] = "analyzing"
    state["updated_at"] = _utc_now()

    try:
        # ----------------------------------------------------
        # VALIDATE LITERATURE
        # ----------------------------------------------------

        papers = state.get(
            "literature_papers",
            [],
        )

        if not papers:
            raise ValueError(
                "Analysis Agent requires retrieved literature."
            )

        # ----------------------------------------------------
        # BUILD EVIDENCE
        # ----------------------------------------------------

        evidence = _build_evidence_items(
            state
        )

        state[
            "retrieved_evidence"
        ] = evidence

        # ----------------------------------------------------
        # FINDINGS
        # ----------------------------------------------------

        findings = _extract_key_findings(
            evidence
        )

        state[
            "key_findings"
        ] = findings

        # ----------------------------------------------------
        # METHODS
        # ----------------------------------------------------

        methods = _extract_methods(
            state
        )

        state[
            "common_methods"
        ] = methods

        # ----------------------------------------------------
        # LIMITATIONS
        # ----------------------------------------------------

        limitations = _extract_limitations(
            state
        )

        state[
            "limitations_found"
        ] = limitations

        # ----------------------------------------------------
        # UNRESOLVED PROBLEMS
        # ----------------------------------------------------

        unresolved = list(
            limitations
        )

        state[
            "unresolved_problems"
        ] = unresolved

        # ----------------------------------------------------
        # EVIDENCE QUALITY
        # ----------------------------------------------------

        quality = (
            _calculate_evidence_quality(
                evidence
            )
        )

        state[
            "evidence_quality_score"
        ] = quality

        # ----------------------------------------------------
        # EVIDENCE SUMMARY
        # ----------------------------------------------------

        state[
            "evidence_summary"
        ] = _build_analysis_summary(
            state=state,
            evidence=evidence,
            findings=findings,
            methods=methods,
            limitations=limitations,
        )

        # ----------------------------------------------------
        # ANALYSIS METADATA
        # ----------------------------------------------------

        metadata = state.get(
            "metadata",
            {},
        )

        metadata[
            "analysis"
        ] = {
            "evidence_count": len(
                evidence
            ),
            "finding_count": len(
                findings
            ),
            "method_count": len(
                methods
            ),
            "limitation_count": len(
                limitations
            ),
            "evidence_quality_score": quality,
        }

        state[
            "metadata"
        ] = metadata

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
            "Analysis Agent failed."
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


async def arun_analysis_agent(
    state: ResearchState,
) -> ResearchState:
    """
    Async-compatible Analysis Agent entry point.
    """
    return run_analysis_agent(
        state
    )


# ============================================================
# LANGGRAPH NODE
# ============================================================


def analysis_agent_node(
    state: ResearchState,
) -> ResearchState:
    """
    LangGraph-compatible node.
    """
    return run_analysis_agent(
        state
    )