from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config import REPORTS_DIR, REPORT_FORMAT
from app.state import (
    ResearchState,
    add_error,
    append_progress_event,
    mark_agent_completed,
    mark_agent_started,
)
from app.tools.academic_report_builder import build_comprehensive_academic_report
from app.tools.pdf_generator import generate_academic_pdf


logger = logging.getLogger(__name__)


AGENT_NAME = "report_agent"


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


def _multiline_text(
    value: Any,
) -> str:
    if value is None:
        return ""

    return str(value).strip()


def _truncate(
    text: str,
    maximum: int = 3000,
) -> str:
    text = _clean_text(text)

    if len(text) <= maximum:
        return text

    return (
        text[: maximum - 3]
        + "..."
    )


# ============================================================
# REPORT IDENTIFIERS
# ============================================================


def _build_report_filename(
    state: ResearchState,
) -> str:
    run_id = _clean_text(
        state.get(
            "run_id",
            "",
        )
    )

    if not run_id:
        run_id = "research-run"

    safe_run_id = "".join(
        character
        if character.isalnum()
        or character in {
            "-",
            "_",
        }
        else "-"
        for character in run_id
    )

    return (
        f"arda_report_{safe_run_id}.md"
    )


# ============================================================
# MARKDOWN HELPERS
# ============================================================


def _format_list(
    values: list[Any],
    empty_text: str = "None recorded.",
) -> str:
    cleaned = [
        _clean_text(value)
        for value in values
        if _clean_text(value)
    ]

    if not cleaned:
        return empty_text

    return "\n".join(
        f"- {value}"
        for value in cleaned
    )


def _format_key_value(
    key: str,
    value: Any,
) -> str:
    return (
        f"**{key}:** "
        f"{_clean_text(value)}"
    )


# ============================================================
# RESEARCH OVERVIEW
# ============================================================


def _build_overview_section(
    state: ResearchState,
) -> str:
    query = _clean_text(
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

    constraints = state.get(
        "constraints",
        [],
    )

    iteration = state.get(
        "iteration",
        0,
    )

    status = _clean_text(
        state.get(
            "status",
            "",
        )
    )

    return f"""## 1. Research Overview

{_format_key_value("Research Query", query)}

{_format_key_value("Domain", domain or "Not specified")}

{_format_key_value("Objective", objective or query)}

{_format_key_value("Status", status)}

{_format_key_value("Research Iteration", iteration)}

### Constraints

{_format_list(constraints)}
"""


# ============================================================
# LITERATURE SECTION
# ============================================================


def _build_literature_section(
    state: ResearchState,
) -> str:
    papers = state.get(
        "literature_papers",
        [],
    )

    lines = [
        "## 2. Literature Research",
        "",
        _format_key_value(
            "Literature Query",
            state.get(
                "literature_query",
                "",
            ),
        ),
        "",
        _format_key_value(
            "Papers Retrieved",
            len(papers),
        ),
        "",
    ]

    if not papers:
        lines.extend(
            [
                "No literature papers were retrieved.",
                "",
            ]
        )

        return "\n".join(
            lines
        )

    lines.append(
        "### Retrieved Literature"
    )

    lines.append("")

    for index, paper in enumerate(
        papers,
        start=1,
    ):
        title = _clean_text(
            paper.get(
                "title",
                "",
            )
        )

        authors = paper.get(
            "authors",
            [],
        )

        author_text = ", ".join(
            _clean_text(author)
            for author in authors
            if _clean_text(author)
        )

        year = paper.get(
            "publication_year"
        )

        source = _clean_text(
            paper.get(
                "source",
                "",
            )
        )

        url = _clean_text(
            paper.get(
                "url",
                "",
            )
        )

        relevance = paper.get(
            "relevance_score"
        )

        lines.append(
            f"### {index}. {title or 'Untitled Paper'}"
        )

        if author_text:
            lines.append(
                f"**Authors:** {author_text}"
            )

        if year:
            lines.append(
                f"**Year:** {year}"
            )

        if source:
            lines.append(
                f"**Source:** {source}"
            )

        if relevance is not None:
            lines.append(
                f"**Relevance Score:** {relevance}"
            )

        if url:
            lines.append(
                f"**URL:** {url}"
            )

        abstract = _multiline_text(
            paper.get(
                "abstract",
                "",
            )
        )

        if abstract:
            lines.append("")
            lines.append(
                "**Abstract:**"
            )
            lines.append(
                _truncate(
                    abstract,
                    2000,
                )
            )

        lines.append("")

    return "\n".join(
        lines
    )


# ============================================================
# EVIDENCE SECTION
# ============================================================


def _build_evidence_section(
    state: ResearchState,
) -> str:
    evidence = state.get(
        "retrieved_evidence",
        [],
    )

    key_findings = state.get(
        "key_findings",
        [],
    )

    common_methods = state.get(
        "common_methods",
        [],
    )

    limitations = state.get(
        "limitations_found",
        [],
    )

    unresolved = state.get(
        "unresolved_problems",
        [],
    )

    evidence_quality = state.get(
        "evidence_quality_score"
    )

    lines = [
        "## 3. Evidence Analysis",
        "",
        _format_key_value(
            "Evidence Items",
            len(evidence),
        ),
        "",
        _format_key_value(
            "Evidence Quality Score",
            (
                evidence_quality
                if evidence_quality is not None
                else "Not calculated"
            ),
        ),
        "",
        "### Key Findings",
        "",
        _format_list(
            key_findings
        ),
        "",
        "### Common Methods",
        "",
        _format_list(
            common_methods
        ),
        "",
        "### Reported Limitations",
        "",
        _format_list(
            limitations
        ),
        "",
        "### Unresolved Problems",
        "",
        _format_list(
            unresolved
        ),
        "",
    ]

    if evidence:
        lines.extend(
            [
                "### Retrieved Evidence",
                "",
            ]
        )

        for index, item in enumerate(
            evidence,
            start=1,
        ):
            paper_title = _clean_text(
                item.get(
                    "paper_title",
                    "",
                )
            )

            text = _truncate(
                _multiline_text(
                    item.get(
                        "text",
                        "",
                    )
                ),
                1200,
            )

            source = _clean_text(
                item.get(
                    "source",
                    "",
                )
            )

            section = _clean_text(
                item.get(
                    "section",
                    "",
                )
            )

            lines.append(
                f"**Evidence {index}**"
            )

            if paper_title:
                lines.append(
                    f"- Paper: {paper_title}"
                )

            if source:
                lines.append(
                    f"- Source: {source}"
                )

            if section:
                lines.append(
                    f"- Section: {section}"
                )

            if text:
                lines.append(
                    f"- Text: {text}"
                )

            lines.append("")

    return "\n".join(
        lines
    )


# ============================================================
# GAP SECTION
# ============================================================


def _build_gap_section(
    state: ResearchState,
) -> str:
    gaps = state.get(
        "candidate_gaps",
        [],
    )

    selected_gap = state.get(
        "selected_gap"
    )

    lines = [
        "## 4. Research Gap Analysis",
        "",
        _format_key_value(
            "Candidate Gaps",
            len(gaps),
        ),
        "",
    ]

    if not gaps:
        lines.extend(
            [
                "No candidate research gaps were identified.",
                "",
            ]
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

        description = _multiline_text(
            gap.get(
                "description",
                "",
            )
        )

        confidence = gap.get(
            "confidence",
            0.0,
        )

        affected_area = _clean_text(
            gap.get(
                "affected_area",
                "",
            )
        )

        novelty_reasoning = _multiline_text(
            gap.get(
                "novelty_reasoning",
                "",
            )
        )

        lines.extend(
            [
                f"### {index}. "
                f"{title or 'Untitled Gap'}",
                "",
                f"**Gap ID:** "
                f"{_clean_text(gap.get('gap_id', ''))}",
                "",
                "**Description:**",
                description or "Not specified.",
                "",
                f"**Candidate Confidence:** "
                f"{confidence}",
                "",
            ]
        )

        if affected_area:
            lines.extend(
                [
                    f"**Affected Area:** "
                    f"{affected_area}",
                    "",
                ]
            )

        supporting_evidence = gap.get(
            "supporting_evidence",
            [],
        )

        lines.extend(
            [
                "**Supporting Evidence:**",
                _format_list(
                    supporting_evidence
                ),
                "",
                "**Novelty Reasoning:**",
                novelty_reasoning
                or "Not specified.",
                "",
            ]
        )

    if selected_gap:
        lines.extend(
            [
                "### Selected Candidate Gap",
                "",
                _format_key_value(
                    "Gap ID",
                    selected_gap.get(
                        "gap_id",
                        "",
                    ),
                ),
                "",
                _format_key_value(
                    "Title",
                    selected_gap.get(
                        "title",
                        "",
                    ),
                ),
                "",
                _multiline_text(
                    selected_gap.get(
                        "description",
                        "",
                    )
                ),
                "",
            ]
        )

    return "\n".join(
        lines
    )


# ============================================================
# HYPOTHESIS SECTION
# ============================================================


def _build_hypothesis_section(
    state: ResearchState,
) -> str:
    hypotheses = state.get(
        "hypotheses",
        [],
    )

    selected = state.get(
        "selected_hypothesis"
    )

    lines = [
        "## 5. Research Hypothesis",
        "",
        _format_key_value(
            "Candidate Hypotheses",
            len(hypotheses),
        ),
        "",
    ]

    if not hypotheses:
        lines.append(
            "No hypothesis was generated."
        )

        return "\n".join(
            lines
        )

    for index, hypothesis in enumerate(
        hypotheses,
        start=1,
    ):
        lines.extend(
            [
                f"### Hypothesis {index}",
                "",
                f"**Hypothesis ID:** "
                f"{_clean_text(hypothesis.get('hypothesis_id', ''))}",
                "",
                "**Statement:**",
                _multiline_text(
                    hypothesis.get(
                        "statement",
                        "",
                    )
                ),
                "",
                "**Rationale:**",
                _multiline_text(
                    hypothesis.get(
                        "rationale",
                        "",
                    )
                ),
                "",
                "**Independent Variables:**",
                _format_list(
                    hypothesis.get(
                        "independent_variables",
                        [],
                    )
                ),
                "",
                "**Dependent Variables:**",
                _format_list(
                    hypothesis.get(
                        "dependent_variables",
                        [],
                    )
                ),
                "",
                "**Control Variables:**",
                _format_list(
                    hypothesis.get(
                        "control_variables",
                        [],
                    )
                ),
                "",
                "**Assumptions:**",
                _format_list(
                    hypothesis.get(
                        "assumptions",
                        [],
                    )
                ),
                "",
                "**Expected Outcome:**",
                _multiline_text(
                    hypothesis.get(
                        "expected_outcome",
                        "",
                    )
                ),
                "",
                f"**Candidate Confidence:** "
                f"{hypothesis.get('confidence', 0.0)}",
                "",
            ]
        )

    if selected:
        lines.extend(
            [
                "### Selected Hypothesis",
                "",
                _multiline_text(
                    selected.get(
                        "statement",
                        "",
                    )
                ),
                "",
            ]
        )

    return "\n".join(
        lines
    )


# ============================================================
# EXPERIMENT PLAN SECTION
# ============================================================


def _build_experiment_plan_section(
    state: ResearchState,
) -> str:
    plan = state.get(
        "experiment_plan"
    )

    if not plan:
        return """## 6. Experiment Design

No experiment plan was generated.
"""

    lines = [
        "## 6. Experiment Design",
        "",
        _format_key_value(
            "Experiment ID",
            plan.get(
                "experiment_id",
                "",
            ),
        ),
        "",
        "**Objective:**",
        _multiline_text(
            plan.get(
                "objective",
                "",
            )
        ),
        "",
        "**Hypothesis:**",
        _multiline_text(
            plan.get(
                "hypothesis",
                "",
            )
        ),
        "",
        "**Methodology:**",
        _multiline_text(
            plan.get(
                "methodology",
                "",
            )
        ),
        "",
        "**Dataset:**",
        _multiline_text(
            plan.get(
                "dataset",
                "",
            )
        ),
        "",
        "**Dataset Source:**",
        _multiline_text(
            plan.get(
                "dataset_source",
                "",
            )
        ),
        "",
        "### Preprocessing",
        "",
        _format_list(
            plan.get(
                "preprocessing_steps",
                [],
            )
        ),
        "",
        "### Baseline Models",
        "",
        _format_list(
            plan.get(
                "baseline_models",
                [],
            )
        ),
        "",
        "### Proposed Method",
        "",
        _multiline_text(
            plan.get(
                "proposed_method",
                "",
            )
        ),
        "",
        "### Independent Variables",
        "",
        _format_list(
            plan.get(
                "independent_variables",
                [],
            )
        ),
        "",
        "### Dependent Variables",
        "",
        _format_list(
            plan.get(
                "dependent_variables",
                [],
            )
        ),
        "",
        "### Evaluation Metrics",
        "",
        _format_list(
            plan.get(
                "evaluation_metrics",
                [],
            )
        ),
        "",
        "### Experiment Steps",
        "",
        _format_list(
            plan.get(
                "experiment_steps",
                [],
            )
        ),
        "",
        "### Expected Results",
        "",
        _multiline_text(
            plan.get(
                "expected_results",
                "",
            )
        ),
        "",
        "### Risks",
        "",
        _format_list(
            plan.get(
                "risks",
                [],
            )
        ),
        "",
        "### Resource Requirements",
        "",
        _format_list(
            plan.get(
                "resource_requirements",
                [],
            )
        ),
        "",
    ]

    return "\n".join(
        lines
    )


# ============================================================
# EXPERIMENT RESULT SECTION
# ============================================================


def _build_experiment_result_section(
    state: ResearchState,
) -> str:
    result = state.get(
        "experiment_result"
    )

    if not result:
        return """## 7. Experiment Execution Result

No experiment result was recorded.
"""

    metrics = result.get(
        "metrics",
        {},
    )

    baseline_results = result.get(
        "baseline_results",
        {},
    )

    proposed_results = result.get(
        "proposed_results",
        {},
    )

    generated_files = result.get(
        "generated_files",
        [],
    )

    lines = [
        "## 7. Experiment Execution Result",
        "",
        _format_key_value(
            "Experiment ID",
            result.get(
                "experiment_id",
                "",
            ),
        ),
        "",
        _format_key_value(
            "Status",
            result.get(
                "status",
                "",
            ),
        ),
        "",
        _format_key_value(
            "Started At",
            result.get(
                "started_at",
                "",
            ),
        ),
        "",
        _format_key_value(
            "Completed At",
            result.get(
                "completed_at",
                "",
            ),
        ),
        "",
        _format_key_value(
            "Execution Time",
            (
                str(
                    result.get(
                        "execution_time_seconds",
                        "",
                    )
                )
                + " seconds"
            ),
        ),
        "",
        "### Metrics",
        "",
    ]

    if metrics:
        for key, value in metrics.items():
            lines.append(
                f"- **{_clean_text(key)}:** {value}"
            )
    else:
        lines.append(
            "No aggregate metrics were recorded."
        )

    lines.extend(
        [
            "",
            "### Baseline Results",
            "",
        ]
    )

    if baseline_results:
        for key, value in baseline_results.items():
            lines.append(
                f"- **{_clean_text(key)}:** {value}"
            )
    else:
        lines.append(
            "No baseline results were recorded."
        )

    lines.extend(
        [
            "",
            "### Proposed Results",
            "",
        ]
    )

    if proposed_results:
        for key, value in proposed_results.items():
            lines.append(
                f"- **{_clean_text(key)}:** {value}"
            )
    else:
        lines.append(
            "No proposed-method results were recorded."
        )

    lines.extend(
        [
            "",
            "### Generated Artifacts",
            "",
            _format_list(
                generated_files
            ),
            "",
        ]
    )

    error = _multiline_text(
        result.get(
            "error",
            "",
        )
    )

    if error:
        lines.extend(
            [
                "### Execution Error",
                "",
                "```text",
                error,
                "```",
                "",
            ]
        )

    raw_output = _multiline_text(
        result.get(
            "raw_output",
            "",
        )
    )

    if raw_output:
        lines.extend(
            [
                "### Raw Execution Output",
                "",
                "```text",
                _truncate(
                    raw_output,
                    6000,
                ),
                "```",
                "",
            ]
        )

    return "\n".join(
        lines
    )


# ============================================================
# EVALUATION SECTION
# ============================================================


def _build_evaluation_section(
    state: ResearchState,
) -> str:
    evaluation = state.get(
        "evaluation"
    )

    if not evaluation:
        return """## 8. Evaluation

No evaluation result was recorded.
"""

    lines = [
        "## 8. Evaluation",
        "",
        _format_key_value(
            "Experiment ID",
            evaluation.get(
                "experiment_id",
                "",
            ),
        ),
        "",
        _format_key_value(
            "Hypothesis Supported",
            evaluation.get(
                "hypothesis_supported",
                False,
            ),
        ),
        "",
        "**Conclusion:**",
        _multiline_text(
            evaluation.get(
                "conclusion",
                "",
            )
        ),
        "",
        "### Findings",
        "",
        _format_list(
            evaluation.get(
                "findings",
                [],
            )
        ),
        "",
        "### Strengths",
        "",
        _format_list(
            evaluation.get(
                "strengths",
                [],
            )
        ),
        "",
        "### Limitations",
        "",
        _format_list(
            evaluation.get(
                "limitations",
                [],
            )
        ),
        "",
        "### Unexpected Results",
        "",
        _format_list(
            evaluation.get(
                "unexpected_results",
                [],
            )
        ),
        "",
        "### Metric Analysis",
        "",
    ]

    metric_analysis = evaluation.get(
        "metric_analysis",
        {},
    )

    if metric_analysis:
        for metric, comparison in metric_analysis.items():
            lines.extend(
                [
                    f"#### {_clean_text(metric)}",
                    "",
                    f"- Baseline: "
                    f"{comparison.get('baseline')}",
                    f"- Proposed: "
                    f"{comparison.get('proposed')}",
                    f"- Absolute Change: "
                    f"{comparison.get('absolute_change')}",
                    f"- Relative Change: "
                    f"{comparison.get('relative_change')}",
                    f"- Direction: "
                    f"{comparison.get('direction')}",
                    f"- Improved: "
                    f"{comparison.get('improved')}",
                    "",
                ]
            )
    else:
        lines.append(
            "No metric comparison was available."
        )

    lines.extend(
        [
            "### Evidence Alignment",
            "",
            _format_list(
                evaluation.get(
                    "evidence_alignment",
                    [],
                )
            ),
            "",
            "### Recommendations",
            "",
            _format_list(
                evaluation.get(
                    "recommendations",
                    [],
                )
            ),
            "",
            _format_key_value(
                "Evaluation Confidence",
                evaluation.get(
                    "confidence",
                    0.0,
                ),
            ),
            "",
            _format_key_value(
                "Requires Refinement",
                evaluation.get(
                    "requires_refinement",
                    False,
                ),
            ),
            "",
        ]
    )

    return "\n".join(
        lines
    )


# ============================================================
# REFINEMENT SECTION
# ============================================================


def _build_refinement_section(
    state: ResearchState,
) -> str:
    refinement_required = state.get(
        "refinement_required",
        False,
    )

    reason = _multiline_text(
        state.get(
            "refinement_reason",
            "",
        )
    )

    iteration = state.get(
        "iteration",
        0,
    )

    max_iterations = state.get(
        "max_iterations",
        3,
    )

    return f"""## 9. Autonomous Refinement

{_format_key_value(
    "Refinement Required",
    refinement_required,
)}

{_format_key_value(
    "Current Iteration",
    iteration,
)}

{_format_key_value(
    "Maximum Iterations",
    max_iterations,
)}

### Refinement Reason

{reason or "No refinement reason recorded."}
"""


# ============================================================
# WARNINGS / ERRORS
# ============================================================


def _build_system_status_section(
    state: ResearchState,
) -> str:
    warnings = state.get(
        "warnings",
        [],
    )

    errors = state.get(
        "errors",
        [],
    )

    completed_agents = state.get(
        "completed_agents",
        [],
    )

    lines = [
        "## 10. System Execution Status",
        "",
        "### Completed Agents",
        "",
        _format_list(
            completed_agents
        ),
        "",
        "### Warnings",
        "",
        _format_list(
            warnings
        ),
        "",
        "### Errors",
        "",
        _format_list(
            errors
        ),
        "",
    ]

    return "\n".join(
        lines
    )


# ============================================================
# FINAL CONCLUSION
# ============================================================


def _build_final_conclusion(
    state: ResearchState,
) -> str:
    evaluation = state.get(
        "evaluation"
    )

    if not evaluation:
        return (
            "The research workflow has not produced "
            "an evaluation result."
        )

    supported = bool(
        evaluation.get(
            "hypothesis_supported",
            False,
        )
    )

    refinement_required = bool(
        evaluation.get(
            "requires_refinement",
            False,
        )
    )

    conclusion = _multiline_text(
        evaluation.get(
            "conclusion",
            "",
        )
    )

    if supported:
        outcome = (
            "The recorded experiment provides "
            "directional support for the selected "
            "hypothesis under the tested conditions."
        )
    else:
        outcome = (
            "The recorded experiment does not "
            "provide support for the selected "
            "hypothesis under the tested conditions."
        )

    if refinement_required:
        next_step = (
            "ARDA has identified a need for another "
            "research iteration based on the evaluation."
        )
    else:
        next_step = (
            "No additional refinement iteration is "
            "currently required under the configured "
            "stopping criteria."
        )

    return "\n\n".join(
        [
            outcome,
            conclusion,
            next_step,
        ]
    )


# ============================================================
# COMPLETE REPORT
# ============================================================


def _build_report(
    state: ResearchState,
) -> str:
    query = _clean_text(
        state.get(
            "research_query",
            "",
        )
    )

    run_id = _clean_text(
        state.get(
            "run_id",
            "",
        )
    )

    created_at = _clean_text(
        state.get(
            "created_at",
            "",
        )
    )

    updated_at = _clean_text(
        state.get(
            "updated_at",
            "",
        )
    )

    generated_at = _utc_now()

    sections = [
        f"# ARDA Research Report",
        "",
        f"**Run ID:** {run_id or 'Not specified'}",
        "",
        f"**Research Query:** "
        f"{query or 'Not specified'}",
        "",
        f"**Created At:** "
        f"{created_at or 'Not specified'}",
        "",
        f"**Last State Update:** "
        f"{updated_at or 'Not specified'}",
        "",
        f"**Report Generated At:** "
        f"{generated_at}",
        "",
        "---",
        "",
        _build_overview_section(
            state
        ),
        "",
        _build_literature_section(
            state
        ),
        "",
        _build_evidence_section(
            state
        ),
        "",
        _build_gap_section(
            state
        ),
        "",
        _build_hypothesis_section(
            state
        ),
        "",
        _build_experiment_plan_section(
            state
        ),
        "",
        _build_experiment_result_section(
            state
        ),
        "",
        _build_evaluation_section(
            state
        ),
        "",
        _build_refinement_section(
            state
        ),
        "",
        "## 11. Final Conclusion",
        "",
        _build_final_conclusion(
            state
        ),
        "",
        _build_system_status_section(
            state
        ),
        "",
        "---",
        "",
        "## Research Integrity Note",
        "",
        (
            "This report records the evidence, hypotheses, "
            "experiment configuration, observed results, "
            "and evaluation produced by the ARDA workflow. "
            "Candidate gaps and hypotheses are not treated "
            "as established scientific facts solely because "
            "the system generated them. Experimental "
            "conclusions are limited to the recorded "
            "conditions and available evidence."
        ),
        "",
    ]

    return "\n".join(
        sections
    )


# ============================================================
# REPORT VALIDATION
# ============================================================


def _validate_report(
    report: str,
) -> None:
    if not report.strip():
        raise ValueError(
            "Generated research report is empty."
        )

    if "## ABSTRACT" in report and "## REFERENCES" in report:
        return

    required_sections = [
        "# ARDA Research Report",
        "## 1. Research Overview",
        "## 2. Literature Research",
        "## 3. Evidence Analysis",
        "## 4. Research Gap Analysis",
        "## 5. Research Hypothesis",
        "## 6. Experiment Design",
        "## 7. Experiment Execution Result",
        "## 8. Evaluation",
        "## 9. Autonomous Refinement",
        "## 10. System Execution Status",
        "## 11. Final Conclusion",
    ]

    missing = [
        section
        for section in required_sections
        if section not in report
    ]

    if missing:
        raise ValueError(
            "Generated report is missing required "
            f"sections: {', '.join(missing)}"
        )


# ============================================================
# SAVE REPORT
# ============================================================


def _save_report(
    state: ResearchState,
    report: str,
) -> str:
    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    filename = _build_report_filename(
        state
    )

    report_path = (
        REPORTS_DIR
        / filename
    )

    report_path.write_text(
        report,
        encoding="utf-8",
    )

    return str(
        report_path
    )


# ============================================================
# MAIN REPORT AGENT
# ============================================================


def run_report_agent(
    state: ResearchState,
) -> ResearchState:
    """
    Generate and persist the final ARDA research report.

    The report is constructed from the current ResearchState,
    including:

        literature
        evidence
        research gaps
        hypothesis
        experiment plan
        experiment result
        evaluation
        refinement status
        execution metadata
    """
    state = mark_agent_started(
        state,
        AGENT_NAME,
    )

    state[
        "updated_at"
    ] = _utc_now()

    try:
        # ----------------------------------------------------
        # BUILD REPORT
        # ----------------------------------------------------

        research_mode = _clean_text(state.get("research_mode") or "deep").lower()
        append_progress_event(
            state,
            "report_synthesis",
            "Synthesising comprehensive academic report..."
            if research_mode != "quick"
            else "Formatting Quick Search summary report...",
        )

        if research_mode != "quick":
            report = build_comprehensive_academic_report(state)
        else:
            report = _build_report(
                state
            )

        # ----------------------------------------------------
        # VALIDATE
        # ----------------------------------------------------

        _validate_report(
            report
        )

        # ----------------------------------------------------
        # SAVE MARKDOWN & GENERATE ACADEMIC PDF
        # ----------------------------------------------------

        report_path = _save_report(
            state=state,
            report=report,
        )

        pdf_path_str: str | None = None
        try:
            append_progress_event(
                state,
                "pdf_generation",
                "Generating A4 academic PDF report...",
            )
            pdf_path = generate_academic_pdf(state, report)
            pdf_path_str = str(pdf_path)
        except Exception as pdf_exc:
            logger.warning("PDF generation failed: %s", pdf_exc)
            warnings = list(state.get("warnings") or [])
            warnings.append(f"PDF generation failed: {pdf_exc}")
            state["warnings"] = warnings

        # ----------------------------------------------------
        # STORE
        # ----------------------------------------------------

        state[
            "final_report"
        ] = report

        state[
            "report_path"
        ] = report_path

        state[
            "pdf_path"
        ] = pdf_path_str

        # ----------------------------------------------------
        # METADATA
        # ----------------------------------------------------

        metadata = state.get(
            "metadata",
            {},
        )

        metadata[
            "report"
        ] = {
            "format": REPORT_FORMAT,
            "path": report_path,
            "character_count": len(
                report
            ),
            "generated_at": _utc_now(),
        }

        state[
            "metadata"
        ] = metadata

        # ----------------------------------------------------
        # STATUS
        # ----------------------------------------------------

        state[
            "status"
        ] = "completed"

        state[
            "current_agent"
        ] = ""

        state[
            "refinement_required"
        ] = False

        state[
            "updated_at"
        ] = _utc_now()

        return mark_agent_completed(
            state,
            AGENT_NAME,
        )

    except Exception as exc:
        logger.exception(
            "Report Agent failed."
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


async def arun_report_agent(
    state: ResearchState,
) -> ResearchState:
    """
    Async-compatible Report Agent entry point.
    """
    return run_report_agent(
        state
    )


# ============================================================
# LANGGRAPH NODE
# ============================================================


def report_agent_node(
    state: ResearchState,
) -> ResearchState:
    """
    LangGraph-compatible node.
    """
    return run_report_agent(
        state
    )