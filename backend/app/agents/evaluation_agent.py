from __future__ import annotations

import logging
import math
import statistics
from datetime import datetime, timezone
from typing import Any

from app.state import (
    EvaluationResult,
    ExperimentResult,
    ResearchState,
    add_error,
    append_progress_event,
    mark_agent_completed,
    mark_agent_started,
)


logger = logging.getLogger(__name__)


AGENT_NAME = "evaluation_agent"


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
# NUMERIC UTILITIES
# ============================================================


def _safe_float(
    value: Any,
) -> float | None:
    if value is None:
        return None

    try:
        result = float(value)

        if not math.isfinite(result):
            return None

        return result

    except (
        TypeError,
        ValueError,
    ):
        return None


def _round_metric(
    value: float,
) -> float:
    return round(
        float(value),
        6,
    )


# ============================================================
# METRIC COMPARISON
# ============================================================


_HIGHER_IS_BETTER = {
    "accuracy",
    "precision",
    "recall",
    "f1",
    "f1_score",
    "f1 score",
    "auc",
    "roc_auc",
    "roc-auc",
    "roc auc",
    "map",
    "mAP",
    "ndcg",
    "ndcg@k",
    "relevance",
    "relevance_score",
    "retrieval_quality",
    "generation_quality",
    "throughput",
}

_LOWER_IS_BETTER = {
    "loss",
    "error",
    "mae",
    "mean_absolute_error",
    "mse",
    "mean_squared_error",
    "rmse",
    "root_mean_squared_error",
    "latency",
    "inference_latency",
    "response_time",
    "inference_time",
}


def _normalize_metric_name(
    metric: str,
) -> str:
    return (
        _clean_text(metric)
        .lower()
        .replace("_", " ")
        .replace("-", " ")
    )


def _metric_direction(
    metric: str,
) -> str:
    normalized = _normalize_metric_name(
        metric
    )

    if normalized in {
        _normalize_metric_name(item)
        for item in _HIGHER_IS_BETTER
    }:
        return "higher"

    if normalized in {
        _normalize_metric_name(item)
        for item in _LOWER_IS_BETTER
    }:
        return "lower"

    return "unknown"


def _compare_metric(
    metric: str,
    baseline: float,
    proposed: float,
) -> dict[str, Any]:
    direction = _metric_direction(
        metric
    )

    absolute_change = (
        proposed - baseline
    )

    if baseline != 0:
        relative_change = (
            absolute_change
            / abs(baseline)
        )
    else:
        relative_change = None

    if direction == "higher":
        improved = proposed > baseline

    elif direction == "lower":
        improved = proposed < baseline

    else:
        improved = None

    return {
        "metric": metric,
        "baseline": _round_metric(
            baseline
        ),
        "proposed": _round_metric(
            proposed
        ),
        "absolute_change": _round_metric(
            absolute_change
        ),
        "relative_change": (
            _round_metric(
                relative_change
            )
            if relative_change is not None
            else None
        ),
        "direction": direction,
        "improved": improved,
    }


# ============================================================
# RESULT EXTRACTION
# ============================================================


def _get_metric_dict(
    result: ExperimentResult,
    field: str,
) -> dict[str, float]:
    raw = result.get(
        field,
        {},
    )

    if not isinstance(
        raw,
        dict,
    ):
        return {}

    output: dict[str, float] = {}

    for key, value in raw.items():
        numeric_value = _safe_float(
            value
        )

        if numeric_value is None:
            continue

        output[
            _clean_text(key)
        ] = numeric_value

    return output


# ============================================================
# METRIC ANALYSIS
# ============================================================


def _build_metric_analysis(
    result: ExperimentResult,
) -> dict[str, Any]:
    baseline_results = _get_metric_dict(
        result,
        "baseline_results",
    )

    proposed_results = _get_metric_dict(
        result,
        "proposed_results",
    )

    metrics = (
        set(baseline_results.keys())
        & set(proposed_results.keys())
    )

    analysis: dict[str, Any] = {}

    for metric in sorted(
        metrics
    ):
        analysis[
            metric
        ] = _compare_metric(
            metric=metric,
            baseline=baseline_results[
                metric
            ],
            proposed=proposed_results[
                metric
            ],
        )

    return analysis


# ============================================================
# IMPROVEMENT ANALYSIS
# ============================================================


def _get_known_comparisons(
    metric_analysis: dict[str, Any],
) -> list[dict[str, Any]]:
    comparisons = []

    for value in metric_analysis.values():
        if not isinstance(
            value,
            dict,
        ):
            continue

        if value.get(
            "improved"
        ) is None:
            continue

        comparisons.append(
            value
        )

    return comparisons


def _calculate_improvement_rate(
    metric_analysis: dict[str, Any],
) -> float | None:
    comparisons = _get_known_comparisons(
        metric_analysis
    )

    if not comparisons:
        return None

    improved_count = sum(
        1
        for item in comparisons
        if item.get(
            "improved"
        ) is True
    )

    return round(
        improved_count
        / len(comparisons),
        4,
    )


# ============================================================
# HYPOTHESIS SUPPORT
# ============================================================


def _determine_hypothesis_support(
    result: ExperimentResult,
    metric_analysis: dict[str, Any],
) -> tuple[
    bool,
    str,
]:
    """
    Determine whether the available experiment results
    support the hypothesis.

    This is a rule-based interpretation of the recorded
    experiment metrics. It does not claim statistical
    significance unless statistical tests are explicitly
    present in the result.
    """
    status = _clean_text(
        result.get(
            "status",
            "",
        )
    ).lower()

    if status != "completed":
        return (
            False,
            "The experiment did not complete successfully, "
            "so the available result cannot provide support "
            "for the hypothesis.",
        )

    comparisons = _get_known_comparisons(
        metric_analysis
    )

    if not comparisons:
        return (
            False,
            "No comparable baseline and proposed metrics "
            "were available, so hypothesis support could "
            "not be established.",
        )

    known_results = [
        item.get(
            "improved"
        )
        for item in comparisons
        if item.get(
            "improved"
        ) is not None
    ]

    improved_count = sum(
        1
        for value in known_results
        if value is True
    )

    unchanged_or_worse = sum(
        1
        for value in known_results
        if value is False
    )

    # --------------------------------------------------------
    # Majority-based support rule
    # --------------------------------------------------------
    #
    # This is deliberately conservative:
    # - improvement in the majority of known metrics
    #   => support
    # - otherwise => not supported
    #
    # Statistical significance is not inferred.
    # --------------------------------------------------------

    if improved_count > unchanged_or_worse:
        return (
            True,
            (
                "The proposed method improved the majority "
                "of comparable evaluation metrics relative "
                "to the baseline. The observed results "
                "therefore support the hypothesis at the "
                "level of the recorded experiment metrics. "
                "This does not establish statistical "
                "significance or generalizability."
            ),
        )

    return (
        False,
        (
            "The proposed method did not improve the "
            "majority of comparable evaluation metrics "
            "relative to the baseline. The recorded results "
            "therefore do not support the hypothesis under "
            "the current experimental conditions."
        ),
    )


# ============================================================
# FINDINGS
# ============================================================


def _build_findings(
    metric_analysis: dict[str, Any],
) -> list[str]:
    findings: list[str] = []

    for metric, comparison in metric_analysis.items():
        baseline = comparison.get(
            "baseline"
        )

        proposed = comparison.get(
            "proposed"
        )

        direction = comparison.get(
            "direction"
        )

        improved = comparison.get(
            "improved"
        )

        absolute_change = comparison.get(
            "absolute_change"
        )

        relative_change = comparison.get(
            "relative_change"
        )

        if improved is True:
            interpretation = (
                "improved relative to the baseline"
            )
        elif improved is False:
            interpretation = (
                "did not improve relative to the baseline"
            )
        else:
            interpretation = (
                "could not be directionally classified"
            )

        finding = (
            f"{metric}: baseline={baseline}, "
            f"proposed={proposed}; "
            f"the proposed method {interpretation}."
        )

        if direction != "unknown":
            finding += (
                f" The configured metric direction is "
                f"'{direction}'."
            )

        if absolute_change is not None:
            finding += (
                f" Absolute change={absolute_change}."
            )

        if relative_change is not None:
            finding += (
                f" Relative change="
                f"{round(relative_change * 100, 2)}%."
            )

        findings.append(
            finding
        )

    if not findings:
        findings.append(
            "No directly comparable metric results "
            "were available for analysis."
        )

    return findings


# ============================================================
# STRENGTHS
# ============================================================


def _build_strengths(
    result: ExperimentResult,
    metric_analysis: dict[str, Any],
) -> list[str]:
    strengths: list[str] = []

    if (
        _clean_text(
            result.get(
                "status",
                "",
            )
        ).lower()
        == "completed"
    ):
        strengths.append(
            "The experiment completed successfully."
        )

    if metric_analysis:
        strengths.append(
            "Baseline and proposed-method metrics "
            "were available for direct comparison."
        )

    if result.get(
        "execution_time_seconds"
    ) is not None:
        strengths.append(
            "Execution time was recorded."
        )

    if result.get(
        "generated_files"
    ):
        strengths.append(
            "Experiment artifacts were generated "
            "and recorded."
        )

    return strengths


# ============================================================
# LIMITATIONS
# ============================================================


def _build_limitations(
    state: ResearchState,
    result: ExperimentResult,
    metric_analysis: dict[str, Any],
) -> list[str]:
    limitations: list[str] = []

    if not metric_analysis:
        limitations.append(
            "No comparable baseline/proposed metric "
            "pairs were available."
        )

    if not result.get(
        "baseline_results"
    ):
        limitations.append(
            "Baseline results were not recorded."
        )

    if not result.get(
        "proposed_results"
    ):
        limitations.append(
            "Proposed-method results were not recorded."
        )

    if not result.get(
        "generated_files"
    ):
        limitations.append(
            "No experiment artifacts were recorded."
        )

    if result.get(
        "raw_output"
    ):
        raw_output = _clean_text(
            result.get(
                "raw_output",
                "",
            )
        )

        if len(raw_output) > 10000:
            limitations.append(
                "The raw execution output is large and "
                "may require separate artifact inspection."
            )

    hypothesis = state.get(
        "selected_hypothesis"
    ) or {}

    if not hypothesis.get(
        "dependent_variables"
    ):
        limitations.append(
            "The hypothesis did not specify an explicit "
            "dependent variable."
        )

    limitations.append(
        "Metric comparison alone does not establish "
        "statistical significance."
    )

    limitations.append(
        "A single experiment run may not establish "
        "generalizability or robustness."
    )

    return limitations


# ============================================================
# UNEXPECTED RESULTS
# ============================================================


def _build_unexpected_results(
    metric_analysis: dict[str, Any],
) -> list[str]:
    unexpected: list[str] = []

    comparisons = _get_known_comparisons(
        metric_analysis
    )

    if not comparisons:
        return unexpected

    improvements = [
        item
        for item in comparisons
        if item.get(
            "improved"
        ) is True
    ]

    regressions = [
        item
        for item in comparisons
        if item.get(
            "improved"
        ) is False
    ]

    if improvements and regressions:
        unexpected.append(
            "The proposed method improved some metrics "
            "while failing to improve others, indicating "
            "a potential trade-off between evaluation "
            "objectives."
        )

    for item in regressions:
        metric = _clean_text(
            item.get(
                "metric",
                "",
            )
        )

        unexpected.append(
            f"The proposed method did not improve "
            f"{metric} relative to the baseline."
        )

    return unexpected


# ============================================================
# EVIDENCE ALIGNMENT
# ============================================================


def _build_evidence_alignment(
    state: ResearchState,
    hypothesis_supported: bool,
) -> list[str]:
    alignment: list[str] = []

    evidence = state.get(
        "retrieved_evidence",
        []
    )

    if evidence:
        alignment.append(
            f"The evaluation was interpreted against "
            f"{len(evidence)} retrieved evidence items."
        )
    else:
        alignment.append(
            "No retrieved evidence items were available "
            "during evaluation."
        )

    if hypothesis_supported:
        alignment.append(
            "The observed experiment result is directionally "
            "consistent with the expected hypothesis outcome."
        )
    else:
        alignment.append(
            "The observed experiment result does not provide "
            "sufficient support for the expected hypothesis outcome."
        )

    return alignment


# ============================================================
# RECOMMENDATIONS
# ============================================================


def _build_recommendations(
    state: ResearchState,
    result: ExperimentResult,
    hypothesis_supported: bool,
    metric_analysis: dict[str, Any],
) -> list[str]:
    recommendations: list[str] = []

    if not metric_analysis:
        recommendations.append(
            "Add directly comparable baseline and proposed "
            "metrics before drawing a research conclusion."
        )

    if result.get(
        "status"
    ) != "completed":
        recommendations.append(
            "Resolve the experiment execution failure before "
            "using the result as evidence."
        )

    comparisons = _get_known_comparisons(
        metric_analysis
    )

    if comparisons:
        regressions = [
            item
            for item in comparisons
            if item.get(
                "improved"
            ) is False
        ]

        if regressions:
            recommendations.append(
                "Investigate metrics that regressed and "
                "determine whether the observed trade-off "
                "is acceptable for the research objective."
            )

    if hypothesis_supported:
        recommendations.append(
            "Repeat the experiment under additional seeds, "
            "splits, or datasets where feasible to evaluate "
            "robustness."
        )

    else:
        recommendations.append(
            "Review the hypothesis, experimental assumptions, "
            "baseline selection, and proposed method before "
            "the next refinement iteration."
        )

    recommendations.append(
        "Preserve experiment configuration, metrics, logs, "
        "and artifacts so that the result is reproducible."
    )

    return recommendations


# ============================================================
# CONFIDENCE
# ============================================================


def _calculate_evaluation_confidence(
    result: ExperimentResult,
    metric_analysis: dict[str, Any],
) -> float:
    """
    Confidence here represents completeness of the observed
    evaluation evidence, not probability that the scientific
    conclusion is true.
    """
    score = 0.0

    if (
        _clean_text(
            result.get(
                "status",
                "",
            )
        ).lower()
        == "completed"
    ):
        score += 0.25

    if result.get(
        "baseline_results"
    ):
        score += 0.20

    if result.get(
        "proposed_results"
    ):
        score += 0.20

    if metric_analysis:
        score += 0.20

    if result.get(
        "raw_output"
    ):
        score += 0.05

    if result.get(
        "generated_files"
    ):
        score += 0.10

    return round(
        min(
            score,
            1.0,
        ),
        2,
    )


# ============================================================
# REFINEMENT DECISION
# ============================================================


def _determine_refinement(
    result: ExperimentResult,
    hypothesis_supported: bool,
    metric_analysis: dict[str, Any],
    state: ResearchState,
) -> tuple[
    bool,
    str,
]:
    """
    Decide whether ARDA should enter another iteration.

    Refinement is required when:
      - execution failed,
      - metrics are missing,
      - the hypothesis is not supported,
      - or the maximum iteration count has not yet been
        reached and additional robustness testing is useful.
    """
    status = _clean_text(
        result.get(
            "status",
            "",
        )
    ).lower()

    current_iteration = int(
        state.get(
            "iteration",
            0,
        )
    )

    max_iterations = int(
        state.get(
            "max_iterations",
            3,
        )
    )

    if current_iteration >= max_iterations:
        return (
            False,
            (
                "Maximum configured research iterations "
                "have been reached."
            ),
        )

    if status != "completed":
        return (
            True,
            (
                "Experiment execution failed or did not "
                "complete successfully. The experiment "
                "configuration or execution path requires "
                "refinement."
            ),
        )

    if not metric_analysis:
        return (
            True,
            (
                "Comparable evaluation metrics are missing. "
                "The experiment must be refined to produce "
                "usable baseline and proposed-method results."
            ),
        )

    if not hypothesis_supported:
        return (
            True,
            (
                "The current experiment does not support "
                "the hypothesis. ARDA should refine the "
                "experimental design, assumptions, or "
                "hypothesis before another iteration."
            ),
        )

    return (
        False,
        (
            "The experiment provides directional support "
            "for the hypothesis under the current conditions."
        ),
    )


# ============================================================
# EVALUATION SUMMARY
# ============================================================


def _build_evaluation_summary(
    evaluation: EvaluationResult,
) -> str:
    lines = [
        "Experiment Evaluation",
        "=====================",
        "",
        "Hypothesis Supported: "
        + str(
            evaluation.get(
                "hypothesis_supported",
                False,
            )
        ),
        "",
        "Conclusion:",
        _clean_text(
            evaluation.get(
                "conclusion",
                "",
            )
        ),
        "",
        "Findings:",
    ]

    for finding in evaluation.get(
        "findings",
        [],
    ):
        lines.append(
            f"- {_clean_text(finding)}"
        )

    lines.extend(
        [
            "",
            "Limitations:",
        ]
    )

    for limitation in evaluation.get(
        "limitations",
        [],
    ):
        lines.append(
            f"- {_clean_text(limitation)}"
        )

    lines.extend(
        [
            "",
            "Recommendations:",
        ]
    )

    for recommendation in evaluation.get(
        "recommendations",
        [],
    ):
        lines.append(
            f"- {_clean_text(recommendation)}"
        )

    lines.extend(
        [
            "",
            "Requires Refinement: "
            + str(
                evaluation.get(
                    "requires_refinement",
                    False,
                )
            ),
            "",
            "Evaluation Confidence: "
            + str(
                evaluation.get(
                    "confidence",
                    0.0,
                )
            ),
        ]
    )

    return "\n".join(
        lines
    )


# ============================================================
# MAIN EVALUATION AGENT
# ============================================================


def run_evaluation_agent(
    state: ResearchState,
) -> ResearchState:
    """
    Evaluate the result produced by the experiment execution
    stage.

    Responsibilities:

    1. Validate experiment execution status.
    2. Compare baseline and proposed metrics.
    3. Determine whether the hypothesis is supported.
    4. Identify findings and limitations.
    5. Decide whether ARDA should refine the research.
    6. Store EvaluationResult in ResearchState.
    """
    state = mark_agent_started(
        state,
        AGENT_NAME,
    )

    state[
        "status"
    ] = "evaluating"

    state[
        "updated_at"
    ] = _utc_now()

    try:
        # ----------------------------------------------------
        # VALIDATE EXPERIMENT RESULT
        # ----------------------------------------------------

        experiment_result = state.get(
            "experiment_result"
        )

        research_mode = _clean_text(state.get("research_mode") or "deep").lower()
        validation_mode = _clean_text(state.get("validation_mode") or "")

        if not experiment_result:
            ev_count = len(state.get("structured_evidence") or state.get("retrieved_evidence") or [])
            gap_count = len(state.get("candidate_gaps") or [])
            msg = (
                "Quick Search completed without experimental execution."
                if research_mode == "quick"
                else "Validation methodology was proposed without local code execution; evaluation is grounded in retrieved literature evidence."
            )
            evaluation = EvaluationResult(
                experiment_id="proposed_validation",
                hypothesis_supported=False,
                conclusion=msg,
                findings=[
                    f"Retrieved evidence records evaluated: {ev_count}.",
                    f"Candidate research gaps identified: {gap_count}.",
                ],
                strengths=["Grounded in multi-provider academic literature and central citation registry."],
                limitations=[
                    "No empirical experiment was executed locally; quantitative validation remains proposed."
                ],
                unexpected_results=[],
                metric_analysis={},
                evidence_alignment=[],
                recommendations=["Execute the proposed validation methodology with domain-appropriate datasets."],
                confidence=0.65 if ev_count >= 5 else 0.45,
                requires_refinement=False,
            )
            state["evaluation"] = evaluation
            state["refinement_required"] = False
            state["updated_at"] = _utc_now()
            append_progress_event(state, "evaluation", msg)
            return mark_agent_completed(state, AGENT_NAME)

        experiment_id = _clean_text(
            experiment_result.get(
                "experiment_id",
                "",
            )
        )

        if not experiment_id:
            raise ValueError(
                "Experiment result has no experiment_id."
            )

        # ----------------------------------------------------
        # METRIC ANALYSIS
        # ----------------------------------------------------

        metric_analysis = (
            _build_metric_analysis(
                experiment_result
            )
        )

        # ----------------------------------------------------
        # HYPOTHESIS SUPPORT
        # ----------------------------------------------------

        (
            hypothesis_supported,
            conclusion,
        ) = _determine_hypothesis_support(
            result=experiment_result,
            metric_analysis=metric_analysis,
        )

        # ----------------------------------------------------
        # FINDINGS
        # ----------------------------------------------------

        findings = _build_findings(
            metric_analysis
        )

        # ----------------------------------------------------
        # STRENGTHS
        # ----------------------------------------------------

        strengths = _build_strengths(
            result=experiment_result,
            metric_analysis=metric_analysis,
        )

        # ----------------------------------------------------
        # LIMITATIONS
        # ----------------------------------------------------

        limitations = _build_limitations(
            state=state,
            result=experiment_result,
            metric_analysis=metric_analysis,
        )

        # ----------------------------------------------------
        # UNEXPECTED RESULTS
        # ----------------------------------------------------

        unexpected_results = (
            _build_unexpected_results(
                metric_analysis
            )
        )

        # ----------------------------------------------------
        # EVIDENCE ALIGNMENT
        # ----------------------------------------------------

        evidence_alignment = (
            _build_evidence_alignment(
                state=state,
                hypothesis_supported=(
                    hypothesis_supported
                ),
            )
        )

        # ----------------------------------------------------
        # RECOMMENDATIONS
        # ----------------------------------------------------

        recommendations = (
            _build_recommendations(
                state=state,
                result=experiment_result,
                hypothesis_supported=(
                    hypothesis_supported
                ),
                metric_analysis=metric_analysis,
            )
        )

        # ----------------------------------------------------
        # REFINEMENT DECISION
        # ----------------------------------------------------

        (
            requires_refinement,
            refinement_reason,
        ) = _determine_refinement(
            result=experiment_result,
            hypothesis_supported=(
                hypothesis_supported
            ),
            metric_analysis=metric_analysis,
            state=state,
        )

        # ----------------------------------------------------
        # CONFIDENCE
        # ----------------------------------------------------

        confidence = (
            _calculate_evaluation_confidence(
                result=experiment_result,
                metric_analysis=metric_analysis,
            )
        )

        # ----------------------------------------------------
        # BUILD EVALUATION RESULT
        # ----------------------------------------------------

        evaluation = EvaluationResult(
            experiment_id=experiment_id,
            hypothesis_supported=(
                hypothesis_supported
            ),
            conclusion=(
                conclusion
            ),
            findings=findings,
            strengths=strengths,
            limitations=limitations,
            unexpected_results=(
                unexpected_results
            ),
            metric_analysis=(
                metric_analysis
            ),
            evidence_alignment=(
                evidence_alignment
            ),
            recommendations=(
                recommendations
            ),
            confidence=confidence,
            requires_refinement=(
                requires_refinement
            ),
        )

        # ----------------------------------------------------
        # STORE
        # ----------------------------------------------------

        state[
            "evaluation"
        ] = evaluation

        state[
            "refinement_required"
        ] = requires_refinement

        state[
            "refinement_reason"
        ] = refinement_reason

        # ----------------------------------------------------
        # METADATA
        # ----------------------------------------------------

        metadata = state.get(
            "metadata",
            {},
        )

        metadata[
            "evaluation"
        ] = {
            "experiment_id": experiment_id,
            "metric_count": len(
                metric_analysis
            ),
            "improvement_rate": (
                _calculate_improvement_rate(
                    metric_analysis
                )
            ),
            "hypothesis_supported": (
                hypothesis_supported
            ),
            "requires_refinement": (
                requires_refinement
            ),
            "confidence": confidence,
        }

        state[
            "metadata"
        ] = metadata

        # ----------------------------------------------------
        # ADD EVALUATION SUMMARY
        # ----------------------------------------------------

        state[
            "evidence_summary"
        ] = (
            state.get(
                "evidence_summary",
                "",
            )
            + "\n\n"
            + _build_evaluation_summary(
                evaluation
            )
        ).strip()

        # ----------------------------------------------------
        # STATUS
        # ----------------------------------------------------

        if requires_refinement:
            state[
                "status"
            ] = "refining"
        else:
            state[
                "status"
            ] = "evaluating"

        state[
            "updated_at"
        ] = _utc_now()

        return mark_agent_completed(
            state,
            AGENT_NAME,
        )

    except Exception as exc:
        logger.exception(
            "Evaluation Agent failed."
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


async def arun_evaluation_agent(
    state: ResearchState,
) -> ResearchState:
    """
    Async-compatible Evaluation Agent entry point.
    """
    return run_evaluation_agent(
        state
    )


# ============================================================
# LANGGRAPH NODE
# ============================================================


def evaluation_agent_node(
    state: ResearchState,
) -> ResearchState:
    """
    LangGraph-compatible node.
    """
    return run_evaluation_agent(
        state
    )