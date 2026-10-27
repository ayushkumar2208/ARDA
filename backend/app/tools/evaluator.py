from __future__ import annotations

import logging
import math
import statistics
from datetime import datetime, timezone
from typing import Any

from ..state import (
    EvaluationResult,
    ExperimentPlan,
    ExperimentResult,
    ResearchHypothesis,
)


logger = logging.getLogger(__name__)


# ============================================================
# CONSTANTS
# ============================================================

AGENT_NAME = "evaluation_agent"

DEFAULT_CONFIDENCE = 0.5

SUPPORTED_STATUS = {
    "not_started",
    "running",
    "completed",
    "failed",
}


# ============================================================
# TIME UTILITIES
# ============================================================


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _utc_iso() -> str:
    return _utc_now().isoformat()


# ============================================================
# GENERAL UTILITIES
# ============================================================


def _clean_text(
    value: Any,
) -> str:
    if value is None:
        return ""

    return str(value).strip()


def _clamp(
    value: float,
    minimum: float = 0.0,
    maximum: float = 1.0,
) -> float:
    return max(
        minimum,
        min(
            maximum,
            value,
        ),
    )


def _safe_float(
    value: Any,
) -> float | None:
    try:
        number = float(value)

        if not math.isfinite(number):
            return None

        return number

    except (
        TypeError,
        ValueError,
    ):
        return None


def _normalize_metric_name(
    name: str,
) -> str:
    return (
        name.strip()
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
    )


# ============================================================
# EXPERIMENT VALIDATION
# ============================================================


def _validate_experiment_result(
    result: ExperimentResult | None,
) -> list[str]:
    problems: list[str] = []

    if result is None:
        problems.append(
            "No experiment result was produced."
        )

        return problems

    status = result.get(
        "status",
        "not_started",
    )

    if status not in SUPPORTED_STATUS:
        problems.append(
            f"Unknown experiment status: {status}"
        )

    if status != "completed":
        error = _clean_text(
            result.get(
                "error",
                "",
            )
        )

        if error:
            problems.append(
                f"Experiment did not complete successfully: {error}"
            )
        else:
            problems.append(
                "Experiment did not complete successfully."
            )

    return problems


# ============================================================
# METRIC EXTRACTION
# ============================================================


def _extract_metrics(
    experiment_result: ExperimentResult,
) -> dict[str, float]:
    raw_metrics = experiment_result.get(
        "metrics",
        {},
    )

    if not isinstance(
        raw_metrics,
        dict,
    ):
        return {}

    metrics: dict[str, float] = {}

    for name, value in raw_metrics.items():
        number = _safe_float(value)

        if number is None:
            continue

        metrics[
            _normalize_metric_name(
                str(name)
            )
        ] = number

    return metrics


def _extract_baseline_metrics(
    experiment_result: ExperimentResult,
) -> dict[str, float]:
    raw_metrics = experiment_result.get(
        "baseline_results",
        {},
    )

    if not isinstance(
        raw_metrics,
        dict,
    ):
        return {}

    metrics: dict[str, float] = {}

    for name, value in raw_metrics.items():
        number = _safe_float(value)

        if number is None:
            continue

        metrics[
            _normalize_metric_name(
                str(name)
            )
        ] = number

    return metrics


def _extract_proposed_metrics(
    experiment_result: ExperimentResult,
) -> dict[str, float]:
    raw_metrics = experiment_result.get(
        "proposed_results",
        {},
    )

    if not isinstance(
        raw_metrics,
        dict,
    ):
        return {}

    metrics: dict[str, float] = {}

    for name, value in raw_metrics.items():
        number = _safe_float(value)

        if number is None:
            continue

        metrics[
            _normalize_metric_name(
                str(name)
            )
        ] = number

    return metrics


# ============================================================
# METRIC COMPARISON
# ============================================================


def _infer_metric_direction(
    metric_name: str,
) -> str:
    """
    Returns:
        "higher" -> higher values generally indicate improvement
        "lower"  -> lower values generally indicate improvement
    """

    lower_is_better_keywords = (
        "loss",
        "error",
        "mae",
        "mse",
        "rmse",
        "mape",
        "latency",
        "time",
        "memory",
        "cost",
    )

    normalized = _normalize_metric_name(
        metric_name
    )

    for keyword in lower_is_better_keywords:
        if keyword in normalized:
            return "lower"

    return "higher"


def _compare_metric(
    metric_name: str,
    baseline: float,
    proposed: float,
) -> dict[str, Any]:
    direction = _infer_metric_direction(
        metric_name
    )

    if baseline == 0:
        if proposed == 0:
            relative_change = 0.0
        else:
            relative_change = None
    else:
        relative_change = (
            proposed - baseline
        ) / abs(baseline)

    if direction == "higher":
        improved = proposed > baseline
        difference = proposed - baseline

    else:
        improved = proposed < baseline
        difference = baseline - proposed

    return {
        "metric": metric_name,
        "direction": direction,
        "baseline": baseline,
        "proposed": proposed,
        "difference": difference,
        "relative_change": relative_change,
        "improved": improved,
    }


def _compare_results(
    baseline: dict[str, float],
    proposed: dict[str, float],
) -> dict[str, Any]:
    comparisons: dict[str, Any] = {}

    common_metrics = sorted(
        set(baseline)
        & set(proposed)
    )

    for metric_name in common_metrics:
        comparisons[metric_name] = (
            _compare_metric(
                metric_name,
                baseline[metric_name],
                proposed[metric_name],
            )
        )

    return comparisons


# ============================================================
# HYPOTHESIS EVALUATION
# ============================================================


def _hypothesis_keywords(
    hypothesis: ResearchHypothesis | None,
) -> list[str]:
    if not hypothesis:
        return []

    statement = _clean_text(
        hypothesis.get(
            "statement",
            "",
        )
    )

    expected_outcome = _clean_text(
        hypothesis.get(
            "expected_outcome",
            "",
        )
    )

    text = (
        statement
        + " "
        + expected_outcome
    ).lower()

    words = [
        word.strip(
            ".,;:!?()[]{}"
        )
        for word in text.split()
    ]

    return [
        word
        for word in words
        if len(word) >= 5
    ]


def _evaluate_hypothesis(
    hypothesis: ResearchHypothesis | None,
    comparisons: dict[str, Any],
    proposed_metrics: dict[str, float],
) -> tuple[
    bool,
    float,
    str,
]:
    if not hypothesis:
        return (
            False,
            0.3,
            "No explicit research hypothesis was available for evaluation.",
        )

    if not comparisons:
        if proposed_metrics:
            return (
                False,
                0.45,
                "The experiment produced metrics, but no baseline comparison was available.",
            )

        return (
            False,
            0.2,
            "The experiment did not provide enough structured metrics to evaluate the hypothesis.",
        )

    improved_count = 0
    degraded_count = 0

    for comparison in comparisons.values():

        if comparison["improved"]:
            improved_count += 1
        else:
            degraded_count += 1

    total = (
        improved_count
        + degraded_count
    )

    if total == 0:
        return (
            False,
            0.3,
            "No comparable metric changes were available.",
        )

    improvement_ratio = (
        improved_count / total
    )

    supported = (
        improvement_ratio >= 0.5
    )

    confidence = _clamp(
        0.4
        + (
            abs(
                improvement_ratio
                - 0.5
            )
            * 1.2
        )
    )

    if supported:
        conclusion = (
            "The observed experiment results "
            "support the hypothesis relative to "
            "the available baseline metrics."
        )
    else:
        conclusion = (
            "The observed experiment results "
            "do not provide sufficient support "
            "for the hypothesis relative to "
            "the available baseline metrics."
        )

    return (
        supported,
        confidence,
        conclusion,
    )


# ============================================================
# FINDINGS
# ============================================================


def _build_metric_findings(
    comparisons: dict[str, Any],
) -> list[str]:
    findings: list[str] = []

    for metric_name, comparison in comparisons.items():

        baseline = comparison["baseline"]
        proposed = comparison["proposed"]
        direction = comparison["direction"]
        improved = comparison["improved"]

        relative_change = comparison[
            "relative_change"
        ]

        if relative_change is None:
            change_text = (
                "relative change could not be calculated"
            )
        else:
            change_text = (
                f"{relative_change * 100:.2f}% relative change"
            )

        if improved:
            interpretation = "improved"
        else:
            interpretation = "did not improve"

        findings.append(
            (
                f"{metric_name}: baseline={baseline:.6g}, "
                f"proposed={proposed:.6g}; "
                f"the proposed method {interpretation} "
                f"the metric under a {direction}-is-better "
                f"interpretation ({change_text})."
            )
        )

    return findings


# ============================================================
# STRENGTHS
# ============================================================


def _identify_strengths(
    experiment_result: ExperimentResult,
    comparisons: dict[str, Any],
) -> list[str]:
    strengths: list[str] = []

    if (
        experiment_result.get(
            "status"
        )
        == "completed"
    ):
        strengths.append(
            "The experiment completed successfully."
        )

    if comparisons:
        strengths.append(
            "Structured baseline and proposed-method metrics were available for comparison."
        )

    generated_files = experiment_result.get(
        "generated_files",
        [],
    )

    if generated_files:
        strengths.append(
            "The experiment produced execution artifacts that can be inspected."
        )

    if experiment_result.get(
        "raw_output"
    ):
        strengths.append(
            "Raw execution output was captured for traceability."
        )

    return strengths


# ============================================================
# LIMITATIONS
# ============================================================


def _identify_limitations(
    experiment_plan: ExperimentPlan | None,
    experiment_result: ExperimentResult | None,
    comparisons: dict[str, Any],
) -> list[str]:
    limitations: list[str] = []

    if not experiment_plan:
        limitations.append(
            "The experiment plan was not available during evaluation."
        )

    if not experiment_result:
        limitations.append(
            "No experiment result was available."
        )
        return limitations

    if (
        experiment_result.get(
            "status"
        )
        != "completed"
    ):
        limitations.append(
            "The experiment did not complete successfully."
        )

    if not comparisons:
        limitations.append(
            "No common baseline/proposed metrics were available for quantitative comparison."
        )

    execution_time = _safe_float(
        experiment_result.get(
            "execution_time_seconds"
        )
    )

    if (
        execution_time is not None
        and execution_time >= 0
    ):
        if execution_time >= 300:
            limitations.append(
                "The experiment reached or approached the configured execution-time boundary."
            )

    if experiment_plan:
        metrics = experiment_plan.get(
            "evaluation_metrics",
            [],
        )

        if not metrics:
            limitations.append(
                "The experiment plan did not explicitly define evaluation metrics."
            )

        risks = experiment_plan.get(
            "risks",
            [],
        )

        if risks:
            limitations.append(
                "The experiment plan contains identified risks that should be considered when interpreting results."
            )

    return limitations


# ============================================================
# UNEXPECTED RESULTS
# ============================================================


def _identify_unexpected_results(
    comparisons: dict[str, Any],
) -> list[str]:
    unexpected: list[str] = []

    if not comparisons:
        return unexpected

    improved = [
        name
        for name, comparison
        in comparisons.items()
        if comparison["improved"]
    ]

    degraded = [
        name
        for name, comparison
        in comparisons.items()
        if not comparison["improved"]
    ]

    if improved and degraded:
        unexpected.append(
            "Different evaluation metrics moved in different directions; the proposed method does not show uniform improvement across the compared metrics."
        )

    return unexpected


# ============================================================
# METRIC ANALYSIS
# ============================================================


def _build_metric_analysis(
    baseline: dict[str, float],
    proposed: dict[str, float],
    comparisons: dict[str, Any],
) -> dict[str, Any]:

    analysis: dict[str, Any] = {
        "baseline_metrics": baseline,
        "proposed_metrics": proposed,
        "comparisons": comparisons,
    }

    if comparisons:

        improvement_count = sum(
            1
            for item in comparisons.values()
            if item["improved"]
        )

        degradation_count = (
            len(comparisons)
            - improvement_count
        )

        analysis[
            "improvement_count"
        ] = improvement_count

        analysis[
            "degradation_count"
        ] = degradation_count

        analysis[
            "improvement_ratio"
        ] = (
            improvement_count
            / len(comparisons)
        )

    else:
        analysis[
            "improvement_count"
        ] = 0

        analysis[
            "degradation_count"
        ] = 0

        analysis[
            "improvement_ratio"
        ] = 0.0

    return analysis


# ============================================================
# EVIDENCE ALIGNMENT
# ============================================================


def _build_evidence_alignment(
    experiment_plan: ExperimentPlan | None,
    experiment_result: ExperimentResult | None,
) -> list[str]:
    alignment: list[str] = []

    if not experiment_plan:
        return alignment

    objective = _clean_text(
        experiment_plan.get(
            "objective",
            "",
        )
    )

    hypothesis = _clean_text(
        experiment_plan.get(
            "hypothesis",
            "",
        )
    )

    metrics = experiment_plan.get(
        "evaluation_metrics",
        [],
    )

    if objective:
        alignment.append(
            "Experiment objective was explicitly recorded."
        )

    if hypothesis:
        alignment.append(
            "Experiment methodology included an explicit hypothesis."
        )

    if metrics:
        alignment.append(
            f"The experiment defined {len(metrics)} evaluation metric(s)."
        )

    if experiment_result:
        result_metrics = experiment_result.get(
            "metrics",
            {},
        )

        if result_metrics:
            alignment.append(
                "Execution produced structured metric results."
            )

    return alignment


# ============================================================
# RECOMMENDATIONS
# ============================================================


def _build_recommendations(
    *,
    hypothesis_supported: bool,
    comparisons: dict[str, Any],
    limitations: list[str],
    experiment_result: ExperimentResult | None,
) -> list[str]:

    recommendations: list[str] = []

    if not experiment_result:
        recommendations.append(
            "Run the experiment before drawing a substantive conclusion."
        )

        return recommendations

    if (
        experiment_result.get(
            "status"
        )
        != "completed"
    ):
        recommendations.append(
            "Investigate and resolve the experiment execution failure before interpreting the result."
        )

    if not comparisons:
        recommendations.append(
            "Add a reproducible baseline so that the proposed method can be quantitatively compared."
        )

    if comparisons:
        degraded_metrics = [
            name
            for name, comparison
            in comparisons.items()
            if not comparison["improved"]
        ]

        if degraded_metrics:
            recommendations.append(
                "Investigate metrics that did not improve before treating the hypothesis as broadly supported."
            )

    if limitations:
        recommendations.append(
            "Address the identified experimental limitations in a subsequent iteration."
        )

    if hypothesis_supported:
        recommendations.append(
            "Repeat the experiment under additional conditions or datasets to test whether the observed improvement generalizes."
        )
    else:
        recommendations.append(
            "Refine the hypothesis or experimental design using the observed failure modes and run another controlled experiment."
        )

    return recommendations


# ============================================================
# CONFIDENCE
# ============================================================


def _calculate_confidence(
    *,
    hypothesis_confidence: float,
    experiment_result: ExperimentResult | None,
    comparisons: dict[str, Any],
) -> float:

    score = 0.0

    # Experiment completion.
    if (
        experiment_result
        and experiment_result.get(
            "status"
        )
        == "completed"
    ):
        score += 0.25

    # Structured metrics.
    if comparisons:
        score += 0.30

    # Number of comparisons.
    if len(comparisons) >= 2:
        score += 0.15

    # Hypothesis confidence.
    score += (
        _clamp(
            hypothesis_confidence
        )
        * 0.30
    )

    return round(
        _clamp(score),
        4,
    )


# ============================================================
# MAIN EVALUATION FUNCTION
# ============================================================


def evaluate_experiment(
    *,
    experiment_plan: ExperimentPlan | None,
    experiment_result: ExperimentResult | None,
    hypothesis: ResearchHypothesis | None,
) -> EvaluationResult:

    validation_problems = (
        _validate_experiment_result(
            experiment_result
        )
    )

    if experiment_result is None:
        return EvaluationResult(
            experiment_id="",
            hypothesis_supported=False,
            conclusion=(
                "No experiment result was available for evaluation."
            ),
            findings=[],
            strengths=[],
            limitations=validation_problems,
            unexpected_results=[],
            metric_analysis={
                "baseline_metrics": {},
                "proposed_metrics": {},
                "comparisons": {},
            },
            evidence_alignment=[],
            recommendations=[
                "Execute the planned experiment before performing evaluation."
            ],
            confidence=0.1,
            requires_refinement=True,
        )

    baseline = _extract_baseline_metrics(
        experiment_result
    )

    proposed = _extract_proposed_metrics(
        experiment_result
    )

    # If the experiment does not explicitly provide
    # proposed_results, use metrics as the proposed values.
    if not proposed:
        proposed = _extract_metrics(
            experiment_result
        )

    comparisons = _compare_results(
        baseline,
        proposed,
    )

    (
        hypothesis_supported,
        hypothesis_confidence,
        conclusion,
    ) = _evaluate_hypothesis(
        hypothesis,
        comparisons,
        proposed,
    )

    findings = _build_metric_findings(
        comparisons
    )

    strengths = _identify_strengths(
        experiment_result,
        comparisons,
    )

    limitations = _identify_limitations(
        experiment_plan,
        experiment_result,
        comparisons,
    )

    unexpected_results = (
        _identify_unexpected_results(
            comparisons
        )
    )

    metric_analysis = _build_metric_analysis(
        baseline,
        proposed,
        comparisons,
    )

    evidence_alignment = (
        _build_evidence_alignment(
            experiment_plan,
            experiment_result,
        )
    )

    recommendations = _build_recommendations(
        hypothesis_supported=hypothesis_supported,
        comparisons=comparisons,
        limitations=limitations,
        experiment_result=experiment_result,
    )

    confidence = _calculate_confidence(
        hypothesis_confidence=hypothesis_confidence,
        experiment_result=experiment_result,
        comparisons=comparisons,
    )

    requires_refinement = (
        not hypothesis_supported
        or bool(
            unexpected_results
        )
        or bool(
            validation_problems
        )
    )

    if validation_problems:
        findings.extend(
            validation_problems
        )

    return EvaluationResult(
        experiment_id=str(
            experiment_result.get(
                "experiment_id",
                "",
            )
        ),
        hypothesis_supported=(
            hypothesis_supported
        ),
        conclusion=conclusion,
        findings=findings,
        strengths=strengths,
        limitations=limitations,
        unexpected_results=unexpected_results,
        metric_analysis=metric_analysis,
        evidence_alignment=evidence_alignment,
        recommendations=recommendations,
        confidence=confidence,
        requires_refinement=(
            requires_refinement
        ),
    )


# ============================================================
# AGENT-STYLE WRAPPER
# ============================================================


def run_evaluation_agent(
    *,
    experiment_plan: ExperimentPlan | None,
    experiment_result: ExperimentResult | None,
    hypothesis: ResearchHypothesis | None,
) -> EvaluationResult:
    """
    Main entry point used by evaluation_agent.py.

    Evaluation is deliberately deterministic here. The LLM can
    later be used by the higher-level agent to interpret the
    structured evaluation, but the core metric comparison remains
    reproducible.
    """

    logger.info(
        "Starting experiment evaluation."
    )

    started_at = _utc_iso()

    result = evaluate_experiment(
        experiment_plan=experiment_plan,
        experiment_result=experiment_result,
        hypothesis=hypothesis,
    )

    completed_at = _utc_iso()

    logger.info(
        "Experiment evaluation completed: "
        "experiment_id=%s supported=%s confidence=%s",
        result.get(
            "experiment_id",
            "",
        ),
        result.get(
            "hypothesis_supported",
            False,
        ),
        result.get(
            "confidence",
            0.0,
        ),
    )

    return result


# ============================================================
# SERIALIZATION
# ============================================================


def evaluation_result_to_dict(
    result: EvaluationResult,
) -> dict[str, Any]:
    return dict(result)


# ============================================================
# PUBLIC EXPORTS
# ============================================================


__all__ = [
    "evaluate_experiment",
    "run_evaluation_agent",
    "evaluation_result_to_dict",
]