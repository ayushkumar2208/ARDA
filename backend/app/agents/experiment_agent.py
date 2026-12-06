"""
ARDA - Experiment Agent

Responsible for:

    Research Hypothesis
          ↓
    Experiment Design
          ↓
    Experiment Code
          ↓
    Experiment Execution
          ↓
    Structured Experiment Result

The agent uses Gemini to design a reproducible computational experiment
and the ARDA experiment executor to run it.

Important:
- Generated experiment code is executed only through code_executor.py.
- Experiment execution can be disabled through ENABLE_EXPERIMENT_EXECUTION.
- The experiment executor provides timeout and basic safety controls.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional

from google import genai
from google.genai import types # type: ignore

from app.config import (
    ENABLE_EXPERIMENT_EXECUTION,
    GOOGLE_API_KEY,
    LLM_MAX_OUTPUT_TOKENS,
    LLM_MODEL,
    LLM_TEMPERATURE,
    EXPERIMENT_TIMEOUT,
)
from app.state import (
    ResearchState,
    add_error,
    add_warning,
    append_progress_event,
    mark_agent_completed,
    mark_agent_started,
)

from app.tools.code_executor import (
    execute_experiment_plan,
)

logger = logging.getLogger(__name__)


# ============================================================================
# CONSTANTS
# ============================================================================

AGENT_NAME = "experiment_agent"


# ============================================================================
# EXCEPTIONS
# ============================================================================

class ExperimentAgentError(Exception):
    """Base experiment-agent exception."""


class ExperimentConfigurationError(
    ExperimentAgentError
):
    """Raised for invalid experiment configuration."""


class ExperimentDesignError(
    ExperimentAgentError
):
    """Raised when experiment design fails."""


class ExperimentExecutionError(
    ExperimentAgentError
):
    """Raised when experiment execution fails."""


# ============================================================================
# GEMINI CLIENT
# ============================================================================

_client: Optional[genai.Client] = None


def _get_client() -> genai.Client:
    """Create and cache the Gemini client."""

    global _client

    if _client is not None:
        return _client

    if not GOOGLE_API_KEY:
        raise ExperimentConfigurationError(
            "GOOGLE_API_KEY is not configured."
        )

    try:
        _client = genai.Client(
            api_key=GOOGLE_API_KEY
        )

    except Exception as exc:
        raise ExperimentConfigurationError(
            f"Failed to initialize Gemini client: {exc}"
        ) from exc

    return _client


# ============================================================================
# HELPERS
# ============================================================================

def _clean_text(value: Any) -> str:
    """Normalize text."""

    if value is None:
        return ""

    return str(value).strip()


def _as_list(value: Any) -> List[Any]:
    """Convert a value into a list."""

    if value is None:
        return []

    if isinstance(value, list):
        return value

    if isinstance(value, tuple):
        return list(value)

    if isinstance(value, set):
        return list(value)

    return [value]


def _safe_float(
    value: Any,
    default: float = 0.0,
) -> float:
    """Safely convert a value to float."""

    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _truncate(
    value: Any,
    max_chars: int = 3000,
) -> str:
    """Limit prompt size."""

    text = _clean_text(value)

    if len(text) <= max_chars:
        return text

    return text[:max_chars].rstrip() + "..."


# ============================================================================
# HYPOTHESIS EXTRACTION
# ============================================================================

def _normalize_hypothesis(
    hypothesis: Any,
) -> Dict[str, Any]:
    """Normalize a hypothesis dictionary."""

    if isinstance(hypothesis, dict):
        return dict(hypothesis)

    result: Dict[str, Any] = {}

    for field in (
        "hypothesis_id",
        "statement",
        "research_gap",
        "rationale",
        "evidence_ids",
        "independent_variables",
        "dependent_variables",
        "control_variables",
        "expected_outcome",
        "falsification_condition",
        "experimentability",
        "feasibility",
        "confidence",
        "assumptions",
        "risks",
    ):
        value = getattr(
            hypothesis,
            field,
            None,
        )

        if value is not None:
            result[field] = value

    return result


def _select_hypothesis(
    state: ResearchState,
) -> Dict[str, Any]:
    """
    Select the most useful hypothesis for experimentation.

    The selection is based on experimentability and feasibility rather
    than simply taking the first generated hypothesis.
    """

    hypotheses = [
        _normalize_hypothesis(item)
        for item in _as_list(
            state.get("hypotheses")
        )
    ]

    if not hypotheses:
        raise ExperimentConfigurationError(
            "No research hypotheses are available."
        )

    def score(
        hypothesis: Dict[str, Any]
    ) -> float:

        experimentability = _safe_float(
            hypothesis.get(
                "experimentability"
            )
        )

        feasibility = _safe_float(
            hypothesis.get(
                "feasibility"
            )
        )

        confidence = _safe_float(
            hypothesis.get(
                "confidence"
            )
        )

        research_value = _safe_float(
            hypothesis.get(
                "research_value"
            )
        )

        return (
            experimentability * 0.35
            + feasibility * 0.30
            + confidence * 0.20
            + research_value * 0.15
        )

    return max(
        hypotheses,
        key=score,
    )


# ============================================================================
# SYSTEM PROMPT
# ============================================================================

SYSTEM_PROMPT = """
You are ARDA's Experiment Design Agent.

Your job is to transform a research hypothesis into a reproducible
computational experiment.

The experiment must:

1. Directly test the hypothesis.
2. Define a baseline.
3. Define a proposed/intervention method.
4. Define measurable metrics.
5. Use controlled variables where appropriate.
6. Produce machine-readable results.
7. Be reproducible.
8. Clearly state how the hypothesis will be supported or falsified.
9. Avoid fabricated results.
10. Avoid requiring external API keys unless explicitly available.

Prefer Python experiments using:
- Python standard library
- NumPy
- Pandas
- Scikit-learn
- PyTorch

The generated code must be self-contained.

Do NOT claim that an experiment has already succeeded.
You are designing the experiment; execution happens separately.

The experiment code must print a final JSON object using this marker:

ARDA_RESULT_JSON:
{"metrics": {...}, "baseline": {...}, "proposed": {...}, "observations": [...]}

Return ONLY valid JSON.
"""


# ============================================================================
# EXPERIMENT PROMPT
# ============================================================================

def build_experiment_prompt(
    state: ResearchState,
    hypothesis: Dict[str, Any],
) -> str:
    """Build the Gemini experiment-design prompt."""

    query = _clean_text(
        state.get("query")
    )

    domain = _clean_text(
        state.get("domain")
    )

    objective = _clean_text(
        state.get("objective")
    )

    constraints = state.get(
        "constraints",
        {},
    )

    findings = _as_list(
        state.get("findings")
        or state.get("key_findings")
    )

    methods = _as_list(
        state.get("methods")
    )

    limitations = _as_list(
        state.get("limitations")
    )

    statement = _clean_text(
        hypothesis.get("statement")
    )

    research_gap = _clean_text(
        hypothesis.get("research_gap")
    )

    rationale = _clean_text(
        hypothesis.get("rationale")
    )

    independent_variables = _as_list(
        hypothesis.get(
            "independent_variables"
        )
    )

    dependent_variables = _as_list(
        hypothesis.get(
            "dependent_variables"
        )
    )

    control_variables = _as_list(
        hypothesis.get(
            "control_variables"
        )
    )

    expected_outcome = _clean_text(
        hypothesis.get(
            "expected_outcome"
        )
    )

    falsification_condition = _clean_text(
        hypothesis.get(
            "falsification_condition"
        )
    )

    findings_text = "\n".join(
        f"- {_truncate(item, 1000)}"
        for item in findings[:8]
    )

    methods_text = "\n".join(
        f"- {_truncate(item, 800)}"
        for item in methods[:8]
    )

    limitations_text = "\n".join(
        f"- {_truncate(item, 800)}"
        for item in limitations[:8]
    )

    if isinstance(
        constraints,
        dict,
    ):
        constraints_text = "\n".join(
            f"- {key}: {value}"
            for key, value in constraints.items()
        )
    else:
        constraints_text = _truncate(
            constraints,
            2000,
        )

    return f"""
Design a computational experiment for ARDA.

RESEARCH TOPIC
{query or "Not specified"}

RESEARCH DOMAIN
{domain or "Not specified"}

RESEARCH OBJECTIVE
{objective or "Not specified"}

RESEARCH CONSTRAINTS
{constraints_text or "No explicit constraints."}

SELECTED HYPOTHESIS

Hypothesis ID:
{hypothesis.get("hypothesis_id", "H1")}

Statement:
{statement}

Research Gap:
{research_gap}

Rationale:
{rationale}

Independent Variables:
{json.dumps(independent_variables)}

Dependent Variables:
{json.dumps(dependent_variables)}

Control Variables:
{json.dumps(control_variables)}

Expected Outcome:
{expected_outcome}

Falsification Condition:
{falsification_condition}

EXISTING FINDINGS
{findings_text or "None available."}

KNOWN METHODS
{methods_text or "None available."}

KNOWN LIMITATIONS
{limitations_text or "None available."}

Create a reproducible computational experiment.

The experiment should include:

- experiment name
- objective
- hypothesis
- baseline method
- proposed method
- dataset generation or dataset specification
- preprocessing
- experimental procedure
- metrics
- expected observations
- reproducibility settings
- limitations
- Python code

The Python code MUST:

1. Be self-contained.
2. Avoid network access.
3. Avoid reading arbitrary files.
4. Avoid requiring secrets.
5. Use a fixed random seed where randomness is used.
6. Execute from beginning to end.
7. Calculate baseline and proposed metrics.
8. Produce an ARDA_RESULT_JSON marker at the end.

Return exactly:

{{
  "experiment_name": "...",
  "objective": "...",
  "hypothesis": "...",
  "baseline": {{
      "name": "...",
      "description": "..."
  }},
  "proposed_method": {{
      "name": "...",
      "description": "..."
  }},
  "dataset": {{
      "type": "...",
      "description": "...",
      "size": 0
  }},
  "preprocessing": [],
  "procedure": [],
  "metrics": [],
  "expected_observations": [],
  "reproducibility": {{
      "random_seed": 42
  }},
  "limitations": [],
  "code": "..."
}}
""".strip()


# ============================================================================
# JSON PARSING
# ============================================================================

def _parse_json_response(
    text: str,
) -> Dict[str, Any]:
    """Parse Gemini JSON output."""

    text = _clean_text(text)

    if not text:
        raise ExperimentDesignError(
            "Gemini returned an empty experiment design."
        )

    # Remove Markdown JSON fences if present.
    fenced = re.search(
        r"```(?:json)?\s*(.*?)\s*```",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )

    if fenced:
        text = fenced.group(1).strip()

    try:
        parsed = json.loads(text)

        if isinstance(parsed, dict):
            return parsed

    except json.JSONDecodeError:
        pass

    # Fallback: locate JSON object.
    start = text.find("{")
    end = text.rfind("}")

    if start >= 0 and end > start:

        candidate = text[
            start:end + 1
        ]

        try:
            parsed = json.loads(
                candidate
            )

            if isinstance(parsed, dict):
                return parsed

        except json.JSONDecodeError:
            pass

    raise ExperimentDesignError(
        "Could not parse experiment design as JSON."
    )


# ============================================================================
# EXPERIMENT DESIGN
# ============================================================================

def design_experiment(
    state: ResearchState,
    hypothesis: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Ask Gemini to design a computational experiment.
    """

    if hypothesis is None:
        hypothesis = _select_hypothesis(
            state
        )

    prompt = build_experiment_prompt(
        state=state,
        hypothesis=hypothesis,
    )

    client = _get_client()

    try:
        response = client.models.generate_content(
            model=LLM_MODEL,
            contents=[
                types.Content(
                    role="user",
                    parts=[
                        types.Part(
                            text=prompt
                        )
                    ],
                )
            ],
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=LLM_TEMPERATURE,
                max_output_tokens=LLM_MAX_OUTPUT_TOKENS,
                response_mime_type="application/json",
            ),
        )

    except Exception as exc:

        raise ExperimentDesignError(
            f"Gemini experiment design failed: {exc}"
        ) from exc

    response_text = getattr(
        response,
        "text",
        None,
    )

    if not response_text:
        raise ExperimentDesignError(
            "Gemini returned no experiment design."
        )

    plan = _parse_json_response(
        response_text
    )

    # Validate required fields.
    required_fields = (
        "experiment_name",
        "objective",
        "hypothesis",
        "code",
    )

    missing = [
        field
        for field in required_fields
        if not plan.get(field)
    ]

    if missing:
        raise ExperimentDesignError(
            "Experiment plan is missing required "
            f"fields: {', '.join(missing)}"
        )

    if not isinstance(
        plan["code"],
        str,
    ):
        raise ExperimentDesignError(
            "Experiment code must be a string."
        )

    return plan


# ============================================================================
# EXPERIMENT PLAN NORMALIZATION
# ============================================================================

def normalize_experiment_plan(
    plan: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Normalize experiment plan for the executor.
    """

    normalized = dict(plan)

    normalized.setdefault(
        "experiment_name",
        "ARDA Experiment",
    )

    normalized.setdefault(
        "objective",
        "",
    )

    normalized.setdefault(
        "hypothesis",
        "",
    )

    normalized.setdefault(
        "baseline",
        {},
    )

    normalized.setdefault(
        "proposed_method",
        {},
    )

    normalized.setdefault(
        "dataset",
        {},
    )

    normalized.setdefault(
        "preprocessing",
        [],
    )

    normalized.setdefault(
        "procedure",
        [],
    )

    normalized.setdefault(
        "metrics",
        [],
    )

    normalized.setdefault(
        "expected_observations",
        [],
    )

    normalized.setdefault(
        "reproducibility",
        {},
    )

    normalized.setdefault(
        "limitations",
        [],
    )

    normalized.setdefault(
        "code",
        "",
    )

    return normalized


# ============================================================================
# EXPERIMENT EXECUTION
# ============================================================================

def execute_experiment(
    plan: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Execute an experiment through ARDA's code executor.
    """

    if not ENABLE_EXPERIMENT_EXECUTION:

        return {
            "status": "disabled",
            "success": False,
            "message": (
                "Experiment execution is disabled by "
                "ENABLE_EXPERIMENT_EXECUTION."
            ),
        }

    plan = normalize_experiment_plan(
        plan
    )

    try:

        result = execute_experiment_plan(
            plan
        )

    except TypeError:
        # Compatibility fallback if the executor accepts
        # the experiment code separately.
        try:

            result = execute_experiment_plan(
                plan=plan
            )

        except Exception as exc:

            raise ExperimentExecutionError(
                f"Experiment execution failed: {exc}"
            ) from exc

    except Exception as exc:

        raise ExperimentExecutionError(
            f"Experiment execution failed: {exc}"
        ) from exc

    if isinstance(
        result,
        dict,
    ):
        return result

    # Support dataclass/object executor results.
    if hasattr(
        result,
        "to_dict",
    ):
        return result.to_dict()

    if hasattr(
        result,
        "__dict__",
    ):
        return dict(
            result.__dict__
        )

    return {
        "status": "completed",
        "success": True,
        "result": result,
    }


# ============================================================================
# STATE UPDATE
# ============================================================================

def _store_experiment_plan(
    state: ResearchState,
    plan: Dict[str, Any],
) -> None:
    """Store the experiment plan in ResearchState."""

    state["experiment_plan"] = plan

    # Some versions of ResearchState may use "experiment".
    # Keep both synchronized where possible.
    state["experiment"] = plan


def _store_experiment_result(
    state: ResearchState,
    result: Dict[str, Any],
) -> None:
    """Store execution result."""

    state["experiment_result"] = result


# ============================================================================
# MAIN AGENT
# ============================================================================

def run_experiment_agent(
    state: ResearchState,
) -> ResearchState:
    """
    Run the complete experiment-design and execution stage.

    Workflow:

        1. Select hypothesis.
        2. Design experiment with Gemini.
        3. Store experiment plan.
        4. Execute experiment.
        5. Store result.
        6. Continue to evaluation stage.
    """

    mark_agent_started(
        state,
        AGENT_NAME,
    )

    research_mode = _clean_text(state.get("research_mode") or "deep").lower()
    if research_mode == "quick":
        state["validation_mode"] = "skipped"
        mark_agent_completed(state, AGENT_NAME)
        return state

    try:

        # --------------------------------------------------------------
        # Select hypothesis (gracefully handle missing hypothesis)
        # --------------------------------------------------------------

        if not _as_list(state.get("hypotheses")):
            state["validation_mode"] = "proposed"
            add_warning(
                state,
                "No testable hypothesis was available; experiment execution skipped.",
            )
            mark_agent_completed(state, AGENT_NAME)
            return state

        hypothesis = _select_hypothesis(
            state
        )

        append_progress_event(
            state,
            "experiment_design",
            "Designing validation methodology / computational experiment...",
        )

        # --------------------------------------------------------------
        # Design experiment
        # --------------------------------------------------------------

        plan = design_experiment(
            state=state,
            hypothesis=hypothesis,
        )

        plan = normalize_experiment_plan(
            plan
        )

        _store_experiment_plan(
            state=state,
            plan=plan,
        )

        # --------------------------------------------------------------
        # Store metadata
        # --------------------------------------------------------------

        metadata = state.get(
            "metadata"
        )

        if not isinstance(
            metadata,
            dict,
        ):
            metadata = {}

        metadata[
            "experiment_agent"
        ] = {
            "model": LLM_MODEL,
            "provider": "google",
            "experiment_name": plan.get(
                "experiment_name"
            ),
            "execution_enabled": (
                ENABLE_EXPERIMENT_EXECUTION
            ),
            "timeout": EXPERIMENT_TIMEOUT,
        }

        state["metadata"] = metadata

        # --------------------------------------------------------------
        # Execute experiment (only if enabled and code is present)
        # --------------------------------------------------------------

        has_code = bool(_clean_text(plan.get("code")))
        dataset_desc = _clean_text(plan.get("dataset")).lower()
        code_text = _clean_text(plan.get("code")).lower()
        uses_synthetic_placeholder = any(
            tok in dataset_desc or tok in code_text
            for tok in ("synthetic", "dummy", "mock", "make_classification", "random.rand", "np.random")
        )
        from app.config import RAW_DATA_DIR, PROCESSED_DATA_DIR
        has_local_dataset = any(
            p.is_file() and p.name != ".gitkeep"
            for d in (RAW_DATA_DIR, PROCESSED_DATA_DIR)
            if d.exists()
            for p in d.iterdir()
        )
        if ENABLE_EXPERIMENT_EXECUTION and has_code and (has_local_dataset or not uses_synthetic_placeholder):
            try:
                result = execute_experiment(plan)
                _store_experiment_result(state=state, result=result)
                exec_status = _clean_text(result.get("status")).lower() if isinstance(result, dict) else ""
                if exec_status in {"failed", "error"}:
                    state["validation_mode"] = "proposed"
                    add_warning(
                        state,
                        "Computational validation could not complete in sandbox; falling back to proposed validation methodology.",
                    )
                else:
                    state["validation_mode"] = "executed"
            except Exception as exec_exc:
                logger.warning("Guarded experiment execution fallback: %s", exec_exc)
                state["validation_mode"] = "proposed"
                add_warning(
                    state,
                    f"Experiment execution did not complete ({exec_exc}); proposed validation methodology retained.",
                )
        else:
            state["validation_mode"] = "proposed"
            if not ENABLE_EXPERIMENT_EXECUTION:
                add_warning(
                    state,
                    "Experiment was designed as proposed validation methodology (ENABLE_EXPERIMENT_EXECUTION=false).",
                )

        # --------------------------------------------------------------
        # Mark completion
        # --------------------------------------------------------------

        mark_agent_completed(
            state,
            AGENT_NAME,
        )

        return state

    except Exception as exc:

        logger.exception(
            "Experiment agent encountered an issue."
        )

        state["validation_mode"] = "proposed"
        add_warning(
            state,
            f"Experiment/validation stage degraded gracefully: {exc}",
        )
        mark_agent_completed(state, AGENT_NAME)

        return state


# ============================================================================
# ASYNC WRAPPER
# ============================================================================

async def run_experiment_agent_async(
    state: ResearchState,
) -> ResearchState:
    """
    Async-compatible wrapper.
    """

    return run_experiment_agent(
        state
    )


# ============================================================================
# LANGGRAPH NODE
# ============================================================================

def experiment_agent_node(
    state: ResearchState,
) -> ResearchState:
    """
    LangGraph-compatible node.
    """

    return run_experiment_agent(
        state
    )


# ============================================================================
# PUBLIC API
# ============================================================================

__all__ = [
    "ExperimentAgentError",
    "ExperimentConfigurationError",
    "ExperimentDesignError",
    "ExperimentExecutionError",
    "build_experiment_prompt",
    "design_experiment",
    "normalize_experiment_plan",
    "execute_experiment",
    "run_experiment_agent",
    "run_experiment_agent_async",
    "experiment_agent_node",
]