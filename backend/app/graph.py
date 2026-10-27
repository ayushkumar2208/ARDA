"""
ARDA - Autonomous Research & Development Agent
Graph Orchestrator

This module connects all ARDA agents into a stateful LangGraph workflow.

Main workflow:

    START
      ↓
    Research
      ↓
    Analysis
      ↓
    Gap Identification
      ↓
    Hypothesis Generation
      ↓
    Experiment Design + Execution
      ↓
    Evaluation
      ↓
    ┌───────────────────────────────┐
    │                               │
    │ refinement required?          │
    │                               │
    └──────────────┬────────────────┘
                   │
             yes   │   no
              ↓    │    ↓
        Hypothesis │   Report
              ↓    │
        Experiment │
              ↓    │
         Evaluation│
              └────┘

The graph uses ResearchState as the shared state between all agents.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from langgraph.graph import ( # type: ignore
    END,
    START,
    StateGraph,
)

from app.config import MAX_RESEARCH_ITERATIONS

from app.state import (
    ResearchState,
    create_initial_state,
)

from app.agents.research_agent import (
    research_agent_node,
)

from app.agents.analysis_agent import (
    analysis_agent_node,
)

from app.agents.gap_agent import (
    gap_agent_node,
)

from app.agents.hypothesis_agent import (
    hypothesis_agent_node,
)

from app.agents.experiment_agent import (
    experiment_agent_node,
)

from app.agents.evaluation_agent import (
    evaluation_agent_node,
)

from app.agents.report_agent import (
    report_agent_node,
)


logger = logging.getLogger(__name__)


# ============================================================================
# CONSTANTS
# ============================================================================

GRAPH_NAME = "arda_research_graph"


# ============================================================================
# GRAPH ERRORS
# ============================================================================

class GraphConfigurationError(Exception):
    """Raised when graph configuration is invalid."""


class GraphExecutionError(Exception):
    """Raised when graph execution fails."""


# ============================================================================
# STATE HELPERS
# ============================================================================

def _get_iteration(
    state: ResearchState,
) -> int:
    """
    Return the current research iteration.

    The state may use either:
        iteration
    or
        current_iteration

    ARDA's canonical field is `iteration`.
    """

    value = state.get(
        "iteration",
        0,
    )

    try:
        return int(value)

    except (
        TypeError,
        ValueError,
    ):
        return 0


def _get_evaluation(
    state: ResearchState,
) -> Dict[str, Any]:
    """
    Safely retrieve the evaluation object.
    """

    evaluation = state.get(
        "evaluation"
    )

    if isinstance(
        evaluation,
        dict,
    ):
        return evaluation

    return {}


def _get_refinement_required(
    state: ResearchState,
) -> bool:
    """
    Determine whether evaluation requested another research iteration.

    Supports several possible evaluator field names so the graph remains
    compatible with different evaluator implementations.
    """

    evaluation = _get_evaluation(
        state
    )

    possible_fields = (
        "refinement_required",
        "requires_refinement",
        "needs_refinement",
        "should_refine",
    )

    for field in possible_fields:

        if field not in evaluation:
            continue

        value = evaluation.get(
            field
        )

        if isinstance(
            value,
            bool,
        ):
            return value

        if isinstance(
            value,
            str,
        ):
            return value.lower() in {
                "true",
                "yes",
                "1",
                "required",
                "refine",
            }

    # Some evaluators may place the value directly in state.
    for field in possible_fields:

        value = state.get(
            field
        )

        if isinstance(
            value,
            bool,
        ):
            return value

    return False


# ============================================================================
# GRAPH ROUTING
# ============================================================================

def route_after_evaluation(
    state: ResearchState,
) -> str:
    """
    Decide whether ARDA should refine the research or generate the report.

    Returns:

        "refine"
        "report"
    """

    # --------------------------------------------------------------
    # Failed execution should go directly to report.
    # --------------------------------------------------------------

    if state.get(
        "status"
    ) == "failed":

        logger.warning(
            "Research state failed; routing to report."
        )

        return "report"

    # --------------------------------------------------------------
    # Check maximum iteration limit.
    # --------------------------------------------------------------

    iteration = _get_iteration(
        state
    )

    if iteration >= MAX_RESEARCH_ITERATIONS:

        logger.info(
            "Maximum research iterations reached: %s",
            iteration,
        )

        return "report"

    # --------------------------------------------------------------
    # Check evaluator recommendation.
    # --------------------------------------------------------------

    if _get_refinement_required(
        state
    ):

        logger.info(
            "Evaluation requested research refinement."
        )

        return "refine"

    # --------------------------------------------------------------
    # Otherwise finish.
    # --------------------------------------------------------------

    return "report"


# ============================================================================
# REFINEMENT NODE
# ============================================================================

def refinement_node(
    state: ResearchState,
) -> ResearchState:
    """
    Prepare ResearchState for another autonomous iteration.

    The actual refinement is performed by the next hypothesis-generation
    stage using the updated state.

    This node deliberately does not discard previous evidence,
    experiments, or evaluations.
    """

    current_iteration = _get_iteration(
        state
    )

    next_iteration = (
        current_iteration + 1
    )

    state["iteration"] = (
        next_iteration
    )

    state["status"] = "refining"

    # --------------------------------------------------------------
    # Preserve a trace of refinement.
    # --------------------------------------------------------------

    metadata = state.get(
        "metadata"
    )

    if not isinstance(
        metadata,
        dict,
    ):
        metadata = {}

    refinement_history = metadata.get(
        "refinement_history"
    )

    if not isinstance(
        refinement_history,
        list,
    ):
        refinement_history = []

    evaluation = _get_evaluation(
        state
    )

    refinement_history.append(
        {
            "iteration": current_iteration,
            "next_iteration": next_iteration,
            "reason": (
                evaluation.get(
                    "refinement_reason"
                )
                or evaluation.get(
                    "recommendations"
                )
                or "Evaluation requested refinement."
            ),
        }
    )

    metadata[
        "refinement_history"
    ] = refinement_history

    state["metadata"] = metadata

    return state


# ============================================================================
# GRAPH CONSTRUCTION
# ============================================================================

def build_research_graph():
    """
    Build and compile the ARDA LangGraph workflow.

    Returns:
        Compiled LangGraph application.
    """

    workflow = StateGraph(
        ResearchState
    )

    # ==================================================================
    # NODES
    # ==================================================================

    workflow.add_node(
        "research",
        research_agent_node,
    )

    workflow.add_node(
        "analysis",
        analysis_agent_node,
    )

    workflow.add_node(
        "gap_identification",
        gap_agent_node,
    )

    workflow.add_node(
        "hypothesis",
        hypothesis_agent_node,
    )

    workflow.add_node(
        "experiment",
        experiment_agent_node,
    )

    workflow.add_node(
        "evaluation",
        evaluation_agent_node,
    )

    workflow.add_node(
        "refinement",
        refinement_node,
    )

    workflow.add_node(
        "report",
        report_agent_node,
    )

    # ==================================================================
    # MAIN FLOW
    # ==================================================================

    workflow.add_edge(
        START,
        "research",
    )

    workflow.add_edge(
        "research",
        "analysis",
    )

    workflow.add_edge(
        "analysis",
        "gap_identification",
    )

    workflow.add_edge(
        "gap_identification",
        "hypothesis",
    )

    workflow.add_edge(
        "hypothesis",
        "experiment",
    )

    workflow.add_edge(
        "experiment",
        "evaluation",
    )

    # ==================================================================
    # EVALUATION DECISION
    # ==================================================================

    workflow.add_conditional_edges(
        "evaluation",
        route_after_evaluation,
        {
            "refine": "refinement",
            "report": "report",
        },
    )

    # ==================================================================
    # REFINEMENT LOOP
    # ==================================================================

    workflow.add_edge(
        "refinement",
        "hypothesis",
    )

    # ==================================================================
    # FINAL REPORT
    # ==================================================================

    workflow.add_edge(
        "report",
        END,
    )

    # ==================================================================
    # COMPILE
    # ==================================================================

    return workflow.compile()


# ============================================================================
# GLOBAL COMPILED GRAPH
# ============================================================================

_research_graph = None


def get_research_graph():
    """
    Return the cached compiled ARDA graph.
    """

    global _research_graph

    if _research_graph is None:
        _research_graph = build_research_graph()

    return _research_graph


# ============================================================================
# STATE CREATION
# ============================================================================

def create_research_state(
    query: str,
    domain: str = "",
    objective: str = "",
    constraints: Optional[Any] = None,
    **kwargs: Any,
) -> ResearchState:
    """
    Create the initial ResearchState for a new ARDA run.
    """

    query = str(
        query or ""
    ).strip()

    domain = str(
        domain or ""
    ).strip()

    objective = str(
        objective or ""
    ).strip()

    if not query:
        raise GraphConfigurationError(
            "Research query cannot be empty."
        )

    if constraints is None:
        constraints = {}

    # --------------------------------------------------------------
    # create_initial_state is the canonical state factory.
    # --------------------------------------------------------------

    try:

        state = create_initial_state(
            query=query,
            domain=domain,
            objective=objective,
            constraints=constraints,
        )

    except TypeError:

        # Compatibility fallback for alternate state factory
        # signatures.
        state = create_initial_state(
            query=query,
            domain=domain,
            objective=objective,
        )

        state["constraints"] = (
            constraints
        )

    # --------------------------------------------------------------
    # Add optional user-provided fields.
    # --------------------------------------------------------------

    for key, value in kwargs.items():

        if key in state:
            state[key] = value

    return state


# ============================================================================
# GRAPH EXECUTION
# ============================================================================

def run_research(
    query: str,
    domain: str = "",
    objective: str = "",
    constraints: Optional[Any] = None,
    initial_state: Optional[
        ResearchState
    ] = None,
    **kwargs: Any,
) -> ResearchState:
    """
    Run a complete ARDA research workflow.

    Example:

        result = run_research(
            query="AI based hospital management systems",
            domain="Healthcare IT",
            objective="Identify research gaps and test an improved approach",
        )
    """

    if initial_state is not None:

        state = initial_state

    else:

        state = create_research_state(
            query=query,
            domain=domain,
            objective=objective,
            constraints=constraints,
            **kwargs,
        )

    graph = get_research_graph()

    try:

        result = graph.invoke(
            state
        )

    except Exception as exc:

        logger.exception(
            "ARDA research graph execution failed."
        )

        raise GraphExecutionError(
            f"Research graph execution failed: {exc}"
        ) from exc

    return result


# ============================================================================
# ASYNC EXECUTION
# ============================================================================

async def run_research_async(
    query: str,
    domain: str = "",
    objective: str = "",
    constraints: Optional[Any] = None,
    initial_state: Optional[
        ResearchState
    ] = None,
    **kwargs: Any,
) -> ResearchState:
    """
    Async version of run_research().
    """

    if initial_state is not None:

        state = initial_state

    else:

        state = create_research_state(
            query=query,
            domain=domain,
            objective=objective,
            constraints=constraints,
            **kwargs,
        )

    graph = get_research_graph()

    try:

        result = await graph.ainvoke(
            state
        )

    except Exception as exc:

        logger.exception(
            "Async ARDA research graph execution failed."
        )

        raise GraphExecutionError(
            f"Async research graph execution failed: {exc}"
        ) from exc

    return result


# ============================================================================
# GRAPH VISUALIZATION
# ============================================================================

def get_graph_mermaid() -> str:
    """
    Return the compiled graph as Mermaid syntax.

    Useful for debugging and documentation.
    """

    graph = get_research_graph()

    try:
        return graph.get_graph().draw_mermaid()

    except Exception as exc:

        raise GraphExecutionError(
            f"Could not generate graph visualization: {exc}"
        ) from exc


# ============================================================================
# GRAPH STRUCTURE
# ============================================================================

def get_graph_structure() -> Dict[str, Any]:
    """
    Return a simple machine-readable representation of the graph.
    """

    return {
        "name": GRAPH_NAME,
        "nodes": [
            "research",
            "analysis",
            "gap_identification",
            "hypothesis",
            "experiment",
            "evaluation",
            "refinement",
            "report",
        ],
        "edges": [
            ["START", "research"],
            ["research", "analysis"],
            ["analysis", "gap_identification"],
            ["gap_identification", "hypothesis"],
            ["hypothesis", "experiment"],
            ["experiment", "evaluation"],
            ["evaluation", "refinement"],
            ["evaluation", "report"],
            ["refinement", "hypothesis"],
            ["report", "END"],
        ],
        "max_iterations": MAX_RESEARCH_ITERATIONS,
    }


# ============================================================================
# PUBLIC API
# ============================================================================

__all__ = [
    "GRAPH_NAME",
    "GraphConfigurationError",
    "GraphExecutionError",
    "build_research_graph",
    "get_research_graph",
    "create_research_state",
    "run_research",
    "run_research_async",
    "route_after_evaluation",
    "get_graph_mermaid",
    "get_graph_structure",
]