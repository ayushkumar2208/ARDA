"""
ARDA - Hypothesis Generation Agent

Generates evidence-grounded research hypotheses using:

    ResearchState
        +
    identified research gaps
        +
    RAG-retrieved evidence
        ↓
    Gemini LLM
        ↓
    structured candidate hypotheses

The agent does not claim that a generated hypothesis is novel.
Novelty is treated as a candidate property that requires further
verification against the literature and experimental evidence.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from google import genai
from google.genai import types # type: ignore

from app.config import (
    GOOGLE_API_KEY,
    LLM_MAX_OUTPUT_TOKENS,
    LLM_MODEL,
    LLM_TEMPERATURE,
    RAG_SIMILARITY_THRESHOLD,
    RAG_TOP_K,
)
from app.rag.retriever import (
    RAGRetriever,
    RetrievalResponse,
    get_retriever,
)
from app.state import (
    ResearchState,
    add_error,
    add_warning,
    append_progress_event,
    mark_agent_completed,
    mark_agent_started,
)


logger = logging.getLogger(__name__)


# ============================================================================
# EXCEPTIONS
# ============================================================================

class HypothesisAgentError(Exception):
    """Base hypothesis-agent exception."""


class HypothesisConfigurationError(HypothesisAgentError):
    """Raised when hypothesis-agent configuration is invalid."""


class HypothesisGenerationError(HypothesisAgentError):
    """Raised when hypothesis generation fails."""


# ============================================================================
# CONSTANTS
# ============================================================================

AGENT_NAME = "hypothesis_agent"

MAX_HYPOTHESES = 5


# ============================================================================
# PROMPT
# ============================================================================

SYSTEM_PROMPT = """
You are ARDA's Hypothesis Generation Agent.

ARDA is an autonomous research and development system.

Your task is to generate candidate research hypotheses from:

1. The research objective.
2. The research domain.
3. Identified research gaps.
4. Existing findings.
5. Retrieved evidence from the RAG knowledge layer.
6. Existing research assumptions and limitations.

Your hypotheses must be:

- Specific.
- Testable.
- Falsifiable.
- Relevant to the research objective.
- Connected to an identified research gap.
- Grounded in retrieved evidence where possible.
- Feasible for a computational experiment when appropriate.

Do NOT claim that a hypothesis is definitely novel.

Novelty is a candidate property that requires further verification.

Do NOT invent citations, papers, authors, datasets, numerical results,
or experimental findings.

If the retrieved evidence is insufficient, explicitly say so.

Prefer hypotheses that can eventually be evaluated through a reproducible
computational experiment.

Return ONLY valid JSON.
"""


# ============================================================================
# CLIENT
# ============================================================================

_client: Optional[genai.Client] = None


def _get_client() -> genai.Client:
    """
    Create and cache the Gemini client.
    """

    global _client

    if _client is not None:
        return _client

    if not GOOGLE_API_KEY:
        raise HypothesisConfigurationError(
            "GOOGLE_API_KEY is not configured."
        )

    try:
        _client = genai.Client(
            api_key=GOOGLE_API_KEY
        )

    except Exception as exc:
        raise HypothesisConfigurationError(
            f"Failed to initialize Gemini client: {exc}"
        ) from exc

    return _client


# ============================================================================
# GENERAL HELPERS
# ============================================================================

def _clean_text(value: Any) -> str:
    """Normalize text."""

    if value is None:
        return ""

    return str(value).strip()


def _as_list(value: Any) -> List[Any]:
    """Convert common values to a list."""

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
    """Convert a value to float safely."""

    try:
        result = float(value)

    except (TypeError, ValueError):
        return default

    return max(
        0.0,
        min(1.0, result),
    )


def _truncate(
    text: str,
    max_chars: int,
) -> str:
    """Limit prompt size."""

    text = _clean_text(text)

    if len(text) <= max_chars:
        return text

    return text[:max_chars].rstrip() + "..."


def _stringify_constraints(
    constraints: Any,
) -> str:
    """Convert research constraints into readable text."""

    if not constraints:
        return ""

    if isinstance(constraints, dict):
        return "\n".join(
            f"- {key}: {value}"
            for key, value in constraints.items()
        )

    if isinstance(constraints, list):
        return "\n".join(
            f"- {item}"
            for item in constraints
        )

    return str(constraints)


# ============================================================================
# GAP NORMALIZATION
# ============================================================================

def _normalize_gap(
    gap: Any,
    index: int,
) -> Dict[str, Any]:
    """
    Normalize a ResearchGap TypedDict/object/dictionary.
    """

    if isinstance(gap, dict):
        data = dict(gap)

    else:
        data = {}

        for field_name in (
            "gap_id",
            "id",
            "title",
            "description",
            "statement",
            "evidence",
            "evidence_ids",
            "supporting_sources",
            "importance",
            "confidence",
            "type",
            "category",
        ):
            value = getattr(
                gap,
                field_name,
                None,
            )

            if value is not None:
                data[field_name] = value

    gap_id = (
        data.get("gap_id")
        or data.get("id")
        or f"gap_{index + 1}"
    )

    description = (
        data.get("description")
        or data.get("statement")
        or data.get("title")
        or ""
    )

    return {
        "gap_id": str(gap_id),
        "title": _clean_text(
            data.get("title")
        ),
        "description": _clean_text(
            description
        ),
        "type": _clean_text(
            data.get("type")
            or data.get("category")
        ),
        "evidence": _as_list(
            data.get("evidence")
        ),
        "evidence_ids": _as_list(
            data.get("evidence_ids")
        ),
        "supporting_sources": _as_list(
            data.get("supporting_sources")
        ),
        "importance": _safe_float(
            data.get("importance"),
            0.0,
        ),
        "confidence": _safe_float(
            data.get("confidence"),
            0.0,
        ),
    }


def _normalize_gaps(
    gaps: Any,
) -> List[Dict[str, Any]]:
    """Normalize all research gaps."""

    normalized: List[Dict[str, Any]] = []

    for index, gap in enumerate(
        _as_list(gaps)
    ):
        normalized.append(
            _normalize_gap(
                gap,
                index,
            )
        )

    return normalized


# ============================================================================
# EVIDENCE NORMALIZATION
# ============================================================================

def _normalize_evidence(
    evidence: Any,
    index: int,
) -> Dict[str, Any]:
    """Normalize evidence into a prompt-friendly dictionary."""

    if isinstance(evidence, dict):
        data = dict(evidence)

    else:
        data = {}

        for field_name in (
            "evidence_id",
            "id",
            "claim",
            "text",
            "content",
            "source",
            "source_title",
            "document_id",
            "relevance",
            "confidence",
        ):
            value = getattr(
                evidence,
                field_name,
                None,
            )

            if value is not None:
                data[field_name] = value

    evidence_id = (
        data.get("evidence_id")
        or data.get("id")
        or f"evidence_{index + 1}"
    )

    text = (
        data.get("claim")
        or data.get("text")
        or data.get("content")
        or ""
    )

    return {
        "evidence_id": str(evidence_id),
        "text": _clean_text(text),
        "source": _clean_text(
            data.get("source")
            or data.get("source_title")
        ),
        "document_id": _clean_text(
            data.get("document_id")
        ),
        "relevance": _safe_float(
            data.get("relevance"),
            0.0,
        ),
        "confidence": _safe_float(
            data.get("confidence"),
            0.0,
        ),
    }


def _normalize_evidence_list(
    evidence: Any,
) -> List[Dict[str, Any]]:
    """Normalize state evidence."""

    return [
        _normalize_evidence(
            item,
            index,
        )
        for index, item in enumerate(
            _as_list(evidence)
        )
    ]


# ============================================================================
# RAG CONTEXT
# ============================================================================

def _format_retrieval_response(
    response: RetrievalResponse,
) -> str:
    """
    Convert RAG results into prompt context.
    """

    if not response.results:
        return "No RAG evidence was retrieved."

    sections: List[str] = []

    for result in response.results:

        source = (
            result.source
            or result.document_id
            or "unknown source"
        )

        sections.append(
            f"""
Evidence ID: {result.chunk_id}
Source: {source}
Similarity: {result.similarity:.4f}

Content:
{_truncate(result.text, 3000)}
""".strip()
        )

    return "\n\n---\n\n".join(
        sections
    )


# ============================================================================
# RETRIEVAL QUERY
# ============================================================================

def build_hypothesis_retrieval_query(
    state: ResearchState,
) -> str:
    """
    Construct a retrieval query specifically for hypothesis generation.
    """

    query = _clean_text(
        state.get("query")
    )

    domain = _clean_text(
        state.get("domain")
    )

    objective = _clean_text(
        state.get("objective")
    )

    gaps = _normalize_gaps(
        state.get("gaps", [])
    )

    parts: List[str] = []

    if domain:
        parts.append(
            f"Research domain: {domain}"
        )

    if query:
        parts.append(
            f"Research topic: {query}"
        )

    if objective:
        parts.append(
            f"Research objective: {objective}"
        )

    if gaps:
        gap_text = "\n".join(
            f"- {gap['description']}"
            for gap in gaps[:5]
            if gap["description"]
        )

        if gap_text:
            parts.append(
                "Research gaps:\n" + gap_text
            )

    parts.append(
        "Find evidence relevant to developing "
        "testable research hypotheses, unresolved "
        "problems, limitations, and promising "
        "research directions."
    )

    return "\n\n".join(parts)


# ============================================================================
# PROMPT BUILDING
# ============================================================================

def build_hypothesis_prompt(
    state: ResearchState,
    retrieval_response: RetrievalResponse,
) -> str:
    """
    Build the Gemini prompt.
    """

    domain = _clean_text(
        state.get("domain")
    )

    query = _clean_text(
        state.get("research_query") or state.get("query")
    )

    objective = _clean_text(
        state.get("objective")
    )

    constraints = _stringify_constraints(
        state.get("constraints")
    )

    gaps = _normalize_gaps(
        state.get("candidate_gaps") or state.get("gaps", [])
    )

    findings = _as_list(
        state.get("key_findings")
        or state.get("findings")
    )

    methods = _as_list(
        state.get("common_methods") or state.get("methods")
    )

    limitations = _as_list(
        state.get("limitations_found") or state.get("limitations")
    )

    selected_candidate = state.get("selected_candidate") or {}
    if isinstance(selected_candidate, dict) and selected_candidate.get("title"):
        findings = [
            f"Selected Candidate Direction: {selected_candidate.get('title')} — "
            f"Research Question: {selected_candidate.get('research_question', '')} — "
            f"Proposed Approach: {selected_candidate.get('proposed_approach', '')}"
        ] + list(findings)

    previous_hypotheses = _as_list(
        state.get("hypotheses")
    )

    gap_text = "\n\n".join(
        (
            f"Gap ID: {gap['gap_id']}\n"
            f"Title: {gap['title']}\n"
            f"Description: {gap['description']}\n"
            f"Type: {gap['type']}\n"
            f"Importance: {gap['importance']:.2f}\n"
            f"Confidence: {gap['confidence']:.2f}"
        )
        for gap in gaps[:8]
        if gap["description"]
    )

    findings_text = "\n".join(
        f"- {_truncate(str(item), 1200)}"
        for item in findings[:10]
    )

    methods_text = "\n".join(
        f"- {_truncate(str(item), 800)}"
        for item in methods[:10]
    )

    limitations_text = "\n".join(
        f"- {_truncate(str(item), 1000)}"
        for item in limitations[:10]
    )

    previous_text = "\n".join(
        f"- {_truncate(str(item), 1000)}"
        for item in previous_hypotheses[:5]
    )

    if not gap_text:
        gap_text = "No explicit research gaps are available."

    if not findings_text:
        findings_text = "No structured findings are available."

    if not methods_text:
        methods_text = "No structured methods are available."

    if not limitations_text:
        limitations_text = "No structured limitations are available."

    if not previous_text:
        previous_text = "No previous hypotheses."

    return f"""
Generate candidate research hypotheses for the ARDA research process.

RESEARCH DOMAIN
{domain or "Not specified"}

RESEARCH TOPIC
{query or "Not specified"}

RESEARCH OBJECTIVE
{objective or "Not specified"}

RESEARCH CONSTRAINTS
{constraints or "No explicit constraints specified."}

IDENTIFIED RESEARCH GAPS
{gap_text}

KEY FINDINGS
{findings_text}

METHODS FOUND IN THE LITERATURE
{methods_text}

KNOWN LIMITATIONS
{limitations_text}

PREVIOUS HYPOTHESES
{previous_text}

RAG-RETRIEVED EVIDENCE
{_format_retrieval_response(retrieval_response)}

Generate up to {MAX_HYPOTHESES} candidate hypotheses.

For each hypothesis provide:

- hypothesis_id
- statement
- research_gap
- rationale
- evidence_ids
- independent_variables
- dependent_variables
- control_variables
- expected_outcome
- falsification_condition
- experimentability
- novelty_potential
- feasibility
- evidence_support
- research_value
- confidence
- assumptions
- risks

Scores must be numbers from 0.0 to 1.0.

The "statement" must be a genuine testable hypothesis rather than a
research question.

The "falsification_condition" must explain what experimental observation
would count against the hypothesis.

Use only evidence actually present in the supplied context.

Return exactly this JSON structure:

{{
  "hypotheses": [
    {{
      "hypothesis_id": "H1",
      "statement": "...",
      "research_gap": "...",
      "rationale": "...",
      "evidence_ids": [],
      "independent_variables": [],
      "dependent_variables": [],
      "control_variables": [],
      "expected_outcome": "...",
      "falsification_condition": "...",
      "experimentability": 0.0,
      "novelty_potential": 0.0,
      "feasibility": 0.0,
      "evidence_support": 0.0,
      "research_value": 0.0,
      "confidence": 0.0,
      "assumptions": [],
      "risks": []
    }}
  ]
}}
""".strip()


# ============================================================================
# JSON PARSING
# ============================================================================

def _extract_json(
    text: str,
) -> Dict[str, Any]:
    """
    Parse JSON returned by Gemini.

    Handles occasional Markdown code fences defensively.
    """

    text = _clean_text(text)

    if not text:
        raise HypothesisGenerationError(
            "Gemini returned an empty response."
        )

    # --------------------------------------------------------------
    # Remove Markdown fences
    # --------------------------------------------------------------

    fenced_match = re.search(
        r"```(?:json)?\s*(.*?)\s*```",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )

    if fenced_match:
        text = fenced_match.group(1).strip()

    # --------------------------------------------------------------
    # Direct JSON
    # --------------------------------------------------------------

    try:
        parsed = json.loads(text)

        if isinstance(parsed, dict):
            return parsed

    except json.JSONDecodeError:
        pass

    # --------------------------------------------------------------
    # Find first JSON object
    # --------------------------------------------------------------

    start = text.find("{")
    end = text.rfind("}")

    if start != -1 and end > start:

        candidate = text[start:end + 1]

        try:
            parsed = json.loads(candidate)

            if isinstance(parsed, dict):
                return parsed

        except json.JSONDecodeError:
            pass

    raise HypothesisGenerationError(
        "Could not parse Gemini response as valid JSON."
    )


# ============================================================================
# HYPOTHESIS NORMALIZATION
# ============================================================================

def _normalize_hypothesis(
    hypothesis: Dict[str, Any],
    index: int,
) -> Dict[str, Any]:
    """
    Normalize one generated hypothesis.
    """

    if not isinstance(
        hypothesis,
        dict,
    ):
        hypothesis = {
            "statement": str(hypothesis)
        }

    hypothesis_id = _clean_text(
        hypothesis.get("hypothesis_id")
    )

    if not hypothesis_id:
        hypothesis_id = f"H{index + 1}"

    statement = _clean_text(
        hypothesis.get("statement")
    )

    if not statement:
        statement = _clean_text(
            hypothesis.get("hypothesis")
        )

    return {
        "hypothesis_id": hypothesis_id,

        "statement": statement,

        "research_gap": _clean_text(
            hypothesis.get("research_gap")
        ),

        "rationale": _clean_text(
            hypothesis.get("rationale")
        ),

        "evidence_ids": [
            str(item)
            for item in _as_list(
                hypothesis.get("evidence_ids")
            )
        ],

        "independent_variables": [
            str(item)
            for item in _as_list(
                hypothesis.get(
                    "independent_variables"
                )
            )
        ],

        "dependent_variables": [
            str(item)
            for item in _as_list(
                hypothesis.get(
                    "dependent_variables"
                )
            )
        ],

        "control_variables": [
            str(item)
            for item in _as_list(
                hypothesis.get(
                    "control_variables"
                )
            )
        ],

        "expected_outcome": _clean_text(
            hypothesis.get(
                "expected_outcome"
            )
        ),

        "falsification_condition": _clean_text(
            hypothesis.get(
                "falsification_condition"
            )
        ),

        "experimentability": _safe_float(
            hypothesis.get(
                "experimentability"
            )
        ),

        "novelty_potential": _safe_float(
            hypothesis.get(
                "novelty_potential"
            )
        ),

        "feasibility": _safe_float(
            hypothesis.get(
                "feasibility"
            )
        ),

        "evidence_support": _safe_float(
            hypothesis.get(
                "evidence_support"
            )
        ),

        "research_value": _safe_float(
            hypothesis.get(
                "research_value"
            )
        ),

        "confidence": _safe_float(
            hypothesis.get(
                "confidence"
            )
        ),

        "assumptions": [
            str(item)
            for item in _as_list(
                hypothesis.get(
                    "assumptions"
                )
            )
        ],

        "risks": [
            str(item)
            for item in _as_list(
                hypothesis.get(
                    "risks"
                )
            )
        ],
    }


def _validate_hypotheses(
    hypotheses: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Validate and clean generated hypotheses.
    """

    valid: List[Dict[str, Any]] = []

    seen_statements = set()

    for index, hypothesis in enumerate(
        hypotheses
    ):

        normalized = _normalize_hypothesis(
            hypothesis,
            index,
        )

        statement = normalized["statement"]

        if not statement:
            continue

        normalized_statement = (
            statement.lower().strip()
        )

        if normalized_statement in seen_statements:
            continue

        seen_statements.add(
            normalized_statement
        )

        valid.append(normalized)

    return valid[:MAX_HYPOTHESES]


# ============================================================================
# GEMINI GENERATION
# ============================================================================

def generate_hypotheses(
    prompt: str,
) -> List[Dict[str, Any]]:
    """
    Send the hypothesis-generation prompt to Gemini.
    """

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

        raise HypothesisGenerationError(
            f"Gemini hypothesis generation failed: {exc}"
        ) from exc

    response_text = getattr(
        response,
        "text",
        None,
    )

    if not response_text:
        raise HypothesisGenerationError(
            "Gemini returned no text."
        )

    parsed = _extract_json(
        response_text
    )

    hypotheses = parsed.get(
        "hypotheses",
        [],
    )

    if not isinstance(
        hypotheses,
        list,
    ):
        raise HypothesisGenerationError(
            "Gemini response contains an invalid "
            "'hypotheses' field."
        )

    return _validate_hypotheses(
        hypotheses
    )


# ============================================================================
# RAG + HYPOTHESIS GENERATION
# ============================================================================

def run_hypothesis_agent(
    state: ResearchState,
    retriever: Optional[RAGRetriever] = None,
) -> ResearchState:
    """
    Execute the complete hypothesis-generation stage.

    Steps:

        1. Mark agent as started.
        2. Build RAG query.
        3. Retrieve supporting evidence.
        4. Build Gemini prompt.
        5. Generate hypotheses.
        6. Update ResearchState.
        7. Record provenance.
    """

    mark_agent_started(
        state,
        AGENT_NAME,
    )

    try:

        # --------------------------------------------------------------
        # Validate research input
        # --------------------------------------------------------------

        query = _clean_text(
            state.get("research_query") or state.get("query")
        )

        objective = _clean_text(
            state.get("objective")
        )

        if not query and not objective:
            raise HypothesisConfigurationError(
                "Research query or objective is required."
            )

        research_mode = (_clean_text(state.get("research_mode")) or "deep").lower()
        if research_mode == "quick":
            state["hypotheses"] = state.get("hypotheses") or []
            state["updated_at"] = datetime.now(timezone.utc).isoformat()
            mark_agent_completed(state, AGENT_NAME)
            return state

        append_progress_event(
            state,
            "hypothesis_generation",
            "Formulating research question and testable hypothesis...",
        )

        # --------------------------------------------------------------
        # RAG retrieval (graceful fallback if vector store is empty)
        # --------------------------------------------------------------

        retrieval_query = build_hypothesis_retrieval_query(state)

        try:
            retriever = retriever or get_retriever()
            retrieval_response = retriever.retrieve_with_fallback(
                query=retrieval_query,
                top_k=RAG_TOP_K,
                similarity_threshold=RAG_SIMILARITY_THRESHOLD,
            )
        except Exception as rag_exc:
            logger.warning("RAG retrieval fallback in hypothesis_agent: %s", rag_exc)
            retrieval_response = RetrievalResponse(
                query=retrieval_query,
                context="",
                sources=[],
                total_results=0,
                top_k=RAG_TOP_K,
                similarity_threshold=RAG_SIMILARITY_THRESHOLD,
            )

        # --------------------------------------------------------------
        # Warn if evidence is weak
        # --------------------------------------------------------------

        if not retrieval_response.results:

            add_warning(
                state,
                (
                    "Hypothesis generation proceeded without "
                    "retrieved RAG evidence."
                ),
            )

        # --------------------------------------------------------------
        # Build prompt
        # --------------------------------------------------------------

        prompt = build_hypothesis_prompt(
            state=state,
            retrieval_response=retrieval_response,
        )

        # --------------------------------------------------------------
        # Generate hypotheses
        # --------------------------------------------------------------

        hypotheses = generate_hypotheses(
            prompt
        )

        if not hypotheses:

            add_warning(
                state,
                "Gemini did not produce any valid hypotheses.",
            )

        # --------------------------------------------------------------
        # Store hypotheses
        # --------------------------------------------------------------

        state["hypotheses"] = hypotheses
        if hypotheses:
            state["selected_hypothesis"] = hypotheses[0]

        # --------------------------------------------------------------
        # Store RAG information in ResearchState
        # --------------------------------------------------------------

        state["rag_context"] = (
            retrieval_response.context
        )

        state["rag_sources"] = (
            retrieval_response.sources
        )

        state["rag_metadata"] = {
            **(
                state.get(
                    "rag_metadata",
                    {}
                )
                or {}
            ),
            "hypothesis_retrieval_query": (
                retrieval_query
            ),
            "hypothesis_retrieval_results": (
                retrieval_response.total_results
            ),
            "hypothesis_retrieval_top_k": (
                retrieval_response.top_k
            ),
            "hypothesis_retrieval_threshold": (
                retrieval_response.similarity_threshold
            ),
        }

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
            "hypothesis_agent"
        ] = {
            "model": LLM_MODEL,
            "provider": "google",
            "hypotheses_generated": len(
                hypotheses
            ),
            "rag_evidence_used": (
                retrieval_response.total_results
            ),
            "rag_sources_used": len(
                retrieval_response.sources
            ),
        }

        state["metadata"] = metadata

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
            "Hypothesis agent failed."
        )

        add_error(
            state,
            f"{AGENT_NAME}: {exc}",
        )

        state["status"] = "failed"

        return state


# ============================================================================
# ASYNC WRAPPER
# ============================================================================

async def run_hypothesis_agent_async(
    state: ResearchState,
    retriever: Optional[RAGRetriever] = None,
) -> ResearchState:
    """
    Async-compatible wrapper.

    The current Gemini SDK call is synchronous, but keeping an async
    interface allows the agent to plug into an async orchestration layer.
    """

    return run_hypothesis_agent(
        state=state,
        retriever=retriever,
    )


# ============================================================================
# LANGGRAPH NODE
# ============================================================================

def hypothesis_agent_node(
    state: ResearchState,
) -> ResearchState:
    """
    LangGraph-compatible node.
    """

    return run_hypothesis_agent(
        state=state
    )


# ============================================================================
# PUBLIC API
# ============================================================================

__all__ = [
    "HypothesisAgentError",
    "HypothesisConfigurationError",
    "HypothesisGenerationError",
    "RAGRetriever",
    "build_hypothesis_retrieval_query",
    "build_hypothesis_prompt",
    "generate_hypotheses",
    "run_hypothesis_agent",
    "run_hypothesis_agent_async",
    "hypothesis_agent_node",
]