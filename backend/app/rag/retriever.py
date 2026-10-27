"""
ARDA RAG Retriever

Retrieves relevant document chunks from the vector store and prepares
structured context for downstream analysis/LLM agents.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Optional

from app.config import RAG_SIMILARITY_THRESHOLD, RAG_TOP_K
from app.rag.vector_store import (
    VectorSearchResult,
    VectorStoreService,
    get_vector_store,
)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class RetrieverError(Exception):
    """Base exception for RAG retrieval errors."""


class RetrieverConfigurationError(RetrieverError):
    """Raised when the retriever configuration is invalid."""


class RetrieverOperationError(RetrieverError):
    """Raised when retrieval fails."""


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class RetrievedChunk:
    """
    A document chunk returned by semantic retrieval.
    """

    chunk_id: str
    text: str
    similarity: float

    document_id: str = ""
    source: str = ""

    metadata: Dict[str, Any] = field(default_factory=dict)

    rank: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RetrievalResponse:
    """
    Complete RAG retrieval response.
    """

    query: str

    results: List[RetrievedChunk] = field(default_factory=list)

    top_k: int = RAG_TOP_K
    similarity_threshold: float = RAG_SIMILARITY_THRESHOLD

    total_results: int = 0

    context: str = ""

    sources: List[str] = field(default_factory=list)

    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "results": [
                result.to_dict()
                for result in self.results
            ],
            "top_k": self.top_k,
            "similarity_threshold": self.similarity_threshold,
            "total_results": self.total_results,
            "context": self.context,
            "sources": self.sources,
            "metadata": self.metadata,
        }


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def _clean_query(query: str) -> str:
    """Normalize a retrieval query."""

    if not isinstance(query, str):
        raise RetrieverConfigurationError(
            "Retrieval query must be a string."
        )

    cleaned = " ".join(query.strip().split())

    if not cleaned:
        raise RetrieverConfigurationError(
            "Retrieval query cannot be empty."
        )

    return cleaned


def _normalize_similarity(value: Any) -> float:
    """Safely normalize similarity into [0, 1]."""

    try:
        similarity = float(value)
    except (TypeError, ValueError):
        return 0.0

    return max(0.0, min(1.0, similarity))


def _result_to_chunk(
    result: VectorSearchResult,
    rank: int,
) -> RetrievedChunk:
    """Convert a vector-store result into a RAG chunk."""

    metadata = dict(result.metadata or {})

    document_id = (
        result.document_id
        or metadata.get("document_id")
        or metadata.get("doc_id")
        or ""
    )

    source = (
        result.source
        or metadata.get("source")
        or metadata.get("file_name")
        or metadata.get("filename")
        or ""
    )

    return RetrievedChunk(
        chunk_id=str(result.chunk_id),
        text=str(result.text or ""),
        similarity=_normalize_similarity(result.similarity),
        document_id=str(document_id),
        source=str(source),
        metadata=metadata,
        rank=rank,
    )


def _deduplicate_results(
    results: Iterable[RetrievedChunk],
) -> List[RetrievedChunk]:
    """
    Remove duplicate chunks while preserving retrieval order.
    """

    seen = set()
    unique: List[RetrievedChunk] = []

    for result in results:
        key = result.chunk_id or (
            result.document_id,
            result.text,
        )

        if key in seen:
            continue

        seen.add(key)
        unique.append(result)

    return unique


def _deduplicate_sources(
    results: Iterable[RetrievedChunk],
) -> List[str]:
    """Return unique source identifiers in retrieval order."""

    sources: List[str] = []
    seen = set()

    for result in results:
        source = result.source.strip()

        if not source:
            continue

        if source in seen:
            continue

        seen.add(source)
        sources.append(source)

    return sources


# ---------------------------------------------------------------------------
# Context builder
# ---------------------------------------------------------------------------

def build_rag_context(
    results: Iterable[RetrievedChunk],
    include_scores: bool = True,
    include_sources: bool = True,
) -> str:
    """
    Build a structured text context for an LLM.

    The context deliberately preserves the retrieved evidence rather than
    generating new claims.
    """

    results = list(results)

    if not results:
        return ""

    sections: List[str] = []

    for index, result in enumerate(results, start=1):
        header = f"[Evidence {index}]"

        if include_sources and result.source:
            header += f"\nSource: {result.source}"

        if result.document_id:
            header += f"\nDocument ID: {result.document_id}"

        if include_scores:
            header += (
                f"\nSimilarity: "
                f"{result.similarity:.4f}"
            )

        section = (
            f"{header}\n"
            f"Content:\n"
            f"{result.text.strip()}"
        )

        sections.append(section)

    return "\n\n".join(sections)


# ---------------------------------------------------------------------------
# Main retriever
# ---------------------------------------------------------------------------

class RAGRetriever:
    """
    High-level RAG retrieval service.

    Responsibilities:

    1. Accept a research question/query.
    2. Perform semantic retrieval.
    3. Filter low-relevance chunks.
    4. Deduplicate retrieved chunks.
    5. Build LLM-ready evidence context.
    6. Return structured retrieval metadata.
    """

    def __init__(
        self,
        vector_store: Optional[VectorStoreService] = None,
        top_k: int = RAG_TOP_K,
        similarity_threshold: float = RAG_SIMILARITY_THRESHOLD,
    ) -> None:

        if top_k <= 0:
            raise RetrieverConfigurationError(
                "top_k must be greater than zero."
            )

        if not 0.0 <= similarity_threshold <= 1.0:
            raise RetrieverConfigurationError(
                "similarity_threshold must be between 0 and 1."
            )

        self.vector_store = vector_store or get_vector_store()

        self.top_k = int(top_k)
        self.similarity_threshold = float(
            similarity_threshold
        )

    # ------------------------------------------------------------------
    # Basic retrieval
    # ------------------------------------------------------------------

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        similarity_threshold: Optional[float] = None,
        where: Optional[Dict[str, Any]] = None,
    ) -> RetrievalResponse:
        """
        Perform semantic retrieval.
        """

        query = _clean_query(query)

        requested_top_k = (
            self.top_k
            if top_k is None
            else int(top_k)
        )

        threshold = (
            self.similarity_threshold
            if similarity_threshold is None
            else float(similarity_threshold)
        )

        if requested_top_k <= 0:
            raise RetrieverConfigurationError(
                "top_k must be greater than zero."
            )

        if not 0.0 <= threshold <= 1.0:
            raise RetrieverConfigurationError(
                "similarity_threshold must be between 0 and 1."
            )

        try:
            vector_results = self.vector_store.search(
                query=query,
                top_k=requested_top_k,
                similarity_threshold=threshold,
                where=where,
            )
        except Exception as exc:
            raise RetrieverOperationError(
                f"RAG retrieval failed: {exc}"
            ) from exc

        retrieved: List[RetrievedChunk] = []

        for index, result in enumerate(
            vector_results,
            start=1,
        ):
            chunk = _result_to_chunk(
                result,
                rank=index,
            )

            retrieved.append(chunk)

        retrieved = _deduplicate_results(retrieved)

        # Reassign ranks after deduplication.
        for index, result in enumerate(
            retrieved,
            start=1,
        ):
            result.rank = index

        context = build_rag_context(
            retrieved,
            include_scores=True,
            include_sources=True,
        )

        sources = _deduplicate_sources(retrieved)

        return RetrievalResponse(
            query=query,
            results=retrieved,
            top_k=requested_top_k,
            similarity_threshold=threshold,
            total_results=len(retrieved),
            context=context,
            sources=sources,
            metadata={
                "retrieval_method": "semantic_similarity",
                "vector_store": "chroma",
            },
        )

    # ------------------------------------------------------------------
    # Retrieval with relaxed threshold
    # ------------------------------------------------------------------

    def retrieve_with_fallback(
        self,
        query: str,
        top_k: Optional[int] = None,
        similarity_threshold: Optional[float] = None,
        fallback_threshold: float = 0.30,
        where: Optional[Dict[str, Any]] = None,
    ) -> RetrievalResponse:
        """
        Retrieve evidence using the configured threshold.

        If nothing is found, retry using a lower fallback threshold.

        This is useful when a research query is highly specialized and
        strict semantic filtering produces no evidence.
        """

        response = self.retrieve(
            query=query,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
            where=where,
        )

        if response.results:
            return response

        configured_threshold = (
            self.similarity_threshold
            if similarity_threshold is None
            else float(similarity_threshold)
        )

        fallback_threshold = float(fallback_threshold)

        if fallback_threshold >= configured_threshold:
            return response

        return self.retrieve(
            query=query,
            top_k=top_k,
            similarity_threshold=fallback_threshold,
            where=where,
        )

    # ------------------------------------------------------------------
    # Multi-query retrieval
    # ------------------------------------------------------------------

    def retrieve_multiple(
        self,
        queries: Iterable[str],
        top_k: Optional[int] = None,
        similarity_threshold: Optional[float] = None,
        where: Optional[Dict[str, Any]] = None,
    ) -> RetrievalResponse:
        """
        Retrieve evidence for multiple related queries and merge results.

        This allows ARDA to search several formulations of the same
        research problem.
        """

        cleaned_queries = [
            _clean_query(query)
            for query in queries
            if query and str(query).strip()
        ]

        if not cleaned_queries:
            raise RetrieverConfigurationError(
                "At least one non-empty query is required."
            )

        merged: List[RetrievedChunk] = []

        for query in cleaned_queries:
            response = self.retrieve(
                query=query,
                top_k=top_k,
                similarity_threshold=similarity_threshold,
                where=where,
            )

            merged.extend(response.results)

        merged = _deduplicate_results(merged)

        # Highest similarity first.
        merged.sort(
            key=lambda item: item.similarity,
            reverse=True,
        )

        effective_top_k = (
            self.top_k
            if top_k is None
            else int(top_k)
        )

        merged = merged[:effective_top_k]

        for index, result in enumerate(
            merged,
            start=1,
        ):
            result.rank = index

        context = build_rag_context(
            merged,
            include_scores=True,
            include_sources=True,
        )

        return RetrievalResponse(
            query=" | ".join(cleaned_queries),
            results=merged,
            top_k=effective_top_k,
            similarity_threshold=(
                self.similarity_threshold
                if similarity_threshold is None
                else float(similarity_threshold)
            ),
            total_results=len(merged),
            context=context,
            sources=_deduplicate_sources(merged),
            metadata={
                "retrieval_method": "multi_query_semantic_similarity",
                "query_count": len(cleaned_queries),
                "queries": cleaned_queries,
            },
        )

    # ------------------------------------------------------------------
    # Source-filtered retrieval
    # ------------------------------------------------------------------

    def retrieve_from_document(
        self,
        query: str,
        document_id: str,
        top_k: Optional[int] = None,
        similarity_threshold: Optional[float] = None,
    ) -> RetrievalResponse:
        """
        Retrieve evidence restricted to one document.
        """

        if not document_id or not str(document_id).strip():
            raise RetrieverConfigurationError(
                "document_id cannot be empty."
            )

        return self.retrieve(
            query=query,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
            where={
                "document_id": str(document_id),
            },
        )

    # ------------------------------------------------------------------
    # Context-only helper
    # ------------------------------------------------------------------

    def retrieve_context(
        self,
        query: str,
        top_k: Optional[int] = None,
        similarity_threshold: Optional[float] = None,
        where: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Convenience method returning only LLM-ready RAG context.
        """

        response = self.retrieve(
            query=query,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
            where=where,
        )

        return response.context


# ---------------------------------------------------------------------------
# State integration
# ---------------------------------------------------------------------------

def retrieve_for_research_state(
    state: Dict[str, Any],
    retriever: Optional[RAGRetriever] = None,
) -> Dict[str, Any]:
    """
    Retrieve evidence using information already present in ResearchState.

    The function does not mutate the input state.

    It uses the research objective/query and stores the retrieval result
    under the state's RAG-related fields.
    """

    retriever = retriever or RAGRetriever()

    query_parts: List[str] = []

    for field_name in (
        "query",
        "domain",
        "objective",
    ):
        value = state.get(field_name)

        if value:
            query_parts.append(str(value).strip())

    constraints = state.get("constraints")

    if constraints:
        if isinstance(constraints, dict):
            constraint_text = "; ".join(
                f"{key}: {value}"
                for key, value in constraints.items()
            )
        elif isinstance(constraints, list):
            constraint_text = "; ".join(
                str(item)
                for item in constraints
            )
        else:
            constraint_text = str(constraints)

        if constraint_text.strip():
            query_parts.append(
                f"Constraints: {constraint_text}"
            )

    if not query_parts:
        raise RetrieverConfigurationError(
            "ResearchState does not contain enough information "
            "to construct a retrieval query."
        )

    query = " ".join(query_parts)

    response = retriever.retrieve_with_fallback(
        query=query,
    )

    return {
        "rag_query": response.query,
        "rag_context": response.context,
        "rag_results": [
            result.to_dict()
            for result in response.results
        ],
        "rag_sources": response.sources,
        "rag_metadata": response.metadata,
    }


# ---------------------------------------------------------------------------
# Service factory
# ---------------------------------------------------------------------------

_default_retriever: Optional[RAGRetriever] = None


def create_retriever(
    top_k: int = RAG_TOP_K,
    similarity_threshold: float = RAG_SIMILARITY_THRESHOLD,
) -> RAGRetriever:
    """
    Create a new RAG retriever.
    """

    return RAGRetriever(
        top_k=top_k,
        similarity_threshold=similarity_threshold,
    )


def get_retriever() -> RAGRetriever:
    """
    Return a cached application-level retriever.
    """

    global _default_retriever

    if _default_retriever is None:
        _default_retriever = create_retriever()

    return _default_retriever


# ---------------------------------------------------------------------------
# Convenience functions
# ---------------------------------------------------------------------------

def retrieve(
    query: str,
    top_k: int = RAG_TOP_K,
    similarity_threshold: float = RAG_SIMILARITY_THRESHOLD,
    where: Optional[Dict[str, Any]] = None,
) -> RetrievalResponse:
    """
    Convenience retrieval function.
    """

    return get_retriever().retrieve(
        query=query,
        top_k=top_k,
        similarity_threshold=similarity_threshold,
        where=where,
    )


def retrieve_context(
    query: str,
    top_k: int = RAG_TOP_K,
    similarity_threshold: float = RAG_SIMILARITY_THRESHOLD,
    where: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Convenience function returning LLM-ready RAG context.
    """

    return get_retriever().retrieve_context(
        query=query,
        top_k=top_k,
        similarity_threshold=similarity_threshold,
        where=where,
    )


def retrieve_multiple(
    queries: Iterable[str],
    top_k: int = RAG_TOP_K,
    similarity_threshold: float = RAG_SIMILARITY_THRESHOLD,
    where: Optional[Dict[str, Any]] = None,
) -> RetrievalResponse:
    """
    Convenience multi-query retrieval function.
    """

    return get_retriever().retrieve_multiple(
        queries=queries,
        top_k=top_k,
        similarity_threshold=similarity_threshold,
        where=where,
    )


def retrieval_response_to_dict(
    response: RetrievalResponse,
) -> Dict[str, Any]:
    """
    Serialize RetrievalResponse.
    """

    return response.to_dict()


__all__ = [
    "RetrieverError",
    "RetrieverConfigurationError",
    "RetrieverOperationError",
    "RetrievedChunk",
    "RetrievalResponse",
    "RAGRetriever",
    "build_rag_context",
    "retrieve_for_research_state",
    "create_retriever",
    "get_retriever",
    "retrieve",
    "retrieve_context",
    "retrieve_multiple",
    "retrieval_response_to_dict",
]