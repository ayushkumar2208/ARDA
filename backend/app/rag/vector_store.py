"""
ARDA Vector Store
-----------------

ChromaDB-backed persistent vector store for ARDA's RAG pipeline.

Responsibilities:
- Store document chunks and their Gemini embeddings.
- Persist vectors locally under vector_db/.
- Perform similarity search using query embeddings.
- Convert Chroma distances into similarity scores.
- Apply configurable similarity thresholds.
- Support metadata filtering.
- Prevent duplicate records through deterministic chunk IDs.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from app.config import (
    RAG_SIMILARITY_THRESHOLD,
    RAG_TOP_K,
    VECTOR_COLLECTION_NAME,
    VECTOR_DB_DIR,
    VECTOR_DB_PROVIDER,
)
from app.rag.chunker import DocumentChunk
from app.rag.embeddings import (
    EmbeddingService,
    create_embedding_service,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class VectorStoreError(RuntimeError):
    """Base exception for vector-store failures."""


class VectorStoreConfigurationError(VectorStoreError):
    """Raised when vector-store configuration is invalid."""


class VectorStoreOperationError(VectorStoreError):
    """Raised when a vector-store operation fails."""


# ---------------------------------------------------------------------------
# Result models
# ---------------------------------------------------------------------------


@dataclass
class VectorSearchResult:
    """
    One result returned by vector similarity search.
    """

    chunk_id: str
    text: str
    similarity: float
    distance: float
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def document_id(self) -> str:
        """Return source document ID when available."""
        return str(self.metadata.get("document_id", ""))

    @property
    def source(self) -> str:
        """Return source path/name when available."""
        return str(self.metadata.get("source", ""))

    def to_dict(self) -> dict[str, Any]:
        """Serialize the result."""
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "source": self.source,
            "text": self.text,
            "similarity": self.similarity,
            "distance": self.distance,
            "metadata": dict(self.metadata),
        }


@dataclass
class VectorStoreStats:
    """Basic vector-store statistics."""

    collection_name: str
    count: int
    provider: str
    database_path: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "collection_name": self.collection_name,
            "count": self.count,
            "provider": self.provider,
            "database_path": self.database_path,
        }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _clean_string(value: Any) -> str:
    """
    Convert a value into a safe non-empty string where possible.
    """
    if value is None:
        return ""

    text = str(value).strip()

    return text


def _safe_metadata_value(value: Any) -> str | int | float | bool:
    """
    Chroma metadata values should be primitive scalar values.

    Complex values are serialized into strings.
    """
    if value is None:
        return ""

    if isinstance(value, (str, int, float, bool)):
        return value

    if isinstance(value, (list, tuple, set)):
        return ", ".join(str(item) for item in value)

    if isinstance(value, dict):
        return str(value)

    return str(value)


def _sanitize_metadata(
    metadata: Mapping[str, Any] | None,
) -> dict[str, str | int | float | bool]:
    """
    Convert arbitrary metadata into Chroma-compatible scalar metadata.
    """
    if not metadata:
        return {}

    sanitized: dict[str, str | int | float | bool] = {}

    for key, value in metadata.items():
        key_text = _clean_string(key)

        if not key_text:
            continue

        sanitized[key_text] = _safe_metadata_value(value)

    return sanitized


def _chunk_attribute(
    chunk: DocumentChunk,
    *names: str,
    default: Any = None,
) -> Any:
    """
    Read an attribute from DocumentChunk while supporting the field naming
    used by the ARDA chunker implementation.
    """
    for name in names:
        if hasattr(chunk, name):
            value = getattr(chunk, name)

            if value is not None:
                return value

    return default


def _chunk_id(chunk: DocumentChunk) -> str:
    """
    Extract the stable chunk ID.

    Supports both:
    - chunk_id
    - id

    The current ARDA chunker uses a stable chunk identifier.
    """
    value = _chunk_attribute(
        chunk,
        "chunk_id",
        "id",
        default="",
    )

    value = _clean_string(value)

    if not value:
        raise VectorStoreError(
            "DocumentChunk does not contain a valid chunk ID."
        )

    return value


def _chunk_text(chunk: DocumentChunk) -> str:
    """
    Extract chunk text.
    """
    value = _chunk_attribute(
        chunk,
        "text",
        "content",
        default="",
    )

    text = _clean_string(value)

    if not text:
        raise VectorStoreError(
            f"Chunk '{_chunk_id(chunk)}' contains empty text."
        )

    return text


def _chunk_document_id(chunk: DocumentChunk) -> str:
    """
    Extract parent document ID.
    """
    return _clean_string(
        _chunk_attribute(
            chunk,
            "document_id",
            "doc_id",
            default="",
        )
    )


def _chunk_source(chunk: DocumentChunk) -> str:
    """
    Extract original source.
    """
    return _clean_string(
        _chunk_attribute(
            chunk,
            "source",
            "filename",
            "file_path",
            default="",
        )
    )


def _chunk_metadata(chunk: DocumentChunk) -> dict[str, Any]:
    """
    Build metadata for a chunk.

    Original chunk metadata is preserved and augmented with useful
    ARDA-specific fields.
    """
    raw_metadata = _chunk_attribute(
        chunk,
        "metadata",
        default={},
    )

    metadata = dict(raw_metadata or {})

    document_id = _chunk_document_id(chunk)
    source = _chunk_source(chunk)

    if document_id:
        metadata["document_id"] = document_id

    if source:
        metadata["source"] = source

    chunk_index = _chunk_attribute(
        chunk,
        "chunk_index",
        "index",
        default=None,
    )

    if chunk_index is not None:
        metadata["chunk_index"] = chunk_index

    start_char = _chunk_attribute(
        chunk,
        "start_char",
        default=None,
    )

    if start_char is not None:
        metadata["start_char"] = start_char

    end_char = _chunk_attribute(
        chunk,
        "end_char",
        default=None,
    )

    if end_char is not None:
        metadata["end_char"] = end_char

    return metadata


def _validate_embedding(embedding: Sequence[float]) -> list[float]:
    """
    Validate and normalize an embedding vector.
    """
    if not embedding:
        raise VectorStoreError("Received an empty embedding vector.")

    result: list[float] = []

    for index, value in enumerate(embedding):
        try:
            numeric = float(value)
        except (TypeError, ValueError) as exc:
            raise VectorStoreError(
                f"Invalid embedding value at index {index}: {value!r}"
            ) from exc

        if not math.isfinite(numeric):
            raise VectorStoreError(
                f"Embedding contains non-finite value at index {index}."
            )

        result.append(numeric)

    return result


def _distance_to_similarity(distance: float) -> float:
    """
    Convert Chroma cosine distance into a [0, 1] similarity score.

    For cosine distance:

        similarity ≈ 1 - distance

    The result is clamped to [0, 1] for safe downstream use.
    """
    try:
        numeric_distance = float(distance)
    except (TypeError, ValueError):
        return 0.0

    similarity = 1.0 - numeric_distance

    return max(0.0, min(1.0, similarity))


def _deduplicate_strings(values: Iterable[str]) -> list[str]:
    """
    Preserve order while removing duplicate IDs.
    """
    seen: set[str] = set()
    result: list[str] = []

    for value in values:
        text = _clean_string(value)

        if not text or text in seen:
            continue

        seen.add(text)
        result.append(text)

    return result


# ---------------------------------------------------------------------------
# Chroma implementation
# ---------------------------------------------------------------------------


class ChromaVectorStore:
    """
    Persistent ChromaDB vector store.

    ARDA generates embeddings using the configured embedding service and
    explicitly passes those embeddings to Chroma.

    This avoids coupling Chroma's automatic embedding function to a different
    model from ARDA's Gemini embedding layer.
    """

    def __init__(
        self,
        collection_name: str = VECTOR_COLLECTION_NAME,
        database_path: str | None = None,
        embedding_service: EmbeddingService | None = None,
    ) -> None:
        if VECTOR_DB_PROVIDER.lower() != "chroma":
            raise VectorStoreConfigurationError(
                "This implementation supports only VECTOR_DB_PROVIDER='chroma'. "
                f"Current value: {VECTOR_DB_PROVIDER!r}"
            )

        if not collection_name.strip():
            raise VectorStoreConfigurationError(
                "Vector collection name cannot be empty."
            )

        self.collection_name = collection_name.strip()

        self.database_path = (
            database_path
            if database_path is not None
            else str(VECTOR_DB_DIR)
        )

        self.embedding_service = (
            embedding_service
            if embedding_service is not None
            else create_embedding_service()
        )

        self._chroma = self._import_chroma()

        try:
            VECTOR_DB_DIR.mkdir(parents=True, exist_ok=True)

            self.client = self._chroma.PersistentClient(
                path=self.database_path
            )

            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={
                    "hnsw:space": "cosine",
                    "arda_provider": "gemini",
                    "arda_collection_version": "1",
                },
            )

        except Exception as exc:
            raise VectorStoreOperationError(
                "Failed to initialize persistent ChromaDB vector store."
            ) from exc

        logger.info(
            "Chroma vector store initialized: collection=%s path=%s",
            self.collection_name,
            self.database_path,
        )

    @staticmethod
    def _import_chroma():
        """
        Import Chroma lazily so the rest of ARDA can still import without
        requiring Chroma until the vector-store layer is used.
        """
        try:
            import chromadb # type: ignore
        except ImportError as exc:
            raise VectorStoreConfigurationError(
                "ChromaDB is not installed.\n\n"
                "Install it with:\n"
                "pip install chromadb"
            ) from exc

        return chromadb

    # ------------------------------------------------------------------
    # Health / information
    # ------------------------------------------------------------------

    def heartbeat(self) -> int:
        """
        Verify that the Chroma client is responsive.
        """
        try:
            return int(self.client.heartbeat())
        except Exception as exc:
            raise VectorStoreOperationError(
                "Chroma heartbeat failed."
            ) from exc

    def count(self) -> int:
        """
        Return the number of stored chunks.
        """
        try:
            return int(self.collection.count())
        except Exception as exc:
            raise VectorStoreOperationError(
                "Failed to count vector-store records."
            ) from exc

    def stats(self) -> VectorStoreStats:
        """
        Return vector-store statistics.
        """
        return VectorStoreStats(
            collection_name=self.collection_name,
            count=self.count(),
            provider="chroma",
            database_path=self.database_path,
        )

    # ------------------------------------------------------------------
    # Insert / update
    # ------------------------------------------------------------------

    def add_chunks(
        self,
        chunks: Sequence[DocumentChunk],
        batch_size: int = 32,
    ) -> int:
        """
        Embed and upsert document chunks.

        Returns:
            Number of chunks successfully submitted.
        """
        if not chunks:
            return 0

        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero.")

        total = 0

        for start in range(0, len(chunks), batch_size):
            batch = list(chunks[start : start + batch_size])

            ids = [_chunk_id(chunk) for chunk in batch]
            ids = _deduplicate_strings(ids)

            if len(ids) != len(batch):
                raise VectorStoreError(
                    "Duplicate chunk IDs detected in the batch."
                )

            documents = [_chunk_text(chunk) for chunk in batch]

            metadata = [
                _sanitize_metadata(_chunk_metadata(chunk))
                for chunk in batch
            ]

            try:
                embeddings = self.embedding_service.embed_documents(
                    documents
                )

                if len(embeddings) != len(batch):
                    raise VectorStoreError(
                        "Embedding count does not match chunk count. "
                        f"chunks={len(batch)} embeddings={len(embeddings)}"
                    )

                validated_embeddings = [
                    _validate_embedding(embedding)
                    for embedding in embeddings
                ]

                self.collection.upsert(
                    ids=ids,
                    documents=documents,
                    embeddings=validated_embeddings,
                    metadatas=metadata,
                )

                total += len(batch)

            except VectorStoreError:
                raise

            except Exception as exc:
                raise VectorStoreOperationError(
                    f"Failed to upsert vector batch "
                    f"{start}:{start + len(batch)}."
                ) from exc

        logger.info(
            "Upserted %d chunks into collection '%s'.",
            total,
            self.collection_name,
        )

        return total

    def add_chunk(self, chunk: DocumentChunk) -> int:
        """
        Add or update one document chunk.
        """
        return self.add_chunks([chunk])

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def search(
        self,
        query: str,
        top_k: int | None = None,
        similarity_threshold: float | None = None,
        where: Mapping[str, Any] | None = None,
    ) -> list[VectorSearchResult]:
        """
        Perform semantic similarity search.

        Args:
            query:
                Natural-language search query.

            top_k:
                Maximum number of results.

            similarity_threshold:
                Minimum similarity score in [0, 1].

            where:
                Optional Chroma metadata filter.

        Returns:
            Ordered list of VectorSearchResult.
        """
        query_text = _clean_string(query)

        if not query_text:
            raise ValueError("Search query cannot be empty.")

        requested_top_k = (
            RAG_TOP_K
            if top_k is None
            else int(top_k)
        )

        if requested_top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        threshold = (
            RAG_SIMILARITY_THRESHOLD
            if similarity_threshold is None
            else float(similarity_threshold)
        )

        if not 0.0 <= threshold <= 1.0:
            raise ValueError(
                "similarity_threshold must be between 0.0 and 1.0."
            )

        try:
            query_embedding = self.embedding_service.embed_query(
                query_text
            )

            validated_query_embedding = _validate_embedding(
                query_embedding
            )

            result = self.collection.query(
                query_embeddings=[validated_query_embedding],
                n_results=requested_top_k,
                where=dict(where) if where else None,
                include=[
                    "documents",
                    "metadatas",
                    "distances",
                ],
            )

        except Exception as exc:
            raise VectorStoreOperationError(
                "Vector similarity search failed."
            ) from exc

        return self._parse_query_results(
            result=result,
            similarity_threshold=threshold,
        )

    def search_by_embedding(
        self,
        embedding: Sequence[float],
        top_k: int | None = None,
        similarity_threshold: float | None = None,
        where: Mapping[str, Any] | None = None,
    ) -> list[VectorSearchResult]:
        """
        Search directly using an already-created embedding vector.

        Useful when another ARDA component already has the query embedding.
        """
        requested_top_k = (
            RAG_TOP_K
            if top_k is None
            else int(top_k)
        )

        if requested_top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        threshold = (
            RAG_SIMILARITY_THRESHOLD
            if similarity_threshold is None
            else float(similarity_threshold)
        )

        if not 0.0 <= threshold <= 1.0:
            raise ValueError(
                "similarity_threshold must be between 0.0 and 1.0."
            )

        validated_embedding = _validate_embedding(embedding)

        try:
            result = self.collection.query(
                query_embeddings=[validated_embedding],
                n_results=requested_top_k,
                where=dict(where) if where else None,
                include=[
                    "documents",
                    "metadatas",
                    "distances",
                ],
            )

        except Exception as exc:
            raise VectorStoreOperationError(
                "Vector search by embedding failed."
            ) from exc

        return self._parse_query_results(
            result=result,
            similarity_threshold=threshold,
        )

    def _parse_query_results(
        self,
        result: Mapping[str, Any],
        similarity_threshold: float,
    ) -> list[VectorSearchResult]:
        """
        Convert Chroma's nested query response into ARDA result objects.
        """
        ids_groups = result.get("ids") or []
        documents_groups = result.get("documents") or []
        metadata_groups = result.get("metadatas") or []
        distance_groups = result.get("distances") or []

        if not ids_groups:
            return []

        ids = list(ids_groups[0] or [])

        documents = (
            list(documents_groups[0] or [])
            if documents_groups
            else []
        )

        metadatas = (
            list(metadata_groups[0] or [])
            if metadata_groups
            else []
        )

        distances = (
            list(distance_groups[0] or [])
            if distance_groups
            else []
        )

        results: list[VectorSearchResult] = []

        for index, chunk_id in enumerate(ids):
            document = (
                documents[index]
                if index < len(documents)
                else ""
            )

            metadata = (
                metadatas[index]
                if index < len(metadatas) and metadatas[index]
                else {}
            )

            distance = (
                distances[index]
                if index < len(distances)
                else 1.0
            )

            numeric_distance = float(distance)

            similarity = _distance_to_similarity(
                numeric_distance
            )

            if similarity < similarity_threshold:
                continue

            results.append(
                VectorSearchResult(
                    chunk_id=str(chunk_id),
                    text=str(document or ""),
                    similarity=similarity,
                    distance=numeric_distance,
                    metadata=dict(metadata),
                )
            )

        results.sort(
            key=lambda item: item.similarity,
            reverse=True,
        )

        return results

    # ------------------------------------------------------------------
    # Retrieval helpers
    # ------------------------------------------------------------------

    def get_chunks(
        self,
        chunk_ids: Sequence[str],
    ) -> list[dict[str, Any]]:
        """
        Retrieve exact chunks by their IDs.
        """
        ids = _deduplicate_strings(chunk_ids)

        if not ids:
            return []

        try:
            result = self.collection.get(
                ids=ids,
                include=[
                    "documents",
                    "metadatas",
                ],
            )
        except Exception as exc:
            raise VectorStoreOperationError(
                "Failed to retrieve chunks by ID."
            ) from exc

        result_ids = list(result.get("ids") or [])
        documents = list(result.get("documents") or [])
        metadatas = list(result.get("metadatas") or [])

        output: list[dict[str, Any]] = []

        for index, chunk_id in enumerate(result_ids):
            output.append(
                {
                    "chunk_id": str(chunk_id),
                    "text": (
                        str(documents[index])
                        if index < len(documents)
                        else ""
                    ),
                    "metadata": (
                        dict(metadatas[index])
                        if index < len(metadatas)
                        and metadatas[index]
                        else {}
                    ),
                }
            )

        return output

    # ------------------------------------------------------------------
    # Delete
    # ------------------------------------------------------------------

    def delete_chunks(
        self,
        chunk_ids: Sequence[str],
    ) -> int:
        """
        Delete chunks by ID.

        Returns:
            Number of IDs submitted for deletion.
        """
        ids = _deduplicate_strings(chunk_ids)

        if not ids:
            return 0

        try:
            self.collection.delete(ids=ids)
        except Exception as exc:
            raise VectorStoreOperationError(
                "Failed to delete vector-store records."
            ) from exc

        logger.info(
            "Deleted %d chunks from collection '%s'.",
            len(ids),
            self.collection_name,
        )

        return len(ids)

    def delete_by_document_id(
        self,
        document_id: str,
    ) -> None:
        """
        Delete every chunk belonging to a document.
        """
        document_id = _clean_string(document_id)

        if not document_id:
            raise ValueError("document_id cannot be empty.")

        try:
            self.collection.delete(
                where={
                    "document_id": document_id,
                }
            )
        except Exception as exc:
            raise VectorStoreOperationError(
                "Failed to delete chunks for document."
            ) from exc

        logger.info(
            "Deleted chunks for document_id=%s",
            document_id,
        )

    # ------------------------------------------------------------------
    # Maintenance
    # ------------------------------------------------------------------

    def clear(self) -> None:
        """
        Delete the current collection and recreate it.

        WARNING:
            This permanently removes all vectors in this collection.
        """
        try:
            self.client.delete_collection(
                name=self.collection_name
            )

            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={
                    "hnsw:space": "cosine",
                    "arda_provider": "gemini",
                    "arda_collection_version": "1",
                },
            )

        except Exception as exc:
            raise VectorStoreOperationError(
                "Failed to clear and recreate vector collection."
            ) from exc

        logger.warning(
            "Vector collection '%s' was cleared.",
            self.collection_name,
        )


# ---------------------------------------------------------------------------
# Service wrapper
# ---------------------------------------------------------------------------


class VectorStoreService:
    """
    High-level ARDA vector-store service.

    This wrapper gives the rest of the application a stable interface while
    keeping Chroma-specific details inside this module.
    """

    def __init__(
        self,
        store: ChromaVectorStore | None = None,
    ) -> None:
        self.store = store or ChromaVectorStore()

    def add_chunks(
        self,
        chunks: Sequence[DocumentChunk],
    ) -> int:
        return self.store.add_chunks(chunks)

    def add_chunk(
        self,
        chunk: DocumentChunk,
    ) -> int:
        return self.store.add_chunk(chunk)

    def search(
        self,
        query: str,
        top_k: int | None = None,
        similarity_threshold: float | None = None,
        where: Mapping[str, Any] | None = None,
    ) -> list[VectorSearchResult]:
        return self.store.search(
            query=query,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
            where=where,
        )

    def search_by_embedding(
        self,
        embedding: Sequence[float],
        top_k: int | None = None,
        similarity_threshold: float | None = None,
        where: Mapping[str, Any] | None = None,
    ) -> list[VectorSearchResult]:
        return self.store.search_by_embedding(
            embedding=embedding,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
            where=where,
        )

    def get_chunks(
        self,
        chunk_ids: Sequence[str],
    ) -> list[dict[str, Any]]:
        return self.store.get_chunks(chunk_ids)

    def delete_chunks(
        self,
        chunk_ids: Sequence[str],
    ) -> int:
        return self.store.delete_chunks(chunk_ids)

    def delete_by_document_id(
        self,
        document_id: str,
    ) -> None:
        self.store.delete_by_document_id(document_id)

    def count(self) -> int:
        return self.store.count()

    def stats(self) -> VectorStoreStats:
        return self.store.stats()

    def heartbeat(self) -> int:
        return self.store.heartbeat()

    def clear(self) -> None:
        self.store.clear()


# ---------------------------------------------------------------------------
# Convenience functions
# ---------------------------------------------------------------------------


_default_vector_store: VectorStoreService | None = None


def create_vector_store() -> VectorStoreService:
    """
    Create a new vector-store service.
    """
    return VectorStoreService()


def get_vector_store() -> VectorStoreService:
    """
    Return a process-level reusable vector-store service.
    """
    global _default_vector_store

    if _default_vector_store is None:
        _default_vector_store = create_vector_store()

    return _default_vector_store


def add_chunks(
    chunks: Sequence[DocumentChunk],
) -> int:
    """
    Convenience function for adding chunks.
    """
    return get_vector_store().add_chunks(chunks)


def search_vectors(
    query: str,
    top_k: int | None = None,
    similarity_threshold: float | None = None,
    where: Mapping[str, Any] | None = None,
) -> list[VectorSearchResult]:
    """
    Convenience semantic-search function.
    """
    return get_vector_store().search(
        query=query,
        top_k=top_k,
        similarity_threshold=similarity_threshold,
        where=where,
    )


def get_vector_store_stats() -> VectorStoreStats:
    """
    Convenience function for vector-store statistics.
    """
    return get_vector_store().stats()


def vector_search_results_to_dict(
    results: Sequence[VectorSearchResult],
) -> list[dict[str, Any]]:
    """
    Serialize vector search results.
    """
    return [
        result.to_dict()
        for result in results
    ]


__all__ = [
    "VectorStoreError",
    "VectorStoreConfigurationError",
    "VectorStoreOperationError",
    "VectorSearchResult",
    "VectorStoreStats",
    "ChromaVectorStore",
    "VectorStoreService",
    "create_vector_store",
    "get_vector_store",
    "add_chunks",
    "search_vectors",
    "get_vector_store_stats",
    "vector_search_results_to_dict",
]