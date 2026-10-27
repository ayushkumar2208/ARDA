"""
ARDA - RAG Ingestion Pipeline

Pipeline:

    Document
        ↓
    Document Loader
        ↓
    Chunker
        ↓
    Embeddings
        ↓
    Chroma Vector Store

This module is responsible for indexing research documents so that
ARDA's retriever can later search them semantically.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from app.config import RAG_CHUNK_OVERLAP, RAG_CHUNK_SIZE
from app.rag.chunker import chunk_document
from app.rag.vector_store import ChromaVectorStore, get_vector_store
from app.tools.document_loader import LoadedDocument, load_document


logger = logging.getLogger(__name__)


# ============================================================================
# EXCEPTIONS
# ============================================================================

class IngestionError(Exception):
    """Base exception for ingestion errors."""


class IngestionConfigurationError(IngestionError):
    """Raised when ingestion configuration is invalid."""


class DocumentIngestionError(IngestionError):
    """Raised when a document cannot be ingested."""


# ============================================================================
# RESULT DATA CLASSES
# ============================================================================

@dataclass
class DocumentIngestionSummary:
    """Result for a single document."""

    document_id: str
    source: str

    success: bool

    chunks_created: int = 0
    chunks_indexed: int = 0

    error: Optional[str] = None

    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class IngestionResult:
    """Result for multiple documents."""

    success: bool

    documents_processed: int = 0
    documents_failed: int = 0

    chunks_created: int = 0
    chunks_indexed: int = 0

    document_ids: List[str] = field(default_factory=list)

    failed_documents: List[str] = field(default_factory=list)

    errors: List[str] = field(default_factory=list)

    warnings: List[str] = field(default_factory=list)

    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def _clean_text(value: Any) -> str:
    """Convert a value to normalized text."""

    if value is None:
        return ""

    return str(value).strip()


def _stable_document_id(
    source: str,
    text: str = "",
) -> str:
    """
    Generate a deterministic document ID.

    The same source + content will produce the same ID.
    """

    payload = (
        f"{str(source).strip().lower()}\n"
        f"{str(text).strip()}"
    ).encode("utf-8")

    digest = hashlib.sha256(payload).hexdigest()

    return f"doc_{digest[:24]}"


def _get_value(
    obj: Any,
    *names: str,
    default: Any = None,
) -> Any:
    """
    Read a value from either a dictionary or an object.
    """

    if isinstance(obj, dict):
        for name in names:
            if name in obj and obj[name] is not None:
                return obj[name]

        return default

    for name in names:
        value = getattr(obj, name, None)

        if value is not None:
            return value

    return default


def _document_source(document: Any) -> str:
    """Extract document source."""

    value = _get_value(
        document,
        "source",
        "path",
        "file_path",
        "filepath",
        "filename",
        "file_name",
        default="",
    )

    return _clean_text(value)


def _document_text(document: Any) -> str:
    """Extract document text."""

    value = _get_value(
        document,
        "text",
        "content",
        "page_content",
        default="",
    )

    return _clean_text(value)


def _document_metadata(
    document: Any,
) -> Dict[str, Any]:
    """Extract document metadata."""

    metadata = _get_value(
        document,
        "metadata",
        default={},
    )

    if isinstance(metadata, dict):
        return dict(metadata)

    return {}


def _chunk_text(chunk: Any) -> str:
    """Extract chunk text."""

    value = _get_value(
        chunk,
        "text",
        "content",
        "page_content",
        default="",
    )

    return _clean_text(value)


def _chunk_id(chunk: Any) -> str:
    """Extract chunk ID."""

    value = _get_value(
        chunk,
        "chunk_id",
        "id",
        default="",
    )

    return _clean_text(value)


def _chunk_metadata(
    chunk: Any,
) -> Dict[str, Any]:
    """Extract chunk metadata."""

    metadata = _get_value(
        chunk,
        "metadata",
        default={},
    )

    if isinstance(metadata, dict):
        return dict(metadata)

    return {}


def _chunk_index(chunk: Any) -> Optional[int]:
    """Extract chunk index if available."""

    value = _get_value(
        chunk,
        "chunk_index",
        "index",
        default=None,
    )

    if value is None:
        return None

    try:
        return int(value)
    except (TypeError, ValueError):
        return None


# ============================================================================
# DOCUMENT NORMALIZATION
# ============================================================================

def normalize_document(
    document: Any,
) -> LoadedDocument:
    """
    Normalize an arbitrary compatible document into LoadedDocument.
    """

    if isinstance(document, LoadedDocument):
        return document

    source = _document_source(document)
    text = _document_text(document)
    metadata = _document_metadata(document)

    if not text:
        raise DocumentIngestionError(
            "Document contains no text."
        )

    if not source:
        source = "unknown_source"

    return LoadedDocument(
        source=source,
        text=text,
        metadata=metadata,
    )


# ============================================================================
# MAIN INGESTION SERVICE
# ============================================================================

class RAGIngestionService:
    """
    Main ARDA RAG ingestion service.

    Responsibilities:

    1. Accept documents.
    2. Generate deterministic document IDs.
    3. Split documents into chunks.
    4. Attach metadata.
    5. Send chunks to Chroma vector storage.
    """

    def __init__(
        self,
        vector_store: Optional[ChromaVectorStore] = None,
        chunk_size: int = RAG_CHUNK_SIZE,
        chunk_overlap: int = RAG_CHUNK_OVERLAP,
    ) -> None:

        if chunk_size <= 0:
            raise IngestionConfigurationError(
                "chunk_size must be greater than zero."
            )

        if chunk_overlap < 0:
            raise IngestionConfigurationError(
                "chunk_overlap cannot be negative."
            )

        if chunk_overlap >= chunk_size:
            raise IngestionConfigurationError(
                "chunk_overlap must be smaller than chunk_size."
            )

        self.vector_store = vector_store or get_vector_store()

        self.chunk_size = int(chunk_size)
        self.chunk_overlap = int(chunk_overlap)

    # ========================================================================
    # SINGLE DOCUMENT
    # ========================================================================

    def ingest_document(
        self,
        document: Any,
        replace_existing: bool = False,
    ) -> DocumentIngestionSummary:
        """
        Chunk and index one document.
        """

        source = _document_source(document)

        try:
            document = normalize_document(document)

            source = _document_source(document)
            text = _document_text(document)

            document_id = _stable_document_id(
                source=source,
                text=text,
            )

            # --------------------------------------------------------------
            # Remove old version if requested
            # --------------------------------------------------------------

            if replace_existing:
                self.vector_store.delete_by_document_id(
                    document_id
                )

            # --------------------------------------------------------------
            # Chunk document
            # --------------------------------------------------------------

            chunks = chunk_document(
                document,
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
            )

            if not chunks:
                raise DocumentIngestionError(
                    f"No chunks were generated for: {source}"
                )

            # --------------------------------------------------------------
            # Prepare chunks for vector store
            # --------------------------------------------------------------

            prepared_chunks: List[Dict[str, Any]] = []

            for position, chunk in enumerate(chunks):

                text_content = _chunk_text(chunk)

                if not text_content:
                    continue

                chunk_id = _chunk_id(chunk)

                if not chunk_id:
                    chunk_id = (
                        f"{document_id}_chunk_{position}"
                    )

                metadata = _document_metadata(document)

                chunk_metadata = _chunk_metadata(chunk)

                metadata.update(chunk_metadata)

                metadata["document_id"] = document_id
                metadata["source"] = source

                index = _chunk_index(chunk)

                if index is None:
                    index = position

                metadata["chunk_index"] = index

                prepared_chunks.append(
                    {
                        "chunk_id": chunk_id,
                        "document_id": document_id,
                        "text": text_content,
                        "source": source,
                        "metadata": metadata,
                    }
                )

            if not prepared_chunks:
                raise DocumentIngestionError(
                    f"No valid text chunks were produced for: {source}"
                )

            # --------------------------------------------------------------
            # Store chunks in Chroma
            # --------------------------------------------------------------

            result = self.vector_store.add_chunks(
                prepared_chunks
            )

            # vector_store.add_chunks() may return an integer,
            # dictionary, list, or None depending on implementation.
            if isinstance(result, int):
                indexed_count = result

            elif isinstance(result, dict):
                indexed_count = int(
                    result.get(
                        "count",
                        result.get(
                            "indexed",
                            len(prepared_chunks),
                        ),
                    )
                )

            elif isinstance(result, (list, tuple, set)):
                indexed_count = len(result)

            else:
                indexed_count = len(prepared_chunks)

            return DocumentIngestionSummary(
                document_id=document_id,
                source=source,
                success=True,
                chunks_created=len(prepared_chunks),
                chunks_indexed=indexed_count,
                metadata={
                    "chunk_size": self.chunk_size,
                    "chunk_overlap": self.chunk_overlap,
                },
            )

        except Exception as exc:

            logger.exception(
                "Failed to ingest document: %s",
                source or "unknown",
            )

            document_id = _stable_document_id(
                source or "unknown_source",
                _document_text(document),
            )

            return DocumentIngestionSummary(
                document_id=document_id,
                source=source or "unknown_source",
                success=False,
                error=str(exc),
            )

    # ========================================================================
    # FILE INGESTION
    # ========================================================================

    def ingest_file(
        self,
        file_path: str | Path,
        replace_existing: bool = False,
    ) -> DocumentIngestionSummary:
        """
        Load and ingest one file.
        """

        path = Path(file_path)

        if not path.exists():
            raise DocumentIngestionError(
                f"File does not exist: {path}"
            )

        if not path.is_file():
            raise DocumentIngestionError(
                f"Path is not a file: {path}"
            )

        try:
            document = load_document(path)

        except Exception as exc:
            raise DocumentIngestionError(
                f"Could not load '{path}': {exc}"
            ) from exc

        return self.ingest_document(
            document=document,
            replace_existing=replace_existing,
        )

    # ========================================================================
    # DIRECTORY INGESTION
    # ========================================================================

    def ingest_directory(
        self,
        directory: str | Path,
        recursive: bool = True,
        replace_existing: bool = False,
    ) -> IngestionResult:
        """
        Load and ingest all supported files in a directory.
        """

        directory = Path(directory)

        if not directory.exists():
            raise DocumentIngestionError(
                f"Directory does not exist: {directory}"
            )

        if not directory.is_dir():
            raise DocumentIngestionError(
                f"Not a directory: {directory}"
            )

        pattern = "**/*" if recursive else "*"

        files = [
            path
            for path in directory.glob(pattern)
            if path.is_file()
        ]

        summaries: List[DocumentIngestionSummary] = []
        loading_errors: List[str] = []

        for path in files:

            try:
                document = load_document(path)

                summary = self.ingest_document(
                    document=document,
                    replace_existing=replace_existing,
                )

                summaries.append(summary)

            except Exception as exc:

                logger.exception(
                    "Failed to process file: %s",
                    path,
                )

                loading_errors.append(
                    f"{path}: {exc}"
                )

        successful = [
            item
            for item in summaries
            if item.success
        ]

        failed = [
            item
            for item in summaries
            if not item.success
        ]

        errors = [
            item.error
            for item in failed
            if item.error
        ]

        errors.extend(loading_errors)

        return IngestionResult(
            success=len(errors) == 0,
            documents_processed=len(successful),
            documents_failed=len(failed) + len(loading_errors),
            chunks_created=sum(
                item.chunks_created
                for item in summaries
            ),
            chunks_indexed=sum(
                item.chunks_indexed
                for item in summaries
            ),
            document_ids=[
                item.document_id
                for item in successful
            ],
            failed_documents=[
                item.source
                for item in failed
            ] + [
                str(path).split(":", 1)[0]
                for path in loading_errors
            ],
            errors=errors,
            metadata={
                "directory": str(directory),
                "recursive": recursive,
                "files_found": len(files),
            },
        )

    # ========================================================================
    # RAW TEXT INGESTION
    # ========================================================================

    def ingest_text(
        self,
        text: str,
        source: str = "manual_input",
        metadata: Optional[Dict[str, Any]] = None,
        replace_existing: bool = False,
    ) -> DocumentIngestionSummary:
        """
        Ingest raw text directly.
        """

        text = _clean_text(text)

        if not text:
            raise DocumentIngestionError(
                "Cannot ingest empty text."
            )

        document = LoadedDocument(
            source=source,
            text=text,
            metadata=metadata or {},
        )

        return self.ingest_document(
            document=document,
            replace_existing=replace_existing,
        )

    # ========================================================================
    # LITERATURE INGESTION
    # ========================================================================

    def ingest_literature_paper(
        self,
        paper: Dict[str, Any],
        replace_existing: bool = False,
    ) -> DocumentIngestionSummary:
        """
        Ingest one literature paper.

        The abstract is used as searchable content when full paper text
        is unavailable.
        """

        if not isinstance(paper, dict):
            raise IngestionConfigurationError(
                "paper must be a dictionary."
            )

        title = _clean_text(
            paper.get("title")
        )

        abstract = _clean_text(
            paper.get("abstract")
        )

        if not abstract:
            abstract = _clean_text(
                paper.get("text")
            )

        if not abstract:
            abstract = _clean_text(
                paper.get("content")
            )

        if not abstract:
            raise DocumentIngestionError(
                f"No searchable text found for paper: "
                f"{title or 'unknown'}"
            )

        paper_id = _clean_text(
            paper.get("paper_id")
            or paper.get("paperId")
            or paper.get("id")
        )

        doi = _clean_text(
            paper.get("doi")
        )

        url = _clean_text(
            paper.get("url")
        )

        source = (
            paper_id
            or doi
            or url
            or title
            or "literature_paper"
        )

        metadata: Dict[str, Any] = {
            "document_type": "literature_paper",
        }

        # Preserve useful literature metadata.
        for key in (
            "title",
            "paper_id",
            "paperId",
            "doi",
            "url",
            "year",
            "venue",
        ):
            value = paper.get(key)

            if value is not None:
                metadata[key] = value

        authors = paper.get("authors")

        if authors:

            if isinstance(authors, list):
                metadata["authors"] = ", ".join(
                    str(author)
                    for author in authors
                )

            else:
                metadata["authors"] = str(authors)

        text = (
            f"Title: {title}\n\n"
            f"Abstract:\n{abstract}"
        ).strip()

        document = LoadedDocument(
            source=source,
            text=text,
            metadata=metadata,
        )

        return self.ingest_document(
            document=document,
            replace_existing=replace_existing,
        )

    # ========================================================================
    # MULTIPLE PAPERS
    # ========================================================================

    def ingest_literature(
        self,
        papers: Iterable[Dict[str, Any]],
        replace_existing: bool = False,
    ) -> IngestionResult:
        """
        Ingest multiple literature papers.
        """

        summaries: List[DocumentIngestionSummary] = []

        for paper in papers:

            try:

                summary = self.ingest_literature_paper(
                    paper=paper,
                    replace_existing=replace_existing,
                )

            except Exception as exc:

                title = "unknown"

                if isinstance(paper, dict):
                    title = paper.get(
                        "title",
                        "unknown",
                    )

                summary = DocumentIngestionSummary(
                    document_id=_stable_document_id(
                        str(title)
                    ),
                    source=str(title),
                    success=False,
                    error=str(exc),
                )

            summaries.append(summary)

        successful = [
            item
            for item in summaries
            if item.success
        ]

        failed = [
            item
            for item in summaries
            if not item.success
        ]

        return IngestionResult(
            success=len(failed) == 0,
            documents_processed=len(successful),
            documents_failed=len(failed),
            chunks_created=sum(
                item.chunks_created
                for item in summaries
            ),
            chunks_indexed=sum(
                item.chunks_indexed
                for item in summaries
            ),
            document_ids=[
                item.document_id
                for item in successful
            ],
            failed_documents=[
                item.source
                for item in failed
            ],
            errors=[
                item.error
                for item in failed
                if item.error
            ],
            metadata={
                "ingestion_type": "literature",
                "papers_processed": len(summaries),
            },
        )


# ============================================================================
# SINGLETON
# ============================================================================

_default_ingestion_service: Optional[
    RAGIngestionService
] = None


def create_ingestion_service(
    chunk_size: int = RAG_CHUNK_SIZE,
    chunk_overlap: int = RAG_CHUNK_OVERLAP,
) -> RAGIngestionService:
    """
    Create a new ingestion service.
    """

    return RAGIngestionService(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )


def get_ingestion_service() -> RAGIngestionService:
    """
    Get the application-level ingestion service.
    """

    global _default_ingestion_service

    if _default_ingestion_service is None:
        _default_ingestion_service = (
            create_ingestion_service()
        )

    return _default_ingestion_service


# ============================================================================
# CONVENIENCE FUNCTIONS
# ============================================================================

def ingest_file(
    file_path: str | Path,
    replace_existing: bool = False,
) -> DocumentIngestionSummary:
    """Ingest one file."""

    return get_ingestion_service().ingest_file(
        file_path=file_path,
        replace_existing=replace_existing,
    )


def ingest_directory(
    directory: str | Path,
    recursive: bool = True,
    replace_existing: bool = False,
) -> IngestionResult:
    """Ingest a directory."""

    return get_ingestion_service().ingest_directory(
        directory=directory,
        recursive=recursive,
        replace_existing=replace_existing,
    )


def ingest_text(
    text: str,
    source: str = "manual_input",
    metadata: Optional[Dict[str, Any]] = None,
    replace_existing: bool = False,
) -> DocumentIngestionSummary:
    """Ingest raw text."""

    return get_ingestion_service().ingest_text(
        text=text,
        source=source,
        metadata=metadata,
        replace_existing=replace_existing,
    )


def ingest_literature(
    papers: Iterable[Dict[str, Any]],
    replace_existing: bool = False,
) -> IngestionResult:
    """Ingest literature papers."""

    return get_ingestion_service().ingest_literature(
        papers=papers,
        replace_existing=replace_existing,
    )


def ingestion_result_to_dict(
    result: IngestionResult,
) -> Dict[str, Any]:
    """Convert ingestion result to a dictionary."""

    return result.to_dict()


# ============================================================================
# PUBLIC API
# ============================================================================

__all__ = [
    "IngestionError",
    "IngestionConfigurationError",
    "DocumentIngestionError",
    "DocumentIngestionSummary",
    "IngestionResult",
    "RAGIngestionService",
    "normalize_document",
    "create_ingestion_service",
    "get_ingestion_service",
    "ingest_file",
    "ingest_directory",
    "ingest_text",
    "ingest_literature",
    "ingestion_result_to_dict",
]