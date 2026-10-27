from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from ..config import RAG_CHUNK_OVERLAP, RAG_CHUNK_SIZE
from ..tools.document_loader import LoadedDocument


logger = logging.getLogger(__name__)


# ============================================================
# CONSTANTS
# ============================================================

DEFAULT_CHUNK_SIZE = RAG_CHUNK_SIZE
DEFAULT_CHUNK_OVERLAP = RAG_CHUNK_OVERLAP

MIN_CHUNK_SIZE = 100
MAX_CHUNK_SIZE = 100_000

MIN_CHUNK_OVERLAP = 0

# Sentence boundary pattern.
SENTENCE_BOUNDARY_PATTERN = re.compile(
    r"(?<=[.!?])\s+"
)

# Paragraph boundary.
PARAGRAPH_BOUNDARY_PATTERN = re.compile(
    r"\n\s*\n+"
)

# Whitespace normalization.
WHITESPACE_PATTERN = re.compile(
    r"[ \t]+"
)

MULTI_NEWLINE_PATTERN = re.compile(
    r"\n{3,}"
)


# ============================================================
# DATA STRUCTURES
# ============================================================


@dataclass(slots=True)
class DocumentChunk:
    """
    A searchable unit produced from a loaded document.
    """

    chunk_id: str
    document_id: str
    text: str
    chunk_index: int
    start_char: int
    end_char: int
    metadata: dict[str, Any] = field(
        default_factory=dict
    )

    @property
    def character_count(self) -> int:
        return len(self.text)

    @property
    def word_count(self) -> int:
        return len(self.text.split())


# ============================================================
# EXCEPTIONS
# ============================================================


class ChunkingError(Exception):
    """Base exception for chunking errors."""


class InvalidChunkConfigurationError(
    ChunkingError
):
    """Raised when chunk configuration is invalid."""


class EmptyChunkError(
    ChunkingError
):
    """Raised when a document produces no usable chunks."""


# ============================================================
# TEXT NORMALIZATION
# ============================================================


def normalize_chunk_text(
    text: str,
) -> str:
    """
    Normalize text before chunking while preserving paragraph
    boundaries.
    """

    if not text:
        return ""

    text = text.replace(
        "\r\n",
        "\n",
    )

    text = text.replace(
        "\r",
        "\n",
    )

    text = text.replace(
        "\x00",
        "",
    )

    text = WHITESPACE_PATTERN.sub(
        " ",
        text,
    )

    text = MULTI_NEWLINE_PATTERN.sub(
        "\n\n",
        text,
    )

    return text.strip()


# ============================================================
# CONFIGURATION
# ============================================================


def _validate_configuration(
    chunk_size: int,
    chunk_overlap: int,
) -> None:

    if chunk_size < MIN_CHUNK_SIZE:
        raise InvalidChunkConfigurationError(
            f"chunk_size must be at least "
            f"{MIN_CHUNK_SIZE}."
        )

    if chunk_size > MAX_CHUNK_SIZE:
        raise InvalidChunkConfigurationError(
            f"chunk_size cannot exceed "
            f"{MAX_CHUNK_SIZE}."
        )

    if chunk_overlap < MIN_CHUNK_OVERLAP:
        raise InvalidChunkConfigurationError(
            "chunk_overlap cannot be negative."
        )

    if chunk_overlap >= chunk_size:
        raise InvalidChunkConfigurationError(
            "chunk_overlap must be smaller than chunk_size."
        )


# ============================================================
# IDENTIFIERS
# ============================================================


def _build_chunk_id(
    document_id: str,
    chunk_index: int,
    text: str,
) -> str:

    raw = (
        f"{document_id}|"
        f"{chunk_index}|"
        f"{text}"
    )

    digest = hashlib.sha256(
        raw.encode("utf-8")
    ).hexdigest()

    return digest[:32]


# ============================================================
# SENTENCE SPLITTING
# ============================================================


def _split_sentences(
    text: str,
) -> list[str]:

    text = text.strip()

    if not text:
        return []

    sentences = (
        SENTENCE_BOUNDARY_PATTERN.split(
            text
        )
    )

    return [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ]


# ============================================================
# PARAGRAPH SPLITTING
# ============================================================


def _split_paragraphs(
    text: str,
) -> list[str]:

    text = text.strip()

    if not text:
        return []

    paragraphs = (
        PARAGRAPH_BOUNDARY_PATTERN.split(
            text
        )
    )

    return [
        paragraph.strip()
        for paragraph in paragraphs
        if paragraph.strip()
    ]


# ============================================================
# LONG TEXT SPLITTING
# ============================================================


def _split_long_text(
    text: str,
    chunk_size: int,
) -> list[str]:
    """
    Split a paragraph that is larger than the target chunk size.

    Preference:
        1. sentence boundaries
        2. whitespace boundaries
        3. hard character boundary
    """

    text = text.strip()

    if len(text) <= chunk_size:
        return [text]

    sentences = _split_sentences(
        text
    )

    if len(sentences) <= 1:
        return _hard_split_text(
            text,
            chunk_size,
        )

    pieces: list[str] = []
    current = ""

    for sentence in sentences:

        if not current:
            current = sentence
            continue

        candidate = (
            current
            + " "
            + sentence
        )

        if len(candidate) <= chunk_size:
            current = candidate
            continue

        pieces.append(
            current.strip()
        )

        current = sentence

    if current.strip():
        pieces.append(
            current.strip()
        )

    # A single sentence may still be larger than the
    # configured chunk size.
    final_pieces: list[str] = []

    for piece in pieces:

        if len(piece) <= chunk_size:
            final_pieces.append(
                piece
            )
        else:
            final_pieces.extend(
                _hard_split_text(
                    piece,
                    chunk_size,
                )
            )

    return final_pieces


def _hard_split_text(
    text: str,
    chunk_size: int,
) -> list[str]:

    pieces: list[str] = []

    start = 0
    text_length = len(text)

    while start < text_length:

        end = min(
            start + chunk_size,
            text_length,
        )

        if end < text_length:

            whitespace_position = (
                text.rfind(
                    " ",
                    start,
                    end,
                )
            )

            if (
                whitespace_position
                > start
            ):
                end = whitespace_position

        piece = text[
            start:end
        ].strip()

        if piece:
            pieces.append(
                piece
            )

        if end >= text_length:
            break

        start = end

    return pieces


# ============================================================
# OVERLAP GENERATION
# ============================================================


def _build_overlap_text(
    previous_chunks: Sequence[str],
    overlap_size: int,
) -> str:
    """
    Take the tail of previous chunks to preserve local context
    across chunk boundaries.
    """

    if overlap_size <= 0:
        return ""

    if not previous_chunks:
        return ""

    collected: list[str] = []
    collected_length = 0

    for chunk in reversed(
        previous_chunks
    ):

        if not chunk:
            continue

        if (
            collected_length
            + len(chunk)
            <= overlap_size
        ):
            collected.insert(
                0,
                chunk,
            )

            collected_length += (
                len(chunk)
            )

            continue

        remaining = (
            overlap_size
            - collected_length
        )

        if remaining > 0:

            tail = chunk[
                -remaining:
            ].strip()

            if tail:
                collected.insert(
                    0,
                    tail,
                )

        break

    return " ".join(
        collected
    ).strip()


# ============================================================
# CHUNK GROUPING
# ============================================================


def _group_text_into_chunks(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[str]:

    paragraphs = _split_paragraphs(
        text
    )

    if not paragraphs:
        return []

    # First turn paragraphs into pieces that are individually
    # small enough to participate in chunk grouping.
    pieces: list[str] = []

    for paragraph in paragraphs:

        if len(paragraph) <= chunk_size:
            pieces.append(
                paragraph
            )
        else:
            pieces.extend(
                _split_long_text(
                    paragraph,
                    chunk_size,
                )
            )

    if not pieces:
        return []

    chunks: list[str] = []

    current_parts: list[str] = []
    current_length = 0

    for piece in pieces:

        piece = piece.strip()

        if not piece:
            continue

        separator_length = (
            2
            if current_parts
            else 0
        )

        candidate_length = (
            current_length
            + separator_length
            + len(piece)
        )

        if (
            current_parts
            and candidate_length
            > chunk_size
        ):
            chunk_text = "\n\n".join(
                current_parts
            ).strip()

            if chunk_text:
                chunks.append(
                    chunk_text
                )

            overlap_text = (
                _build_overlap_text(
                    current_parts,
                    chunk_overlap,
                )
            )

            if overlap_text:
                current_parts = [
                    overlap_text
                ]

                current_length = len(
                    overlap_text
                )
            else:
                current_parts = []
                current_length = 0

        if current_parts:
            current_parts.append(
                piece
            )

            current_length += (
                2 + len(piece)
            )

        else:
            current_parts = [
                piece
            ]

            current_length = len(
                piece
            )

    if current_parts:
        chunk_text = "\n\n".join(
            current_parts
        ).strip()

        if chunk_text:
            chunks.append(
                chunk_text
            )

    return chunks


# ============================================================
# CHARACTER OFFSET TRACKING
# ============================================================


def _find_chunk_offsets(
    original_text: str,
    chunks: Sequence[str],
) -> list[tuple[int, int]]:

    offsets: list[
        tuple[int, int]
    ] = []

    search_start = 0

    for chunk in chunks:

        normalized_chunk = chunk.strip()

        if not normalized_chunk:
            offsets.append(
                (
                    search_start,
                    search_start,
                )
            )
            continue

        position = original_text.find(
            normalized_chunk,
            search_start,
        )

        if position == -1:
            # Overlap normalization can cause the exact chunk
            # string to differ from the original document.
            # Fall back to the current search position.
            position = search_start

        end_position = (
            position
            + len(normalized_chunk)
        )

        offsets.append(
            (
                position,
                end_position,
            )
        )

        search_start = min(
            end_position,
            len(original_text),
        )

    return offsets


# ============================================================
# DOCUMENT CHUNKING
# ============================================================


def chunk_document(
    document: LoadedDocument,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[DocumentChunk]:

    _validate_configuration(
        chunk_size,
        chunk_overlap,
    )

    if not document.content.strip():
        raise EmptyChunkError(
            f"Document '{document.document_id}' "
            "contains no text to chunk."
        )

    normalized_content = (
        normalize_chunk_text(
            document.content
        )
    )

    if not normalized_content:
        raise EmptyChunkError(
            f"Document '{document.document_id}' "
            "contains no usable text."
        )

    raw_chunks = _group_text_into_chunks(
        normalized_content,
        chunk_size,
        chunk_overlap,
    )

    if not raw_chunks:
        raise EmptyChunkError(
            f"Document '{document.document_id}' "
            "produced no chunks."
        )

    offsets = _find_chunk_offsets(
        normalized_content,
        raw_chunks,
    )

    chunks: list[DocumentChunk] = []

    for index, (
        chunk_text,
        offsets_pair,
    ) in enumerate(
        zip(
            raw_chunks,
            offsets,
        )
    ):

        start_char, end_char = (
            offsets_pair
        )

        chunk_id = _build_chunk_id(
            document.document_id,
            index,
            chunk_text,
        )

        metadata = dict(
            document.metadata
        )

        metadata.update(
            {
                "document_id": document.document_id,
                "chunk_id": chunk_id,
                "chunk_index": index,
                "start_char": start_char,
                "end_char": end_char,
                "chunk_size": chunk_size,
                "chunk_overlap": chunk_overlap,
                "character_count": len(
                    chunk_text
                ),
                "word_count": len(
                    chunk_text.split()
                ),
            }
        )

        chunks.append(
            DocumentChunk(
                chunk_id=chunk_id,
                document_id=document.document_id,
                text=chunk_text,
                chunk_index=index,
                start_char=start_char,
                end_char=end_char,
                metadata=metadata,
            )
        )

    logger.info(
        "Chunked document %s into %d chunks.",
        document.document_id,
        len(chunks),
    )

    return chunks


# ============================================================
# BATCH CHUNKING
# ============================================================


def chunk_documents(
    documents: Iterable[LoadedDocument],
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[DocumentChunk]:

    _validate_configuration(
        chunk_size,
        chunk_overlap,
    )

    all_chunks: list[DocumentChunk] = []

    for document in documents:

        chunks = chunk_document(
            document,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        all_chunks.extend(
            chunks
        )

    return all_chunks


# ============================================================
# STRING-LEVEL CHUNKING
# ============================================================


def chunk_text(
    text: str,
    *,
    document_id: str = "document",
    metadata: dict[str, Any] | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[DocumentChunk]:

    normalized = normalize_chunk_text(
        text
    )

    if not normalized:
        raise EmptyChunkError(
            "Cannot chunk empty text."
        )

    raw_chunks = _group_text_into_chunks(
        normalized,
        chunk_size,
        chunk_overlap,
    )

    offsets = _find_chunk_offsets(
        normalized,
        raw_chunks,
    )

    base_metadata = dict(
        metadata or {}
    )

    chunks: list[DocumentChunk] = []

    for index, (
        chunk,
        offset,
    ) in enumerate(
        zip(
            raw_chunks,
            offsets,
        )
    ):

        start_char, end_char = offset

        chunk_id = _build_chunk_id(
            document_id,
            index,
            chunk,
        )

        chunk_metadata = dict(
            base_metadata
        )

        chunk_metadata.update(
            {
                "document_id": document_id,
                "chunk_id": chunk_id,
                "chunk_index": index,
                "start_char": start_char,
                "end_char": end_char,
                "chunk_size": chunk_size,
                "chunk_overlap": chunk_overlap,
                "character_count": len(
                    chunk
                ),
                "word_count": len(
                    chunk.split()
                ),
            }
        )

        chunks.append(
            DocumentChunk(
                chunk_id=chunk_id,
                document_id=document_id,
                text=chunk,
                chunk_index=index,
                start_char=start_char,
                end_char=end_char,
                metadata=chunk_metadata,
            )
        )

    return chunks


# ============================================================
# CHUNK SERIALIZATION
# ============================================================


def chunk_to_dict(
    chunk: DocumentChunk,
) -> dict[str, Any]:

    return {
        "chunk_id": chunk.chunk_id,
        "document_id": chunk.document_id,
        "text": chunk.text,
        "chunk_index": chunk.chunk_index,
        "start_char": chunk.start_char,
        "end_char": chunk.end_char,
        "metadata": chunk.metadata,
    }


def chunks_to_dicts(
    chunks: Iterable[DocumentChunk],
) -> list[dict[str, Any]]:

    return [
        chunk_to_dict(chunk)
        for chunk in chunks
    ]


# ============================================================
# CHUNK STATISTICS
# ============================================================


def get_chunk_statistics(
    chunks: Sequence[DocumentChunk],
) -> dict[str, Any]:

    if not chunks:
        return {
            "chunk_count": 0,
            "total_characters": 0,
            "total_words": 0,
            "average_characters": 0.0,
            "average_words": 0.0,
            "minimum_characters": 0,
            "maximum_characters": 0,
        }

    character_counts = [
        chunk.character_count
        for chunk in chunks
    ]

    word_counts = [
        chunk.word_count
        for chunk in chunks
    ]

    return {
        "chunk_count": len(
            chunks
        ),
        "total_characters": sum(
            character_counts
        ),
        "total_words": sum(
            word_counts
        ),
        "average_characters": round(
            sum(character_counts)
            / len(character_counts),
            2,
        ),
        "average_words": round(
            sum(word_counts)
            / len(word_counts),
            2,
        ),
        "minimum_characters": min(
            character_counts
        ),
        "maximum_characters": max(
            character_counts
        ),
    }


# ============================================================
# PUBLIC EXPORTS
# ============================================================


__all__ = [
    "DocumentChunk",
    "ChunkingError",
    "InvalidChunkConfigurationError",
    "EmptyChunkError",
    "normalize_chunk_text",
    "chunk_document",
    "chunk_documents",
    "chunk_text",
    "chunk_to_dict",
    "chunks_to_dicts",
    "get_chunk_statistics",
]