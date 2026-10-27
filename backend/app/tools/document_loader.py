from __future__ import annotations

import hashlib
import logging
import mimetypes
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

logger = logging.getLogger(__name__)


# ============================================================
# CONSTANTS
# ============================================================

SUPPORTED_EXTENSIONS = {
    ".txt",
    ".md",
    ".markdown",
    ".pdf",
    ".docx",
    ".csv",
    ".json",
}

DEFAULT_ENCODING = "utf-8"

MAX_DOCUMENT_SIZE = 50 * 1024 * 1024  # 50 MB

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
class LoadedDocument:
    """
    Normalized document representation used by the RAG pipeline.
    """

    document_id: str
    source: str
    filename: str
    file_type: str
    content: str
    metadata: dict[str, Any]

    @property
    def character_count(self) -> int:
        return len(self.content)

    @property
    def word_count(self) -> int:
        return len(
            self.content.split()
        )


# ============================================================
# EXCEPTIONS
# ============================================================


class DocumentLoaderError(Exception):
    """Base document loading error."""


class UnsupportedDocumentTypeError(
    DocumentLoaderError
):
    """Raised when a file type is not supported."""


class DocumentTooLargeError(
    DocumentLoaderError
):
    """Raised when a document exceeds the configured size limit."""


class EmptyDocumentError(
    DocumentLoaderError
):
    """Raised when a document contains no usable text."""


# ============================================================
# TEXT NORMALIZATION
# ============================================================


def normalize_text(
    text: str,
) -> str:
    """
    Normalize extracted text while preserving meaningful
    paragraph and line structure.
    """

    if not text:
        return ""

    # Normalize line endings.
    text = text.replace(
        "\r\n",
        "\n",
    )

    text = text.replace(
        "\r",
        "\n",
    )

    # Remove null characters.
    text = text.replace(
        "\x00",
        "",
    )

    # Normalize horizontal whitespace.
    text = WHITESPACE_PATTERN.sub(
        " ",
        text,
    )

    # Remove trailing whitespace.
    text = "\n".join(
        line.rstrip()
        for line in text.splitlines()
    )

    # Prevent excessive blank lines.
    text = MULTI_NEWLINE_PATTERN.sub(
        "\n\n",
        text,
    )

    return text.strip()


# ============================================================
# DOCUMENT IDENTIFICATION
# ============================================================


def _calculate_document_id(
    path: Path,
) -> str:
    """
    Generate a stable document identifier based on the absolute
    path, file size and modification timestamp.

    The identifier changes when the source file changes.
    """

    try:
        stat = path.stat()

        identity = (
            f"{path.resolve()}|"
            f"{stat.st_size}|"
            f"{stat.st_mtime_ns}"
        )

    except OSError:
        identity = str(
            path.resolve()
        )

    return hashlib.sha256(
        identity.encode("utf-8")
    ).hexdigest()[:32]


def _calculate_content_hash(
    content: str,
) -> str:
    return hashlib.sha256(
        content.encode("utf-8")
    ).hexdigest()


# ============================================================
# FILE VALIDATION
# ============================================================


def validate_document_path(
    path: str | Path,
) -> Path:

    document_path = Path(path).expanduser()

    if not document_path.exists():
        raise DocumentLoaderError(
            f"Document does not exist: {document_path}"
        )

    if not document_path.is_file():
        raise DocumentLoaderError(
            f"Document path is not a file: {document_path}"
        )

    try:
        size = document_path.stat().st_size
    except OSError as exc:
        raise DocumentLoaderError(
            f"Could not inspect document: {exc}"
        ) from exc

    if size > MAX_DOCUMENT_SIZE:
        raise DocumentTooLargeError(
            f"Document exceeds the maximum supported size "
            f"of {MAX_DOCUMENT_SIZE / (1024 * 1024):.1f} MB."
        )

    extension = document_path.suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise UnsupportedDocumentTypeError(
            f"Unsupported document type: {extension or '[none]'}"
        )

    return document_path


# ============================================================
# TEXT FILE LOADING
# ============================================================


def _read_text_file(
    path: Path,
) -> str:

    try:
        return path.read_text(
            encoding=DEFAULT_ENCODING,
            errors="replace",
        )

    except OSError as exc:
        raise DocumentLoaderError(
            f"Could not read text file '{path}': {exc}"
        ) from exc


# ============================================================
# PDF LOADING
# ============================================================


def _read_pdf_file(
    path: Path,
) -> str:

    try:
        from pypdf import PdfReader # type: ignore
    except ImportError as exc:
        raise DocumentLoaderError(
            "PDF support requires the 'pypdf' package."
        ) from exc

    try:
        reader = PdfReader(
            str(path)
        )

    except Exception as exc:
        raise DocumentLoaderError(
            f"Could not open PDF '{path}': {exc}"
        ) from exc

    pages: list[str] = []

    for page_number, page in enumerate(
        reader.pages,
        start=1,
    ):
        try:
            text = page.extract_text() or ""

        except Exception as exc:
            logger.warning(
                "Failed to extract PDF page %s from %s: %s",
                page_number,
                path,
                exc,
            )

            text = ""

        text = normalize_text(
            text
        )

        if text:
            pages.append(
                f"[Page {page_number}]\n{text}"
            )

    return "\n\n".join(
        pages
    )


# ============================================================
# DOCX LOADING
# ============================================================


def _read_docx_file(
    path: Path,
) -> str:

    try:
        from docx import Document # type: ignore
    except ImportError as exc:
        raise DocumentLoaderError(
            "DOCX support requires the 'python-docx' package."
        ) from exc

    try:
        document = Document(
            str(path)
        )

    except Exception as exc:
        raise DocumentLoaderError(
            f"Could not open DOCX '{path}': {exc}"
        ) from exc

    paragraphs: list[str] = []

    for paragraph in document.paragraphs:
        text = normalize_text(
            paragraph.text
        )

        if text:
            paragraphs.append(
                text
            )

    # Include table content because research documents often
    # contain important experimental results in tables.
    tables: list[str] = []

    for table_index, table in enumerate(
        document.tables,
        start=1,
    ):
        rows: list[str] = []

        for row in table.rows:
            cells = [
                normalize_text(
                    cell.text
                )
                for cell in row.cells
            ]

            cells = [
                cell
                for cell in cells
                if cell
            ]

            if cells:
                rows.append(
                    " | ".join(cells)
                )

        if rows:
            tables.append(
                f"[Table {table_index}]\n"
                + "\n".join(rows)
            )

    sections = []

    if paragraphs:
        sections.append(
            "\n\n".join(paragraphs)
        )

    if tables:
        sections.append(
            "\n\n".join(tables)
        )

    return "\n\n".join(
        sections
    )


# ============================================================
# CSV LOADING
# ============================================================


def _read_csv_file(
    path: Path,
) -> str:

    try:
        import csv

        with path.open(
            "r",
            encoding=DEFAULT_ENCODING,
            errors="replace",
            newline="",
        ) as file:
            reader = csv.reader(file)

            rows: list[str] = []

            for row in reader:
                cleaned = [
                    normalize_text(
                        str(cell)
                    )
                    for cell in row
                ]

                rows.append(
                    " | ".join(cleaned)
                )

        return "\n".join(
            rows
        )

    except OSError as exc:
        raise DocumentLoaderError(
            f"Could not read CSV '{path}': {exc}"
        ) from exc


# ============================================================
# JSON LOADING
# ============================================================


def _read_json_file(
    path: Path,
) -> str:

    try:
        import json

        raw = path.read_text(
            encoding=DEFAULT_ENCODING,
            errors="replace",
        )

        data = json.loads(
            raw
        )

    except json.JSONDecodeError as exc:
        raise DocumentLoaderError(
            f"Invalid JSON document '{path}': {exc}"
        ) from exc

    except OSError as exc:
        raise DocumentLoaderError(
            f"Could not read JSON '{path}': {exc}"
        ) from exc

    return _json_to_searchable_text(
        data
    )


def _json_to_searchable_text(
    value: Any,
    prefix: str = "",
) -> str:

    lines: list[str] = []

    if isinstance(
        value,
        dict,
    ):
        for key, item in value.items():

            current_prefix = (
                f"{prefix}.{key}"
                if prefix
                else str(key)
            )

            nested = _json_to_searchable_text(
                item,
                current_prefix,
            )

            if nested:
                lines.append(
                    nested
                )

    elif isinstance(
        value,
        list,
    ):
        for index, item in enumerate(
            value
        ):
            current_prefix = (
                f"{prefix}[{index}]"
                if prefix
                else f"[{index}]"
            )

            nested = _json_to_searchable_text(
                item,
                current_prefix,
            )

            if nested:
                lines.append(
                    nested
                )

    else:
        if prefix:
            lines.append(
                f"{prefix}: {value}"
            )
        else:
            lines.append(
                str(value)
            )

    return "\n".join(
        lines
    )


# ============================================================
# FORMAT DISPATCH
# ============================================================


def _extract_content(
    path: Path,
) -> str:

    extension = path.suffix.lower()

    if extension in {
        ".txt",
        ".md",
        ".markdown",
    }:
        return _read_text_file(
            path
        )

    if extension == ".pdf":
        return _read_pdf_file(
            path
        )

    if extension == ".docx":
        return _read_docx_file(
            path
        )

    if extension == ".csv":
        return _read_csv_file(
            path
        )

    if extension == ".json":
        return _read_json_file(
            path
        )

    raise UnsupportedDocumentTypeError(
        f"Unsupported document type: {extension}"
    )


# ============================================================
# DOCUMENT METADATA
# ============================================================


def _build_metadata(
    path: Path,
    content: str,
) -> dict[str, Any]:

    try:
        stat = path.stat()

        file_size = stat.st_size
        modified_at = datetime.fromtimestamp(
            stat.st_mtime,
            tz=timezone.utc,
        ).isoformat()

    except OSError:
        file_size = None
        modified_at = None

    mime_type, _ = mimetypes.guess_type(
        str(path)
    )

    return {
        "filename": path.name,
        "source": str(
            path.resolve()
        ),
        "extension": path.suffix.lower(),
        "mime_type": mime_type,
        "file_size_bytes": file_size,
        "modified_at": modified_at,
        "character_count": len(
            content
        ),
        "word_count": len(
            content.split()
        ),
        "content_hash": _calculate_content_hash(
            content
        ),
    }


# ============================================================
# SINGLE DOCUMENT LOADING
# ============================================================


def load_document(
    path: str | Path,
) -> LoadedDocument:

    document_path = validate_document_path(
        path
    )

    logger.info(
        "Loading document: %s",
        document_path,
    )

    raw_content = _extract_content(
        document_path
    )

    content = normalize_text(
        raw_content
    )

    if not content:
        raise EmptyDocumentError(
            f"Document contains no extractable text: "
            f"{document_path}"
        )

    document_id = _calculate_document_id(
        document_path
    )

    metadata = _build_metadata(
        document_path,
        content,
    )

    metadata[
        "document_id"
    ] = document_id

    metadata[
        "loader"
    ] = "arda_document_loader"

    return LoadedDocument(
        document_id=document_id,
        source=str(
            document_path.resolve()
        ),
        filename=document_path.name,
        file_type=document_path.suffix.lower(),
        content=content,
        metadata=metadata,
    )


# ============================================================
# MULTIPLE DOCUMENT LOADING
# ============================================================


def load_documents(
    paths: Iterable[str | Path],
    *,
    skip_errors: bool = False,
) -> list[LoadedDocument]:

    documents: list[LoadedDocument] = []

    for path in paths:

        try:
            document = load_document(
                path
            )

            documents.append(
                document
            )

        except DocumentLoaderError as exc:

            if not skip_errors:
                raise

            logger.warning(
                "Skipping document '%s': %s",
                path,
                exc,
            )

    return documents


# ============================================================
# DIRECTORY LOADING
# ============================================================


def discover_documents(
    directory: str | Path,
    *,
    recursive: bool = True,
) -> list[Path]:

    directory_path = Path(
        directory
    ).expanduser()

    if not directory_path.exists():
        raise DocumentLoaderError(
            f"Directory does not exist: "
            f"{directory_path}"
        )

    if not directory_path.is_dir():
        raise DocumentLoaderError(
            f"Path is not a directory: "
            f"{directory_path}"
        )

    if recursive:
        candidates = directory_path.rglob(
            "*"
        )
    else:
        candidates = directory_path.glob(
            "*"
        )

    documents = [
        path
        for path in candidates
        if (
            path.is_file()
            and path.suffix.lower()
            in SUPPORTED_EXTENSIONS
        )
    ]

    return sorted(
        documents,
        key=lambda path: str(path).lower(),
    )


def load_directory(
    directory: str | Path,
    *,
    recursive: bool = True,
    skip_errors: bool = True,
) -> list[LoadedDocument]:

    paths = discover_documents(
        directory,
        recursive=recursive,
    )

    return load_documents(
        paths,
        skip_errors=skip_errors,
    )


# ============================================================
# PAPER-SPECIFIC HELPERS
# ============================================================


def load_research_paper(
    path: str | Path,
) -> LoadedDocument:
    """
    Load a research paper using the same normalized document
    interface as other RAG documents.
    """

    document = load_document(
        path
    )

    document.metadata[
        "document_type"
    ] = "research_paper"

    return document


def load_research_papers(
    directory: str | Path,
    *,
    recursive: bool = True,
    skip_errors: bool = True,
) -> list[LoadedDocument]:

    documents = load_directory(
        directory,
        recursive=recursive,
        skip_errors=skip_errors,
    )

    for document in documents:
        document.metadata[
            "document_type"
        ] = "research_paper"

    return documents


# ============================================================
# SERIALIZATION
# ============================================================


def document_to_dict(
    document: LoadedDocument,
) -> dict[str, Any]:

    return {
        "document_id": document.document_id,
        "source": document.source,
        "filename": document.filename,
        "file_type": document.file_type,
        "content": document.content,
        "metadata": document.metadata,
    }


# ============================================================
# PUBLIC EXPORTS
# ============================================================


__all__ = [
    "LoadedDocument",
    "DocumentLoaderError",
    "UnsupportedDocumentTypeError",
    "DocumentTooLargeError",
    "EmptyDocumentError",
    "SUPPORTED_EXTENSIONS",
    "normalize_text",
    "validate_document_path",
    "load_document",
    "load_documents",
    "discover_documents",
    "load_directory",
    "load_research_paper",
    "load_research_papers",
    "document_to_dict",
]