import os
from pathlib import Path

from dotenv import load_dotenv


# ============================================================
# PROJECT ROOT
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]


# ============================================================
# LOAD ENVIRONMENT VARIABLES
# ============================================================

ENV_FILE = BASE_DIR / ".env"

if ENV_FILE.exists():
    load_dotenv(ENV_FILE)
else:
    load_dotenv()


# ============================================================
# APPLICATION
# ============================================================

APP_NAME = os.getenv(
    "APP_NAME",
    "ARDA - Autonomous Research & Development Agent",
)

APP_VERSION = os.getenv(
    "APP_VERSION",
    "1.0.0",
)

APP_ENV = os.getenv(
    "APP_ENV",
    "development",
)

DEBUG = os.getenv(
    "DEBUG",
    "false",
).lower() in {"true", "1", "yes", "on"}


# ============================================================
# SERVER
# ============================================================

HOST = os.getenv(
    "HOST",
    "127.0.0.1",
)

PORT = int(
    os.getenv(
        "PORT",
        "8000",
    )
)

API_PREFIX = os.getenv(
    "API_PREFIX",
    "/api",
)


# ============================================================
# CORS
# ============================================================

CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "CORS_ORIGINS",
        "http://127.0.0.1:5500,http://localhost:5500,http://127.0.0.1:8000,http://localhost:8000,null",
    ).split(",")
    if origin.strip()
]


# ============================================================
# LLM
# ============================================================

LLM_PROVIDER = os.getenv(
    "LLM_PROVIDER",
    "google",
)

LLM_MODEL = os.getenv(
    "LLM_MODEL",
    "gemini-flash-latest",
)

GOOGLE_API_KEY = os.getenv(
    "GOOGLE_API_KEY",
    "",
)

LLM_TEMPERATURE = float(
    os.getenv(
        "LLM_TEMPERATURE",
        "0.2",
    )
)

LLM_MAX_OUTPUT_TOKENS = int(
    os.getenv(
        "LLM_MAX_OUTPUT_TOKENS",
        "4096",
    )
)


# ============================================================
# EMBEDDINGS
# ============================================================

EMBEDDING_PROVIDER = os.getenv(
    "EMBEDDING_PROVIDER",
    "google",
)

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "models/text-embedding-004",
)


# ============================================================
# RAG
# ============================================================

RAG_TOP_K = int(
    os.getenv(
        "RAG_TOP_K",
        "5",
    )
)

RAG_CHUNK_SIZE = int(
    os.getenv(
        "RAG_CHUNK_SIZE",
        "1000",
    )
)

RAG_CHUNK_OVERLAP = int(
    os.getenv(
        "RAG_CHUNK_OVERLAP",
        "150",
    )
)

RAG_SIMILARITY_THRESHOLD = float(
    os.getenv(
        "RAG_SIMILARITY_THRESHOLD",
        "0.50",
    )
)


# ============================================================
# VECTOR DATABASE
# ============================================================

VECTOR_DB_PROVIDER = os.getenv(
    "VECTOR_DB_PROVIDER",
    "chroma",
)

VECTOR_DB_DIR = BASE_DIR / "vector_db"

VECTOR_COLLECTION_NAME = os.getenv(
    "VECTOR_COLLECTION_NAME",
    "arda_research_papers",
)


# ============================================================
# DATA DIRECTORIES
# ============================================================

DATA_DIR = BASE_DIR / "data"

PAPERS_DIR = DATA_DIR / "papers"

RAW_DATA_DIR = DATA_DIR / "raw"

PROCESSED_DATA_DIR = DATA_DIR / "processed"


# ============================================================
# EXPERIMENT DIRECTORIES
# ============================================================

EXPERIMENTS_DIR = BASE_DIR / "experiments"

EXPERIMENT_RUNS_DIR = EXPERIMENTS_DIR / "runs"


# ============================================================
# REPORT DIRECTORIES
# ============================================================

REPORTS_DIR = BASE_DIR / "reports"


# ============================================================
# LITERATURE SEARCH
# ============================================================

LITERATURE_SEARCH_MODE = os.getenv(
    "LITERATURE_SEARCH_MODE",
    "hybrid",
)

MAX_LITERATURE_RESULTS = int(
    os.getenv(
        "MAX_LITERATURE_RESULTS",
        "20",
    )
)

SEMANTIC_SCHOLAR_API_KEY = os.getenv(
    "SEMANTIC_SCHOLAR_API_KEY",
    "",
)

CROSSREF_MAILTO = os.getenv(
    "CROSSREF_MAILTO",
    "",
)


# ============================================================
# EXPERIMENT EXECUTION
# ============================================================

ENABLE_EXPERIMENT_EXECUTION = (
    os.getenv(
        "ENABLE_EXPERIMENT_EXECUTION",
        "true",
    ).lower()
    in {"true", "1", "yes", "on"}
)

EXPERIMENT_TIMEOUT = int(
    os.getenv(
        "EXPERIMENT_TIMEOUT",
        "300",
    )
)

MAX_RESEARCH_ITERATIONS = int(
    os.getenv(
        "MAX_RESEARCH_ITERATIONS",
        "3",
    )
)


# ============================================================
# REPORT CONFIGURATION
# ============================================================

REPORT_FORMAT = os.getenv(
    "REPORT_FORMAT",
    "markdown",
)


# ============================================================
# LOGGING
# ============================================================

LOG_LEVEL = os.getenv(
    "LOG_LEVEL",
    "INFO",
).upper()


# ============================================================
# SECURITY
# ============================================================

SECRET_KEY = os.getenv(
    "SECRET_KEY",
    "",
)


# ============================================================
# LEGACY COMPATIBILITY
# ============================================================

# Existing ARDA modules can continue using API_KEY.
API_KEY = GOOGLE_API_KEY


# ============================================================
# CREATE REQUIRED DIRECTORIES
# ============================================================

REQUIRED_DIRECTORIES = [
    DATA_DIR,
    PAPERS_DIR,
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    VECTOR_DB_DIR,
    EXPERIMENTS_DIR,
    EXPERIMENT_RUNS_DIR,
    REPORTS_DIR,
]


for directory in REQUIRED_DIRECTORIES:
    directory.mkdir(
        parents=True,
        exist_ok=True,
    )