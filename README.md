# ARDA — Autonomous Research & Development Agent

**A generalized, evidence-driven research orchestration framework that transforms a research topic into multi-provider scholarly retrieval, structured evidence synthesis, global and regional landscape mapping, clustered research-gap discovery, ranked candidate directions, conditional validation, and citation-backed A4 academic PDF reporting.**

---

## Overview

Standalone Large Language Model (LLM) prompting treats academic research as single-turn text generation, which frequently leads to unverified claims, fabricated citations, and shallow summaries. **ARDA** addresses this by wrapping Google Gemini inside a structured, stateful orchestration layer built on **FastAPI** and **LangGraph**. Gemini serves as the reasoning and synthesis engine, while ARDA manages external academic retrieval, Retrieval-Augmented Generation (RAG), shared typed state, programmatic citation traceability, persistence, and PDF compilation.

### Why ARDA Instead of Prompting an LLM Directly?
- **Live Bibliographic Grounding:** Queries four scholarly APIs (**OpenAlex**, **arXiv**, **Semantic Scholar**, and **Crossref**) in real time instead of relying on static model memory.
- **Zero Fabricated References:** Every retrieved paper is registered in a **Central Citation Registry** (`paper_001` → `[1]`) with real metadata (title, authors, year, venue, DOI, URL, PDF URL). Missing DOIs are explicitly marked `"DOI unavailable"`.
- **Stateful Seven-Agent Orchestration:** Decomposes research into dedicated stages (planning, retrieval, analysis, gap discovery, hypothesis formulation, validation, evaluation, and reporting) connected by a LangGraph state machine with bounded refinement.
- **Conditional Validation Integrity:** Executes AST-guarded Python experiments only when a suitable local dataset and non-synthetic protocol exist; otherwise generates a **Proposed Validation Methodology** without fabricating metrics.

---

## Core Capabilities

- **Dual Execution Modes:**
  - **Quick Search (Default):** Fast single-query retrieval across all four providers, early XML/JATS text sanitization, thematic cross-paper synthesis, clustered gaps, and a concise report/PDF.
  - **Deep Research (Toggle ON):** Multi-stage investigation with Gemini query planning (8–12 domain queries + 2–3 regional queries), staged corpus funnel, batched structured evidence extraction, Existing/Global/India landscape analysis, candidate direction generation, transparent heuristic ranking, hypothesis generation, and a comprehensive multi-section academic PDF.
- **Regional Comparative Analysis:** Evaluates India-specific literature alongside global research and explicitly discloses `"Insufficient India-specific evidence was retrieved to support a reliable conclusion"` when fewer than two regional papers are found.
- **Report Quality & Synthesis Safeguards:** Early JATS/XML/HTML stripping (`text_sanitizer.py`), decimal- and abbreviation-safe sentence splitting (preserving values like `0.7983` and `U.S.`), word-boundary domain method extraction, false-positive limitation filtering, and calibrated Evidence Support Confidence (`0.45–0.92`).
- **Persistence & Live Progress:** Persists runs in **SQLite** (`data/arda_runs.db`) across server restarts and streams live stage-by-stage progress to the web UI via `/api/research/{run_id}/status`.

---

## System Architecture & Workflow

```text
User / Web Frontend (HTML, CSS, Vanilla JS)
        │  POST /api/research (mode: quick | deep, run_async: true)
        ▼
FastAPI Backend (backend/app/main.py) ──► SQLite Persistence (data/arda_runs.db)
        │
        ▼
LangGraph Orchestrator (backend/app/graph.py) + Typed ResearchState
        │
        ├──► 1. Research Agent ──► Gemini Planning + OpenAlex / arXiv / Semantic Scholar / Crossref
        │                          └──► Deduplication, Ranking & Central Citation Registry
        ├──► 2. Analysis Agent ──► Sanitized Structured Evidence + Thematic Synthesis
        │                          └──► Existing, Global & India-Specific Landscapes
        ├──► 3. Gap Agent      ──► Clustered Evidence-Backed Gaps + 3–5 Ranked Candidates
        ├──► 4. Hypothesis Agent ► ChromaDB RAG + Research Question / Hypothesis
        ├──► 5. Experiment Agent ► Conditional AST-Guarded Execution OR Proposed Validation
        ├──► 6. Evaluation Agent ► Metric / Evidence Evaluation + Bounded Refinement Loop
        └──► 7. Report Agent   ──► Citation-Backed Markdown + ReportLab A4 Academic PDF
```

### The Seven Agents

| # | Agent | Module | Core Responsibilities & Key State Outputs |
|---:|---|---|---|
| 1 | **Research Agent** | `agents/research_agent.py` | Classifies inquiry, generates dynamic queries (Deep mode), retrieves & deduplicates papers across 4 providers, runs India fallback, builds `citation_registry` & `retrieval_stats`. |
| 2 | **Analysis Agent** | `agents/analysis_agent.py` | Normalizes evidence, extracts `structured_evidence` via Gemini, synthesizes `thematic_synthesis`, filters domain `common_methods`, and builds `landscape_analysis`, `global_research_landscape`, `india_research_landscape`, and `india_vs_global`. |
| 3 | **Gap Agent** | `agents/gap_agent.py` | Synthesizes 3–5 clustered `candidate_gaps` with calibrated confidence (`0.45–0.92`), generates `candidate_directions`, and computes weighted heuristic `candidate_ranking` to select `selected_candidate`. |
| 4 | **Hypothesis Agent** | `agents/hypothesis_agent.py` | Queries ChromaDB RAG (with graceful fallback) and formulates domain-appropriate `hypotheses` and `selected_hypothesis`. |
| 5 | **Experiment Agent** | `agents/experiment_agent.py` | Checks dataset availability and non-synthetic code; runs AST-guarded Python via `code_executor.py` (`validation_mode="executed"`) or records a proposed methodology (`validation_mode="proposed"`). |
| 6 | **Evaluation Agent** | `agents/evaluation_agent.py` | Evaluates executed metrics or evidence-grounded validation status (`evaluation`) and sets `refinement_required` within `max_iterations`. |
| 7 | **Report Agent** | `agents/report_agent.py` | Compiles Quick Search reports or delegates Deep Research to `academic_report_builder.py`, resolves `[paper_XXX]` citations to `[n]`, builds programmatic References, and renders A4 PDFs via `pdf_generator.py`. |

---

## Quick Search vs. Deep Research

| Dimension | Quick Search (Default) | Deep Research (Toggle ON) |
|---|---|---|
| **Query Strategy** | Single primary user query | 8–12 dynamic academic queries + 2–3 regional queries |
| **Literature Funnel** | Up to 12 ranked papers across 4 providers | Multi-query corpus funnel (up to 30–32 selected papers) |
| **Evidence Extraction** | Sanitized structured evidence + thematic synthesis | Batched deep structured extraction across up to 24 papers |
| **Landscape Analysis** | Corpus overview | Existing, Global, India-specific, and India vs. Global |
| **Gap & Candidate Analysis** | Up to 5 clustered evidence-backed gaps | Clustered gaps + 3–5 candidates + heuristic priority table |
| **Hypothesis & Validation** | Skipped for speed | Domain-adapted hypothesis + conditional AST experiment or proposed methodology |
| **Report & PDF** | Compact 12-section Markdown + A4 PDF | Comprehensive multi-section academic report + A4 PDF |

---

## Academic Literature Providers, RAG & Safety

### Multi-Provider Retrieval (`tools/literature_search.py`)
- **OpenAlex:** Broad scholarly catalog with inverted-index abstract reconstruction, open-access URLs, and citation counts (no key required).
- **arXiv:** Atom/XML preprint search with full abstracts, categories, and direct PDF links (no key required).
- **Crossref:** Authoritative DOI and publisher metadata (optional `CROSSREF_MAILTO` for polite pool).
- **Semantic Scholar:** Paper metadata and citation counts; unauthenticated HTTP `429` responses fast-fail immediately so OpenAlex, arXiv, and Crossref continue without stalling.

### RAG Subsystem (`backend/app/rag/`)
- **Chunking:** `RAG_CHUNK_SIZE = 1000` characters, `RAG_CHUNK_OVERLAP = 150` characters (`chunker.py`).
- **Embeddings:** Google Gemini `gemini-embedding-001` (`embeddings.py`).
- **Vector Store:** Local persistent **ChromaDB** (`vector_db/`, collection `arda_research_papers`).
- **Retrieval:** Top-`5` chunks (`RAG_TOP_K = 5`) above `RAG_SIMILARITY_THRESHOLD = 0.50` (`retriever.py`).

### Guarded Experiment Execution (`tools/code_executor.py`)
When computational validation is feasible, `code_executor.py` parses generated Python scripts via `ast.parse()` to block restricted imports and dangerous calls before executing in an isolated subprocess bounded by `EXPERIMENT_TIMEOUT` (`300s`). When no suitable local dataset exists, ARDA sets `validation_mode = "proposed"` and documents a validation methodology instead of running synthetic placeholders.

---

## REST API Reference (`backend/app/main.py`)

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/` | Basic service metadata and links |
| `GET` | `/api/health` | Liveness and configuration check |
| `GET` | `/api/status` | System configuration and active run count |
| `GET` | `/api/graph` | LangGraph node and edge topology |
| `GET` | `/api/research` | List runs from memory and SQLite |
| `POST` | `/api/research` | Start Quick or Deep Research (`mode`, `run_async`, `timeline`, `regional_focus`) |
| `GET` | `/api/research/{run_id}` | Retrieve full serialized `ResearchState` |
| `GET` | `/api/research/{run_id}/status` | Poll real-time progress, counts, and `progress_log` |
| `GET` | `/api/research/{run_id}/pdf` | Download generated A4 academic PDF |
| `GET` | `/api/research/{run_id}/summary` | Compact summary of a research run |
| `DELETE` | `/api/research/{run_id}` | Delete a run from memory and SQLite |

---

## Project Structure

```text
ARDA/
├── backend/
│   ├── requirements.txt
│   └── app/
│       ├── agents/
│       │   ├── research_agent.py
│       │   ├── analysis_agent.py
│       │   ├── gap_agent.py
│       │   ├── hypothesis_agent.py
│       │   ├── experiment_agent.py
│       │   ├── evaluation_agent.py
│       │   └── report_agent.py
│       ├── rag/
│       │   ├── chunker.py
│       │   ├── embeddings.py
│       │   ├── ingestion.py
│       │   ├── retriever.py
│       │   └── vector_store.py
│       ├── tools/
│       │   ├── literature_search.py
│       │   ├── text_sanitizer.py
│       │   ├── gemini_client.py
│       │   ├── citation_registry.py
│       │   ├── persistence.py
│       │   ├── code_executor.py
│       │   ├── document_loader.py
│       │   ├── evaluator.py
│       │   ├── academic_report_builder.py
│       │   └── pdf_generator.py
│       ├── config.py
│       ├── graph.py
│       ├── main.py
│       └── state.py
├── frontend/
│   ├── index.html
│   ├── css/style.css
│   └── js/ (app.js, research.js, files.js, pages.js, i18n.js)
├── tests/
│   └── test_report_quality.py
├── reports/                # Representative Quick & Deep sample outputs
├── experiments/
├── data/
├── .env.example
└── README.md
```

---

## Installation & Running Locally (Windows)

### Prerequisites
- Python 3.10+ (tested on Python 3.13)
- A Google Gemini API key
- Outbound HTTPS access to OpenAlex, arXiv, Crossref, Semantic Scholar, and Google Gemini APIs

### 1. Clone & Create Virtual Environment
```powershell
git clone https://github.com/ayushkumar2208/ARDA.git
cd ARDA
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt
```

### 2. Configure Environment Variables
```powershell
Copy-Item .env.example .env
```
Open `.env` and set `GOOGLE_API_KEY` to your Gemini API key. Never commit `.env` to version control.

### 3. Start the Backend Server
```powershell
.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --app-dir backend
```
- Backend API: `http://127.0.0.1:8000`
- Swagger UI Docs: `http://127.0.0.1:8000/docs`

### 4. Start the Frontend
```powershell
python -m http.server 5500 --directory frontend
```
Open `http://127.0.0.1:5500` in your browser. *(Opening `frontend/index.html` directly via `file://` is also supported as an alternative.)*

---

## Testing & Sample Runs

Run the automated report-quality regression suite:
```powershell
.venv\Scripts\python.exe -m unittest tests\test_report_quality.py -v
```

### Example Research Topics Tested
- **Tumor** (Deep Research & Quick Search)
- **EV Batteries** (Quick Search)
- **Chronic Kidney Disease** (Quick Search)
- **Solar Energy** (Quick Search)

*These runs demonstrate functional operation across unrelated research domains.*

---

## Verified Implementation Status

| Component | Status |
|---|---|
| FastAPI Backend | Implemented |
| LangGraph Seven-Agent Workflow | Implemented |
| Google Gemini (`gemini-flash-latest` + `gemini-2.5-flash-lite` fallback) | Implemented |
| OpenAlex & arXiv Retrieval | Implemented |
| Semantic Scholar Retrieval | Implemented (with HTTP 429 fast-fail) |
| Crossref Retrieval | Implemented |
| RAG / ChromaDB (`gemini-embedding-001`) | Implemented |
| Central Citation Registry | Implemented |
| SQLite Persistence (`data/arda_runs.db`) | Implemented |
| Quick Search & Deep Research Modes | Implemented |
| Conditional AST-Guarded Validation | Implemented |
| Synthesis-First Report & ReportLab A4 PDF | Implemented |
| Frontend Live `/status` Polling & PDF Download | Implemented |

---

## Project Evolution & Limitations

- **Project Evolution:** Earlier mid-semester planning explored an experimental custom small language model (*QUBERA*) and model routing; in the final implementation, this direction was deprioritized so development could focus on evidence-grounded research orchestration, citation traceability, multi-provider retrieval, and academic PDF quality.
- **Limitations:**
  - Dependence on external academic API availability and rate limits (e.g., unauthenticated Semantic Scholar HTTP 429s) as well as Gemini API quota.
  - External retrieval operates primarily on titles and abstracts unless full PDFs are uploaded to RAG.
  - Candidate priority scores and gap confidence values (`0.45–0.92`) are transparent heuristic prioritization aids, not calibrated statistical probabilities or proof of novelty.
  - Computational validation requires a suitable local dataset; otherwise ARDA outputs a proposed validation methodology.
  - Outputs on medical topics provide academic literature synthesis only and must not be interpreted as clinical or patient-specific medical advice.
