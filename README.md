# ARDA — Autonomous Research & Development Agent

**An evidence-driven research orchestration framework that transforms a research topic into scholarly retrieval, evidence synthesis, research-gap analysis, candidate research directions, validation planning, and citation-backed academic reporting.**

Google Gemini provides the language reasoning and synthesis layer inside ARDA, while ARDA contributes the orchestration architecture around the model: dynamic research planning, multi-provider academic retrieval, Retrieval-Augmented Generation (RAG), shared typed state, central citation traceability, conditional validation, SQLite persistence, and academic PDF export.

---

## Key Features

- **Dual Research Modes:** Fast **Quick Search** (default) for rapid paper discovery and synthesis, and multi-stage **Deep Research** for full autonomous investigation.
- **Multi-Provider Academic Retrieval:** Queries **OpenAlex**, **arXiv**, **Semantic Scholar** (with HTTP 429 fast-fail handling), and **Crossref**, followed by DOI/title deduplication, metadata merging, timeline filtering, and relevance ranking.
- **Dynamic Research Planning:** In Deep Research mode, Gemini classifies the inquiry and generates 8–12 topic-specific academic queries plus 2–3 regional queries.
- **Structured Evidence Extraction & RAG:** Extracts per-paper methodology, findings, and limitations using safe sentence/XML sanitation, alongside ChromaDB vector retrieval (`gemini-embedding-001`).
- **Research Landscape & Regional Comparison:** Synthesizes existing research, global research trends, and **India-specific** literature (explicitly disclosing insufficient regional evidence rather than fabricating findings).
- **Clustered Gap Discovery & Candidate Ranking:** Produces 3–5 evidence-backed research gaps with calibrated evidence-support confidence (`0.45–0.92`), proposes candidate directions, and ranks them with transparent heuristic ARDA priority scores.
- **Conditional Validation:** Executes AST-guarded Python experiments only when a suitable local dataset and non-synthetic protocol exist; otherwise generates a **Proposed Validation Methodology** without fabricating metrics.
- **Central Citation Registry & Academic PDF:** Maps every retrieved work (`paper_001` → `[1]`), constructs References programmatically from provider metadata, and exports A4 academic PDFs via **ReportLab**.
- **Persistence & Live Progress:** Persists runs in **SQLite** (`data/arda_runs.db`) and streams live execution progress to the minimalistic web frontend.

---

## Architecture & Seven-Agent Workflow

```text
Research Topic
      ↓
Research Planning (Research Agent)
      ↓
Multi-Provider Literature Retrieval (OpenAlex, arXiv, Semantic Scholar, Crossref)
      ↓
Evidence Extraction / RAG (Analysis Agent + ChromaDB)
      ↓
Research Landscape Analysis (Existing, Global, India vs. Global)
      ↓
Research Gap Discovery & Candidate Ranking (Gap Agent)
      ↓
Hypothesis / Research Question (Hypothesis Agent)
      ↓
Conditional Validation (Experiment Agent — AST-Guarded or Proposed)
      ↓
Evaluation & Bounded Refinement (Evaluation Agent)
      ↓
Citation-Backed Academic Report & A4 PDF (Report Agent + ReportLab)
```

*Note: **Quick Search** executes a lighter path (single-query multi-provider retrieval, sanitized structured evidence, thematic synthesis, clustered gaps, and compact report/PDF) without running deep multi-query planning or experiment execution.*

| # | Agent | Responsibility |
|---:|---|---|
| 1 | **Research Agent** | Plans queries, searches all 4 academic providers, runs regional fallback, and builds the central citation registry. |
| 2 | **Analysis Agent** | Sanitizes abstracts, extracts structured evidence, synthesizes cross-paper themes, and maps global/India landscapes. |
| 3 | **Gap Agent** | Clusters evidence-backed gaps, computes heuristic confidence, generates 3–5 candidate directions, and ranks them. |
| 4 | **Hypothesis Agent** | Retrieves optional RAG context from ChromaDB and formulates domain-appropriate research questions/hypotheses. |
| 5 | **Experiment Agent** | Checks computational feasibility; executes AST-guarded Python code or records a proposed validation methodology. |
| 6 | **Evaluation Agent** | Evaluates executed metrics or proposed validation status and triggers bounded refinement when warranted. |
| 7 | **Report Agent** | Compiles the citation-backed Markdown report and renders the A4 academic PDF via ReportLab. |

LangGraph coordinates all seven agents over a shared `ResearchState` (`backend/app/state.py`).

---

## Quick Search vs. Deep Research

| Capability | Quick Search (Default) | Deep Research (Toggle ON) |
|---|---|---|
| Academic retrieval | Yes (up to 12 papers) | Yes (staged funnel, up to 30–32 papers) |
| Multi-provider search | Yes (all 4 providers) | Yes (all 4 providers + regional fallback) |
| Dynamic multi-query planning | Single primary query | 8–12 academic + 2–3 regional queries |
| Evidence synthesis | Compact thematic + structured table | Batched deep structured extraction |
| Research landscape | Corpus overview | Existing, Global, India-specific, India vs. Global |
| Gap discovery | Clustered gaps (up to 5) | Detailed evidence-backed gaps + citations |
| Candidate ranking | Skipped | 3–5 candidates + heuristic priority table |
| Conditional validation | Skipped | Guarded experiment or proposed methodology |
| Report & PDF | Concise report + A4 PDF | Comprehensive multi-section report + A4 PDF |

---

## Academic Providers, RAG & Safety

- **Academic Providers:** **OpenAlex** (broad works & open-access URLs), **arXiv** (preprints & direct PDF links), **Crossref** (DOI/publisher metadata), and **Semantic Scholar** (abstracts & citation counts; immediate fast-fail on HTTP 429 rate limits so other providers continue uninterrupted).
- **Report Quality:** Early JATS/XML/HTML sanitization (`text_sanitizer.py`), decimal/abbreviation-safe sentence splitting, thematic cross-paper synthesis, clustered gaps, sequential section ordering, and programmatic References (no raw abstract dumps or fabricated DOIs).
- **RAG Configuration (`backend/app/config.py`):** Chunk size `1000`, chunk overlap `150`, embedding model `gemini-embedding-001`, vector store `ChromaDB` (`vector_db/`), Top-K `5`, similarity threshold `0.50`.
- **Conditional Validation & Safety (`code_executor.py`):** Any locally executed validation script undergoes `ast.parse()` screening to block restricted imports/calls and runs in an isolated subprocess bounded by `EXPERIMENT_TIMEOUT` (`300s`). When no real local dataset is available, ARDA produces a **Proposed Validation Methodology** and never fabricates metrics.

---

## Project Structure

```text
ARDA/
├── backend/
│   ├── requirements.txt
│   └── app/
│       ├── agents/         # 7 LangGraph agents
│       ├── rag/            # Chunker, Gemini embeddings, ChromaDB store & retriever
│       ├── tools/          # Literature search, Gemini client, citation registry, SQLite, PDF
│       ├── config.py
│       ├── graph.py
│       ├── main.py
│       └── state.py
├── frontend/
│   ├── index.html
│   ├── css/style.css
│   └── js/                 # app.js, research.js, files.js, pages.js, i18n.js
├── tests/
│   └── test_report_quality.py
├── reports/                # Representative sample outputs
├── experiments/
├── data/
├── .env.example
└── README.md
```

---

## Installation & Running Locally (Windows)

### 1. Clone & Set Up Environment
```powershell
git clone https://github.com/ayushkumar2208/ARDA.git
cd ARDA
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt
```

### 2. Configure Environment Variables
Copy `.env.example` to `.env` and add your Gemini API key:
```powershell
Copy-Item .env.example .env
```
Edit `.env` and set `GOOGLE_API_KEY`. Never commit `.env`.

### 3. Start the Backend
```powershell
.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --app-dir backend
```
- Backend API: `http://127.0.0.1:8000`
- Interactive API Docs: `http://127.0.0.1:8000/docs`

### 4. Start the Frontend
```powershell
python -m http.server 5500 --directory frontend
```
Open `http://127.0.0.1:5500` in your browser. *(Opening `frontend/index.html` directly via `file://` is also supported as an alternative.)*

---

## Testing

Run the report-quality unit regression suite:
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
| LangGraph Workflow | Implemented |
| Google Gemini (`gemini-flash-latest`) | Implemented (with transient 503 retry & fallback) |
| OpenAlex | Implemented |
| arXiv | Implemented |
| Semantic Scholar | Implemented (with HTTP 429 fast-fail) |
| Crossref | Implemented |
| RAG / ChromaDB | Implemented |
| Central Citation Registry | Implemented |
| SQLite Persistence | Implemented |
| Quick Search | Implemented |
| Deep Research | Implemented |
| Conditional Validation | Implemented |
| Academic Report & ReportLab A4 PDF | Implemented |
| Frontend Integration | Implemented (live `/status` polling & PDF download) |

---

## Project Evolution & Limitations

- **Project Evolution:** Earlier mid-semester planning explored an experimental custom small language model (*QUBERA*) and model routing; in the final implementation, this direction was deprioritized so development could focus on evidence-grounded research orchestration, citation traceability, multi-provider retrieval, and academic PDF quality.
- **Limitations:** ARDA depends on external academic API uptime and rate limits (e.g., unauthenticated Semantic Scholar HTTP 429s) as well as Gemini API quota; external retrieval operates primarily at the abstract level unless PDFs are uploaded to RAG; gap/candidate scores are heuristic prioritization aids rather than calibrated scientific metrics; computational validation requires a suitable local dataset; and outputs on medical topics provide academic literature synthesis only, not clinical advice.
