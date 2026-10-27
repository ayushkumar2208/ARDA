# ARDA — Autonomous Research & Development Agent

ARDA (Autonomous Research & Development Agent) is an AI-powered research automation system designed to coordinate multiple specialized agents across the research lifecycle. It aims to streamline literature discovery, evidence retrieval, research gap identification, hypothesis generation, experiment execution, evaluation, and report generation within a structured workflow.

## 1. Project Overview

Traditional research workflows often require researchers to manually search academic literature, analyze existing work, identify research gaps, formulate hypotheses, design experiments, and document findings.

ARDA aims to coordinate these activities through a multi-agent architecture, Retrieval-Augmented Generation (RAG), and an evaluation-driven refinement loop.

The primary contribution of ARDA is its **research workflow orchestration layer**, which coordinates specialized agents and manages the flow of information between research stages.

## 2. Objectives

- Automate and coordinate multiple stages of the research process.
- Retrieve relevant academic literature and supporting evidence.
- Identify potential research gaps from retrieved information.
- Generate testable research hypotheses.
- Design and execute experiments under controlled execution limits.
- Evaluate results and support iterative refinement.
- Generate structured research reports.

## 3. Key Features

- **Academic literature search:** Integrates academic metadata sources such as Semantic Scholar and Crossref.
- **Retrieval-Augmented Generation (RAG):** Retrieves relevant document passages to provide contextual evidence to the language model.
- **Multi-agent workflow:** Divides research activities among specialized agents.
- **Workflow orchestration:** Uses LangGraph to coordinate execution, manage shared state, and control workflow routing.
- **Hypothesis generation:** Produces candidate hypotheses based on research context and identified gaps.
- **Experiment execution:** Supports controlled execution of experiment code with timeout and preliminary safety checks.
- **Evaluation and refinement:** Evaluates workflow outputs and supports refinement when required.
- **Report generation:** Produces a structured research report from workflow results.
- **REST API:** Exposes backend functionality through FastAPI.

## 4. System Architecture

The system follows a layered architecture:

1. **Frontend:** Provides the user interface for submitting research queries and viewing workflow results.
2. **Backend API:** Uses FastAPI to receive requests, initiate workflows, and expose research results.
3. **Orchestration layer:** Uses LangGraph to coordinate agents, maintain shared state, and route workflow execution.
4. **Research agents:** Perform literature search, analysis, gap identification, hypothesis generation, experimentation, evaluation, and reporting.
5. **RAG subsystem:** Processes documents, generates embeddings, stores vectors, and retrieves relevant evidence.
6. **LLM integration:** Uses Gemini for supported language-generation tasks.
7. **Experiment execution subsystem:** Runs experiment code subject to configured restrictions and execution limits.

### Research Workflow

Research Query → Literature Search → Evidence Retrieval → Analysis → Research Gap Identification → Hypothesis Generation → Experiment Design and Execution → Evaluation → Refinement or Final Report

The workflow can revisit earlier stages when refinement is required.

## 5. Specialized Agents

| Agent | Responsibility |
|---|---|
| Research Agent | Searches for relevant academic literature. |
| Analysis Agent | Analyzes retrieved research evidence. |
| Gap Identification Agent | Identifies candidate research gaps. |
| Hypothesis Agent | Generates candidate research hypotheses. |
| Experiment Agent | Designs and coordinates experiments. |
| Evaluation Agent | Evaluates experiment and workflow outputs. |
| Report Agent | Produces the final structured research report. |

LangGraph coordinates these agents through a graph-based workflow and shared state.

## 6. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Backend implementation |
| FastAPI | REST API |
| Uvicorn | ASGI server |
| Pydantic | Request and data validation |
| LangGraph | Stateful workflow orchestration |
| Gemini 2.5 Flash | Language generation and reasoning tasks |
| `gemini-embedding-001` | Text embedding generation |
| ChromaDB | Vector storage and similarity retrieval |
| RAG | Evidence retrieval and contextual generation |
| PyTorch | Experimental QUBERA model development |
| HTML, CSS, JavaScript | Frontend implementation |
| Semantic Scholar | Academic literature discovery |
| Crossref | Academic metadata retrieval |

## 7. RAG Configuration

The reported RAG configuration includes:

- Embedding model: `gemini-embedding-001`
- Vector database: ChromaDB
- Chunk size: 1,000 characters
- Chunk overlap: 150 characters
- Retrieval count: Up to 5 chunks
- Similarity threshold: 0.50

### RAG Pipeline

Document Loading → Text Chunking → Embedding Generation → Vector Storage → Similarity Search → Context Retrieval → LLM Generation

These parameters describe the documented configuration. Retrieval quality must be established through testing rather than inferred from the configuration alone.

## 8. QUBERA

QUBERA 1.0 is an experimental decoder-only Transformer language model, described in the project report as having approximately 10 million parameters and being developed using Python and PyTorch.

Planned work includes:

- Evaluating QUBERA's language-generation performance.
- Comparing QUBERA with Gemini.
- Exploring model routing for different research tasks.

The model's performance and the proposed routing approach should not be considered validated until implementation and evaluation are completed.

## 9. Project Structure

The intended project structure is:

```text
ARDA_FINAL/
├── backend/
│   └── app/
│       ├── main.py
│       ├── config.py
│       ├── state.py
│       ├── graph.py
│       ├── agents/
│       ├── rag/
│       └── tools/
├── frontend/
│   ├── index.html
│   ├── css/
│   └── js/
├── data/
├── experiments/
├── reports/
├── tests/
├── requirements.txt
├── README.md
└── .gitignore
```

The actual directory contents may vary with the current implementation.

## 10. Prerequisites

Before running ARDA, install:

- Python 3.10 or a compatible version supported by the project's dependencies.
- pip.
- A supported Google Gemini API key for features that use Gemini.
- A modern web browser.
- Git, if cloning the repository.

Check the Python version:

```bash
python --version
```

## 11. Installation and Setup

### Step 1: Clone the repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd ARDA_FINAL
```

Replace `<YOUR_REPOSITORY_URL>` with the actual repository URL.

### Step 2: Create a virtual environment

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Configure environment variables

Create a `.env` file in the location expected by the backend configuration.

Example:

```env
GOOGLE_API_KEY=your_gemini_api_key
```

Use the exact variable name expected by your implementation. Never commit real API keys or secrets to Git.

### Step 5: Start the backend

Run the command from the directory that makes the `app` package importable. For example, if `backend/app/main.py` is the FastAPI entry point:

```bash
cd backend
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Backend URL:

```text
http://127.0.0.1:8000
```

Interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

### Step 6: Start the frontend

Open the frontend using a local development server, configured frontend server, or the method appropriate to the current implementation.

If using VS Code Live Server, open the frontend's `index.html` and launch Live Server.

If the frontend calls the backend, configure the API base URL to match the backend and ensure the backend's CORS settings permit the frontend origin.

## 12. API Endpoints

The backend API is organized under `/api`.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Root service information |
| GET | `/docs` | Interactive API documentation |
| GET | `/api/health` | Health check, if configured |
| POST | `/api/research` | Start a research run |
| GET | `/api/research` | List research runs |
| GET | `/api/research/{run_id}` | Retrieve a research run |
| GET | `/api/research/{run_id}/summary` | Retrieve a run summary |

Verify the current route definitions in `backend/app/main.py`, as endpoint names and behavior may change during development.

## 13. Example API Request

The following illustrates how a client might submit a research query. Confirm the required request schema in `/docs` before using it.

```bash
curl -X POST http://127.0.0.1:8000/api/research \
  -H "Content-Type: application/json" \
  -d '{"query":"Investigate efficient retrieval methods for research literature"}'
```

A successful response is expected to provide a run identifier and status according to the implemented API contract.

Retrieve the run using the returned identifier:

```text
GET /api/research/{run_id}
```

## 14. Experiment Execution and Security

ARDA includes preliminary controls for experiment-code execution, such as AST-based screening, separate-process execution, a configured timeout, and removal of secrets from the child-process environment.

These controls do not constitute a hardened security sandbox. Untrusted code should not be executed on a production machine without stronger isolation, such as a properly configured container or sandbox, resource limits, restricted filesystem access, and network controls.

Keep API keys and other secrets outside source control. Ensure `.env` is listed in `.gitignore`.

## 15. Current Implementation Status

ARDA is an evolving research project. Features should be described according to their actual implementation and test results.

| Component | Status described in the mid-semester report |
|---|---|
| LangGraph research workflow | Implemented in the backend snapshot |
| Academic literature search | Implemented, subject to source availability and API limits |
| RAG and ChromaDB integration | Implemented components documented |
| Gemini integration | Used for supported generation tasks |
| Frontend-to-backend integration | Pending in the report's mid-semester snapshot |
| Persistent run-history database | Pending; run state was held in memory |
| QUBERA evaluation | Pending |
| Model router | Planned |
| MCP integration | Planned |
| Hardened experiment sandbox | Future work |

Update this table to reflect the latest code and test results before publishing the repository.

## 16. Limitations

- Academic source APIs may return incomplete results or enforce rate limits.
- LLM-generated research gaps and hypotheses require human verification.
- RAG performance depends on document quality, chunking, embeddings, and retrieval settings.
- Experiment execution controls are not equivalent to hardened sandboxing.
- In-memory run state can be lost when the backend restarts.
- Evaluation metrics and heuristic scores require validation.
- QUBERA and model-routing performance remain to be established through experiments.

## 17. Future Work

- Complete and verify frontend-backend integration.
- Add persistent database storage for research runs.
- Expand automated tests and error handling.
- Improve citation traceability and evidence attribution.
- Benchmark retrieval, hypothesis quality, and experiment reproducibility.
- Evaluate QUBERA against Gemini using consistent tasks and metrics.
- Implement and validate model routing.
- Add stronger isolation for experiment execution.
- Explore MCP-based external tool integration.
- Improve evaluation-driven workflow decisions.

## 18. Contributing

Contributions can focus on agent development, retrieval quality, evaluation methodology, testing, documentation, and security.

Before submitting changes:

1. Test the modified components.
2. Document new configuration requirements.
3. Do not commit API keys or other secrets.
4. Update this README when behavior or endpoints change.

## 19. Disclaimer

ARDA is an experimental research automation project. Its outputs are intended to assist research, not replace expert judgment, critical evaluation of academic evidence, or independent verification of experimental results.

## 20. License

Add the license selected for this repository. Until a license is specified, do not assume the project is released under an open-source license.

---

**ARDA — Autonomous Research & Development Agent**

*Coordinating the research lifecycle through AI agents, retrieval-augmented generation, experimentation, and iterative evaluation.*