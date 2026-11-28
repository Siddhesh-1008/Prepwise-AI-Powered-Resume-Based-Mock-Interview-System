# Prepwise – AI-Powered Resume-Based Mock Interview System

Prepwise is a local-first interview preparation application that builds role-specific practice questions from a candidate's reviewed resume profile and, when relevant, retrieved technical-book passages. It is intended for students, internship applicants, and job seekers who want practice connected to their real experience instead of a generic question list.

The system combines resume parsing, role analysis, retrieval, topic planning, local LLM generation, and evidence validation. It does not currently accept spoken or written answers, evaluate interview performance, or produce reports.

## Problem and approach

Conventional preparation often relies on generic questions that do not reflect an applicant's skills or projects. It can also be difficult to connect technical concepts to actual experience or verify whether a generated question is supported by its source.

Prepwise addresses these gaps by letting candidates review parsed resume information, select a role and interview configuration, retrieve relevant resume and book passages, and generate questions with source attribution. Its validation pipeline checks planned-topic relevance, evidence and citation support, resume claims, interview mode, difficulty, and duplicates. These safeguards improve traceability; they do not guarantee that every model output is correct.

## Current capabilities

- PDF resume upload (up to 5 MB), selectable-text extraction, conservative rule-based parsing, profile review/editing, and saved resume retrieval.
- Interview configuration by role, experience level, interview type (Technical, HR, Mixed), difficulty (Easy, Medium, Hard), and question count (5, 10, 12, 15, or 20).
- Dynamic role analysis and role-aware technical topic planning.
- Local RAG over user-supplied PDFs in `Books/` and candidate-specific resume chunks using persistent ChromaDB and ChromaDB's ONNX-backed `all-MiniLM-L6-v2` embedding function.
- Source selection by mode: Technical uses role concepts with relevant book and resume evidence when available; HR uses role context and resume-grounded behavioral topics without forcing book evidence; Mixed combines behavioral and technical topics and uses resume experience for behavioral questions.
- Local question generation through Ollama (configured default model: `llama3.2`).
- Structured output validation for requested count, topic relevance, evidence and citation integrity, supported resume claims, question mode, difficulty, and semantic/lexical duplicates.
- SQLite persistence for resumes, interview configurations, generated questions, and privacy-conscious generation diagnostics.
- Next.js pages for the landing page, resume review, interview setup, knowledge-base retrieval, and saved interview questions.

Resume parsing is rule-based; it does not call an LLM. Scanned PDFs need OCR, which is not included. The application does not implement authentication, answer evaluation, analytics reports, or deployment infrastructure.

## Architecture

```mermaid
flowchart LR
    C[Candidate] --> FE[Next.js App Router UI]
    FE -->|REST / JSON and PDF upload| API[FastAPI]
    API --> RP[PDF extraction and rule-based resume parser]
    RP --> DB[(SQLite: resumes, sessions, questions, generation runs)]
    API --> RA[Dynamic role analysis and topic planner]
    RA --> QB[Role-first query builder]
    QB --> RAG[RAG service]
    RAG --> EMB[ChromaDB ONNX MiniLM embeddings]
    EMB --> VDB[(Persistent ChromaDB: book and resume chunks)]
    VDB --> RAG
    RAG --> GEN[Evidence-aware question generation and validation]
    GEN --> LLM[Ollama local chat API: llama3.2]
    LLM --> GEN
    GEN --> DB
    DB --> API
    API --> FE
```

### Data flow

1. The candidate uploads a PDF to FastAPI. PyMuPDF extracts text page by page; the rule-based parser returns a validated profile for review.
2. The reviewed resume profile and the saved interview configuration are stored in SQLite. The original PDF is stored privately under the configured upload directory.
3. For knowledge-base indexing, the RAG service extracts selectable text from local PDFs, chunks the pages, creates embeddings with ChromaDB's ONNX MiniLM function, and stores chunks with source and page metadata. Unchanged PDFs are skipped by content fingerprint; missing or stale source files are not returned as book citations. Resume indexing is scoped to its resume ID.
4. For question generation, the selected role drives role analysis and technical topic planning. The service retrieves role-relevant book passages and selected-resume evidence, then plans source-aware topics for the chosen interview mode.
5. Ollama produces structured question data. The backend validates topic, mode, evidence, citations, resume claims, difficulty, and duplicates; source labels and book citations are derived from retrieved metadata.
6. The requested set is persisted transactionally only when the full set passes validation. The frontend then fetches saved questions and renders the returned list. If validation cannot complete the set, partial drafts are not saved.

### Component responsibilities

| Component | Responsibility |
|---|---|
| Next.js, React, TypeScript, Tailwind CSS | Resume review, interview configuration, knowledge-base search, and displaying saved questions. |
| FastAPI | REST API, validation, PDF handling, orchestration, CORS, and error responses. |
| SQLAlchemy and SQLite | Structured application records and generation-run diagnostics. |
| ChromaDB | Persistent vector collections for book and resume chunks, with source metadata. |
| ChromaDB ONNX MiniLM function | Local text embeddings used for semantic retrieval; the project does not depend on the Python `sentence-transformers` package. |
| Ollama | Local LLM inference for role analysis and interview question generation. |

## Technology stack

**Frontend:** Next.js App Router, React, TypeScript, Tailwind CSS, Lucide React.

**Backend:** Python, FastAPI, Pydantic, SQLAlchemy, PyMuPDF.

**Application database:** SQLite.

**Retrieval:** ChromaDB, ONNX Runtime-backed `all-MiniLM-L6-v2` embeddings, page-aware PDF chunking, metadata filtering, and semantic ranking.

**LLM:** Ollama chat API with the locally installed model selected by `OLLAMA_MODEL` (default `llama3.2`). No paid model API key is required by the current implementation.

**Development checks:** Pytest and HTTPX2 for backend tests; npm scripts run Node's test runner and ESLint; Next.js production build.

## Project novelty and key engineering contributions

Prepwise is an integrated interview-practice workflow rather than a plain chatbot. Its engineering contributions include:

1. Resume-grounded questions with checks against the selected candidate's saved evidence.
2. Dynamic role analysis and role-first topic planning instead of a fixed topic list for a handful of job titles.
3. Different source-selection behavior for Technical, HR, and Mixed sessions.
4. Retrieval of relevant, page-cited technical-book passages when the local corpus contains explanatory evidence.
5. Evidence-aware generation that distinguishes role guidance, candidate resume context, and book context.
6. Server-derived source attribution and validation of citations and supported resume claims.
7. Relevance, interview-mode, difficulty, unsupported-claim, and duplicate checks before persistence.
8. Local inference through Ollama and persistent local data stores.

These are implementation capabilities, not claims of guaranteed accuracy. Retrieval and generated-question quality still require systematic evaluation.

## Repository structure

```text
.
├── Books/                         # Local PDF inputs; PDF binaries are Git-ignored
├── backend/
│   ├── app/
│   │   ├── core/                  # Environment settings and build information
│   │   ├── db/                    # SQLAlchemy base, connection, and models
│   │   ├── integrations/          # Ollama text-generation adapter
│   │   ├── routers/               # Health, resume, interview, and RAG APIs
│   │   ├── schemas/               # Pydantic request/response schemas
│   │   └── services/              # Resume, PDF, RAG, role, and generation logic
│   ├── tests/                     # API, retrieval, planning, and generation tests
│   ├── .env.example               # Backend configuration template
│   └── requirements*.txt          # Runtime and development dependencies
├── frontend/
│   ├── app/                       # App Router pages and global styles
│   ├── components/                # Resume, interview, and knowledge-base UI
│   ├── lib/                       # API client, schemas, and question refresh flow
│   ├── tests/                     # Frontend response/count regression tests
│   ├── .env.local.example         # Frontend API URL template
│   └── package.json               # Frontend scripts and dependencies
├── .gitignore
├── pytest.ini
└── README.md
```

Local SQLite files, uploaded resumes, ChromaDB files, cached embedding models, environment secrets, and PDF binaries are excluded from Git.

## Local setup (Windows PowerShell)

### Prerequisites

- Python 3.11 or later (the backend tests use HTTPX2 and require a recent Python version).
- Node.js 20.9 or later and npm.
- Ollama installed locally for question generation, plus a model you choose to install.
- Your own legally distributable, text-readable technical PDFs if you want to populate the knowledge base. Do not copy copyrighted books into this public repository.

### Backend

From the project root:

```powershell
cd backend
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
Copy-Item .env.example .env
```

The example settings use SQLite at `backend/data/interview_prep.db`, private uploads at `backend/data/uploads`, ChromaDB at `backend/data/chroma`, the project-root `Books/` folder, and Ollama at `http://127.0.0.1:11434`. Adjust `backend/.env` for your local paths if needed. Do not commit that file.

Start FastAPI from `backend/`:

```powershell
python -m uvicorn app.main:app --reload
```

API base URL: <http://localhost:8000> · OpenAPI UI: <http://localhost:8000/docs> · Health check: <http://localhost:8000/api/health>.

### Ollama

Install Ollama from its [official Windows download page](https://ollama.com/download/windows), then install the default model and confirm the local service is running:

```powershell
ollama pull llama3.2
ollama list
Invoke-RestMethod http://127.0.0.1:11434/api/tags
```

`backend/.env` supports `LLM_PROVIDER`, `OLLAMA_BASE_URL`, `OLLAMA_MODEL`, and `LLM_TIMEOUT_SECONDS`. The current provider is local Ollama; no credentials should be added to source files.

### Frontend

In a second PowerShell window, from the project root:

```powershell
cd frontend
Copy-Item .env.local.example .env.local
npm ci
npm run dev
```

The template sets `NEXT_PUBLIC_API_BASE_URL=http://localhost:8000`. The frontend opens at <http://localhost:3000>.

### Add local books

Place PDFs you are authorized to use in the project-root `Books/` directory. PDF files are intentionally ignored by Git. Use the Knowledge Base page to inspect and index them. Scanned PDFs without selectable text are reported as requiring OCR; OCR is not built into Prepwise.

### Run checks

```powershell
# Backend (from backend/)
python -m pytest -v

# Frontend (from frontend/)
npm test
npm run lint
npm run build
```

Last verified on 2026-11-27: backend **192 passed**, frontend **5 passed**, frontend lint passed, and production build passed. Backend tests use mocked providers and do not verify real Ollama output. Live generation and browser-based end-to-end verification are not included in those results.

## API overview

Interactive schemas and request examples are available at `/docs` while the backend is running.

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/health` | API health check. |
| `POST` | `/api/resume/upload` | Upload and parse a PDF resume (multipart form field `file`; 5 MB maximum). |
| `GET` | `/api/resume` | List resumes for selection without returning private paths or extracted text. |
| `GET` | `/api/resume/{resume_id}` | Retrieve a saved resume profile. |
| `PATCH` | `/api/resume/{resume_id}` | Save edited profile information. |
| `DELETE` | `/api/resume/{resume_id}` | Delete a resume record and its safely scoped upload. |
| `POST` | `/api/interview/sessions` | Create a session from resume, role, experience, mode, difficulty, and count. |
| `GET` | `/api/interview/sessions/{session_id}` | Retrieve saved interview configuration. |
| `POST` | `/api/interview/sessions/{session_id}/generate-questions` | Generate and persist the configured question set; exposes `X-Generation-Run-ID`. |
| `GET` | `/api/interview/sessions/{session_id}/questions` | Retrieve saved questions after generation or refresh; `run_id` is null for this resource. |
| `GET` | `/api/interview/generation-runs/{run_id}` | Retrieve privacy-safe generation summary and attempt diagnostics. |
| `GET` | `/api/rag/books` | List discovered local PDFs and their indexing status. |
| `POST` | `/api/rag/ingest` | Index new or changed PDFs and skip unchanged sources. |
| `POST` | `/api/rag/search` | Search technical-book passages. |
| `POST` | `/api/rag/resume/index/{resume_id}` | Index or refresh a selected resume for semantic retrieval. |
| `POST` | `/api/rag/retrieve` | Retrieve book, resume, or combined context according to the request. |

There are no answer-submission, answer-evaluation, or report endpoints yet. The API also does not currently authenticate users; do not expose it publicly with private resumes before adding authentication and authorization.

## Next milestone: RAG evaluation and optimization (planned, 3–4 weeks)

The next development priority is to measure the current retrieval and generation pipeline before tuning it. This work has not yet been completed, and no benchmark scores are claimed.

1. **Build an evaluation dataset:** use representative resumes, multiple roles and technical subjects, relevant book-passage mappings, interview modes, and difficulty levels. Use documents with appropriate permission and remove personal information from test fixtures.
2. **Measure retrieval:** calculate Precision@K, Recall@K, Mean Reciprocal Rank (MRR), and normalized discounted cumulative gain (nDCG) against judged relevant passages.
3. **Assess generated questions:** review context relevance, evidence faithfulness, citation correctness, topic alignment, answerability, unsupported technical claims, and duplicate rate.
4. **Measure performance:** record retrieval latency, embedding/indexing time, model-generation latency, end-to-end time, and behavior for different requested counts.
5. **Investigate measured weaknesses:** evaluate chunking, embeddings, retrieval parameters, query construction, ranking, evidence selection, prompts, planning, and validation. Change them only when evaluation identifies a need.
6. **Compare against a baseline:** run the same dataset before and after each meaningful improvement, then report measured gains and remaining limitations.

## Proposed future architecture (not implemented)

After RAG evaluation, a separate milestone can plan a production deployment. Candidate choices below require evaluation; none of these deployment services are currently part of Prepwise.

| Layer | Options to evaluate |
|---|---|
| Frontend | Next.js on Vercel or another managed platform |
| Backend | FastAPI on Render, Railway, or AWS |
| Relational database | Managed PostgreSQL |
| Vector store | Persistent ChromaDB or Qdrant |
| File storage | Private AWS S3 or Cloudflare R2 buckets |
| Inference | GPU-hosted Ollama or a hosted LLM API, selected with cost and privacy analysis |
| Operations | Docker, GitHub Actions, HTTPS, secrets management, monitoring, backups, and access controls |

Moving from the current local setup would require migrating SQLite to PostgreSQL, replacing local paths with authenticated object storage, providing durable vector storage, securing and scaling inference, introducing authentication and authorization, and adding monitoring, backup, retention, and deletion policies for resumes. Capacity planning must account for concurrent inference, GPU availability, latency, and operating cost.

```mermaid
flowchart LR
    U[Users] --> WEB[Next.js hosting]
    WEB --> API[FastAPI service]
    API --> PG[(Managed PostgreSQL)]
    API --> VDB[(Persistent ChromaDB or Qdrant)]
    API --> OBJ[(Private S3 or R2 storage)]
    API --> LLM[GPU-hosted Ollama or hosted LLM]
    API --> OBS[Monitoring and logs]
    CI[GitHub Actions] --> WEB
    CI --> API
```

This diagram is a proposal only. The current project runs locally and does not include deployment, hosted databases, object storage, CI/CD, or monitoring services.

## Privacy and licensing

Never commit `.env` files, API credentials, local databases, ChromaDB data, embedding caches, uploaded resumes, or private documents. Resume content and contact fields are private; generation prompts are not stored in run diagnostics. Supply only books and documents you are authorized to process, and check the license before distributing any source PDF. The repository ignores PDFs so local book inputs are not published accidentally.
