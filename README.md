# 🚀 Advance RAG (Retrieval-Augmented Generation)

An end-to-end, production-ready **Advanced Hybrid RAG** application built with a high-performance **FastAPI** backend and a sleek, interactive **Next.js** frontend, orchestrated seamlessly using **LangChain LCEL (LangChain Expression Language)**.

This project implements advanced retrieval techniques including **LangChain Pipeline Orchestration**, **Multi-Query Expansion Chains**, **Hybrid Retrieval (Dense ChromaDB Vector Search + Sparse TF-IDF Keyword Search)**, **Jev Fast Decision Reranking (TypeSafe AI)**, and **Grounded Generation via Groq (Primary) with Anthropic Claude Fallback**, complete with full UI explainability and retrieval score inspection.

---

## 📑 Table of Contents

- [Overview & Key Features](#-overview--key-features)
- [System Architecture & Working Flow](#-system-architecture--working-flow)
  - [1. Ingestion & Indexing Pipeline](#1-ingestion--indexing-pipeline)
  - [2. Hybrid Retrieval & Generation Pipeline](#2-hybrid-retrieval--generation-pipeline)
- [🦜🔗 LangChain Workflow Orchestration](#-langchain-workflow-orchestration)
- [Project Directory Structure](#-project-directory-structure)
- [Backend Deep Dive (FastAPI & LangChain)](#-backend-deep-dive-fastapi--langchain)
  - [Core Technologies](#core-technologies)
  - [API Endpoints Reference](#api-endpoints-reference)
- [Frontend Deep Dive (Next.js)](#-frontend-deep-dive-nextjs)
  - [UI Components & Capabilities](#ui-components--capabilities)
- [Getting Started](#-getting-started)
  - [Prerequisites](#prerequisites)
  - [1. Backend Setup](#1-backend-setup)
  - [2. Frontend Setup](#2-frontend-setup)
- [Environment Configuration](#-environment-configuration)
- [Troubleshooting & FAQs](#-troubleshooting--faqs)

---

## 🌟 Overview & Key Features

Unlike standard naive RAG systems that rely solely on dense semantic vector matching, **Advance RAG** solves common retrieval pitfalls (vocabulary mismatch, lost in the middle, and poor recall) using a multi-stage hybrid pipeline arranged via LangChain:

- 🦜🔗 **LangChain LCEL Orchestration**: End-to-end modular pipeline (`backend/rag_chain.py`) tying together document creation, vector stores, multi-query formulation, hybrid retrievers, Jev decision gating, and resilient generation.
- 🌐 **Automated Webpage Ingestion**: Clean HTML scraping via BeautifulSoup4, stripping irrelevant boilerplate (scripts, styles, nav, footer).
- 🧩 **Sliding-Window Text Chunking**: 120-word chunks with a 25-word overlap to preserve semantic context across chunk boundaries wrapped in LangChain `Document` abstractions.
- ⚡ **Local Dense Vector Embeddings**: Uses `sentence-transformers/all-MiniLM-L6-v2` locally via a LangChain `Embeddings` interface (no external embedding API fees or rate limits) stored in **ChromaDB** with cosine distance.
- 🔎 **Sparse Keyword Search**: In-memory **TF-IDF Vectorizer** (scikit-learn) capturing domain-specific terminology, acronyms, and exact keywords.
- 🔀 **Multi-Query Expansion**: LangChain prompt template and LLM runnable to rephrase user questions into alternative search queries to maximize retrieval recall.
- ⚖️ **Weighted Hybrid Fusion**: Combines semantic and keyword scores using the weighted formula:
  $$\text{Score} = 0.65 \times \text{Semantic} + 0.35 \times \text{Keyword}$$
- ⚡ **Jev Fast Decision Reranker (TypeSafe AI)**: High-speed decision model evaluating evidence usefulness, filtering out noise below a strict cutoff threshold (default 0.20), cutting LLM token costs and latency before generation.
- ⚡ **Dual LLM Architecture (Groq + Claude Fallback)**: Resilient generation using LangChain `ChatGroq.with_fallbacks([ChatAnthropic])` for high speed and high availability.
- 🛡️ **Grounded Synthesis**: Produces strictly grounded responses citing indexed sources and avoiding hallucination.
- 🖥️ **Full UI Explainability**: Inspect query variations, similarity match percentages, source excerpts, and backend metrics in real-time.

---

## 🔄 System Architecture & Working Flow

### 1. Ingestion & Indexing Pipeline

```
[ User Input URL ]
        │
        ▼
[ URL Validation (Public HTTP/HTTPS) ]
        │
        ▼
[ Webpage Scraping (Requests & BeautifulSoup4) ]
   └── Strips <script>, <style>, <nav>, <footer>
        │
        ▼
[ Sliding-Window Chunking (120 words / 25 overlap) ]
        │
 ┌──────┴──────────────────────────┐
 │                                 │
 ▼                                 ▼
[ Dense Vector Embedding ]     [ Sparse Keyword Index ]
(all-MiniLM-L6-v2, 384-dim)   (TF-IDF Vectorizer, English Stopwords)
 │                                 │
 ▼                                 ▼
[ ChromaDB Storage (Persistent) ] [ In-Memory TF-IDF Matrix ]
```

### 2. Hybrid Retrieval, Jev Decision Reranking & Generation Pipeline

```
[ User Question ]
        │
        ▼
[ Multi-Query Expansion (Claude LLM) ]
   └── Generates 2 alternative search queries
        │
        ▼
[ Multi-Query Hybrid Search (ChromaDB 65% + TF-IDF 35%) ]
   └── Pulls broader candidate pool (e.g. 8 candidates)
        │
        ▼
[ Jev Fast Decision Reranker (TypeSafe AI Decision Engine) ]
 ├── Evidence usefulness scoring & calibration
 ├── Relevance decision gating (< 0.20 threshold dropped)
 └── Drastically cuts prompt tokens & LLM generation latency
        │
        ▼
[ Purified Top-K Chunks Grounded Context Assembly ]
        │
        ▼
[ Grounded Claude Generation (claude-sonnet-4-5) ]
        │
        ▼
[ Next.js UI Presentation ]
 ├── Streamed/Rendered Answer
 ├── Query Expansion Inspector Drawer
 ├── Jev Decision Telemetry (Dropped Chunks & Saved Tokens)
 └── Retrieved Chunks & Score Progress Bars
```

---

## 📂 Project Directory Structure

```text
advance_rag/
├── README.md                      # Root documentation (this file)
├── .gitignore                     # Git ignore rules for node_modules, venv, ChromaDB
│
├── backend/                       # FastAPI Backend Service
│   ├── main.py                    # Core FastAPI app, RAG pipeline, and endpoints
│   ├── requirements.txt           # Python dependencies
│   ├── .env                       # Local environment variables (Anthropic API Key)
│   ├── .env.example               # Template environment file
│   ├── chroma_db/                 # Persistent ChromaDB vector database directory
│   └── venv/                      # Python virtual environment (ignored in git)
│
└── frontend/                      # Next.js 16 Client Application
    ├── package.json               # Node.js dependencies and scripts
    ├── next.config.js             # Next.js configuration and API proxy rewrites
    ├── .env.local                 # Frontend environment variables
    ├── README.md                  # Frontend-specific documentation
    │
    ├── app/                       # Next.js App Router
    │   ├── layout.jsx             # Root HTML layout and metadata
    │   ├── page.jsx               # Main interactive RAG workspace page
    │   ├── globals.css            # Global CSS, scrollbar styles, and animations
    │   └── tailwind-compiled.css  # Compiled Tailwind CSS utilities
    │
    ├── components/                # Modular UI Components
    │   ├── Navbar.jsx             # Top bar with branding, status, and settings modal
    │   ├── StatusBadge.jsx        # Live backend connection & indexed corpus badge
    │   ├── UrlIndexer.jsx         # Webpage indexer with presets and progress steps
    │   ├── ChatMessage.jsx        # Message bubble with query expansion & chunk telemetry
    │   ├── ChatInput.jsx          # Auto-resizing textarea with starter prompt pills
    │   ├── PipelineExplainer.jsx  # Interactive architecture explanation drawer
    │   └── SettingsModal.jsx      # Backend API URL config & live ping diagnostic
    │
    └── lib/                       # Utilities and Clients
        └── api.js                 # API client wrapper with fallback proxy handling
```

---

## ⚙️ Backend Deep Dive (FastAPI)

### Core Technologies
- **FastAPI**: Modern, high-performance web framework with automatic OpenAPI documentation.
- **Anthropic Claude (`claude-sonnet-4-5`)**: Generates query expansions and grounded answers.
- **ChromaDB**: Local, persistent vector database utilizing cosine similarity (`hnsw:space = cosine`).
- **Sentence-Transformers**: Local embeddings via `sentence-transformers/all-MiniLM-L6-v2`.
- **Scikit-Learn**: `TfidfVectorizer` and `cosine_similarity` for sparse keyword search.
- **BeautifulSoup4**: HTML parsing and cleaning.

### API Endpoints Reference

| Method | Endpoint | Description | Request Body / Parameters |
|---|---|---|---|
| `GET` | `/` | Service root and list of available endpoints | None |
| `GET` | `/api/health` | Health check, vector DB status, and indexing state | None |
| `GET` | `/api/indexing/status` | Current corpus status, chunk count, and collection | None |
| `GET` | `/api/documents` | Returns all currently indexed chunks and metadata | None |
| `DELETE`| `/api/documents` | Clears all indexed chunks and resets vector store | None |
| `GET` | `/api/sample-questions` | Returns recommended questions for the user | None |
| `POST`| `/api/indexing/url` *(or `/index`)* | Scrapes, chunks, embeds, and indexes a website | `{"url": "https://..."}` |
| `POST`| `/api/query` *(or `/ask`)* | Executes multi-query hybrid search and generates answer | `{"question": "...", "top_k": 4}` |

#### Example Query Request
```bash
curl -X POST http://localhost:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is machine learning?", "top_k": 4}'
```

#### Example Query Response
```json
{
  "question": "What is machine learning?",
  "expanded_queries": [
    "What is machine learning?",
    "Machine learning definition and overview",
    "How does statistical learning work"
  ],
  "answer": "Machine learning is a field of artificial intelligence...",
  "sources": ["https://en.wikipedia.org/wiki/Artificial_intelligence"],
  "retrieved_documents": [
    {
      "text": "Machine learning algorithms build a model based on sample data...",
      "source": "https://en.wikipedia.org/wiki/Artificial_intelligence",
      "score": 0.8412
    }
  ]
}
```

---

## 💻 Frontend Deep Dive (Next.js)

### UI Components & Capabilities

1. **Website Knowledge Base Hub ([`UrlIndexer.jsx`](file:///home/summit/Desktop/Python/rag/advance_rag/frontend/components/UrlIndexer.jsx))**:
   - Quick presets for 1-click testing (Wikipedia AI, Python Docs, FastAPI Tutorial).
   - Live multi-stage animated progress during scraping, chunking, embedding, and TF-IDF fitting.
   - Active corpus status card displaying chunk count and source URL.

2. **Interactive Chat Arena ([`ChatMessage.jsx`](file:///home/summit/Desktop/Python/rag/advance_rag/frontend/components/ChatMessage.jsx))**:
   - **Explainable Query Expansions**: Toggle drawer showing the alternative queries generated by Claude.
   - **Retrieved Chunks & Scores**: View top-ranked chunks with dynamic percentage match bars (`Score × 100`), relevance color-coding, and full excerpt expanders.
   - 1-click **Copy Answer** with visual confirmation.
   - Clickable source reference badges.

3. **Smart Prompting ([`ChatInput.jsx`](file:///home/summit/Desktop/Python/rag/advance_rag/frontend/components/ChatInput.jsx))**:
   - Auto-growing input box with character counter (2-1000 characters).
   - Preset question pills enabled as soon as a webpage is indexed.

4. **Resilient Communication ([`lib/api.js`](file:///home/summit/Desktop/Python/rag/advance_rag/frontend/lib/api.js))**:
   - Communicates directly via CORS (`http://localhost:8000`) and seamlessly falls back to Next.js reverse proxy rewrites (`/api/*`) if direct access is restricted.

---

## 🚀 Getting Started

### Prerequisites

- **Python 3.10+**
- **Node.js 18.0+** and **npm**
- **Anthropic API Key** (for Claude generation)

---

### 1. Backend Setup

1. Open a terminal and navigate to the `backend/` directory:
   ```bash
   cd backend
   ```

2. Create and activate a Python virtual environment:
   ```bash
   # Linux / macOS
   python3 -m venv venv
   source venv/bin/activate

   # Windows
   python -m venv venv
   venv\Scripts\activate
   ```

3. Install required packages:
   ```bash
   pip install -r requirements.txt
   ```

4. Configure your `.env` file:
   ```bash
   cp .env.example .env
   ```
   Edit `.env` and add your Anthropic API Key:
   ```env
   ANTHROPIC_API_KEY=sk-ant-api03-your-actual-key-here
   CLAUDE_MODEL=claude-sonnet-4-5
   CHROMA_PATH=./chroma_db
   ```

5. Start the FastAPI development server:
   ```bash
   uvicorn main:app --reload --port 8000
   ```
   The backend will be running at **http://localhost:8000** (OpenAPI documentation available at **http://localhost:8000/docs**).

---

### 2. Frontend Setup

1. Open a second terminal and navigate to the `frontend/` directory:
   ```bash
   cd frontend
   ```

2. Install Node.js dependencies:
   ```bash
   npm install
   ```

3. Configure environment variables (optional, defaults to `http://localhost:8000`):
   ```bash
   # frontend/.env.local
   NEXT_PUBLIC_API_URL=http://localhost:8000
   BACKEND_URL=http://localhost:8000
   ```

4. Start the Next.js development server:
   ```bash
   npm run dev
   ```

5. Open **[http://localhost:3000](http://localhost:3000)** in your browser.

---

## ⚙️ Environment Configuration

### Backend (`backend/.env`)

| Variable | Default Value | Description |
|---|---|---|
| `GROQ_API_KEY` | *(Primary)* | Groq API key for ultra-fast query expansion and answer generation |
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | Groq model identifier (e.g. `openai/gpt-oss-120b`, `llama-3.3-70b-versatile`) |
| `ANTHROPIC_API_KEY` | *(Fallback)* | Anthropic API key used if `GROQ_API_KEY` is not set or fails |
| `CLAUDE_MODEL` | `claude-sonnet-4-5` | Anthropic model identifier |
| `CHROMA_PATH` | `./chroma_db` | Storage path for ChromaDB vector embeddings |
| `HF_HUB_OFFLINE` | `1` | Uses cached HuggingFace models offline without network wait |
| `TYPESAFE_API_KEY` | *(Optional)* | TypeSafe Jev Decision Model API key for cloud decision reranking |
| `JEV_THRESHOLD` | `0.20` | Cutoff threshold for dropping noise chunks during Jev decision gating |

### Frontend (`frontend/.env.local`)

| Variable | Default Value | Description |
|---|---|---|
| `NEXT_PUBLIC_API_URL`| `http://localhost:8000`| Direct FastAPI URL accessed by the client browser |
| `BACKEND_URL` | `http://127.0.0.1:8000`| Server-side URL used by Next.js proxy rewrites |

---

## 🛠️ Troubleshooting & FAQs

### 1. `FastAPI Backend is Offline` Banner in Frontend
- Ensure the FastAPI server is running on port `8000` with `uvicorn main:app --reload --port 8000`.
- If running on a custom port (e.g. `8001`), click the **Sliders icon** in the top-right navbar of the UI to configure your custom API URL and run the connection test.

### 2. Port `8000` Already In Use
If another process (e.g. another project) is occupying port 8000:
```bash
# Check process holding port 8000
lsof -i :8000

# Kill process if necessary
kill -9 <PID>

# Or start the backend on port 8001
uvicorn main:app --reload --port 8001
```

### 3. Missing Anthropic API Key
- If you receive `⚠️ Query Error: Add your Anthropic API key to backend/.env file`, open `backend/.env` and ensure `ANTHROPIC_API_KEY` contains your active key.
- Indexing webpages (`POST /index`) works completely offline without an API key using local Sentence-Transformers; the API key is only needed when asking questions (`POST /ask`).

---
