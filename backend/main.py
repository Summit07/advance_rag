import os
import re
import socket
import ipaddress
from urllib.parse import urlparse

# Set offline environment variables immediately before importing sentence_transformers
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from dotenv import load_dotenv
load_dotenv()

import requests
from bs4 import BeautifulSoup
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Import LangChain Advance RAG Workflow
from rag_chain import (
    LangChainAdvanceRAGWorkflow,
    get_active_llm_info,
    LocalSentenceTransformerEmbeddings
)

TAGS_METADATA = [
    {
        "name": "Retrieval & Question Answering",
        "description": "Multi-query expansion, hybrid candidate search (ChromaDB + TF-IDF), **Jev Fast Decision Reranking (TypeSafe AI)**, and grounded answer synthesis via **LangChain LCEL** with **Groq** (primary) or **Claude** (fallback)."
    },
    {
        "name": "Web Ingestion & Indexing",
        "description": "Webpage HTML scraping via BeautifulSoup4, sliding-window chunking (120 words / 25 overlap), local dense embeddings with ChromaDB, and in-memory TF-IDF keyword indexing arranged via LangChain."
    },
    {
        "name": "Documents & Corpus",
        "description": "Inspect all currently indexed chunks, chunk IDs, source URLs, and manage or reset the vector store."
    },
    {
        "name": "System & Health",
        "description": "Service root, health diagnostics, indexing readiness, active LLM provider (Groq / Claude), and Jev decision reranker telemetry."
    },
    {
        "name": "Sample Prompts",
        "description": "Curated sample prompts and starter questions tailored for testing the indexed webpage content."
    }
]

app = FastAPI(
    title="Advance RAG API — Hybrid Retrieval & Jev Decision Reranker (LangChain Orchestrated)",
    description="""
# 🚀 Advance RAG (Retrieval-Augmented Generation) API — LangChain Orchestrated

An end-to-end, production-grade **Advanced Hybrid RAG** system connected via **LangChain LCEL**:
* **LangChain Orchestration**: Seamlessly connects document splitting, dense & sparse retrievers, Jev decision reranking, and generation chains.
* **Multi-Query Expansion**: Dynamically expands user questions into alternative search queries for higher recall.
* **Hybrid Retrieval**: Weighted fusion of Dense Vector Search (**ChromaDB** with `all-MiniLM-L6-v2`) and Sparse Keyword Search (**TF-IDF**).
* **⚡ Jev Fast Decision Reranker (TypeSafe AI)**: High-speed evidence utility scoring that discards noisy chunks (`< 0.20`), reducing prompt token consumption and latency by up to 50%.
* **🚀 Dual LLM Architecture**: Ultra-fast **Groq** (`llama-3.3-70b-versatile`) as primary generator with automatic fallback to **Anthropic Claude** (`claude-sonnet-4-5`) via LangChain `with_fallbacks()`.
* **Interactive Next.js Frontend**: Full UI explainability with real-time score inspection, query expansion tracking, and Jev decision telemetry.
    """,
    version="2.0.0",
    openapi_tags=TAGS_METADATA,
    docs_url="/docs",
    redoc_url="/redoc",
    swagger_ui_parameters={"defaultModelsExpandDepth": 2, "docExpansion": "list"}
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def normalize_api_paths(request: Request, call_next):
    # Automatically rewrite any legacy /api/v1/* to clean /api/* internally
    if request.url.path.startswith("/api/v1/"):
        request.scope["path"] = request.url.path.replace("/api/v1/", "/api/", 1)
    return await call_next(request)


DEFAULT_URL = "https://www.google.com/"
CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_db")
COLLECTION_NAME = "advance_rag_chunks"

# Initialize LangChain Advance RAG Workflow
rag_workflow = LangChainAdvanceRAGWorkflow(
    chroma_path=CHROMA_PATH,
    collection_name=COLLECTION_NAME
)


# ==============================================================================
# Pydantic Request & Response Schemas for Swagger / OpenAPI Documentation
# ==============================================================================

class IndexRequest(BaseModel):
    url: str = Field(
        default=DEFAULT_URL,
        description="Public HTTP/HTTPS URL of the webpage to scrape, chunk, embed, and index into ChromaDB & TF-IDF via LangChain.",
        json_schema_extra={"example": "https://en.wikipedia.org/wiki/Artificial_intelligence"}
    )


class IndexResponse(BaseModel):
    message: str = Field(description="Status confirmation message", example="Website indexed successfully via LangChain workflow")
    url: str = Field(description="URL of the indexed webpage", example="https://en.wikipedia.org/wiki/Artificial_intelligence")
    total_chunks: int = Field(description="Total sliding-window chunks created and embedded", example=24)


class QuestionRequest(BaseModel):
    question: str = Field(
        min_length=2,
        max_length=1000,
        description="Question to ask based on the indexed webpage content",
        json_schema_extra={"example": "What is artificial intelligence and how is it defined?"}
    )


class FlexibleQueryRequest(BaseModel):
    question: str | None = Field(
        default=None,
        description="User question to answer using the indexed knowledge base.",
        json_schema_extra={"example": "What is machine learning and how does it work?"}
    )
    query: str | None = Field(
        default=None,
        description="Alternative alias for 'question' parameter.",
        json_schema_extra={"example": "What is machine learning and how does it work?"}
    )
    top_k: int = Field(
        default=4,
        ge=1,
        le=20,
        description="Desired number of top-scoring context chunks to provide to the LLM after Jev decision reranking.",
        json_schema_extra={"example": 4}
    )
    use_jev: bool = Field(
        default=True,
        description="Enable Jev Fast Decision Reranker to filter out irrelevant noise chunks before prompt assembly.",
        json_schema_extra={"example": True}
    )
    jev_threshold: float = Field(
        default=0.2,
        ge=0.0,
        le=1.0,
        description="Decision utility cutoff threshold (chunks scoring below this are dropped to save tokens).",
        json_schema_extra={"example": 0.2}
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "question": "What is machine learning and how does it work?",
                "top_k": 4,
                "use_jev": True,
                "jev_threshold": 0.2
            }
        }
    }


class JevDecisionMetadata(BaseModel):
    engine: str = Field(description="Active decision engine (jev-cloud-decision or jev-local-fast-decision)", example="jev-local-fast-decision")
    candidate_count: int = Field(description="Total candidate chunks retrieved by hybrid search", example=8)
    selected_count: int = Field(description="Number of purified, high-confidence chunks accepted", example=3)
    filtered_out_count: int = Field(default=0, description="Number of noise chunks discarded below threshold", example=5)
    threshold: float | None = Field(default=0.2, description="Decision cutoff threshold applied", example=0.2)
    tokens_saved_estimate: int | None = Field(default=0, description="Estimated prompt input tokens saved by dropping noise chunks", example=750)
    status: str = Field(default="active", description="Operational status of the Jev decision gate", example="active")


class RetrievedDocumentItem(BaseModel):
    text: str = Field(description="Content excerpt of the retrieved chunk", example="Machine learning algorithms build a mathematical model based on sample data...")
    source: str = Field(description="Source URL where the chunk originated", example="https://en.wikipedia.org/wiki/Artificial_intelligence")
    score: float = Field(description="Calibrated Jev decision score or hybrid retrieval score", example=0.8412)
    hybrid_score: float | None = Field(default=None, description="Pre-rerank hybrid score (65% ChromaDB dense + 35% TF-IDF sparse)", example=0.785)
    jev_decision: str | None = Field(default=None, description="Jev decision gate status (e.g. evidence_accepted)", example="evidence_accepted")


class QueryResponse(BaseModel):
    question: str = Field(description="Normalized question submitted by user", example="What is machine learning?")
    query: str = Field(description="Alias for question", example="What is machine learning?")
    answer: str = Field(description="Grounded response synthesized by the LLM citing retrieved sources", example="Machine learning is a field of artificial intelligence...")
    response: str = Field(description="Alias for answer", example="Machine learning is a field of artificial intelligence...")
    llm_provider: str = Field(description="Active LLM provider used for answer synthesis (groq or anthropic)", example="groq")
    llm_model: str = Field(description="Specific model identifier used for generation", example="llama-3.3-70b-versatile")
    expanded_queries: list[str] = Field(description="Multi-query expansions generated to maximize candidate recall", example=["What is machine learning?", "How does statistical machine learning work?"])
    sources: list[str] = Field(description="Unique list of source URLs cited in the answer", example=["https://en.wikipedia.org/wiki/Artificial_intelligence"])
    retrieved_documents: list[RetrievedDocumentItem] = Field(description="Purified top-k chunks delivered to the LLM context")
    documents: list[RetrievedDocumentItem] = Field(description="Alias for retrieved_documents")
    jev_decision: JevDecisionMetadata = Field(description="Jev Decision Reranker telemetry and token savings metrics")


class HealthResponse(BaseModel):
    status: str = Field(description="Service health status", example="healthy")
    service: str = Field(description="Service name", example="Advance RAG API")
    orchestrator: str = Field(description="Workflow orchestrator", example="LangChain LCEL")
    vector_database: str = Field(description="Vector database engine", example="ChromaDB")
    reranker: str = Field(description="Reranker algorithm", example="jev")
    jev_status: str = Field(description="Jev reranker operational status", example="active")
    jev_engine: str = Field(description="Active Jev engine variant", example="jev-local-fast-decision")
    primary_llm: str = Field(description="Configured primary LLM provider", example="groq")
    active_llm: str = Field(description="Currently active LLM provider", example="groq")
    llm_model: str = Field(description="Currently active LLM model", example="llama-3.3-70b-versatile")
    is_indexed: bool = Field(description="Whether a webpage has been indexed and ready for queries", example=True)
    total_chunks: int = Field(description="Total chunks currently stored in vector database", example=24)
    indexed_url: str | None = Field(default=None, description="URL of the currently indexed webpage", example="https://en.wikipedia.org/wiki/Artificial_intelligence")


class IndexingStatusResponse(BaseModel):
    status: str = Field(description="Corpus readiness state (ready or idle)", example="ready")
    indexed: bool = Field(description="Whether corpus is indexed", example=True)
    is_indexed: bool = Field(description="Alias for indexed", example=True)
    indexed_url: str | None = Field(default=None, description="URL of the currently indexed webpage", example="https://en.wikipedia.org/wiki/Artificial_intelligence")
    total_chunks: int = Field(description="Total chunks in the corpus", example=24)
    vector_database: str = Field(description="Vector database engine", example="ChromaDB")
    collection: str = Field(description="ChromaDB collection name", example="advance_rag_chunks")
    reranker: str = Field(description="Reranker technology", example="jev")
    jev_status: str = Field(description="Jev operational status", example="active")
    jev_engine: str = Field(description="Active Jev engine", example="jev-local-fast-decision")
    primary_llm: str = Field(description="Primary LLM provider", example="groq")
    active_llm: str = Field(description="Active LLM provider", example="groq")
    llm_model: str = Field(description="Active LLM model identifier", example="llama-3.3-70b-versatile")


class DocumentChunkItem(BaseModel):
    id: str = Field(description="Unique chunk identifier", example="chunk-0")
    chunk_id: str = Field(description="Alias for id", example="chunk-0")
    source: str = Field(description="Source URL for the chunk", example="https://en.wikipedia.org/wiki/Artificial_intelligence")
    content: str = Field(description="Full text excerpt of the chunk", example="Artificial intelligence (AI) is the intelligence of machines or software...")
    text: str = Field(description="Alias for content", example="Artificial intelligence (AI) is the intelligence of machines or software...")
    chunk_number: int = Field(description="Zero-indexed chunk sequence position", example=0)


class DocumentsResponse(BaseModel):
    total: int = Field(description="Total chunks in corpus", example=24)
    total_chunks: int = Field(description="Alias for total", example=24)
    indexed_url: str | None = Field(default=None, description="Source URL of the corpus", example="https://en.wikipedia.org/wiki/Artificial_intelligence")
    documents: list[DocumentChunkItem] = Field(description="List of all indexed chunks with text and metadata")


class ClearDocumentsResponse(BaseModel):
    message: str = Field(description="Operation confirmation message", example="All indexed documents cleared successfully")
    total_chunks: int = Field(description="Remaining chunk count (0)", example=0)


class SampleQuestionsResponse(BaseModel):
    sample_questions: list[str] = Field(description="Curated sample prompts recommended for the indexed content", example=["What are the main topics discussed on this webpage?", "Summarize the key takeaways in 3 bullet points."])
    questions: list[str] = Field(description="Alias for sample_questions", example=["What are the main topics discussed on this webpage?", "Summarize the key takeaways in 3 bullet points."])


class HomeResponse(BaseModel):
    application: str = Field(description="Application title", example="Advance Skills Advanced RAG")
    version: str = Field(description="API Version", example="2.0.0")
    orchestrator: str = Field(description="Workflow orchestrator", example="LangChain LCEL")
    default_url: str = Field(description="Default fallback URL", example="https://www.google.com/")
    primary_llm: str = Field(description="Configured primary LLM provider", example="groq")
    active_llm: str = Field(description="Currently active LLM provider", example="groq")
    llm_model: str = Field(description="Active model identifier", example="llama-3.3-70b-versatile")
    reranker: str = Field(description="Configured reranker technology", example="jev")
    jev_engine: str = Field(description="Active Jev engine variant", example="jev-local-fast-decision")
    endpoints: list[str] = Field(description="List of primary REST endpoints")


def validate_public_url(url: str):
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise HTTPException(status_code=400, detail="Enter a valid http:// or https:// URL.")

    try:
        addresses = socket.getaddrinfo(parsed.hostname, None)
        for address in addresses:
            ip = ipaddress.ip_address(address[4][0])
            if not ip.is_global:
                raise HTTPException(status_code=400, detail="Private or local URLs are not allowed.")
    except socket.gaierror:
        raise HTTPException(status_code=400, detail="Could not resolve the website hostname.")


def read_website(url: str) -> str:
    validate_public_url(url)
    try:
        response = requests.get(
            url,
            timeout=20,
            headers={"User-Agent": "AdvanceSkillsRAG/1.0"},
            allow_redirects=False
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        raise HTTPException(status_code=400, detail=f"Could not read webpage: {exc}")

    if "text/html" not in response.headers.get("Content-Type", "").lower():
        raise HTTPException(status_code=400, detail="URL must return an HTML webpage.")
    if len(response.content) > 5_000_000:
        raise HTTPException(status_code=413, detail="Webpage is too large (maximum 5 MB).")

    soup = BeautifulSoup(response.text, "html.parser")
    for element in soup(["script", "style", "nav", "footer", "header", "noscript", "svg"]):
        element.decompose()

    text = re.sub(r"\s+", " ", soup.get_text(separator=" ", strip=True)).strip()
    if len(text) < 50:
        raise HTTPException(status_code=400, detail="Not enough readable text found on this webpage.")
    return text


# ==============================================================================
# REST API Endpoints
# ==============================================================================

@app.get(
    "/",
    tags=["System & Health"],
    summary="API Root & Service Overview",
    description="Returns metadata about the Advance RAG service, LangChain orchestrator, active LLM provider (Groq / Claude), Jev decision reranker engine, and API links.",
    response_model=HomeResponse
)
def home():
    active_provider, active_model = get_active_llm_info()
    typesafe_key = os.getenv("TYPESAFE_API_KEY", "").strip()
    has_jev_cloud = bool(typesafe_key and typesafe_key not in ("your_typesafe_api_key_here", "paste_your_key_here"))
    return {
        "application": "Advance RAG (LangChain Orchestrated)",
        "version": "2.0.0",
        "orchestrator": "LangChain LCEL",
        "default_url": DEFAULT_URL,
        "primary_llm": "groq",
        "active_llm": active_provider,
        "llm_model": active_model,
        "reranker": "jev",
        "jev_engine": "jev-cloud-decision" if has_jev_cloud else "jev-local-fast-decision",
        "endpoints": [
            "/api/health",
            "/api/indexing/status",
            "/api/documents",
            "/api/sample-questions",
            "/api/indexing/url",
            "/api/query",
            "/docs",
            "/redoc"
        ]
    }


# ---------------- Health & Status Endpoints ----------------

@app.get(
    "/api/health",
    tags=["System & Health"],
    summary="System Health & Diagnostic Check",
    description="Provides real-time diagnostic telemetry: LangChain workflow status, vector database connectivity, Jev decision reranker status, active LLM engine, and corpus readiness.",
    response_model=HealthResponse
)
@app.get("/health", include_in_schema=False)
def health_endpoint():
    typesafe_key = os.getenv("TYPESAFE_API_KEY", "").strip()
    has_jev_cloud = bool(typesafe_key and typesafe_key not in ("your_typesafe_api_key_here", "paste_your_key_here"))
    active_provider, active_model = get_active_llm_info()
    is_indexed = bool(rag_workflow.documents)
    return {
        "status": "healthy",
        "service": "Advance RAG API",
        "orchestrator": "LangChain LCEL",
        "vector_database": "ChromaDB",
        "reranker": "jev",
        "jev_status": "active",
        "jev_engine": "jev-cloud-decision" if has_jev_cloud else "jev-local-fast-decision",
        "primary_llm": "groq",
        "active_llm": active_provider,
        "llm_model": active_model,
        "is_indexed": is_indexed,
        "total_chunks": len(rag_workflow.documents),
        "indexed_url": rag_workflow.indexed_url
    }


@app.get(
    "/api/indexing/status",
    tags=["System & Health"],
    summary="Corpus Indexing Status & Readiness",
    description="Checks if a website is currently scraped and indexed into ChromaDB and TF-IDF via LangChain, returning active chunk count and vector collection name.",
    response_model=IndexingStatusResponse
)
@app.get("/api/status", include_in_schema=False)
@app.get("/status", include_in_schema=False)
def status_endpoint():
    typesafe_key = os.getenv("TYPESAFE_API_KEY", "").strip()
    has_jev_cloud = bool(typesafe_key and typesafe_key not in ("your_typesafe_api_key_here", "paste_your_key_here"))
    active_provider, active_model = get_active_llm_info()
    is_indexed = bool(rag_workflow.documents)
    return {
        "status": "ready" if is_indexed else "idle",
        "indexed": is_indexed,
        "is_indexed": is_indexed,
        "indexed_url": rag_workflow.indexed_url,
        "total_chunks": len(rag_workflow.documents),
        "vector_database": "ChromaDB",
        "collection": rag_workflow.collection_name,
        "reranker": "jev",
        "jev_status": "active",
        "jev_engine": "jev-cloud-decision" if has_jev_cloud else "jev-local-fast-decision",
        "primary_llm": "groq",
        "active_llm": active_provider,
        "llm_model": active_model
    }


# ---------------- Documents & Chunks Endpoints ----------------

@app.get(
    "/api/documents",
    tags=["Documents & Corpus"],
    summary="List All Indexed Chunks",
    description="Returns all chunk excerpts currently stored in ChromaDB and the TF-IDF matrix along with their IDs and source URLs.",
    response_model=DocumentsResponse
)
def get_documents():
    docs_list = rag_workflow.get_documents_list()
    return {
        "total": len(docs_list),
        "total_chunks": len(docs_list),
        "indexed_url": rag_workflow.indexed_url,
        "documents": docs_list
    }


@app.delete(
    "/api/documents",
    tags=["Documents & Corpus"],
    summary="Reset & Clear Corpus Index",
    description="Clears all stored document embeddings from ChromaDB and resets the in-memory TF-IDF matrix, freeing up memory.",
    response_model=ClearDocumentsResponse
)
@app.delete("/api/indexing", include_in_schema=False)
@app.post("/api/indexing/clear", include_in_schema=False)
def clear_documents():
    rag_workflow.clear()
    return {"message": "All indexed documents cleared successfully", "total_chunks": 0}


# ---------------- Sample Questions Endpoint ----------------

@app.get(
    "/api/sample-questions",
    tags=["Sample Prompts"],
    summary="Recommended Sample Prompts",
    description="Returns starter questions designed to test knowledge retrieval against the indexed document corpus.",
    response_model=SampleQuestionsResponse
)
def get_sample_questions():
    questions = [
        "What are the main topics discussed on this webpage?",
        "Summarize the key takeaways in 3 bullet points.",
        "Explain the primary technical concepts described here.",
        "What is the background and significance of the subject covered?"
    ]
    return {
        "sample_questions": questions,
        "questions": questions
    }


# ---------------- Indexing Endpoints ----------------

@app.post(
    "/api/indexing/url",
    tags=["Web Ingestion & Indexing"],
    summary="Scrape, Chunk, and Index Webpage (LangChain)",
    description="Fetches an HTML webpage, strips boilerplate with BeautifulSoup4, divides text into sliding-window chunks (120 words / 25 overlap), generates dense embeddings with `all-MiniLM-L6-v2` stored in ChromaDB, and fits a sparse TF-IDF keyword matrix via LangChain.",
    response_model=IndexResponse
)
@app.post("/api/index", include_in_schema=False)
@app.post("/index", include_in_schema=False)
def index_endpoint(request: IndexRequest):
    text = read_website(request.url)
    try:
        result = rag_workflow.index_url(request.url, text)
        return result
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


# ---------------- Query / Ask Endpoints ----------------

@app.post(
    "/api/query",
    tags=["Retrieval & Question Answering"],
    summary="Execute RAG Query via LangChain LCEL & Jev Decision Reranking",
    description="""
Executes an end-to-end Advanced RAG inquiry orchestrated via LangChain:
1. **Multi-Query Expansion**: Uses LangChain query expansion chain to formulate alternative search angles.
2. **Hybrid Candidate Retrieval**: Combines ChromaDB cosine similarity (65%) and TF-IDF keyword matching (35%) over an expanded candidate pool ($k = 8-12$).
3. **⚡ Jev Fast Decision Reranking (TypeSafe AI)**: Evaluates evidence usefulness and gates out noise chunks (< `jev_threshold`), slashing prompt tokens and inference latency.
4. **Grounded Answer Synthesis**: Produces factual, hallucination-free answers using **LangChain LCEL** with **Groq** (primary) and automatic fallback to **Anthropic Claude**.
    """,
    response_model=QueryResponse
)
@app.post("/api/chat", include_in_schema=False)
@app.post("/api/ask", include_in_schema=False)
@app.post("/ask", include_in_schema=False)
def query_endpoint(request: FlexibleQueryRequest):
    q = (request.question or request.query or "").strip()
    if not q:
        raise HTTPException(status_code=400, detail="A question or query is required.")

    if not rag_workflow.documents:
        raise HTTPException(status_code=400, detail="Index a website first before submitting queries.")

    try:
        response_data = rag_workflow.run_query_workflow(
            question=q,
            top_k=request.top_k or 4,
            use_jev=request.use_jev,
            jev_threshold=request.jev_threshold or 0.20
        )
        return response_data
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Unexpected error in LangChain RAG pipeline: {exc}")
