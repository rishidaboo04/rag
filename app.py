"""
FastAPI RAG System with Role-Based Document Access Control
===========================================================

This module implements a secure RAG (Retrieval-Augmented Generation) system with 
department-based access control. The key security feature is that document filtering
is enforced at the RETRIEVER level, not the LLM level. This means:

1. Users can ONLY retrieve documents from their authorized departments
2. The LLM never sees documents the user shouldn't access
3. Access control is enforced server-side based on session tokens
4. Clients cannot bypass security by manipulating requests

Security Architecture:
- Authentication: UUID session tokens mapped to user credentials
- Authorization: Department-based document filtering at retrieval time
- Session Management: In-memory token store (use Redis/DB in production)
"""

import os
import uuid
import logging
from pathlib import Path
from typing import Dict, List, Optional
from contextlib import asynccontextmanager

from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, HTTPException, Depends, Header
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from haystack import Document, Pipeline
from haystack.document_stores.in_memory import InMemoryDocumentStore
from haystack.components.retrievers.in_memory import InMemoryEmbeddingRetriever
from haystack.components.embedders import SentenceTransformersDocumentEmbedder, SentenceTransformersTextEmbedder
from haystack.components.builders import ChatPromptBuilder
from haystack.dataclasses import ChatMessage
from haystack.components.generators.chat import OpenAIChatGenerator
from haystack.utils import Secret

# ============================================================================
# LOGGING CONFIGURATION
# ============================================================================
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ============================================================================
# USER DATABASE (Mock - Use a real database in production)
# ============================================================================
# This dictionary simulates a user database with password hashes and department access.
# In production, use proper password hashing (bcrypt/argon2) and a secure database.

USERS = {
    "alice": {"password": "hr123", "departments": ["HR"]},
    "bob": {"password": "eng456", "departments": ["Engineering"]},
    "carol": {"password": "phys789", "departments": ["Physics"]},
    "david": {"password": "multi999", "departments": ["Engineering", "Physics"]},
    "admin": {"password": "admin000", "departments": []}  # Empty list = access to ALL departments
}

# ============================================================================
# IN-MEMORY SESSION STORE
# ============================================================================
# Maps session tokens to user information. In production, use Redis or a database
# with TTL (time-to-live) for automatic session expiration.
#
# Structure: {token: {"username": str, "departments": List[str]}}

sessions: Dict[str, Dict] = {}

# ============================================================================
# GLOBAL STATE FOR RAG COMPONENTS
# ============================================================================
# These are initialized at startup and shared across all requests.

document_store: Optional[InMemoryDocumentStore] = None
rag_pipeline: Optional[Pipeline] = None
use_mock_generator: bool = False

# ============================================================================
# PYDANTIC MODELS (Request/Response Schemas)
# ============================================================================

class LoginRequest(BaseModel):
    """Request body for user login."""
    username: str = Field(..., description="Username for authentication")
    password: str = Field(..., description="User password")


class LoginResponse(BaseModel):
    """Response after successful login."""
    message: str
    token: str = Field(..., description="Session token for authenticated requests")
    username: str
    departments: List[str] = Field(..., description="Departments the user has access to")
    access_level: str = Field(..., description="Human-readable access level description")


class QueryRequest(BaseModel):
    """Request body for querying the RAG system."""
    question: str = Field(..., min_length=1, description="The question to ask the RAG system")


class RetrievedDocument(BaseModel):
    """A document retrieved from the document store."""
    title: str
    department: str
    content: str
    score: Optional[float] = None


class QueryResponse(BaseModel):
    """Response from a RAG query."""
    answer: str = Field(..., description="The generated answer from the LLM or mock generator")
    retrieved_documents: List[RetrievedDocument] = Field(
        ..., description="Documents retrieved based on user's access level"
    )
    filter_used: Optional[Dict] = Field(
        None, description="The department filter applied to the retrieval"
    )
    user: str = Field(..., description="The authenticated user who made the query")
    access_level: str = Field(..., description="User's access level")
    mock_generator_used: bool = Field(
        ..., description="Whether the mock generator was used instead of real LLM"
    )


class LogoutResponse(BaseModel):
    """Response after logout."""
    message: str


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    document_count: int
    pipeline_ready: bool
    llm_mode: str


# ============================================================================
# DEPARTMENT-BASED FILTER BUILDER 
# ============================================================================

def build_filter(departments: List[str]) -> Optional[Dict]:
    """
    Build a Haystack filter from a list of department names.
    
    SECURITY NOTE: This is the core of our access control system.
    The filter is applied at the RETRIEVER level, meaning:
    - Documents outside the user's departments are NEVER retrieved
    - The LLM cannot see or reference unauthorized documents
    - This is more secure than filtering LLM output, which could leak information
    
    Args:
        departments: List of department names the user can access.
                     Empty list means admin access (no filter = all docs).
    
    Returns:
        Haystack filter dict, or None for admin access (no restrictions).
    
    Examples:
        build_filter(["HR"]) -> {"field": "meta.department", "operator": "==", "value": "HR"}
        build_filter(["HR", "Engineering"]) -> {"operator": "OR", "conditions": [...]}
        build_filter([]) -> None (admin, no filter)
    """
    # Empty departments list = admin with access to everything
    if not departments:
        return None
    
    # Single department: simple equality filter
    if len(departments) == 1:
        return {"field": "meta.department", "operator": "==", "value": departments[0]}
    
    # Multiple departments: OR condition across all allowed departments
    return {
        "operator": "OR",
        "conditions": [
            {"field": "meta.department", "operator": "==", "value": d} 
            for d in departments
        ]
    }


# ============================================================================
# MOCK GENERATOR (Used when GROQ_API_KEY is not available)
# ============================================================================

def mock_generate_response(documents: List[Document], question: str) -> str:
    """
    Generate a mock response by summarizing retrieved documents.
    
    This is used as a fallback when GROQ_API_KEY is not set.
    It concatenates document contents and provides a simple summary.
    
    In production, you might want to use a local model (e.g., llama.cpp)
    as a fallback instead of this mock implementation.
    
    Args:
        documents: Retrieved documents from the document store
        question: The user's question
    
    Returns:
        A mock answer based on document contents
    """
    if not documents:
        return "No documents found matching your query within your authorized departments."
    
    # Combine document contents
    combined = " ".join([doc.content for doc in documents])
    
    # Create a simple summary (first 500 chars + indication of truncation)
    summary = combined[:500]
    if len(combined) > 500:
        summary += "..."
    
    return f"[MOCK GENERATOR - No LLM API Key] Based on {len(documents)} retrieved document(s): {summary}"


# ============================================================================
# DOCUMENT STORE SETUP
# ============================================================================

def setup_document_store() -> InMemoryDocumentStore:
    """
    Initialize the document store with sample documents.
    
    Each document has metadata including:
    - title: Human-readable document title
    - department: The department that owns this document (used for access control)
    
    The department metadata is CRITICAL for security - it's used by build_filter()
    to restrict which documents users can access.
    """
    logger.info("Initializing document store...")
    
    docs = [
        # -----------------
        # HR DOCUMENTS (3)
        # -----------------
        Document(
            content=(
                "The HR department's position on renewable energy focuses on corporate responsibility, "
                "employee well-being, and long-term sustainability. HR supports company-wide renewable "
                "energy initiatives because they align with environmental values, improve employer branding, "
                "and contribute to a healthier workplace culture. HR policies encourage green benefits, "
                "remote work to reduce carbon footprints, and sustainability training for employees."
            ),
            meta={
                "title": "HR Policy on Renewable Energy and Sustainability",
                "department": "HR"
            }
        ),
        Document(
            content=(
                "HR manages an employee benefits program that includes incentives for using public transit, "
                "subsidies for electric vehicle purchases, and grants for home energy-efficiency upgrades. "
                "These programs are designed to lower commuting emissions, reduce household energy demand, "
                "and increase employee satisfaction and retention through tangible sustainability benefits."
            ),
            meta={
                "title": "Employee Benefits & Green Incentives",
                "department": "HR"
            }
        ),
        Document(
            content=(
                "The People & Culture team runs a sustainability training series that educates staff on "
                "corporate goals, low-carbon workplace practices, and how individual teams can propose "
                "green initiatives. HR coordinates cross-departmental committees to collect employee ideas "
                "and translate them into pilot projects with executive sponsorship."
            ),
            meta={
                "title": "Sustainability Training & Employee Engagement",
                "department": "HR"
            }
        ),

        # -----------------
        # ENGINEERING DOCUMENTS (3)
        # -----------------
        Document(
            content=(
                "A recent engineering feasibility study analyzed rooftop solar deployment across the corporate "
                "estate. The study quantified expected energy generation, site-specific constraints, payback "
                "periods, and integration points with existing electrical infrastructure and building management systems."
            ),
            meta={
                "title": "Rooftop Solar Feasibility Study",
                "department": "Engineering"
            }
        ),
        Document(
            content=(
                "Engineering's design notes for battery energy storage outline chemistry choices, thermal "
                "management, modularity for scaling, and control algorithms for peak-shaving and UPS functionality. "
                "Key trade-offs include energy density, lifecycle cost, and maintenance windows for safe operation."
            ),
            meta={
                "title": "Battery Energy Storage Design Notes",
                "department": "Engineering"
            }
        ),
        Document(
            content=(
                "The data center efficiency project documents practical measures to reduce power usage: "
                "server consolidation, dynamic workload scheduling, chilled-water system optimization, and "
                "on-site microgrid integration for improved resilience and lower grid energy consumption."
            ),
            meta={
                "title": "Data Center Energy Efficiency & Microgrid Integration",
                "department": "Engineering"
            }
        ),

        # -----------------
        # PHYSICS DOCUMENTS (3)
        # -----------------
        Document(
            content=(
                "Research on photovoltaic materials compares silicon, perovskite, and multi-junction cells. "
                "The document outlines bandgap engineering, carrier recombination losses, and laboratory "
                "measurements of conversion efficiency under standard testing conditions."
            ),
            meta={
                "title": "Photovoltaic Materials & Conversion Efficiency",
                "department": "Physics"
            }
        ),
        Document(
            content=(
                "A fluid-dynamics analysis of wind-turbine blade profiles examines lift-to-drag ratios, "
                "stall behavior, and turbulence effects at different Reynolds numbers. The report includes "
                "modeling results and experimental validation for mid-scale turbines."
            ),
            meta={
                "title": "Wind Turbine Aerodynamics Study",
                "department": "Physics"
            }
        ),
        Document(
            content=(
                "Thermodynamics and energy-conversion limits are summarized for various renewable systems. "
                "The note includes Carnot efficiency considerations for heat engines, second-law losses in "
                "conversion chains, and idealized bounds on maximum extractable work from given resource flows."
            ),
            meta={
                "title": "Thermodynamic Limits & Energy Conversion Theory",
                "department": "Physics"
            }
        ),
    ]
    
    store = InMemoryDocumentStore()
    embedder = SentenceTransformersDocumentEmbedder(model="sentence-transformers/all-MiniLM-L6-v2")
    embedder.warm_up()
    
    docs_with_embeddings = embedder.run(docs)
    store.write_documents(docs_with_embeddings["documents"])
    
    logger.info(f"Loaded {store.count_documents()} documents")
    for doc in store.filter_documents():
        logger.info(f"  - [{doc.meta['department']}] {doc.meta['title']}")
    
    return store


# ============================================================================
# RAG PIPELINE SETUP
# ============================================================================

def setup_pipeline(store: InMemoryDocumentStore) -> Pipeline:
    """
    Build the RAG pipeline with embedder, retriever, prompt builder, and LLM.
    
    Pipeline Flow:
    1. text_embedder: Converts user question to vector embedding
    2. retriever: Finds similar documents (WITH DEPARTMENT FILTER)
    3. prompt_builder: Constructs the prompt with retrieved context
    4. llm: Generates the final answer
    
    SECURITY NOTE: The retriever applies the department filter, so the LLM
    only ever sees documents the user is authorized to access.
    """
    global use_mock_generator
    
    logger.info("Building RAG pipeline...")
    
    # Check if we have an API key for the LLM
    groq_api_key = os.environ.get("GROQ_API_KEY")
    
    if not groq_api_key:
        logger.warning("GROQ_API_KEY not set - using mock generator")
        use_mock_generator = True
    else:
        logger.info("GROQ_API_KEY found - using Groq LLM")
        use_mock_generator = False
    
    # Build the pipeline components
    text_embedder = SentenceTransformersTextEmbedder(model="sentence-transformers/all-MiniLM-L6-v2")
    retriever = InMemoryEmbeddingRetriever(document_store=store)
    
    pipeline = Pipeline()
    pipeline.add_component("text_embedder", text_embedder)
    pipeline.add_component("retriever", retriever)
    
    # Only add LLM components if we have an API key
    if not use_mock_generator:
        prompt_builder = ChatPromptBuilder(template=[
            ChatMessage.from_user(
                "Given the following information, answer the question.\n\n"
                "Context:\n{% for document in documents %}{{ document.content }}\n{% endfor %}\n"
                "Question: {{question}}\nAnswer:"
            )
        ])
        llm = OpenAIChatGenerator(
            api_key=Secret.from_env_var("GROQ_API_KEY"),
            model="llama-3.3-70b-versatile",
            api_base_url="https://api.groq.com/openai/v1"
        )
        
        pipeline.add_component("prompt_builder", prompt_builder)
        pipeline.add_component("llm", llm)
        
        # Connect all components
        pipeline.connect("text_embedder.embedding", "retriever.query_embedding")
        pipeline.connect("retriever.documents", "prompt_builder.documents")
        pipeline.connect("prompt_builder.prompt", "llm.messages")
    else:
        # Mock mode: only connect embedder to retriever
        pipeline.connect("text_embedder.embedding", "retriever.query_embedding")
    
    logger.info("Pipeline ready")
    return pipeline


# ============================================================================
# FASTAPI APPLICATION
# ============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan handler for startup and shutdown events.
    Initializes the document store and RAG pipeline on startup.
    """
    global document_store, rag_pipeline
    
    logger.info("=" * 60)
    logger.info("STARTING RAG API SERVER")
    logger.info("=" * 60)
    
    # Initialize RAG components
    document_store = setup_document_store()
    rag_pipeline = setup_pipeline(document_store)
    
    logger.info("=" * 60)
    logger.info("SERVER READY")
    logger.info("=" * 60)
    
    yield
    
    # Cleanup on shutdown
    logger.info("Shutting down RAG API server...")
    sessions.clear()


app = FastAPI(
    title="Department-Based RAG API",
    description=(
        "A secure RAG system with role-based document access control. "
        "Users can only query documents from their authorized departments."
    ),
    version="1.0.0",
    lifespan=lifespan
)

# Enable CORS for all origins (demo purposes - restrict in production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================================
# AUTHENTICATION DEPENDENCY
# ============================================================================

async def get_current_user(authorization: str = Header(..., description="Bearer token")) -> Dict:
    """
    FastAPI dependency to validate session tokens and get user info.
    
    This dependency:
    1. Extracts the token from the Authorization header
    2. Looks up the token in the session store
    3. Returns user info if valid, raises 401 if invalid
    
    SECURITY NOTE: The department list returned here is used for filtering.
    It comes from the SERVER's session store, NOT from the client request.
    This prevents clients from escalating their access privileges.
    
    Args:
        authorization: Bearer token from request header
    
    Returns:
        Dict with username and departments
    
    Raises:
        HTTPException 401 if token is invalid or missing
    """
    if not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=401,
            detail="Invalid authorization header format. Use 'Bearer <token>'"
        )
    
    token = authorization.replace("Bearer ", "")
    
    if token not in sessions:
        raise HTTPException(
            status_code=401,
            detail="Invalid or expired session token. Please login again."
        )
    
    return sessions[token]


# ============================================================================
# API ENDPOINTS
# ============================================================================

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """
    Health check endpoint.
    Returns the status of the RAG system including document count and pipeline state.
    """
    return HealthResponse(
        status="healthy",
        document_count=document_store.count_documents() if document_store else 0,
        pipeline_ready=rag_pipeline is not None,
        llm_mode="mock" if use_mock_generator else "groq"
    )


@app.post("/login", response_model=LoginResponse, tags=["Authentication"])
async def login(request: LoginRequest):
    """
    Authenticate a user and create a session.
    
    Returns a session token that must be included in subsequent requests
    as a Bearer token in the Authorization header.
    
    The session stores the user's department access, which is used
    to filter documents during queries.
    """
    username = request.username
    password = request.password
    
    # Validate credentials
    if username not in USERS:
        logger.warning(f"Login attempt for unknown user: {username}")
        raise HTTPException(status_code=401, detail="Invalid username or password")
    
    if USERS[username]["password"] != password:
        logger.warning(f"Invalid password for user: {username}")
        raise HTTPException(status_code=401, detail="Invalid username or password")
    
    # Create session token
    token = str(uuid.uuid4())
    departments = USERS[username]["departments"]
    
    # Store session
    sessions[token] = {
        "username": username,
        "departments": departments
    }
    
    # Determine access level description
    access_level = "Admin (All Departments)" if not departments else ", ".join(departments)
    
    logger.info(f"User logged in: {username} (Access: {access_level})")
    
    return LoginResponse(
        message="Login successful",
        token=token,
        username=username,
        departments=departments,
        access_level=access_level
    )


@app.post("/logout", response_model=LogoutResponse, tags=["Authentication"])
async def logout(user: Dict = Depends(get_current_user), authorization: str = Header(...)):
    """
    Logout the current user and invalidate their session token.
    """
    token = authorization.replace("Bearer ", "")
    username = user["username"]
    
    # Remove session
    if token in sessions:
        del sessions[token]
    
    logger.info(f"User logged out: {username}")
    
    return LogoutResponse(message=f"Goodbye, {username}. Session invalidated.")


@app.post("/query", response_model=QueryResponse, tags=["RAG"])
async def query(request: QueryRequest, user: Dict = Depends(get_current_user)):
    """
    Query the RAG system with department-based access control.
    
    SECURITY: The department filter is determined by the user's session,
    NOT by any client-provided parameter. This ensures users can only
    access documents from their authorized departments.
    
    The filter is applied at the RETRIEVER level, which means:
    1. Only authorized documents are retrieved from the store
    2. The LLM only sees documents the user can access
    3. There's no possibility of prompt injection to access other docs
    
    Audit logging records the query, user, filter, and retrieved documents.
    """
    username = user["username"]
    departments = user["departments"]
    question = request.question
    
    # Build the department filter based on user's access level
    # NOTE: This comes from the SERVER's session store, not the client
    filter_config = build_filter(departments)
    access_level = "Admin (All Departments)" if not departments else ", ".join(departments)
    
    logger.info(f"Query from {username}: '{question}'")
    logger.info(f"Filter applied: {filter_config}")
    
    # Build pipeline parameters
    params = {
        "text_embedder": {"text": question},
    }
    
    # Add filter if user has department restrictions
    if filter_config:
        params["retriever"] = {"filters": filter_config}
    
    try:
        # Run the pipeline
        if use_mock_generator:
            # Mock mode: only get retrieved documents
            response = rag_pipeline.run(params, include_outputs_from={"retriever"})
            retrieved_docs = response["retriever"]["documents"]
            answer = mock_generate_response(retrieved_docs, question)
        else:
            # Full mode: get both retriever and LLM outputs
            params["prompt_builder"] = {"question": question}
            response = rag_pipeline.run(params, include_outputs_from={"retriever", "llm"})
            retrieved_docs = response["retriever"]["documents"]
            answer = response["llm"]["replies"][0].text
        
        # Format retrieved documents for response
        retrieved = [
            RetrievedDocument(
                title=doc.meta.get("title", "Untitled"),
                department=doc.meta.get("department", "Unknown"),
                content=doc.content,
                score=doc.score if hasattr(doc, 'score') else None
            )
            for doc in retrieved_docs
        ]
        
        # Audit logging
        logger.info(f"Retrieved {len(retrieved_docs)} documents for {username}")
        for doc in retrieved_docs:
            logger.info(f"  - [{doc.meta['department']}] {doc.meta['title']}")
        logger.info(f"Answer generated ({len(answer)} chars)")
        
        return QueryResponse(
            answer=answer,
            retrieved_documents=retrieved,
            filter_used=filter_config,
            user=username,
            access_level=access_level,
            mock_generator_used=use_mock_generator
        )
        
    except Exception as e:
        logger.error(f"Query error for {username}: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Query processing failed: {str(e)}")


# ============================================================================
# SERVE FRONTEND
# ============================================================================
# Serve the index.html file at the root URL so users only need to run one server.
# The frontend is served from the same directory as this app.py file.

@app.get("/", include_in_schema=False)
async def serve_frontend():
    """
    Serve the frontend index.html at the root URL.
    This allows running a single server for both API and frontend.
    """
    frontend_path = Path(__file__).parent / "index.html"
    if frontend_path.exists():
        return FileResponse(frontend_path, media_type="text/html")
    else:
        return {"message": "Frontend not found. Place index.html in the same directory as app.py."}


# ============================================================================
# HOW TO RUN
# ============================================================================
"""
How to Run This Application
===========================

1. Set up a virtual environment:
   python -m venv venv
   
   # Windows:
   .\venv\Scripts\Activate.ps1
   
   # Linux/Mac:
   source venv/bin/activate

2. Install dependencies:
   pip install fastapi uvicorn python-dotenv haystack-ai sentence-transformers

3. (Optional) Set GROQ_API_KEY for real LLM responses:
   # Windows PowerShell:
   $env:GROQ_API_KEY = "your-groq-api-key"
   
   # Linux/Mac:
   export GROQ_API_KEY="your-groq-api-key"
   
   Without this, the system uses a mock generator that summarizes retrieved docs.

4. Run the server:
   uvicorn app:app --reload --host 0.0.0.0 --port 8000

5. Access Swagger UI:
   Open http://localhost:8000/docs in your browser

6. Example curl commands:

   # Health check:
   curl http://localhost:8000/health

   # Login as HR user:
   curl -X POST http://localhost:8000/login \
     -H "Content-Type: application/json" \
     -d '{"username": "alice", "password": "hr123"}'
   
   # Save the token from the response, then query:
   curl -X POST http://localhost:8000/query \
     -H "Content-Type: application/json" \
     -H "Authorization: Bearer YOUR_TOKEN_HERE" \
     -d '{"question": "What is the HR policy on renewables?"}'
   
   # Login as admin (access to all departments):
   curl -X POST http://localhost:8000/login \
     -H "Content-Type: application/json" \
     -d '{"username": "admin", "password": "admin000"}'

   # Logout:
   curl -X POST http://localhost:8000/logout \
     -H "Authorization: Bearer YOUR_TOKEN_HERE"

Test Users:
-----------
| Username | Password   | Departments              |
|----------|------------|--------------------------|
| alice    | hr123      | HR                       |
| bob      | eng456     | Engineering              |
| carol    | phys789    | Physics                  |
| david    | multi999   | Engineering, Physics     |
| admin    | admin000   | All (no restrictions)    |
"""

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
