"""
ShieldMine FastAPI Application - Modular Architecture
====================================================

Main application entry point that orchestrates:
- Data management routes
- RAG system routes
- Statistical analysis routes
- NLP analysis routes
- Report generation routes

All business logic is separated into services, schemas, and routes.
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from routes import (
    data_router,
    rag_router,
    analysis_router,
    nlp_router,
    report_router
)


# Initialize FastAPI application
app = FastAPI(
    title="ShieldMine API",
    version="2.0.0",
    description="""
    **ShieldMine** - AI-Powered Mining Safety Analysis System
    
    Features:
    - **LangGraph RAG**: State-of-the-art retrieval with conditional routing
    - **Query Reformulation**: Domain terminology translation
    - **Adaptive Retrieval**: Query-type-aware document selection
    - **Statistical Analysis**: Chi-squared tests, clustering, PCA
    - **NLP Analysis**: Topic modeling, classification, summarization
    - **Safety Reports**: Comprehensive audit report generation
    
    Architecture:
    - **Schemas**: Pydantic models for request/response validation
    - **Services**: Business logic and state management
    - **Routes**: API endpoint definitions
    - **Agents**: LangGraph modular pipeline components
    """,
    docs_url="/docs",
    redoc_url="/redoc"
)


# CORS middleware for cross-origin requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Register route modules
app.include_router(data_router)
app.include_router(rag_router)
app.include_router(analysis_router)
app.include_router(nlp_router)
app.include_router(report_router)


@app.get("/", tags=["Health"])
def root():
    """Root endpoint - API status check."""
    return {
        "status": "ok",
        "message": "ShieldMine API v2.0 - Modular Architecture",
        "architecture": "LangGraph + Modular Services",
        "endpoints": {
            "data": "/data",
            "rag": "/rag",
            "analysis": "/analysis",
            "nlp": "/nlp",
            "reports": "/reports"
        }
    }


@app.get("/health", tags=["Health"])
def health():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "version": "2.0.0"
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
