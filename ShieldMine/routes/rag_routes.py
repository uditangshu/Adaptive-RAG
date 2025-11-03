"""
RAG system routes - Building, querying, and cache management.
"""
from fastapi import APIRouter
from typing import Dict, Any
from schemas import RAGBuildRequest, AskRequest
from services import RAGService


router = APIRouter(prefix="/rag", tags=["RAG System"])


@router.post("/build")
def build_rag(req: RAGBuildRequest) -> Dict[str, Any]:
    """
    Build RAG (Retrieval-Augmented Generation) system with LangGraph architecture.
    
    Initializes:
    - Embedding model (BGE or Gemini)
    - Cross-encoder reranker (MiniLM-L-6-v2 for speed)
    - Hybrid retriever (BM25 + Vector Search)
    - LLM (Gemini 2.0 Flash Exp - 1M token context)
    - LangGraph state machine with 6 nodes
    
    Features:
    - Query reformulation (domain terminology translation)
    - Query classification (aggregation/analytical/specific)
    - Metadata filtering (year, state auto-detection)
    - Adaptive reranking (conditional routing)
    - Answer generation (comprehensive responses)
    
    Returns:
    - Document count
    - Model configuration
    - Architecture details (LangGraph)
    - Retrieval strategy parameters
    """
    return RAGService.build_rag(req)


@router.post("/ask")
def ask_question(req: AskRequest) -> Dict[str, Any]:
    """
    Ask a question using LangGraph RAG pipeline.
    
    Pipeline Stages:
    1. Query Reformulation: Translates domain terminology
       Example: "methane accidents" → "gas accidents OR explosive gas"
    
    2. Query Classification: Detects intent and filters
       - Aggregation: "list all 2021 accidents" → year:2021, limit:100
       - Analytical: "common causes in Queensland" → state:QLD, limit:40
       - Specific: "tell me about Tawa Mine" → limit:10
    
    3. Document Retrieval: Hybrid search (BM25 + FAISS)
       - Retrieves top-k from keyword and semantic indices
       - Ensemble merging with RRF (Reciprocal Rank Fusion)
    
    4. Metadata Filtering: Applies detected filters (conditional)
       - Skipped if no filters detected (performance optimization)
    
    5. Document Reranking: Cross-encoder scoring (conditional)
       - Aggregation ≤50 docs: No reranking (keeps all)
       - Aggregation >50 docs: Light reranking to 50
       - Analytical: Rerank to 40
       - Specific: Rerank to 10
    
    6. Answer Generation: LLM synthesis with citations
       - Uses context from retrieved documents
       - Provides comprehensive answer
       - Lists all sources with metadata
    
    Returns:
    - Generated answer
    - Number of sources used
    - Query type (aggregation/analytical/specific)
    - Reformulated query
    - Pipeline stage information
    - Execution time (optional)
    
    Example Queries:
    - "List all 2021 accidents" → Pre-filters to year:2021, returns all ~43 matches
    - "What are common causes of methane explosions?" → Reformulated, analyzed across 40 docs
    - "Tell me about the Tawa Mine incident" → Focused retrieval, detailed answer
    """
    return RAGService.ask_question(req)


@router.get("/cache/info")
def get_cache_info() -> Dict[str, Any]:
    """
    Get embeddings cache information.
    
    Returns:
    - Cache directory path
    - Number of cached models
    - Total cache size
    - Individual model cache sizes
    """
    return RAGService.get_cache_info()


@router.post("/cache/clear")
def clear_cache() -> Dict[str, str]:
    """
    Clear all embeddings cache.
    
    This will force re-computation of all embeddings on next RAG build.
    Use this if you suspect cache corruption or want to free disk space.
    """
    return RAGService.clear_cache()
