"""
Pydantic schemas for API request/response models.
"""
from pydantic import BaseModel
from typing import List, Optional


class RAGBuildRequest(BaseModel):
    """
    RAG Configuration with Adaptive Retrieval Strategy.
    
    The system automatically adapts based on query type:
    
    - AGGREGATION queries ("all 2021 accidents", "list incidents"):
      * Auto-detects year/state filters from query
      * Rebuilds retriever with pre-filtered data
      * Returns ALL matching documents (up to 100)
      * Example: "2021 accidents" → filters to 35 docs → returns all 35
    
    - ANALYTICAL queries ("common causes", "trends"):
      * Retrieves diverse sample (40 docs)
      * Analyzes patterns across documents
    
    - SPECIFIC queries ("tell me about incident X"):
      * Focused retrieval (10 docs)
      * Detailed answer from top matches
    
    Configuration parameters affect base retrieval (before adaptation).
    """
    embedding_model: str = "BAAI/bge-base-en-v1.5"  # 768-dim embeddings, SOTA for CPU
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"  # Fast: 22M params, ~10x faster than BGE
    bm25_weight: float = 0.5  # Weight for keyword vs semantic (0-1)
    bm25_k: int = 50  # Base BM25 retrieval limit
    vector_k: int = 50  # Base vector retrieval limit
    rerank_top_k: int = 20  # Base reranking limit (overridden by adaptive strategy)
    use_gemini: bool = False  # Use Google Gemini embeddings instead of local BGE


class AskRequest(BaseModel):
    """
    Ask a question to the RAG system.
    
    The system uses adaptive retrieval:
    - Automatically detects query type (aggregation/analytical/specific)
    - Extracts filters (year, state) from natural language
    - Adjusts retrieval strategy accordingly
    
    Examples:
    - "List all 2021 accidents" → Pre-filters to 2021, returns all matches
    - "What are common causes in Queensland?" → Filters by state, analyzes patterns
    - "Tell me about the Tawa Mine incident" → Focused retrieval, detailed answer
    """
    question: str
    top_k: int = 5  # Optional override for reranking limit (adaptive strategy determines optimal value)


class TopicsRequest(BaseModel):
    n_topics: int = 5
    method: str = "lda"  # lda | lsa | nmf


class SummarizeRequest(BaseModel):
    texts: List[str]


class ClassifyRequest(BaseModel):
    texts: List[str]
