"""
LangGraph State Models - Type definitions for RAG pipeline state.
"""
from typing import TypedDict, List, Dict, Any, Optional
from langchain_core.documents import Document


class RAGState(TypedDict):
    """State passed through LangGraph RAG pipeline."""
    # Input
    question: str
    override_k: Optional[int]
    
    # Step 1: Reformulation
    reformulated_query: str
    
    # Step 2: Classification
    query_type: str  # aggregation | analytical | specific
    filters: Dict[str, str]  # e.g., {'year': '2021'}
    recommended_k: int
    
    # Step 3: Retrieval
    retrieved_docs: List[Document]
    
    # Step 4: Filtering
    filtered_docs: List[Document]
    
    # Step 5: Reranking
    reranked_docs: List[Document]
    
    # Step 6: Generation
    answer: str
    
    # Metadata
    error: Optional[str]
    pipeline_stage: str
