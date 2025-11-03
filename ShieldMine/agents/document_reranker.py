"""
Document Reranker Agent - Reranks documents using cross-encoder.
"""
from typing import List
from langchain_core.documents import Document


class DocumentReranker:
    """Reranks documents using cross-encoder for improved relevance."""
    
    def __init__(self, reranker_model=None):
        """Initialize with reranker model."""
        self.reranker = reranker_model
    
    def rerank(self, query: str, documents: List[Document], top_k: int = 20, 
               query_type: str = 'specific') -> List[Document]:
        """Rerank documents based on query type.
        
        Args:
            query: Search query
            documents: Documents to rerank
            top_k: Number of documents to return
            query_type: Type of query (aggregation/analytical/specific)
            
        Returns:
            Reranked documents
        """
        if not documents:
            return []
        
        # Adaptive reranking based on query type
        if query_type == 'aggregation':
            # For aggregation: return ALL if reasonable count
            if len(documents) <= 100:
                print(f"[OK] Returning all {len(documents)} docs (no reranking)")
                return documents
            else:
                # Light reranking for very large sets
                top_k = min(150, len(documents))
        
        # Perform reranking if model available
        if not self.reranker:
            print(f"[FAST] No reranker, returning top {top_k} docs")
            return documents[:top_k]
        
        try:
            pairs = [(query, doc.page_content) for doc in documents]
            scores = self.reranker.predict(pairs)
            doc_score_pairs = list(zip(documents, scores))
            doc_score_pairs.sort(key=lambda x: x[1], reverse=True)
            reranked = [doc for doc, score in doc_score_pairs[:top_k]]
            print(f"[FAST] Reranked to top {len(reranked)} docs")
            return reranked
        except Exception as e:
            print(f"[WARNING] Reranking failed: {e}")
            return documents[:top_k]
