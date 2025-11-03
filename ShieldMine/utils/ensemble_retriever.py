"""
Custom EnsembleRetriever implementation for combining BM25 and vector retrievers.
Uses Reciprocal Rank Fusion (RRF) for better document scoring.
"""
from typing import List, Any
from langchain_core.documents import Document


class EnsembleRetriever:
    """Ensemble retriever that combines multiple retrievers with weighted RRF scoring.
    
    Compatible with LangChain 1.0+ without BaseRetriever inheritance issues.
    """
    
    def __init__(self, retrievers: List[Any], weights: List[float], c: int = 60):
        """Initialize ensemble retriever.
        
        Args:
            retrievers: List of retrievers to combine (must have invoke() method)
            weights: Weights for each retriever (should sum to 1.0)
            c: RRF constant for rank fusion (default 60)
        """
        self.retrievers = retrievers
        self.weights = weights
        self.c = c
    
    def invoke(self, query: str) -> List[Document]:
        """Get relevant documents using Reciprocal Rank Fusion (RRF).
        
        RRF Score = sum(weight / (c + rank)) for each retriever
        This gives higher scores to documents that appear in multiple retrievers
        and rewards higher rankings.
        
        Args:
            query: Search query
            
        Returns:
            List of documents sorted by RRF score
        """
        # Collect documents from all retrievers with their ranks
        all_docs = {}  # {content: {'doc': Document, 'score': float}}
        
        for retriever, weight in zip(self.retrievers, self.weights):
            docs = retriever.invoke(query)
            
            # Assign RRF scores based on rank position
            for rank, doc in enumerate(docs):
                content = doc.page_content
                # RRF formula: weight / (c + rank)
                rrf_score = weight / (self.c + rank + 1)
                
                if content in all_docs:
                    # Document appears in multiple retrievers - add scores
                    all_docs[content]['score'] += rrf_score
                else:
                    # New document
                    all_docs[content] = {
                        'doc': doc,
                        'score': rrf_score
                    }
        
        # Sort by RRF score (higher is better) and return documents
        sorted_docs = sorted(all_docs.values(), key=lambda x: x['score'], reverse=True)
        return [item['doc'] for item in sorted_docs]
