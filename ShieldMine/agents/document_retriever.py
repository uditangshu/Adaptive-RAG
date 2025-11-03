"""
Document Retriever Agent - Handles retrieval from BM25 and vector stores.
"""
from typing import List, Dict, Any
from langchain_core.documents import Document
from utils.ensemble_retriever import EnsembleRetriever


class DocumentRetriever:
    """Retrieves documents using hybrid BM25 + vector search."""
    
    def __init__(self, ensemble_retriever: EnsembleRetriever = None):
        """Initialize with ensemble retriever."""
        self.ensemble_retriever = ensemble_retriever
    
    def retrieve(self, query: str, top_k: int = 200) -> List[Document]:
        if not self.ensemble_retriever:
            return []
        
        try:
            print(f"[SEARCH] Searching for: '{query}'")
            docs = self.ensemble_retriever.invoke(query)
            print(f"[STATS] Retrieved {len(docs)} documents from ensemble (BM25 + Vector)")
            return docs[:top_k]
        except Exception as e:
            print(f" Retrieval error: {e}")
            return []
    
    def filter_by_metadata(self, documents: List[Document], filters: Dict[str, str]) -> List[Document]:
        if not filters:
            return documents
        
        filtered = []
        for doc in documents:
            if not hasattr(doc, 'metadata') or not doc.metadata:
                continue
            
            match = True
            for key, value in filters.items():
                if key in doc.metadata:
                    if str(doc.metadata[key]).lower() != str(value).lower():
                        match = False
                        break
            
            if match:
                filtered.append(doc)
        
        if filtered:
            print(f"[SEARCH] Filtered to {len(filtered)} documents (filters: {filters})")
            return filtered
        
        return documents  # Fallback if no matches
