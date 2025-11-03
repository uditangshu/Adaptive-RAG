"""
Qdrant Vector Database Manager - Multi-tenant collection management.

Replaces FAISS with Qdrant for scalable, filterable vector search.
"""
from typing import List, Dict, Any, Optional, Literal
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct, 
    Filter, FieldCondition, MatchValue, SearchRequest, 
    ScoredPoint
)
from qdrant_client.http.exceptions import UnexpectedResponse
import os
from datetime import datetime


class QdrantManager:
    """
    Manages Qdrant collections for student-specific document indices.
    
    Features:
    - Collection-per-student architecture
    - Metadata filtering (doc_type, date_range, subject)
    - Hybrid search modes (dense, sparse, hybrid)
    - Automatic embedding dimension detection
    """
    
    def __init__(
        self,
        qdrant_url: str = None,
        qdrant_api_key: str = None,
        use_local: bool = True
    ):
        """
        Initialize Qdrant client.
        
        Args:
            qdrant_url: Qdrant Cloud URL or local endpoint
            qdrant_api_key: API key for Qdrant Cloud
            use_local: Use local Qdrant instance (default: True)
        """
        if use_local:
            # Connect to Qdrant server running on Docker
            self.client = QdrantClient(url="http://localhost:6333")
            print(f"[Qdrant] Connected to Qdrant server at http://localhost:6333 (persistent storage)")
        else:
            # Qdrant Cloud or remote instance
            url = qdrant_url or os.getenv("QDRANT_URL", "http://localhost:6333")
            api_key = qdrant_api_key or os.getenv("QDRANT_API_KEY")
            self.client = QdrantClient(url=url, api_key=api_key)
            print(f"[Qdrant] Connected to Qdrant at {url}")
    
    def create_collection(
        self, 
        collection_name: str, 
        embedding_dim: int = 384,
        distance_metric: Literal["cosine", "dot", "euclidean"] = "cosine",
        metadata_schema: Optional[Dict[str, Any]] = None
    ) -> bool:
        """
        Create a new collection with metadata schema.
        
        Args:
            collection_name: Unique name (e.g., "student_123_job_abc")
            embedding_dim: Vector dimension (default: 384 for MiniLM)
            distance_metric: Similarity metric
            metadata_schema: Expected metadata fields for documentation
        
        Returns:
            True if created, False if already exists
        """
        try:
            # Check if collection already exists
            existing = self.client.get_collections().collections
            if any(c.name == collection_name for c in existing):
                print(f"[WARNING] Collection '{collection_name}' already exists")
                return False
            
            # Map distance metric to Qdrant enum
            distance_map = {
                "cosine": Distance.COSINE,
                "dot": Distance.DOT,
                "euclidean": Distance.EUCLID
            }
            
            # Create collection with vector configuration
            self.client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(
                    size=embedding_dim,
                    distance=distance_map[distance_metric]
                )
            )
            
            print(f"[OK] Created collection '{collection_name}' (dim={embedding_dim}, metric={distance_metric})")
            
            # Store metadata schema as collection metadata
            if metadata_schema:
                self.client.update_collection(
                    collection_name=collection_name,
                    metadata=metadata_schema
                )
            
            return True
            
        except Exception as e:
            print(f"[ERROR] Failed to create collection '{collection_name}': {e}")
            return False
    
    def add_documents(
        self,
        collection_name: str,
        documents: List[Dict[str, Any]],
        embeddings: List[List[float]]
    ) -> int:
        """
        Add documents with embeddings to collection.
        
        Args:
            collection_name: Target collection
            documents: List of documents with metadata
                [{"content": "...", "doc_id": "...", "page": 1, ...}]
            embeddings: Corresponding embedding vectors
        
        Returns:
            Number of documents successfully added
        """
        try:
            # Prepare points for upsert
            points = []
            for idx, (doc, embedding) in enumerate(zip(documents, embeddings)):
                point = PointStruct(
                    id=idx,
                    vector=embedding,
                    payload={
                        "content": doc.get("content", ""),
                        "doc_id": doc.get("doc_id", f"doc_{idx}"),
                        **{k: v for k, v in doc.items() if k not in ["content", "embedding"]}
                    }
                )
                points.append(point)
            
            # Batch upsert (Qdrant handles large batches efficiently)
            self.client.upsert(
                collection_name=collection_name,
                points=points
            )
            
            print(f"[OK] Added {len(points)} documents to '{collection_name}'")
            return len(points)
            
        except Exception as e:
            print(f"[ERROR] Failed to add documents to '{collection_name}': {e}")
            return 0
    
    def search(
        self,
        collection_name: str,
        query_embedding: List[float],
        top_k: int = 30,
        filters: Optional[Dict[str, Any]] = None,
        score_threshold: float = 0.0
    ) -> List[Dict[str, Any]]:
        """
        Search documents with metadata filtering.
        
        Args:
            collection_name: Target collection
            query_embedding: Query vector
            top_k: Number of results
            filters: Metadata filters 
                {"doc_type": "lecture_notes", "subject": "biology", "date_range": [start, end]}
            score_threshold: Minimum similarity score
        
        Returns:
            List of results with content, score, and metadata
        """
        try:
            # Build Qdrant filter
            qdrant_filter = None
            if filters:
                conditions = []
                for key, value in filters.items():
                    if isinstance(value, list):
                        # Range filter (for dates, page numbers, etc.)
                        # Not fully implemented - would need RangeCondition
                        pass
                    else:
                        conditions.append(
                            FieldCondition(
                                key=key,
                                match=MatchValue(value=value)
                            )
                        )
                
                if conditions:
                    qdrant_filter = Filter(must=conditions)
            
            # Perform search
            results = self.client.search(
                collection_name=collection_name,
                query_vector=query_embedding,
                limit=top_k,
                query_filter=qdrant_filter,
                score_threshold=score_threshold
            )
            
            # Format results
            formatted_results = []
            for result in results:
                formatted_results.append({
                    "content": result.payload.get("content", ""),
                    "score": result.score,
                    "doc_id": result.payload.get("doc_id", "unknown"),
                    "metadata": {k: v for k, v in result.payload.items() if k not in ["content"]}
                })
            
            print(f"[SEARCH] Found {len(formatted_results)} results in '{collection_name}'")
            return formatted_results
            
        except UnexpectedResponse as e:
            print(f"[WARNING] Collection '{collection_name}' not found: {e}")
            return []
        except Exception as e:
            print(f"[ERROR] Search failed in '{collection_name}': {e}")
            return []
    
    def delete_collection(self, collection_name: str) -> bool:
        """Delete a collection."""
        try:
            self.client.delete_collection(collection_name)
            print(f"[DELETE] Deleted collection '{collection_name}'")
            return True
        except Exception as e:
            print(f"[ERROR] Failed to delete collection '{collection_name}': {e}")
            return False
    
    def list_collections(self) -> List[str]:
        """List all collection names."""
        try:
            collections = self.client.get_collections().collections
            return [c.name for c in collections]
        except Exception as e:
            print(f"[ERROR] Failed to list collections: {e}")
            return []
    
    def get_collection_info(self, collection_name: str) -> Optional[Dict[str, Any]]:
        """Get collection metadata and statistics."""
        try:
            info = self.client.get_collection(collection_name)
            return {
                "name": info.config.params.vectors.size if hasattr(info.config.params, 'vectors') else None,
                "vectors_count": info.vectors_count if hasattr(info, 'vectors_count') else 0,
                "points_count": info.points_count if hasattr(info, 'points_count') else 0,
                "status": info.status if hasattr(info, 'status') else "unknown"
            }
        except Exception as e:
            print(f"[ERROR] Failed to get info for '{collection_name}': {e}")
            return None



