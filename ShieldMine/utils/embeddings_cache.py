"""
Embeddings cache management for persistent storage of vector embeddings.
"""
import os
import pickle
import hashlib
import json
from typing import Optional, Dict, Any
from pathlib import Path


class EmbeddingsCache:
    """Manages persistent storage and retrieval of embeddings."""
    
    def __init__(self, cache_dir: str = ".cache/embeddings"):
        
        # Resolve cache directory relative to project root
        project_root = Path(__file__).parent.parent.parent
        self.cache_dir = project_root / cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        self.metadata_file = self.cache_dir / "metadata.json"
        self.metadata = self._load_metadata()
    
    def _load_metadata(self) -> Dict[str, Any]:
        """Load cache metadata from disk."""
        if self.metadata_file.exists():
            try:
                with open(self.metadata_file, 'r') as f:
                    return json.load(f)
            except Exception:
                return {}
        return {}
    
    def _save_metadata(self):
        """Save cache metadata to disk."""
        try:
            with open(self.metadata_file, 'w') as f:
                json.dump(self.metadata, f, indent=2)
        except Exception as e:
            print(f"Warning: Failed to save cache metadata: {e}")
    
    def _compute_data_hash(self, df) -> str:
    
        try:
            import pandas as pd
            # Create a deterministic representation of the dataframe
            data_str = f"{len(df)}_{list(df.columns)}_{df.iloc[0].to_dict() if len(df) > 0 else ''}"
            return hashlib.md5(data_str.encode()).hexdigest()
        except Exception:
            return hashlib.md5(str(df.shape).encode()).hexdigest()
    
    def _get_cache_key(self, data_hash: str, embedding_model: str) -> str:
        """Generate cache key from data hash and model name."""
        model_safe = embedding_model.replace('/', '_').replace('\\', '_')
        return f"{data_hash}_{model_safe}"
    
    def _get_cache_path(self, cache_key: str) -> Path:
        """Get the file path for a cache key."""
        return self.cache_dir / f"{cache_key}.pkl"
    
    def load_vectorstore(self, df, embedding_model: str):
        
        try:
            data_hash = self._compute_data_hash(df)
            cache_key = self._get_cache_key(data_hash, embedding_model)
            cache_path = self._get_cache_path(cache_key)
            
            # Check if cache exists and is valid
            if cache_path.exists() and cache_key in self.metadata:
                meta = self.metadata[cache_key]
                print(f"[OK] Loading cached embeddings from {cache_path.name}")
                print(f"   Cached: {meta.get('timestamp', 'unknown')}")
                print(f"   Documents: {meta.get('num_docs', 'unknown')}")
                
                with open(cache_path, 'rb') as f:
                    cached_data = pickle.load(f)
                
                return cached_data.get('vectorstore'), cached_data.get('documents')
            
            return None, None
        except Exception as e:
            print(f"Warning: Failed to load cache: {e}")
            return None, None
    
    def save_vectorstore(self, vectorstore, documents, df, embedding_model: str):
        """
        Save vectorstore and documents to cache.
        
        Args:
            vectorstore: FAISS vectorstore to cache
            documents: List of documents
            df: Source dataframe
            embedding_model: Name of the embedding model
        """
        try:
            data_hash = self._compute_data_hash(df)
            cache_key = self._get_cache_key(data_hash, embedding_model)
            cache_path = self._get_cache_path(cache_key)
            
            # Save vectorstore and documents
            cache_data = {
                'vectorstore': vectorstore,
                'documents': documents
            }
            
            with open(cache_path, 'wb') as f:
                pickle.dump(cache_data, f)
            
            # Update metadata
            from datetime import datetime
            self.metadata[cache_key] = {
                'data_hash': data_hash,
                'embedding_model': embedding_model,
                'num_docs': len(documents),
                'timestamp': datetime.now().isoformat(),
                'cache_file': cache_path.name
            }
            self._save_metadata()
            
            print(f"[CACHE] Embeddings cached successfully to {cache_path.name}")
            print(f"   Documents: {len(documents)}")
            
            # Clean up old cache files (keep last 5)
            self._cleanup_old_caches()
            
        except Exception as e:
            print(f"Warning: Failed to save cache: {e}")
    
    def _cleanup_old_caches(self, keep_n: int = 5):
        """Remove old cache files, keeping only the most recent ones."""
        try:
            # Sort by timestamp
            sorted_keys = sorted(
                self.metadata.items(),
                key=lambda x: x[1].get('timestamp', ''),
                reverse=True
            )
            
            # Remove old entries
            if len(sorted_keys) > keep_n:
                for cache_key, meta in sorted_keys[keep_n:]:
                    cache_file = self.cache_dir / meta.get('cache_file', f"{cache_key}.pkl")
                    if cache_file.exists():
                        cache_file.unlink()
                    del self.metadata[cache_key]
                
                self._save_metadata()
                print(f"[CLEANUP] Cleaned up old cache files (keeping {keep_n} most recent)")
        except Exception as e:
            print(f"Warning: Cache cleanup failed: {e}")
    
    def clear_cache(self):
        """Clear all cached embeddings."""
        try:
            for cache_file in self.cache_dir.glob("*.pkl"):
                cache_file.unlink()
            
            self.metadata = {}
            self._save_metadata()
            
            print("[DELETE] Cache cleared successfully")
        except Exception as e:
            print(f"Warning: Failed to clear cache: {e}")
    
    def get_cache_info(self) -> Dict[str, Any]:
        """Get information about cached embeddings."""
        cache_files = list(self.cache_dir.glob("*.pkl"))
        total_size = sum(f.stat().st_size for f in cache_files)
        
        return {
            "cache_dir": str(self.cache_dir),
            "num_cached": len(self.metadata),
            "total_size_mb": round(total_size / (1024 * 1024), 2),
            "cached_models": list(set(m.get('embedding_model', '') for m in self.metadata.values())),
            "entries": self.metadata
        }
