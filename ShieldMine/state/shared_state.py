"""
Shared State Registry - Tracks all processed documents per student.

Uses JSON-based registry for fast lookups and Pub/Sub coordination.
"""
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any, Optional
import threading


class ProcessedDataRegistry:
    """
    Registry for tracking processed documents across students.
    
    Structure:
    {
        "student_123": {
            "biology_textbook_v1": {
                "collection_name": "student_123_job_abc",
                "schema": {...},
                "chunk_count": 1250,
                "file_hashes": ["sha256_hash1", "sha256_hash2"],
                "created_at": "2024-11-04T10:30:00Z",
                "last_updated": "2024-11-04T10:30:00Z",
                "status": "active"
            }
        }
    }
    """
    
    def __init__(self, registry_path: str = "data/registry/processed_data_registry.json"):
        """Initialize registry with file-based storage."""
        self.registry_path = Path(registry_path)
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        
        # Load existing registry or create new
        if self.registry_path.exists():
            with open(self.registry_path, 'r') as f:
                self.registry = json.load(f)
        else:
            self.registry = {}
            self._save()
    
    def register_collection(self, student_id: str, dataset_name: str, metadata: Dict[str, Any]):
        """Register a newly created collection."""
        with self._lock:
            if student_id not in self.registry:
                self.registry[student_id] = {}
            
            self.registry[student_id][dataset_name] = {
                **metadata,
                "created_at": datetime.now().isoformat(),
                "last_updated": datetime.now().isoformat(),
                "status": "active"
            }
            
            self._save()
            print(f"[Registry] Registered collection: {student_id}/{dataset_name}")
    
    def get_collections(self, student_id: str) -> Dict[str, Any]:
        """Get all collections for a student."""
        return self.registry.get(student_id, {})
    
    def get_collection_metadata(self, student_id: str, dataset_name: str) -> Optional[Dict[str, Any]]:
        """Get metadata for a specific collection."""
        return self.registry.get(student_id, {}).get(dataset_name)
    
    def update_collection(self, student_id: str, dataset_name: str, updates: Dict[str, Any]):
        """Update collection metadata."""
        with self._lock:
            if student_id in self.registry and dataset_name in self.registry[student_id]:
                self.registry[student_id][dataset_name].update(updates)
                self.registry[student_id][dataset_name]["last_updated"] = datetime.now().isoformat()
                self._save()
                print(f"[Registry] Updated collection: {student_id}/{dataset_name}")
    
    def deactivate_collection(self, student_id: str, dataset_name: str):
        """Mark collection as inactive (soft delete)."""
        self.update_collection(student_id, dataset_name, {"status": "inactive"})
    
    def _reload(self):
        """Reload registry from disk."""
        with self._lock:
            if self.registry_path.exists():
                with open(self.registry_path, 'r') as f:
                    self.registry = json.load(f)
    
    def get_active_collections(self, student_id: str) -> Dict[str, Any]:
        """Get only active collections for a student."""
        # Reload from disk to get latest data
        self._reload()
        all_collections = self.get_collections(student_id)
        return {
            name: meta for name, meta in all_collections.items()
            if meta.get("status") == "active"
        }
    
    def check_duplicate(self, student_id: str, file_hashes: List[str]) -> Optional[str]:
        """Check if files with these hashes are already processed."""
        collections = self.get_active_collections(student_id)
        for dataset_name, meta in collections.items():
            existing_hashes = set(meta.get("file_hashes", []))
            if existing_hashes & set(file_hashes):  # Intersection
                return dataset_name
        return None
    
    def get_all_students(self) -> List[str]:
        """Get list of all student IDs."""
        return list(self.registry.keys())
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get registry statistics."""
        total_students = len(self.registry)
        total_collections = sum(len(collections) for collections in self.registry.values())
        active_collections = sum(
            1 for student_collections in self.registry.values()
            for meta in student_collections.values()
            if meta.get("status") == "active"
        )
        
        return {
            "total_students": total_students,
            "total_collections": total_collections,
            "active_collections": active_collections,
            "last_updated": datetime.now().isoformat()
        }
    
    def _save(self):
        """Persist registry to disk."""
        with open(self.registry_path, 'w') as f:
            json.dump(self.registry, f, indent=2)
    
    def __repr__(self):
        stats = self.get_statistics()
        return f"ProcessedDataRegistry(students={stats['total_students']}, collections={stats['active_collections']})"



