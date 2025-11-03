"""
Redis Pub/Sub Manager - Inter-graph communication.

Enables Graph 1 (data processing) to notify Graph 2 (query) when new indices are ready.
"""
import redis
import json
from typing import Dict, Any, Callable, Optional
from datetime import datetime
import threading


class PubSubManager:
    """
    Redis-based publish-subscribe system for graph coordination.
    
    Channels:
    - data_processing:complete - Emitted when Graph 1 finishes processing
    - query:reload_index - Trigger for Graph 2 to reload indices
    """
    
    def __init__(
        self, 
        redis_host: str = "localhost",
        redis_port: int = 6379,
        redis_db: int = 0
    ):
        """
        Initialize Redis connection.
        
        Args:
            redis_host: Redis server host
            redis_port: Redis server port
            redis_db: Redis database number
        """
        try:
            self.client = redis.Redis(
                host=redis_host,
                port=redis_port,
                db=redis_db,
                decode_responses=True
            )
            # Test connection
            self.client.ping()
            print(f"[Redis] Connected to Redis at {redis_host}:{redis_port}")
            self.connected = True
        except redis.ConnectionError as e:
            print(f"[WARNING] Redis not available: {e}")
            print("[INFO] Running in fallback mode (no pub/sub)")
            self.connected = False
            self.client = None
        
        self._pubsub = None
        self._listener_thread = None
    
    def publish_data_processing_complete(
        self, 
        student_id: str,
        collection_name: str,
        metadata: Dict[str, Any]
    ):
        """
        Publish event when data processing completes.
        
        Args:
            student_id: Student who uploaded data
            collection_name: Newly created collection name
            metadata: Additional info (chunk_count, schema, etc.)
        """
        if not self.connected:
            print("[WARNING] Pub/Sub disabled - skipping event publication")
            return
        
        event = {
            "event_type": "data_processing_complete",
            "student_id": student_id,
            "collection_name": collection_name,
            "metadata": metadata,
            "timestamp": datetime.now().isoformat()
        }
        
        try:
            self.client.publish("data_processing:complete", json.dumps(event))
            print(f"[UPLOAD] Published: Data processing complete for {student_id}")
        except Exception as e:
            print(f"[ERROR] Failed to publish event: {e}")
    
    def subscribe_to_processing_events(
        self, 
        callback: Callable[[Dict[str, Any]], None]
    ):
        """
        Subscribe to data processing completion events.
        
        Args:
            callback: Function to call when event is received
                Signature: callback(event: Dict[str, Any]) -> None
        """
        if not self.connected:
            print("[WARNING] Pub/Sub disabled - cannot subscribe")
            return
        
        def listener():
            pubsub = self.client.pubsub()
            pubsub.subscribe("data_processing:complete")
            print(" Subscribed to data_processing:complete")
            
            for message in pubsub.listen():
                if message["type"] == "message":
                    try:
                        event = json.loads(message["data"])
                        callback(event)
                    except Exception as e:
                        print(f"[ERROR] Error processing event: {e}")
        
        # Run listener in background thread
        self._listener_thread = threading.Thread(target=listener, daemon=True)
        self._listener_thread.start()
    
    def trigger_index_reload(self, student_id: str, collection_name: str):
        """
        Trigger query graph to reload indices.
        
        Args:
            student_id: Target student
            collection_name: Collection to reload
        """
        if not self.connected:
            return
        
        event = {
            "event_type": "reload_index",
            "student_id": student_id,
            "collection_name": collection_name,
            "timestamp": datetime.now().isoformat()
        }
        
        try:
            self.client.publish("query:reload_index", json.dumps(event))
            print(f"[UPDATE] Triggered: Index reload for {student_id}/{collection_name}")
        except Exception as e:
            print(f"[ERROR] Failed to trigger reload: {e}")
    
    def close(self):
        """Close Redis connection."""
        if self.connected and self.client:
            self.client.close()
            print("[Redis] Closed Redis connection")



