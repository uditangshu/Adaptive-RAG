"""
Data Processing Graph - Asynchronous pipeline for document ingestion and embedding generation.

Architecture:
    FileUpload → SchemaDetection → DataCleaning → Chunking → EmbeddingGeneration → IndexBuilding → Validation

State Persistence: LangGraph's built-in SQLite checkpointing for resumability
"""
from typing import TypedDict, List, Dict, Any, Annotated
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.sqlite import SqliteSaver
import pandas as pd
from pathlib import Path
from datetime import datetime
import hashlib
import operator


class DataProcessingState(TypedDict):
    """State schema for data processing pipeline."""
    # Input
    student_id: str
    uploaded_files: List[Dict[str, Any]]  # [{"path": ..., "type": ..., "size": ...}]
    job_id: str
    
    # Processing stages
    detected_schemas: Dict[str, Any]  # filename -> schema mapping
    cleaned_dataframes: Dict[str, pd.DataFrame]  # filename -> cleaned df
    document_chunks: List[Dict[str, Any]]  # [{"content": ..., "metadata": ...}]
    embeddings_generated: bool
    
    # Output
    collection_name: str  # Qdrant collection name
    index_metadata: Dict[str, Any]
    validation_results: Dict[str, Any]
    
    # Error tracking
    errors: Annotated[List[str], operator.add]
    current_stage: str
    completed_stages: Annotated[List[str], operator.add]


class DataProcessingGraph:
    """LangGraph-based data processing pipeline."""
    
    def __init__(self, checkpoint_path: str = "data/checkpoints/data_processing.db", qdrant_manager=None):
        """Initialize graph with SQLite checkpointing."""
        self.checkpoint_path = Path(checkpoint_path)
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Store shared Qdrant manager instance
        self.qdrant_manager = qdrant_manager
        
        # Initialize checkpointer for state persistence
        # Use check_same_thread=False to allow multi-threaded access
        import sqlite3
        self.conn = sqlite3.connect(str(self.checkpoint_path), check_same_thread=False)
        self.checkpointer = SqliteSaver(self.conn)
        
        # Build graph
        self.graph = self._build_graph()
    
    def _build_graph(self) -> StateGraph:
        """Construct the data processing graph with nodes and edges."""
        workflow = StateGraph(DataProcessingState)
        
        # Add nodes
        workflow.add_node("file_upload", self.file_upload_node)
        workflow.add_node("schema_detection", self.schema_detection_node)
        workflow.add_node("data_cleaning", self.data_cleaning_node)
        workflow.add_node("chunking", self.chunking_node)
        workflow.add_node("embedding_generation", self.embedding_generation_node)
        workflow.add_node("index_building", self.index_building_node)
        workflow.add_node("validation", self.validation_node)
        workflow.add_node("error_handler", self.error_handler_node)
        
        # Define edges
        workflow.set_entry_point("file_upload")
        workflow.add_edge("file_upload", "schema_detection")
        workflow.add_edge("schema_detection", "data_cleaning")
        workflow.add_edge("data_cleaning", "chunking")
        workflow.add_edge("chunking", "embedding_generation")
        workflow.add_edge("embedding_generation", "index_building")
        workflow.add_edge("index_building", "validation")
        
        # Conditional edge for validation
        workflow.add_conditional_edges(
            "validation",
            self.should_continue,
            {
                "success": END,
                "error": "error_handler"
            }
        )
        workflow.add_edge("error_handler", END)
        
        return workflow.compile(checkpointer=self.checkpointer)
    
    # ==================== NODE IMPLEMENTATIONS ====================
    
    def file_upload_node(self, state: DataProcessingState) -> DataProcessingState:
        """Process uploaded files and compute fingerprints for duplicate detection."""
        print(f"[UPLOAD] [FILE UPLOAD] Processing {len(state['uploaded_files'])} files for student {state['student_id']}")
        
        try:
            processed_files = []
            for file_info in state['uploaded_files']:
                file_path = Path(file_info['path'])
                
                # Compute file hash for duplicate detection
                file_hash = self._compute_file_hash(file_path)
                
                processed_files.append({
                    **file_info,
                    'hash': file_hash,
                    'timestamp': datetime.now().isoformat()
                })
            
            state['uploaded_files'] = processed_files
            state['current_stage'] = 'file_upload'
            state['completed_stages'] = ['file_upload']
            
            print(f"[OK] File upload complete: {len(processed_files)} files processed")
            return state
            
        except Exception as e:
            state['errors'] = [f"File upload error: {str(e)}"]
            state['current_stage'] = 'error'
            return state
    
    def schema_detection_node(self, state: DataProcessingState) -> DataProcessingState:
        """Detect schema for each uploaded file using adaptive analysis."""
        print(f"[SEARCH] [SCHEMA DETECTION] Analyzing file structures...")
        
        try:
            from agents.document_ingestion_agent import DocumentIngestionAgent
            from agents.schema_discovery_agent import SchemaDiscoveryAgent
            
            ingestion_agent = DocumentIngestionAgent()
            schema_agent = SchemaDiscoveryAgent()
            detected_schemas = {}
            
            for file_info in state['uploaded_files']:
                file_path = file_info['path']
                print(f"  Processing file: {file_path}")
                
                # Ingest file content
                ingested = ingestion_agent.ingest_file(file_path)
                print(f"  Ingestion result: success={ingested.get('success')}, content_type={ingested.get('content_type')}")
                if not ingested['success']:
                    print(f"  [WARNING] Skipping file due to ingestion failure: {ingested.get('error')}")
                    continue
                
                # Discover schema from content samples
                content_samples = [ingested['content']] if not isinstance(ingested['content'], list) else ingested['content'][:5]
                schema = schema_agent.discover_schema(
                    student_id=state['student_id'],
                    dataset_name=state['job_id'],
                    content_samples=content_samples,
                    content_type=ingested['content_type']
                )
                detected_schemas[Path(file_path).name] = schema
            
            state['detected_schemas'] = detected_schemas
            state['current_stage'] = 'schema_detection'
            state['completed_stages'] = state.get('completed_stages', []) + ['schema_detection']
            
            print(f"[OK] Schema detection complete: {len(detected_schemas)} schemas detected")
            return state
            
        except Exception as e:
            import traceback
            error_msg = f"Schema detection error: {str(e)}\n{traceback.format_exc()}"
            print(f"[ERROR] {error_msg}")
            state['errors'] = state.get('errors', []) + [error_msg]
            state['current_stage'] = 'error'
            return state
    
    def data_cleaning_node(self, state: DataProcessingState) -> DataProcessingState:
        """Clean and normalize data based on detected schemas."""
        print(f"[CLEANUP] [DATA CLEANING] Cleaning and normalizing data...")
        
        try:
            from agents.document_ingestion_agent import DocumentIngestionAgent
            from agents.data_cleaning_agent import DataCleaningAgent
            
            ingestion_agent = DocumentIngestionAgent()
            cleaning_agent = DataCleaningAgent()
            cleaned_documents = []
            
            for file_info in state['uploaded_files']:
                file_path = file_info['path']
                schema = state['detected_schemas'].get(Path(file_path).name)
                
                if not schema:
                    continue
                
                # Re-ingest to get content for cleaning
                ingested = ingestion_agent.ingest_file(file_path)
                if not ingested['success']:
                    continue
                
                # Clean based on content type
                content_type = ingested['content_type']
                content = ingested['content']
                
                if isinstance(content, list):
                    cleaned = cleaning_agent.clean_documents(content, content_type)
                else:
                    cleaned = cleaning_agent.clean_documents([content], content_type)
                
                cleaned_documents.extend(cleaned)
            
            # Store cleaned documents instead of dataframes
            state['cleaned_dataframes'] = {'all_documents': cleaned_documents}
            state['current_stage'] = 'data_cleaning'
            state['completed_stages'] = state.get('completed_stages', []) + ['data_cleaning']
            
            print(f"[OK] Data cleaning complete: {len(cleaned_documents)} documents cleaned")
            return state
            
        except Exception as e:
            import traceback
            error_msg = f"Data cleaning error: {str(e)}\n{traceback.format_exc()}"
            print(f"[ERROR] {error_msg}")
            state['errors'] = state.get('errors', []) + [error_msg]
            state['current_stage'] = 'error'
            return state
    
    def chunking_node(self, state: DataProcessingState) -> DataProcessingState:
        """Create adaptive chunks based on content type."""
        print(f"[CHUNK] [CHUNKING] Creating adaptive document chunks...")
        
        try:
            from agents.adaptive_chunker import AdaptiveChunker
            from agents.document_ingestion_agent import DocumentIngestionAgent
            
            chunker = AdaptiveChunker()
            ingestion_agent = DocumentIngestionAgent()
            all_chunks = []
            
            # Get cleaned documents
            cleaned_docs = state['cleaned_dataframes'].get('all_documents', [])
            
            # For each original file, get its content type and chunk appropriately
            for file_info in state['uploaded_files']:
                file_path = file_info['path']
                filename = Path(file_path).name
                schema = state['detected_schemas'].get(filename, {})
                
                # Get content type from ingestion
                ingested = ingestion_agent.ingest_file(file_path)
                content_type = ingested.get('content_type', 'txt')
                
                # Find matching cleaned documents for this file
                file_docs = [d for d in cleaned_docs if isinstance(d, dict) and d.get('metadata', {}).get('filename') == filename]
                if not file_docs:
                    file_docs = cleaned_docs  # Fallback to all
                
                # Chunk the documents
                chunks = chunker.chunk_documents(file_docs, content_type, schema)
                all_chunks.extend(chunks)
            
            state['document_chunks'] = all_chunks
            state['current_stage'] = 'chunking'
            state['completed_stages'] = state.get('completed_stages', []) + ['chunking']
            
            print(f"[OK] Chunking complete: {len(all_chunks)} chunks created")
            return state
            
        except Exception as e:
            import traceback
            error_msg = f"Chunking error: {str(e)}\n{traceback.format_exc()}"
            print(f"[ERROR] {error_msg}")
            state['errors'] = state.get('errors', []) + [error_msg]
            state['current_stage'] = 'error'
            return state
    
    def embedding_generation_node(self, state: DataProcessingState) -> DataProcessingState:
        """Generate embeddings for document chunks (handled by vector DB)."""
        print(f"[EMBED] [EMBEDDING GENERATION] Generating vector embeddings...")
        
        try:
            # Embeddings will be generated during Qdrant insertion
            # This node prepares metadata and validates chunks
            
            total_chunks = len(state['document_chunks'])
            print(f"[STATS] Prepared {total_chunks} chunks for embedding")
            
            state['embeddings_generated'] = True
            state['current_stage'] = 'embedding_generation'
            state['completed_stages'] = state.get('completed_stages', []) + ['embedding_generation']
            
            print(f"[OK] Embedding preparation complete")
            return state
            
        except Exception as e:
            state['errors'] = state.get('errors', []) + [f"Embedding generation error: {str(e)}"]
            state['current_stage'] = 'error'
            return state
    
    def index_building_node(self, state: DataProcessingState) -> DataProcessingState:
        """Build Qdrant index from document chunks."""
        print(f"[BUILD] [INDEX BUILDING] Building Qdrant vector index...")
        
        try:
            from langchain_huggingface import HuggingFaceEmbeddings
            
            collection_name = f"student_{state['student_id']}_{state['job_id']}"
            # Use shared Qdrant manager instance
            vector_db = self.qdrant_manager if self.qdrant_manager else self._get_qdrant_manager()
            
            # Create collection
            created = vector_db.create_collection(
                collection_name=collection_name,
                embedding_dim=384,
                distance_metric="cosine"
            )
            
            print(f"   Collection created: {created}")
            print(f"   Document chunks available: {len(state['document_chunks'])}")
            
            if created and state['document_chunks']:
                print(f"   Generating embeddings for {len(state['document_chunks'])} chunks...")
                # Generate embeddings
                embeddings_model = HuggingFaceEmbeddings(
                    model_name="sentence-transformers/all-MiniLM-L6-v2",
                    model_kwargs={"device": "cpu"}
                )
                
                # Extract content and prepare documents
                documents = []
                embeddings = []
                for i, chunk in enumerate(state['document_chunks']):
                    content = chunk.get('content', '')
                    if content:
                        documents.append(chunk)
                        embedding = embeddings_model.embed_query(content)
                        embeddings.append(embedding)
                        if i < 2:  # Show first 2
                            print(f"   Chunk {i+1}: {content[:100]}... (embedding dim: {len(embedding)})")
                
                print(f"   Prepared {len(documents)} documents with embeddings")
                
                # Add to Qdrant
                if documents:
                    print(f"   Adding {len(documents)} documents to Qdrant...")
                    num_added = vector_db.add_documents(collection_name, documents, embeddings)
                    print(f"[OK] Added {num_added} documents to Qdrant collection '{collection_name}'")
                else:
                    print(f"[WARNING] No documents to add (all chunks had empty content)")
            else:
                if not created:
                    print(f"[WARNING] Collection creation failed")
                if not state['document_chunks']:
                    print(f"[WARNING] No document chunks to index")
            
            state['collection_name'] = collection_name
            state['index_metadata'] = {'collection_name': collection_name, 'num_chunks': len(state['document_chunks'])}
            state['current_stage'] = 'index_building'
            state['completed_stages'] = state.get('completed_stages', []) + ['index_building']
            
            print(f"[OK] Index building complete: Collection '{collection_name}' created")
            return state
            
        except Exception as e:
            import traceback
            error_msg = f"Index building error: {str(e)}\n{traceback.format_exc()}"
            print(f"[ERROR] {error_msg}")
            state['errors'] = state.get('errors', []) + [error_msg]
            state['current_stage'] = 'error'
            return state
    
    def validation_node(self, state: DataProcessingState) -> DataProcessingState:
        """Validate the processed data and index quality."""
        print(f"[OK] [VALIDATION] Validating index quality...")
        
        try:
            validation_results = {
                'total_chunks': len(state['document_chunks']),
                'collection_name': state['collection_name'],
                'schemas_detected': len(state['detected_schemas']),
                'dataframes_cleaned': len(state['cleaned_dataframes']),
                'timestamp': datetime.now().isoformat(),
                'status': 'success'
            }
            
            # Basic validation checks
            if validation_results['total_chunks'] == 0:
                validation_results['status'] = 'warning'
                validation_results['message'] = 'No chunks generated'
            
            state['validation_results'] = validation_results
            state['current_stage'] = 'validation'
            state['completed_stages'] = state.get('completed_stages', []) + ['validation']
            
            print(f"[OK] Validation complete: {validation_results['status']}")
            return state
            
        except Exception as e:
            state['errors'] = state.get('errors', []) + [f"Validation error: {str(e)}"]
            state['current_stage'] = 'error'
            return state
    
    def error_handler_node(self, state: DataProcessingState) -> DataProcessingState:
        """Handle errors and log for manual review."""
        print(f"[ERROR] [ERROR HANDLER] Processing errors...")
        
        try:
            from monitoring.error_reviewer import ErrorReviewer
            reviewer = ErrorReviewer()
            
            # Log each error
            for error in state.get('errors', []):
                reviewer.log_error(
                    student_id=state['student_id'],
                    job_id=state['job_id'],
                    node_name=state['current_stage'],
                    error_type='processing_error',
                    error_message=error,
                    state_snapshot=dict(state)
                )
            
            print(f"[ERROR] Errors logged for manual review: {len(state.get('errors', []))} errors")
        except Exception as e:
            print(f"[WARNING] Failed to log errors: {e}")
        
        return state
    
    # ==================== HELPER METHODS ====================
    
    def should_continue(self, state: DataProcessingState) -> str:
        """Determine if processing should continue or handle errors."""
        if state.get('errors') and len(state['errors']) > 0:
            return "error"
        return "success"
    
    def _get_qdrant_manager(self):
        """Fallback: create Qdrant manager if not provided."""
        from storage.vector_db import QdrantManager
        return QdrantManager(use_local=True)
    
    def _compute_file_hash(self, file_path: Path) -> str:
        """Compute SHA256 hash of file for duplicate detection."""
        sha256_hash = hashlib.sha256()
        with open(file_path, "rb") as f:
            for byte_block in iter(lambda: f.read(4096), b""):
                sha256_hash.update(byte_block)
        return sha256_hash.hexdigest()
    
    # ==================== PUBLIC API ====================
    
    def process_documents(self, student_id: str, uploaded_files: List[Dict[str, Any]], job_id: str) -> Dict[str, Any]:
        """
        Execute the data processing pipeline.
        
        Args:
            student_id: Unique student identifier
            uploaded_files: List of uploaded file metadata
            job_id: Unique job identifier for tracking
        
        Returns:
            Final state after processing
        """
        initial_state = {
            "student_id": student_id,
            "uploaded_files": uploaded_files,
            "job_id": job_id,
            "detected_schemas": {},
            "cleaned_dataframes": {},
            "document_chunks": [],
            "embeddings_generated": False,
            "collection_name": "",
            "index_metadata": {},
            "validation_results": {},
            "errors": [],
            "current_stage": "initialized",
            "completed_stages": []
        }
        
        # Execute graph with checkpointing
        config = {"configurable": {"thread_id": job_id}}
        
        print(f"\n[START] Starting data processing pipeline for job {job_id}")
        print(f"[DATA] Student: {student_id}, Files: {len(uploaded_files)}\n")
        
        final_state = self.graph.invoke(initial_state, config)
        
        # Publish completion event via Redis
        self._publish_completion_event(final_state)
        
        return final_state
    
    def _publish_completion_event(self, state: DataProcessingState):
        """Publish completion event to Redis for Query Graph to consume."""
        try:
            from messaging.pubsub_manager import PubSubManager
            from state.shared_state import ProcessedDataRegistry
            
            # Save to registry
            registry = ProcessedDataRegistry()
            registry.register_collection(
                student_id=state['student_id'],
                dataset_name=state['job_id'],
                metadata={
                    'collection_name': state.get('collection_name', ''),
                    'schema': state.get('detected_schemas', {}),
                    'chunk_count': len(state.get('document_chunks', [])),
                    'file_hashes': [f.get('hash', '') for f in state.get('uploaded_files', [])]
                }
            )
            
            # Publish to Redis
            pubsub = PubSubManager()
            pubsub.publish_data_processing_complete(
                student_id=state['student_id'],
                collection_name=state.get('collection_name', ''),
                metadata=state.get('index_metadata', {})
            )
            print(f"[PUBLISH] Published completion event to Redis for job {state['job_id']}")
        except Exception as e:
            print(f"[WARNING] Failed to publish completion event: {e}")
