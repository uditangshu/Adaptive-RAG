"""
Graph Orchestrator - FastAPI endpoints for adaptive RAG system.

Coordinates data processing and query graphs with multi-student isolation.
"""
from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import uuid
from datetime import datetime
import asyncio
from pathlib import Path
import os

# Import graphs
from graphs.data_processing_graph import DataProcessingGraph
from graphs.query_processing_graph import QueryProcessingGraph

# Import state management
from state.shared_state import ProcessedDataRegistry
from storage.vector_db import QdrantManager
from messaging.pubsub_manager import PubSubManager
from monitoring.error_reviewer import ErrorReviewer


# FastAPI app
app = FastAPI(
    title="ShieldMine Adaptive RAG API",
    description="Universal study assistant with automated data processing and intelligent Q&A",
    version="2.0.0"
)


# Pydantic models
class ProcessDataRequest(BaseModel):
    student_id: str
    dataset_name: Optional[str] = None


class ProcessDataResponse(BaseModel):
    job_id: str
    student_id: str
    status: str
    message: str


class QueryRequest(BaseModel):
    student_id: str
    query: str


class QueryResponse(BaseModel):
    answer: str
    citations: List[Dict[str, Any]]
    confidence: float
    intent: str
    filters_applied: Dict[str, Any]
    num_sources: int


class JobStatusResponse(BaseModel):
    job_id: str
    status: str
    current_stage: Optional[str]
    completed_stages: List[str]
    errors: List[str]
    result: Optional[Dict[str, Any]]


# Global instances
registry = ProcessedDataRegistry()
qdrant_manager = QdrantManager(use_local=True)
pubsub_manager = PubSubManager()
error_reviewer = ErrorReviewer()

# Initialize graphs with shared Qdrant manager
data_processing_graph = DataProcessingGraph(qdrant_manager=qdrant_manager)
query_processing_graph = QueryProcessingGraph()

# In-memory job tracking (in production, use Redis/database)
job_statuses: Dict[str, Dict[str, Any]] = {}


@app.on_event("startup")
async def startup_event():
    """Initialize system on startup."""
    print("[STARTUP] ShieldMine Adaptive RAG API")
    print(f"[STARTUP] Registry: {registry}")
    print(f"[STARTUP] Qdrant collections: {len(qdrant_manager.list_collections())}")
    
    # Subscribe to processing completion events (only if Redis is available)
    if pubsub_manager.connected:
        def on_processing_complete(event: Dict[str, Any]):
            """Handle data processing completion."""
            job_id = event.get("metadata", {}).get("job_id")
            if job_id and job_id in job_statuses:
                job_statuses[job_id]["status"] = "completed"
                job_statuses[job_id]["completed_at"] = datetime.now().isoformat()
        
        pubsub_manager.subscribe_to_processing_events(on_processing_complete)
    else:
        print("[INFO] Pub/Sub disabled - running without real-time notifications")


@app.get("/")
async def root():
    """API health check."""
    return {
        "service": "ShieldMine Adaptive RAG",
        "version": "2.0.0",
        "status": "operational",
        "endpoints": [
            "POST /process_data",
            "GET /process_status/{job_id}",
            "POST /query",
            "GET /student/{student_id}/collections",
            "GET /errors/pending"
        ]
    }


@app.post("/process_data", response_model=ProcessDataResponse)
async def process_data(
    student_id: str,
    dataset_name: Optional[str] = None,
    files: List[UploadFile] = File(...),
    background_tasks: BackgroundTasks = None
):
    """
    Upload and process documents for a student.
    
    Args:
        student_id: Student identifier
        dataset_name: Optional dataset name (auto-generated if not provided)
        files: Uploaded files (PDF, DOCX, CSV, Excel, images, etc.)
    
    Returns:
        Job ID for tracking processing status
    """
    # Generate job ID
    job_id = str(uuid.uuid4())
    
    # Auto-generate dataset name if not provided
    if not dataset_name:
        dataset_name = f"dataset_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    # Save uploaded files temporarily
    temp_dir = Path(f"data/uploads/{student_id}/{job_id}")
    temp_dir.mkdir(parents=True, exist_ok=True)
    
    uploaded_files = []
    for file in files:
        file_path = temp_dir / file.filename
        content = await file.read()
        with open(file_path, 'wb') as f:
            f.write(content)
        
        uploaded_files.append({
            "filename": file.filename,
            "path": str(file_path),
            "size": len(content)
        })
    
    # Initialize job status
    job_statuses[job_id] = {
        "job_id": job_id,
        "student_id": student_id,
        "dataset_name": dataset_name,
        "status": "processing",
        "started_at": datetime.now().isoformat(),
        "current_stage": "file_upload",
        "completed_stages": [],
        "errors": []
    }
    
    # Process synchronously (wait for completion)
    try:
        print(f"\n[START] Starting data processing pipeline for job {job_id}")
        print(f"[DATA] Student: {student_id}, Files: {len(uploaded_files)}\n")
        
        result = data_processing_graph.process_documents(
            student_id=student_id,
            uploaded_files=uploaded_files,
            job_id=job_id
        )
        
        # Check if processing had errors
        if result.get('errors') and len(result['errors']) > 0:
            job_statuses[job_id]["status"] = "failed"
            job_statuses[job_id]["errors"] = result['errors']
            job_statuses[job_id]["result"] = result
            
            print(f"\n[ERROR] Processing completed with errors:")
            for err in result['errors']:
                print(f"   - {err}")
            
            return ProcessDataResponse(
                job_id=job_id,
                student_id=student_id,
                status="failed",
                message=f"Processing failed: {result['errors'][0][:100]}"
            )
        
        # Update job status - SUCCESS
        job_statuses[job_id]["status"] = "completed"
        job_statuses[job_id]["result"] = result
        job_statuses[job_id]["completed_at"] = datetime.now().isoformat()
        
        print(f"\n[OK] Processing completed successfully!")
        print(f"   Collection: {result.get('collection_name', 'N/A')}")
        print(f"   Chunks: {len(result.get('document_chunks', []))}")
        print(f"   Stages: {', '.join(result.get('completed_stages', []))}\n")
        
        return ProcessDataResponse(
            job_id=job_id,
            student_id=student_id,
            status="completed",
            message=f"Successfully processed {len(files)} files. Collection: {result.get('collection_name', 'N/A')}"
        )
        
    except Exception as e:
        import traceback
        error_trace = traceback.format_exc()
        full_error = f"{str(e)}\n\nFull traceback:\n{error_trace}"
        
        print(f"\n[ERROR][ERROR][ERROR] PROCESSING FAILED [ERROR][ERROR][ERROR]")
        print(f"Job ID: {job_id}")
        print(f"Error: {full_error}")
        print(f"[ERROR][ERROR][ERROR][ERROR][ERROR][ERROR][ERROR][ERROR][ERROR][ERROR][ERROR][ERROR][ERROR][ERROR][ERROR]\n")
        
        job_statuses[job_id]["status"] = "failed"
        job_statuses[job_id]["errors"].append(full_error)
        
        # Log to error reviewer
        error_reviewer.log_error(
            student_id=student_id,
            job_id=job_id,
            node_name="orchestrator",
            error_type="processing_failed",
            error_message=full_error,
            state_snapshot=job_statuses[job_id]
        )
        
        raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")


@app.get("/process_status/{job_id}", response_model=JobStatusResponse)
async def get_process_status(job_id: str):
    """
    Get processing status for a job.
    
    Args:
        job_id: Job identifier from /process_data
    
    Returns:
        Current status and progress
    """
    if job_id not in job_statuses:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    
    status = job_statuses[job_id]
    
    return JobStatusResponse(
        job_id=job_id,
        status=status["status"],
        current_stage=status.get("current_stage"),
        completed_stages=status.get("completed_stages", []),
        errors=status.get("errors", []),
        result=status.get("result")
    )


@app.post("/query", response_model=QueryResponse)
async def answer_query(request: QueryRequest):
    """
    Answer a student's query using their processed documents.
    
    Args:
        request: Query request with student_id and query text
    
    Returns:
        Answer with citations and metadata
    """
    # Get student's collections
    collections = registry.get_active_collections(request.student_id)
    
    if not collections:
        raise HTTPException(
            status_code=404,
            detail=f"No processed documents found for student {request.student_id}. Please upload documents first via /process_data"
        )
    
    # Automatically use the most recent collection
    latest = max(collections.items(), key=lambda x: x[1].get("last_updated", ""))
    collection_name = latest[1]["collection_name"]
    
    # Execute query processing graph
    try:
        result = query_processing_graph.answer_query(
            student_id=request.student_id,
            query=request.query,
            collection_name=collection_name
        )
        
        return QueryResponse(
            answer=result["answer"],
            citations=result["citations"],
            confidence=result["confidence"],
            intent=result["intent"],
            filters_applied=result["filters_applied"],
            num_sources=result["num_sources"]
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Query processing failed: {str(e)}")


@app.get("/student/{student_id}/collections")
async def get_student_collections(student_id: str):
    """Get all collections for a student."""
    collections = registry.get_active_collections(student_id)
    
    return {
        "student_id": student_id,
        "collections": collections,
        "total": len(collections)
    }


@app.get("/errors/pending")
async def get_pending_errors(student_id: Optional[str] = None, limit: int = 50):
    """Get errors awaiting manual review."""
    errors = error_reviewer.get_pending_errors(student_id=student_id, limit=limit)
    
    return {
        "pending_errors": errors,
        "count": len(errors)
    }


@app.post("/errors/{error_id}/approve")
async def approve_error(error_id: int, retry: bool = False, notes: str = ""):
    """Approve an error for retry or dismissal."""
    success = error_reviewer.approve_error(error_id, reviewer_notes=notes, retry=retry)
    
    if not success:
        raise HTTPException(status_code=404, detail=f"Error {error_id} not found")
    
    return {"message": f"Error {error_id} approved", "retry": retry}


@app.post("/errors/{error_id}/reject")
async def reject_error(error_id: int, notes: str = ""):
    """Reject an error (will not retry)."""
    success = error_reviewer.reject_error(error_id, reviewer_notes=notes)
    
    if not success:
        raise HTTPException(status_code=404, detail=f"Error {error_id} not found")
    
    return {"message": f"Error {error_id} rejected"}


@app.get("/statistics")
async def get_statistics():
    """Get system-wide statistics."""
    registry_stats = registry.get_statistics()
    error_stats = error_reviewer.get_error_statistics()
    
    return {
        "registry": registry_stats,
        "errors": error_stats,
        "qdrant_collections": len(qdrant_manager.list_collections())
    }


if __name__ == "__main__":
    import uvicorn
    # Disable reload to prevent Qdrant lock issues on Windows
    uvicorn.run("orchestrator:app", host="0.0.0.0", port=8000, reload=False)
