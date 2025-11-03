# ShieldMine Adaptive RAG System v2.0

## Overview

**ShieldMine v2.0** is a universal, adaptive RAG (Retrieval-Augmented Generation) system designed as a global study assistant. Students can upload **ANY study material** (biology, law, engineering, history, etc.) and the system automatically:

1. **Processes documents** - Auto-detects file formats, extracts content, discovers schema
2. **Builds searchable indices** - Creates vector embeddings with Qdrant
3. **Answers questions intelligently** - Understands intent, retrieves relevant context, generates answers with citations

### Key Features

- **🌍 Universal Adaptivity**: No hardcoded domain knowledge - learns from student's own documents
- **📄 Multi-Format Support**: PDF, DOCX, CSV, Excel, JSON, TXT, Images (OCR)
- **🧠 LLM-Powered Schema Discovery**: Auto-infers structure from content
- **✂️ Context-Aware Chunking**: Splits by sections, headings, tables (not fixed sizes)
- **🔍 Intent-Based Retrieval**: Adaptive search strategy (dense/sparse/hybrid) based on query type
- **📊 Multi-Tenant Architecture**: Student-isolated collections
- **🔄 LangGraph State Management**: Resumable pipelines with SQLite checkpointing
- **⚠️ Manual Error Review**: Human-in-the-loop for failed nodes

---

## Architecture

### Two-Graph Design

```
┌─────────────────────────────────────────────────────────────┐
│                      ORCHESTRATOR                           │
│                    (FastAPI + Uvicorn)                      │
└─────────────────┬───────────────────────────────┬───────────┘
                  │                               │
         ┌────────▼────────┐           ┌──────────▼────────┐
         │  Graph 1:       │           │  Graph 2:         │
         │  DATA PROCESSING│           │  QUERY PROCESSING │
         └────────┬────────┘           └──────────┬────────┘
                  │                               │
       ┌──────────▼──────────┐         ┌─────────▼─────────┐
       │  - File Upload      │         │ - Query           │
       │  - Schema Detection │         │   Understanding   │
       │  - Data Cleaning    │         │ - Index Selection │
       │  - Chunking         │         │ - Retrieval       │
       │  - Embedding        │         │ - Reranking       │
       │  - Index Building   │         │ - Answer Gen      │
       │  - Validation       │         │ - Citations       │
       └─────────────────────┘         └───────────────────┘
                  │                               │
                  └───────Redis Pub/Sub───────────┘
                              │
                    ┌─────────▼──────────┐
                    │  Qdrant Vector DB   │
                    │  (Student-Isolated) │
                    └─────────────────────┘
```

### Core Components

#### **1. Graphs** (`ShieldMine/graphs/`)
- **`data_processing_graph.py`**: Asynchronous ETL pipeline with 8 nodes
- **`query_processing_graph.py`**: Real-time inference pipeline with 6 nodes

#### **2. Agents** (`ShieldMine/agents/`)
- **`document_ingestion_agent.py`**: Auto-detects file types, extracts content
- **`schema_discovery_agent.py`**: LLM-powered schema inference (no hardcoded schemas)
- **`data_cleaning_agent.py`**: Normalization, deduplication, preprocessing
- **`adaptive_chunker.py`**: Context-aware segmentation (by section/heading/table)
- **`adaptive_query_agent.py`**: Intent detection, filter extraction, query reformulation

#### **3. Storage** (`ShieldMine/storage/`)
- **`vector_db.py`**: Qdrant vector database manager with metadata filtering

#### **4. State Management** (`ShieldMine/state/`)
- **`shared_state.py`**: JSON-based registry for tracking processed documents per student

#### **5. Messaging** (`ShieldMine/messaging/`)
- **`pubsub_manager.py`**: Redis pub/sub for inter-graph communication

#### **6. Monitoring** (`ShieldMine/monitoring/`)
- **`error_reviewer.py`**: SQLite-based error tracking with manual approval dashboard

#### **7. Orchestrator** (`ShieldMine/orchestrator.py`)
- FastAPI REST API coordinating both graphs

---

## Installation

### Prerequisites

- Python 3.10+
- Redis (optional, for pub/sub; system falls back if unavailable)
- Tesseract OCR (optional, for image text extraction)

### Step 1: Install Dependencies

```powershell
pip install -r requirements.txt
```

**Key Dependencies:**
- `langgraph>=0.2.45` - State graph orchestration
- `qdrant-client>=1.7.0` - Vector database
- `langchain-google-genai>=2.0.5` - Gemini LLM
- `sentence-transformers>=3.3.1` - Embeddings
- `fastapi>=0.115.5` - REST API
- `redis>=5.0.0` - Pub/sub messaging
- `PyPDF2`, `pdfplumber`, `python-docx`, `pytesseract` - Document parsing

### Step 2: Set Environment Variables

Create a `.env` file:

```env
GOOGLE_API_KEY=your_gemini_api_key_here
GROQ_API_KEY=your_groq_api_key_here  # Optional fallback
```

### Step 3: (Optional) Start Redis

If Redis is available:

```powershell
# Windows - download from https://github.com/microsoftarchive/redis/releases
redis-server
```

If Redis is not available, the system will run in fallback mode (no pub/sub).

---

## Usage

### Starting the API Server

```powershell
cd ShieldMine
python orchestrator.py
```

Or use Uvicorn directly:

```powershell
uvicorn ShieldMine.orchestrator:app --reload --host 0.0.0.0 --port 8000
```

**API available at:** `http://localhost:8000`

**Interactive docs:** `http://localhost:8000/docs`

---

## API Endpoints

### 1. **Upload & Process Documents**

```http
POST /process_data
Content-Type: multipart/form-data

Parameters:
- student_id: str (required)
- dataset_name: str (optional, auto-generated if not provided)
- files: List[UploadFile] (required, multiple files)

Response:
{
  "job_id": "uuid",
  "student_id": "student_123",
  "status": "processing",
  "message": "Processing 5 files for dataset_20240104"
}
```

**Example with cURL:**

```powershell
curl -X POST "http://localhost:8000/process_data?student_id=student_123&dataset_name=biology_101" `
  -F "files=@textbook_chapter1.pdf" `
  -F "files=@lecture_notes.docx" `
  -F "files=@exam_data.csv"
```

**Supported File Types:**
- **PDF**: Academic papers, textbooks, scanned documents
- **DOCX**: Microsoft Word documents
- **CSV/Excel**: Tabular data, datasets
- **JSON**: Structured data
- **TXT**: Plain text notes
- **Images**: PNG, JPEG, TIFF (with OCR)

---

### 2. **Check Processing Status**

```http
GET /process_status/{job_id}

Response:
{
  "job_id": "uuid",
  "status": "completed",  # or "processing", "failed"
  "current_stage": "validation",
  "completed_stages": [
    "file_upload",
    "schema_detection",
    "data_cleaning",
    "chunking",
    "embedding_generation",
    "index_building"
  ],
  "errors": [],
  "result": {
    "collection_name": "student_123_job_abc",
    "chunk_count": 1250,
    "validation_results": {...}
  }
}
```

---

### 3. **Ask Questions**

```http
POST /query
Content-Type: application/json

Body:
{
  "student_id": "student_123",
  "query": "What is mitochondria?",
  "collection_name": null  # Optional, uses most recent if null
}

Response:
{
  "answer": "Mitochondria are organelles found in eukaryotic cells...",
  "citations": [
    {
      "doc_id": "textbook_chapter1",
      "content_preview": "Mitochondria are the powerhouse...",
      "metadata": {
        "page": 42,
        "section": "Cell Biology"
      }
    }
  ],
  "confidence": 0.92,
  "intent": "factual",
  "filters_applied": {},
  "num_sources": 5
}
```

**Intent Types:**
- `factual`: Definitions, facts (uses dense search)
- `conceptual`: Theories, ideas (uses dense search)
- `procedural`: How-to, steps (uses sparse search)
- `analytical`: Patterns, insights (uses hybrid search)
- `comparison`: Contrasting topics (uses hybrid search)

---

### 4. **Get Student Collections**

```http
GET /student/{student_id}/collections

Response:
{
  "student_id": "student_123",
  "collections": {
    "biology_101": {
      "collection_name": "student_123_job_abc",
      "schema": {...},
      "chunk_count": 1250,
      "created_at": "2024-01-04T10:30:00Z",
      "last_updated": "2024-01-04T10:30:00Z",
      "status": "active"
    }
  },
  "total": 1
}
```

---

### 5. **Error Management**

#### Get Pending Errors

```http
GET /errors/pending?student_id=student_123&limit=50

Response:
{
  "pending_errors": [
    {
      "error_id": 1,
      "student_id": "student_123",
      "job_id": "uuid",
      "node_name": "schema_detection",
      "error_type": "llm_error",
      "error_message": "API rate limit exceeded",
      "occurred_at": "2024-01-04T10:32:00Z"
    }
  ],
  "count": 1
}
```

#### Approve Error (Retry)

```http
POST /errors/{error_id}/approve?retry=true&notes=Fixed%20API%20key

Response:
{
  "message": "Error 1 approved",
  "retry": true
}
```

#### Reject Error

```http
POST /errors/{error_id}/reject?notes=Invalid%20file%20format

Response:
{
  "message": "Error 1 rejected"
}
```

---

### 6. **System Statistics**

```http
GET /statistics

Response:
{
  "registry": {
    "total_students": 10,
    "total_collections": 25,
    "active_collections": 23
  },
  "errors": {
    "total_errors": 5,
    "by_status": {
      "pending": 1,
      "approved_retry": 2,
      "rejected": 2
    },
    "pending_count": 1
  },
  "qdrant_collections": 23
}
```

---

## How It Works

### Data Processing Pipeline (Graph 1)

1. **File Upload**: Saves files, computes SHA256 hashes for deduplication
2. **Schema Detection**: LLM analyzes samples to infer fields/entities (no hardcoding)
3. **Data Cleaning**: Normalizes text, removes duplicates, handles missing values
4. **Chunking**: Context-aware segmentation (by section for PDFs, by row for tables)
5. **Embedding Generation**: Creates vector embeddings (HuggingFace or Gemini)
6. **Index Building**: Creates Qdrant collection with metadata
7. **Validation**: Checks chunk count, saves to registry
8. **Error Handler**: Logs failures to error reviewer if any step fails

**Checkpointing:** Each node's progress is saved to SQLite (`data/checkpoints/data_processing.db`). If the process crashes, it resumes from the last completed node.

**Pub/Sub:** On completion, publishes event to Redis for Graph 2 to reload indices.

---

### Query Processing Pipeline (Graph 2)

1. **Query Understanding**: LLM analyzes intent, extracts filters, reformulates query
2. **Index Selection**: Routes based on intent (factual→dense, procedural→sparse, analytical→hybrid)
3. **Retrieval**: Searches Qdrant with metadata filters, returns top 30 results
4. **Reranking**: CrossEncoder reranks by relevance, adaptive top_k (20 for analytical, 10 for others)
5. **Answer Generation**: Gemini LLM generates answer with context, adaptive prompts per intent
6. **Citation Formatting**: Formats citations with previews, computes confidence score

**Confidence Scoring:**
- 0.9: ≥5 sources found
- 0.7: ≥3 sources
- 0.5: ≥1 source
- 0.2: 0 sources (LLM's general knowledge)

---

## Database Schema

### Qdrant Collections

- **Naming**: `student_{student_id}_{job_id}`
- **Vector Dimension**: 384 (default for `sentence-transformers/all-MiniLM-L6-v2`)
- **Distance Metric**: Cosine similarity
- **Metadata Fields**: `doc_id`, `page`, `section`, `content_type`, `subject`, etc.

### Registry (`data/registry/processed_data_registry.json`)

```json
{
  "student_123": {
    "biology_101": {
      "collection_name": "student_123_job_abc",
      "schema": {...},
      "chunk_count": 1250,
      "file_hashes": ["sha256_hash1", "sha256_hash2"],
      "created_at": "2024-01-04T10:30:00Z",
      "last_updated": "2024-01-04T10:30:00Z",
      "status": "active"
    }
  }
}
```

### Error Tracking (`data/monitoring/errors.db`)

**Table: `errors`**

| Column | Type | Description |
|--------|------|-------------|
| `error_id` | INTEGER | Primary key |
| `student_id` | TEXT | Student identifier |
| `job_id` | TEXT | Job identifier |
| `node_name` | TEXT | Graph node where error occurred |
| `error_type` | TEXT | Error category |
| `error_message` | TEXT | Detailed error message |
| `state_snapshot` | TEXT | JSON state when error occurred |
| `status` | TEXT | `pending`, `approved_retry`, `approved_dismiss`, `rejected` |
| `occurred_at` | TIMESTAMP | When error happened |
| `reviewed_at` | TIMESTAMP | When human reviewed |
| `reviewer_notes` | TEXT | Human's comments |
| `retry_count` | INTEGER | Number of retries |

---

## Customization

### Changing Embedding Model

Edit `ShieldMine/graphs/data_processing_graph.py`:

```python
from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-mpnet-base-v2",  # Change model
    model_kwargs={"device": "cpu"}
)
```

### Changing LLM

Edit `ShieldMine/graphs/query_processing_graph.py`:

```python
from langchain_google_genai import ChatGoogleGenerativeAI

llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-pro",  # Change model
    temperature=0.1,
    max_tokens=8192
)
```

### Adjusting Chunk Size

Edit `ShieldMine/agents/adaptive_chunker.py`:

```python
chunker = AdaptiveChunker(
    max_chunk_size=1500,  # Increase from 1000
    overlap=150           # Increase overlap
)
```

---

## Troubleshooting

### Issue: "Import could not be resolved"

**Solution:** Install missing dependencies:

```powershell
pip install PyPDF2 pdfplumber python-docx pytesseract Pillow qdrant-client redis
```

### Issue: "Redis not available"

**Solution:** System will run in fallback mode (no pub/sub). To enable:
1. Install Redis: https://github.com/microsoftarchive/redis/releases
2. Start: `redis-server`

### Issue: "GOOGLE_API_KEY not found"

**Solution:** Set environment variable:

```powershell
$env:GOOGLE_API_KEY="your_key_here"
```

Or create `.env` file in project root.

### Issue: OCR not working

**Solution:** Install Tesseract:
1. Download: https://github.com/UB-Mannheim/tesseract/wiki
2. Add to PATH
3. Test: `tesseract --version`

---

## Performance Optimization

### Production Recommendations

1. **Use Qdrant Cloud** instead of local:
   ```python
   qdrant_manager = QdrantManager(
       use_local=False,
       qdrant_url="https://your-cluster.qdrant.io",
       qdrant_api_key="your_api_key"
   )
   ```

2. **Enable GPU for embeddings**:
   ```python
   embeddings = HuggingFaceEmbeddings(
       model_kwargs={"device": "cuda"}
   )
   ```

3. **Scale with Kubernetes**: Deploy orchestrator as multiple replicas

4. **Use PostgreSQL** instead of JSON for registry (for high-volume)

5. **Enable Caching**: Add Redis cache for repeated queries

---

## Future Enhancements

- [ ] WebSocket for real-time processing updates
- [ ] Multi-modal support (audio, video transcripts)
- [ ] Collaborative filtering (recommend docs to students)
- [ ] Advanced analytics dashboard (Streamlit)
- [ ] Automated hyperparameter tuning
- [ ] Integration with LMS platforms (Canvas, Moodle)

---

## License

MIT License - See `LICENSE` file for details.

---

## Support

For issues or questions:
- GitHub Issues: [Repository Issues Page]
- Email: support@shieldmine.io
- Documentation: https://docs.shieldmine.io

---

**Version**: 2.0.0  
**Last Updated**: January 2024  
**Maintainer**: ShieldMine Development Team
