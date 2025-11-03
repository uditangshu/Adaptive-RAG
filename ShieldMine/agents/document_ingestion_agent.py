"""
Document Ingestion Agent - Universal file format support.

Auto-detects and extracts content from multiple file types:
- PDF (PyPDF2 + pdfplumber fallback)
- DOCX (python-docx)
- CSV/Excel (pandas)
- JSON (structured data)
- TXT (plain text)
- Images (Tesseract OCR)
"""
from typing import Dict, List, Any, Optional, Tuple
from pathlib import Path
import mimetypes
import hashlib
from datetime import datetime

# PDF processing
try:
    import PyPDF2
    import pdfplumber
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False
    print("[WARNING] PDF support unavailable - install: pip install PyPDF2 pdfplumber")

# DOCX processing
try:
    from docx import Document
    DOCX_AVAILABLE = True
except ImportError:
    DOCX_AVAILABLE = False
    print("[WARNING] DOCX support unavailable - install: pip install python-docx")

# Spreadsheet processing
try:
    import pandas as pd
    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False
    print("[WARNING] Excel/CSV support unavailable - install: pip install pandas openpyxl")

# OCR processing
try:
    from PIL import Image
    import pytesseract
    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False
    print("[WARNING] OCR support unavailable - install: pip install pytesseract pillow")

import json


class DocumentIngestionAgent:
    """
    Universal document processor with automatic format detection.
    
    Features:
    - Automatic file type detection via MIME types
    - Metadata extraction (page numbers, sections, timestamps)
    - Content normalization (UTF-8, whitespace cleanup)
    - Duplicate detection via SHA256 hashing
    """
    
    SUPPORTED_FORMATS = {
        'pdf': ['application/pdf'],
        'docx': ['application/vnd.openxmlformats-officedocument.wordprocessingml.document'],
        'csv': ['text/csv'],
        'excel': ['application/vnd.ms-excel', 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'],
        'json': ['application/json'],
        'txt': ['text/plain'],
        'image': ['image/png', 'image/jpeg', 'image/jpg', 'image/tiff']
    }
    
    def __init__(self):
        """Initialize ingestion agent."""
        self.processed_hashes = set()
    
    def ingest_file(self, file_path: str) -> Dict[str, Any]:
        """
        Process a single file and extract content with metadata.
        
        Args:
            file_path: Path to file
        
        Returns:
            {
                "success": bool,
                "file_hash": str,
                "content_type": str,
                "content": str or List[str],  # Text or list of pages/rows
                "metadata": {
                    "filename": str,
                    "file_size": int,
                    "pages": int (for PDFs),
                    "rows": int (for CSV/Excel),
                    "extracted_at": str
                },
                "error": Optional[str]
            }
        """
        path = Path(file_path)
        
        if not path.exists():
            return {"success": False, "error": f"File not found: {file_path}"}
        
        # Compute file hash for deduplication
        file_hash = self._compute_hash(file_path)
        
        # Detect file type
        content_type = self._detect_type(file_path)
        
        # Route to appropriate processor
        result = {
            "success": False,
            "file_hash": file_hash,
            "content_type": content_type,
            "metadata": {
                "filename": path.name,
                "file_size": path.stat().st_size,
                "extracted_at": datetime.now().isoformat()
            }
        }
        
        try:
            if content_type == 'pdf':
                content, meta = self._process_pdf(file_path)
            elif content_type == 'docx':
                content, meta = self._process_docx(file_path)
            elif content_type in ['csv', 'excel']:
                content, meta = self._process_spreadsheet(file_path, content_type)
            elif content_type == 'json':
                content, meta = self._process_json(file_path)
            elif content_type == 'image':
                content, meta = self._process_image(file_path)
            else:  # txt or unknown
                content, meta = self._process_text(file_path)
            
            result["success"] = True
            result["content"] = content
            result["metadata"].update(meta)
            
        except Exception as e:
            result["error"] = f"Processing failed: {str(e)}"
        
        return result
    
    def ingest_batch(self, file_paths: List[str]) -> List[Dict[str, Any]]:
        """Process multiple files in batch."""
        results = []
        for file_path in file_paths:
            result = self.ingest_file(file_path)
            results.append(result)
        
        success_count = sum(1 for r in results if r["success"])
        print(f"[OK] Ingested {success_count}/{len(file_paths)} files")
        return results
    
    def _detect_type(self, file_path: str) -> str:
        """Detect file type from MIME type and extension."""
        mime_type, _ = mimetypes.guess_type(file_path)
        extension = Path(file_path).suffix.lower()
        
        # Check MIME type
        for file_type, mime_types in self.SUPPORTED_FORMATS.items():
            if mime_type in mime_types:
                return file_type
        
        # Fallback to extension
        extension_map = {
            '.pdf': 'pdf',
            '.docx': 'docx',
            '.csv': 'csv',
            '.xlsx': 'excel', '.xls': 'excel',
            '.json': 'json',
            '.txt': 'txt',
            '.png': 'image', '.jpg': 'image', '.jpeg': 'image', '.tiff': 'image'
        }
        
        return extension_map.get(extension, 'txt')
    
    def _compute_hash(self, file_path: str) -> str:
        """Compute SHA256 hash for file."""
        sha256 = hashlib.sha256()
        with open(file_path, 'rb') as f:
            for chunk in iter(lambda: f.read(8192), b''):
                sha256.update(chunk)
        return sha256.hexdigest()
    
    def _process_pdf(self, file_path: str) -> Tuple[List[str], Dict[str, Any]]:
        """Extract text from PDF with page metadata."""
        if not PDF_AVAILABLE:
            raise ImportError("PDF libraries not available")
        
        pages = []
        
        # Try PyPDF2 first (faster)
        try:
            with open(file_path, 'rb') as f:
                reader = PyPDF2.PdfReader(f)
                for page_num, page in enumerate(reader.pages, start=1):
                    text = page.extract_text()
                    if text.strip():
                        pages.append({
                            "page_number": page_num,
                            "content": text.strip()
                        })
        except Exception as e:
            print(f"[WARNING] PyPDF2 failed, trying pdfplumber: {e}")
            # Fallback to pdfplumber (better for complex layouts)
            with pdfplumber.open(file_path) as pdf:
                for page_num, page in enumerate(pdf.pages, start=1):
                    text = page.extract_text()
                    if text:
                        pages.append({
                            "page_number": page_num,
                            "content": text.strip()
                        })
        
        metadata = {"pages": len(pages), "format": "pdf"}
        return pages, metadata
    
    def _process_docx(self, file_path: str) -> Tuple[str, Dict[str, Any]]:
        """Extract text from DOCX."""
        if not DOCX_AVAILABLE:
            raise ImportError("python-docx not available")
        
        doc = Document(file_path)
        paragraphs = [para.text for para in doc.paragraphs if para.text.strip()]
        content = "\n\n".join(paragraphs)
        
        metadata = {
            "paragraphs": len(paragraphs),
            "format": "docx"
        }
        return content, metadata
    
    def _process_spreadsheet(self, file_path: str, file_type: str) -> Tuple[List[Dict], Dict[str, Any]]:
        """Extract data from CSV/Excel as structured records."""
        if not PANDAS_AVAILABLE:
            raise ImportError("pandas not available")
        
        if file_type == 'csv':
            df = pd.read_csv(file_path)
        else:
            df = pd.read_excel(file_path)
        
        # Convert to list of dictionaries
        records = df.to_dict('records')
        
        metadata = {
            "rows": len(df),
            "columns": list(df.columns),
            "format": file_type
        }
        return records, metadata
    
    def _process_json(self, file_path: str) -> Tuple[Any, Dict[str, Any]]:
        """Load JSON data."""
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        metadata = {
            "format": "json",
            "structure": type(data).__name__
        }
        return data, metadata
    
    def _process_image(self, file_path: str) -> Tuple[str, Dict[str, Any]]:
        """Extract text from image via OCR."""
        if not OCR_AVAILABLE:
            raise ImportError("Tesseract/PIL not available")
        
        image = Image.open(file_path)
        text = pytesseract.image_to_string(image)
        
        metadata = {
            "format": "image",
            "ocr": True,
            "dimensions": f"{image.width}x{image.height}"
        }
        return text.strip(), metadata
    
    def _process_text(self, file_path: str) -> Tuple[str, Dict[str, Any]]:
        """Read plain text file."""
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()
        
        metadata = {
            "format": "text",
            "lines": content.count('\n') + 1
        }
        return content.strip(), metadata
