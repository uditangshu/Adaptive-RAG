"""
Adaptive Chunker - Context-aware document segmentation.

Chunks documents based on content structure, not fixed sizes.
"""
from typing import List, Dict, Any, Tuple
import re
import os

try:
    from langchain_google_genai import ChatGoogleGenerativeAI
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False
    print("[WARNING] Gemini unavailable - using rule-based chunking")


class AdaptiveChunker:
    """
    Intelligent document chunking based on content type.
    
    Strategies:
    - Academic papers: Split by sections (Introduction, Methods, Results, etc.)
    - Textbooks: Split by heading hierarchy
    - Tables: Keep rows together
    - Code: Split by function/class
    - General text: Semantic boundaries (paragraphs, topic shifts)
    """
    
    def __init__(self, max_chunk_size: int = 1000, overlap: int = 100):
        """
        Initialize adaptive chunker.
        
        Args:
            max_chunk_size: Maximum characters per chunk
            overlap: Overlap between chunks for context preservation
        """
        self.max_chunk_size = max_chunk_size
        self.overlap = overlap
        
        # Initialize LLM with fallback chain
        self.llm = self._init_llm_with_fallback()
    
    def _init_llm_with_fallback(self):
        """Try Groq first for chunking, then Gemini."""
        try:
            from langchain_groq import ChatGroq
            llm = ChatGroq(
                model="llama-3.3-70b-versatile",
                temperature=0,
                groq_api_key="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"
            )
            print("[OK] Using Groq (Llama 3.3) for chunking")
            return llm
        except Exception as e:
            print(f"[WARNING] Groq failed: {e}")
        
        if GEMINI_AVAILABLE:
            try:
                llm = ChatGoogleGenerativeAI(
                    model="gemini-2.0-flash-exp",
                    temperature=0,
                    google_api_key="AIzaSyB23XuL72MySFmwKNEMbea5qL-RvGVa6Ic"
                )
                print("[OK] Using Gemini for chunking")
                return llm
            except Exception as e:
                print(f"[WARNING] Gemini failed: {e}")
        
        print("ℹ Using basic chunking (no LLM)")
        return None
    
    def chunk_documents(
        self, 
        documents: List[Dict[str, Any]],
        content_type: str,
        detected_schema: Dict[str, Any] = None
    ) -> List[Dict[str, Any]]:
        """
        Chunk documents adaptively based on type.
        
        Args:
            documents: List of documents to chunk
            content_type: Type (pdf, docx, csv, etc.)
            detected_schema: Schema from SchemaDiscoveryAgent
        
        Returns:
            List of chunks with metadata:
            [
                {
                    "chunk_id": str,
                    "content": str,
                    "doc_id": str,
                    "chunk_index": int,
                    "metadata": {...}
                }
            ]
        """
        all_chunks = []
        
        for doc_idx, doc in enumerate(documents):
            # Route to appropriate chunking strategy
            if content_type == 'pdf' and isinstance(doc, list):
                chunks = self._chunk_pdf_pages(doc, doc_idx)
            elif content_type in ['csv', 'excel']:
                chunks = self._chunk_tabular(doc, doc_idx, detected_schema)
            elif content_type in ['txt', 'docx']:
                chunks = self._chunk_text_hierarchical(doc, doc_idx)
            else:
                chunks = self._chunk_generic(doc, doc_idx)
            
            all_chunks.extend(chunks)
        
        print(f"[CHUNK] Created {len(all_chunks)} chunks from {len(documents)} documents")
        return all_chunks
    
    def _chunk_pdf_pages(
        self, 
        pages: List[Dict[str, Any]], 
        doc_idx: int
    ) -> List[Dict[str, Any]]:
        """Chunk PDF by pages, with section detection."""
        chunks = []
        
        for page in pages:
            page_num = page.get('page_number', 0)
            content = page.get('content', '')
            
            # Detect section headers (heuristic: all caps or numbered)
            sections = self._detect_sections(content)
            
            if sections:
                # Split by sections
                for section_idx, (section_title, section_text) in enumerate(sections):
                    chunks.append({
                        "chunk_id": f"doc{doc_idx}_page{page_num}_sec{section_idx}",
                        "content": section_text,
                        "doc_id": f"doc_{doc_idx}",
                        "chunk_index": len(chunks),
                        "metadata": {
                            "page": page_num,
                            "section": section_title,
                            "content_type": "pdf"
                        }
                    })
            else:
                # No sections detected - chunk by size
                text_chunks = self._chunk_by_size(content)
                for sub_idx, text_chunk in enumerate(text_chunks):
                    chunks.append({
                        "chunk_id": f"doc{doc_idx}_page{page_num}_chunk{sub_idx}",
                        "content": text_chunk,
                        "doc_id": f"doc_{doc_idx}",
                        "chunk_index": len(chunks),
                        "metadata": {
                            "page": page_num,
                            "content_type": "pdf"
                        }
                    })
        
        return chunks
    
    def _chunk_tabular(
        self, 
        records: List[Dict[str, Any]], 
        doc_idx: int,
        schema: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """Chunk tabular data by rows (keep rows intact)."""
        chunks = []
        
        for row_idx, record in enumerate(records):
            # Convert row to text representation
            content = self._row_to_text(record, schema)
            
            chunks.append({
                "chunk_id": f"doc{doc_idx}_row{row_idx}",
                "content": content,
                "doc_id": f"doc_{doc_idx}",
                "chunk_index": row_idx,
                "metadata": {
                    "row_number": row_idx,
                    "content_type": "table",
                    **record  # Include all columns as metadata
                }
            })
        
        return chunks
    
    def _chunk_text_hierarchical(
        self, 
        content: Any, 
        doc_idx: int
    ) -> List[Dict[str, Any]]:
        """Chunk text by heading hierarchy."""
        if isinstance(content, dict):
            text = content.get('content', str(content))
        else:
            text = str(content)
        
        # Detect markdown/HTML-style headings
        heading_pattern = r'^(#{1,6}\s+.+|[A-Z][A-Za-z\s]+:)$'
        lines = text.split('\n')
        
        chunks = []
        current_section = []
        current_heading = "Introduction"
        
        for line in lines:
            if re.match(heading_pattern, line.strip()):
                # Save previous section
                if current_section:
                    section_text = '\n'.join(current_section).strip()
                    if section_text:
                        chunks.append({
                            "chunk_id": f"doc{doc_idx}_sec{len(chunks)}",
                            "content": section_text,
                            "doc_id": f"doc_{doc_idx}",
                            "chunk_index": len(chunks),
                            "metadata": {
                                "section": current_heading,
                                "content_type": "text"
                            }
                        })
                
                # Start new section
                current_heading = line.strip()
                current_section = []
            else:
                current_section.append(line)
        
        # Save last section
        if current_section:
            section_text = '\n'.join(current_section).strip()
            if section_text:
                chunks.append({
                    "chunk_id": f"doc{doc_idx}_sec{len(chunks)}",
                    "content": section_text,
                    "doc_id": f"doc_{doc_idx}",
                    "chunk_index": len(chunks),
                    "metadata": {
                        "section": current_heading,
                        "content_type": "text"
                    }
                })
        
        # If no headings found, fall back to size-based chunking
        if not chunks:
            return self._chunk_generic(content, doc_idx)
        
        return chunks
    
    def _chunk_generic(self, content: Any, doc_idx: int) -> List[Dict[str, Any]]:
        """Generic chunking by size with overlap."""
        if isinstance(content, dict):
            text = content.get('content', str(content))
        else:
            text = str(content)
        
        text_chunks = self._chunk_by_size(text)
        
        chunks = []
        for chunk_idx, chunk_text in enumerate(text_chunks):
            chunks.append({
                "chunk_id": f"doc{doc_idx}_chunk{chunk_idx}",
                "content": chunk_text,
                "doc_id": f"doc_{doc_idx}",
                "chunk_index": chunk_idx,
                "metadata": {
                    "content_type": "generic"
                }
            })
        
        return chunks
    
    def _chunk_by_size(self, text: str) -> List[str]:
        """Chunk text by size with overlap."""
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + self.max_chunk_size
            
            # Try to break at sentence boundary
            if end < len(text):
                # Look for period, newline, or exclamation
                break_chars = ['. ', '\n', '! ', '? ']
                best_break = end
                
                for char in break_chars:
                    pos = text.rfind(char, start, end)
                    if pos > start + (self.max_chunk_size // 2):
                        best_break = pos + len(char)
                        break
                
                end = best_break
            
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            
            start = end - self.overlap
        
        return chunks
    
    def _detect_sections(self, text: str) -> List[Tuple[str, str]]:
        """Detect section headers in text."""
        # Common academic section headers
        section_keywords = [
            'abstract', 'introduction', 'background', 'methods', 'methodology',
            'results', 'discussion', 'conclusion', 'references', 'appendix'
        ]
        
        sections = []
        lines = text.split('\n')
        current_section_title = None
        current_section_text = []
        
        for line in lines:
            line_lower = line.strip().lower()
            
            # Check if line is a section header
            is_header = False
            for keyword in section_keywords:
                if line_lower.startswith(keyword) or line_lower == keyword:
                    is_header = True
                    break
            
            if is_header and len(line.strip()) < 50:
                # Save previous section
                if current_section_title and current_section_text:
                    sections.append((current_section_title, '\n'.join(current_section_text)))
                
                current_section_title = line.strip()
                current_section_text = []
            else:
                current_section_text.append(line)
        
        # Save last section
        if current_section_title and current_section_text:
            sections.append((current_section_title, '\n'.join(current_section_text)))
        
        return sections if len(sections) > 1 else []
    
    def _row_to_text(self, record: Dict[str, Any], schema: Dict[str, Any]) -> str:
        """Convert table row to readable text."""
        # Create natural language representation
        parts = []
        for key, value in record.items():
            parts.append(f"{key}: {value}")
        
        return " | ".join(parts)
