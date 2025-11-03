"""
Data Cleaning Agent - Preprocessing pipeline.

Handles cleaning tasks for different content types.
"""
from typing import Dict, List, Any, Optional
import re
import pandas as pd
from datetime import datetime


class DataCleaningAgent:
    """
    Cleans and normalizes data before chunking.
    
    Features:
    - Text normalization (whitespace, encoding)
    - Deduplication
    - Missing value handling
    - Format standardization
    """
    
    def __init__(self):
        """Initialize cleaning agent."""
        pass
    
    def clean_documents(
        self,
        documents: List[Dict[str, Any]],
        content_type: str
    ) -> List[Dict[str, Any]]:
        """
        Clean documents based on type.
        
        Args:
            documents: Raw documents from ingestion
            content_type: Type (pdf, csv, excel, txt, etc.)
        
        Returns:
            Cleaned documents
        """
        if content_type in ['csv', 'excel']:
            return self._clean_tabular(documents)
        else:
            return self._clean_text(documents)
    
    def _clean_text(self, documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Clean text documents."""
        cleaned = []
        
        for doc in documents:
            if isinstance(doc, dict):
                content = doc.get('content', '')
            else:
                content = str(doc)
            
            # Apply text cleaning
            cleaned_text = self._normalize_text(content)
            
            if isinstance(doc, dict):
                doc['content'] = cleaned_text
                cleaned.append(doc)
            else:
                cleaned.append(cleaned_text)
        
        # Remove duplicates
        cleaned = self._deduplicate(cleaned)
        
        return cleaned
    
    def _clean_tabular(self, records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Clean tabular data."""
        if not records:
            return []
        
        # Convert to DataFrame for easier cleaning
        df = pd.DataFrame(records)
        
        # Handle missing values
        df = df.fillna('')
        
        # Remove duplicate rows
        df = df.drop_duplicates()
        
        # Strip whitespace from string columns
        for col in df.select_dtypes(include=['object']).columns:
            df[col] = df[col].astype(str).str.strip()
        
        # Convert back to records
        return df.to_dict('records')
    
    def _normalize_text(self, text: str) -> str:
        """Normalize text content."""
        if not text:
            return ""
        
        # Fix encoding issues
        text = text.encode('utf-8', errors='ignore').decode('utf-8')
        
        # Normalize whitespace
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'\n\s*\n', '\n\n', text)
        
        # Remove control characters
        text = ''.join(char for char in text if ord(char) >= 32 or char in '\n\t')
        
        # Strip
        text = text.strip()
        
        return text
    
    def _deduplicate(self, documents: List[Any]) -> List[Any]:
        """Remove duplicate documents."""
        seen = set()
        unique = []
        
        for doc in documents:
            if isinstance(doc, dict):
                # Hash the content
                content = doc.get('content', '')
                content_hash = hash(content)
            else:
                content_hash = hash(str(doc))
            
            if content_hash not in seen:
                seen.add(content_hash)
                unique.append(doc)
        
        if len(unique) < len(documents):
            print(f"[DELETE] Removed {len(documents) - len(unique)} duplicate documents")
        
        return unique
