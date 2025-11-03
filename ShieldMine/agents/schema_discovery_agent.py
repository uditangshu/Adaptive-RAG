"""
Schema Discovery Agent - LLM-powered automatic schema inference.

NO hardcoded schemas - learns from the actual content structure.
"""
from typing import Dict, List, Any, Optional
import json
from pathlib import Path
from datetime import datetime
import os

try:
    from langchain_google_genai import ChatGoogleGenerativeAI
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False

try:
    from langchain_groq import ChatGroq
    GROQ_AVAILABLE = True
except ImportError:
    GROQ_AVAILABLE = False


class SchemaDiscoveryAgent:
    """
    Automatically discovers schema from uploaded content using LLM.
    
    Features:
    - Infers schema from CSV/Excel columns
    - Extracts entities from unstructured text
    - Identifies relationships and hierarchies
    - Adapts to any domain (biology, law, engineering, etc.)
    """
    
    def __init__(self, schema_registry_path: str = "data/schema_registry.json"):
        """Initialize schema discovery agent."""
        self.schema_registry_path = Path(schema_registry_path)
        self.schema_registry_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Load existing schemas
        if self.schema_registry_path.exists():
            with open(self.schema_registry_path, 'r') as f:
                self.schemas = json.load(f)
        else:
            self.schemas = {}
        
        # Initialize LLM with fallback chain: Gemini -> Groq -> Heuristics
        self.llm = self._init_llm_with_fallback()
    
    def _init_llm_with_fallback(self):
        """Try multiple LLM providers in order: Gemini, Groq, then None."""
        # Try Gemini first (Google's free API)
        if GEMINI_AVAILABLE:
            try:
                llm = ChatGoogleGenerativeAI(
                    model="gemini-2.0-flash-exp",
                    temperature=0,
                    google_api_key="AIzaSyB23XuL72MySFmwKNEMbea5qL-RvGVa6Ic"
                )
                print("[OK] Using Gemini for schema discovery")
                return llm
            except Exception as e:
                print(f"[WARNING] Gemini failed: {e}")
        
        # Fallback to Groq
        if GROQ_AVAILABLE:
            try:
                llm = ChatGroq(
                    model="llama-3.3-70b-versatile",
                    temperature=0,
                    groq_api_key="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"
                )
                print("[OK] Using Groq (Llama 3.3) for schema discovery")
                return llm
            except Exception as e:
                print(f"[WARNING] Groq failed: {e}")
        
        # No LLM available - use heuristics
        print("ℹ Using heuristic schema detection (no LLM)")
        return None
    
    def discover_schema(
        self, 
        student_id: str,
        dataset_name: str,
        content_samples: List[Dict[str, Any]],
        content_type: str
    ) -> Dict[str, Any]:
        schema = {
            "schema_id": f"{student_id}_{dataset_name}",
            "content_type": content_type,
            "detected_at": datetime.now().isoformat()
        }
        
        # Route to appropriate discovery method
        if content_type in ['csv', 'excel']:
            schema.update(self._discover_tabular_schema(content_samples))
        else:  # text, pdf, docx
            schema.update(self._discover_text_schema(content_samples))
        
        # Save to registry
        self._save_schema(student_id, dataset_name, schema)
        
        return schema
    
    def _discover_tabular_schema(self, samples: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Discover schema from tabular data (CSV/Excel)."""
        if not samples:
            return {"fields": {}, "confidence": 0.0}
        
        # Extract columns and infer types
        fields = {}
        sample_row = samples[0] if samples else {}
        
        for column, value in sample_row.items():
            field_type = self._infer_type(value)
            fields[column] = {
                "type": field_type,
                "sample_values": [str(s.get(column, ""))[:100] for s in samples[:3]]
            }
        
        # Use LLM to infer semantic meaning
        if self.llm and len(samples) > 0:
            semantic_info = self._llm_analyze_columns(fields, samples)
            fields.update(semantic_info)
        
        return {
            "fields": fields,
            "num_columns": len(fields),
            "confidence": 0.9 if self.llm else 0.7
        }
    
    def _discover_text_schema(self, samples: List[Any]) -> Dict[str, Any]:
        """Discover schema from text/documents."""
        if not samples:
            return {"entities": [], "confidence": 0.0}
        
        # Extract sample text
        sample_texts = []
        for sample in samples[:5]:
            if isinstance(sample, dict):
                text = sample.get('content', '')
            elif isinstance(sample, str):
                text = sample
            else:
                text = str(sample)
            
            sample_texts.append(text[:500])  # First 500 chars
        
        # Use LLM to extract entities and themes
        if self.llm:
            entities = self._llm_extract_entities(sample_texts)
            return {
                "entities": entities,
                "confidence": 0.85
            }
        else:
            # Fallback: keyword extraction (basic)
            return {
                "entities": ["document_text"],
                "confidence": 0.5
            }
    
    def _llm_analyze_columns(
        self, 
        fields: Dict[str, Any], 
        samples: List[Dict]
    ) -> Dict[str, Any]:
        """Use LLM to analyze column semantics."""
        prompt = f"""Analyze the following CSV/Excel columns and provide semantic descriptions.

Columns: {list(fields.keys())}
Sample data: {json.dumps(samples[:3], indent=2)}

For each column, provide:
1. Semantic meaning (what does it represent?)
2. Possible filters (how might users query this field?)
3. Relationships to other columns

Return JSON format:
{{
    "column_name": {{
        "semantic_meaning": "...",
        "query_hints": ["filter1", "filter2"],
        "related_to": ["other_column"]
    }}
}}
"""
        
        try:
            response = self.llm.invoke(prompt)
            analysis = json.loads(response.content)
            
            # Merge with existing fields
            for col, info in analysis.items():
                if col in fields:
                    fields[col].update(info)
            
            return fields
        except Exception as e:
            print(f"[WARNING] LLM analysis failed: {e}")
            return fields
    
    def _llm_extract_entities(self, text_samples: List[str]) -> List[Dict[str, Any]]:
        """Use LLM to extract key entities from text."""
        prompt = f"""Extract key entities and concepts from these document samples.

Samples:
{chr(10).join(f"--- Sample {i+1} ---{chr(10)}{text}" for i, text in enumerate(text_samples))}

Identify:
1. Named entities (people, places, organizations, dates)
2. Key concepts/topics
3. Technical terms or jargon
4. Potential metadata fields

Return JSON array:
[
    {{"entity_type": "...", "examples": [...], "importance": "high/medium/low"}}
]
"""
        
        try:
            response = self.llm.invoke(prompt)
            entities = json.loads(response.content)
            return entities
        except Exception as e:
            print(f"[WARNING] Entity extraction failed: {e}")
            return []
    
    def _infer_type(self, value: Any) -> str:
        """Infer data type from value."""
        if isinstance(value, bool):
            return "boolean"
        elif isinstance(value, int):
            return "integer"
        elif isinstance(value, float):
            return "float"
        elif isinstance(value, str):
            # Check if date
            if self._is_date(value):
                return "date"
            return "string"
        else:
            return "unknown"
    
    def _is_date(self, value: str) -> bool:
        """Check if string looks like a date."""
        date_patterns = ['/', '-', 'T', ':']
        return any(p in value for p in date_patterns) and len(value) > 8
    
    def _save_schema(self, student_id: str, dataset_name: str, schema: Dict[str, Any]):
        """Save schema to registry."""
        if student_id not in self.schemas:
            self.schemas[student_id] = {}
        
        self.schemas[student_id][dataset_name] = schema
        
        with open(self.schema_registry_path, 'w') as f:
            json.dump(self.schemas, f, indent=2)
        
        print(f"[CACHE] Saved schema for {student_id}/{dataset_name}")
    
    def get_schema(self, student_id: str, dataset_name: str) -> Optional[Dict[str, Any]]:
        """Retrieve saved schema."""
        return self.schemas.get(student_id, {}).get(dataset_name)
    
    def list_schemas(self, student_id: str) -> List[str]:
        """List all schemas for a student."""
        return list(self.schemas.get(student_id, {}).keys())
