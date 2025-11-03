"""
Adaptive Query Agent - Domain-agnostic query understanding.

Replaces hardcoded query_reformulator.py with dynamic, schema-aware analysis.
"""
from typing import Dict, List, Any, Optional, Literal
import json
import os

try:
    from langchain_google_genai import ChatGoogleGenerativeAI
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False
    print("[WARNING] Gemini unavailable - install: pip install langchain-google-genai")


IntentType = Literal["factual", "conceptual", "procedural", "analytical", "comparison"]


class AdaptiveQueryAgent:
    """
    Analyzes queries without hardcoded domain knowledge.
    
    Features:
    - Intent detection (factual, conceptual, procedural, analytical, comparison)
    - Dynamic filter extraction based on student's schema
    - Query reformulation using document terminology (not predefined mappings)
    - Multi-language support
    """
    
    def __init__(self):
        """Initialize adaptive query agent."""
        self.llm = self._init_llm_with_fallback()
    
    def _init_llm_with_fallback(self):
        """Alternate between Gemini and Groq for query processing."""
        import random
        providers = []
        
        if GEMINI_AVAILABLE:
            providers.append(('gemini', lambda: ChatGoogleGenerativeAI(
                model="gemini-2.0-flash-exp",
                temperature=0.1,
                google_api_key="AIzaSyB23XuL72MySFmwKNEMbea5qL-RvGVa6Ic"
            )))
        
        try:
            from langchain_groq import ChatGroq
            providers.append(('groq', lambda: ChatGroq(
                model="llama-3.3-70b-versatile",
                temperature=0.1,
                groq_api_key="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"
            )))
        except:
            pass
        
        # Randomly pick one to distribute load
        if providers:
            name, provider_fn = random.choice(providers)
            try:
                llm = provider_fn()
                print(f"[OK] Using {name} for query understanding")
                return llm
            except Exception as e:
                print(f"[WARNING] {name} failed: {e}")
        
        print("ℹ Using basic query analysis (no LLM)")
        return None
    
    def analyze_query(
        self,
        raw_query: str,
        student_schema: Optional[Dict[str, Any]] = None,
        student_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Analyze query to extract intent, filters, and reformulation.
        
        Args:
            raw_query: User's original query
            student_schema: Schema discovered from student's documents
            student_id: Student identifier (for personalization)
        
        Returns:
            {
                "reformulated_query": str,
                "detected_intent": IntentType,
                "detected_filters": Dict[str, Any],
                "expansion_terms": List[str],
                "confidence": float
            }
        """
        if not raw_query.strip():
            return {
                "reformulated_query": "",
                "detected_intent": "factual",
                "detected_filters": {},
                "expansion_terms": [],
                "confidence": 0.0
            }
        
        # Use LLM for comprehensive analysis
        if self.llm:
            return self._llm_analyze_query(raw_query, student_schema)
        else:
            # Fallback: rule-based analysis
            return self._rule_based_analysis(raw_query)
    
    def _llm_analyze_query(
        self,
        query: str,
        schema: Optional[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Use LLM to analyze query comprehensively."""
        schema_context = ""
        if schema:
            schema_context = f"""
Student's Document Schema:
{json.dumps(schema.get('fields', {}), indent=2)}

Available filters: {list(schema.get('fields', {}).keys())}
"""
        
        prompt = f"""Analyze this student query and extract structured information.

Query: "{query}"

{schema_context}

Tasks:
1. **Intent Detection**: Classify as one of:
   - factual: Seeking specific facts or definitions
   - conceptual: Understanding ideas or theories
   - procedural: How-to or step-by-step instructions
   - analytical: Analysis, patterns, or insights
   - comparison: Comparing multiple items

2. **Filter Extraction**: If the query mentions specific values that match schema fields, extract them.
   Example: "biology lectures from 2023" → {{"subject": "biology", "year": 2023}}

3. **Query Reformulation**: Rewrite the query to be more search-friendly.
   - Add synonyms and related terms
   - Expand abbreviations
   - Break down compound questions

4. **Expansion Terms**: List related terms that might appear in relevant documents.

Return ONLY valid JSON (no markdown, no extra text):
{{
    "reformulated_query": "expanded and clarified query",
    "detected_intent": "factual|conceptual|procedural|analytical|comparison",
    "detected_filters": {{"field": "value"}},
    "expansion_terms": ["term1", "term2"],
    "confidence": 0.0-1.0
}}
"""
        
        try:
            response = self.llm.invoke(prompt)
            content = response.content.strip()
            
            # Remove markdown code blocks if present
            if content.startswith("```"):
                content = content.split("```")[1]
                if content.startswith("json"):
                    content = content[4:]
            
            result = json.loads(content.strip())
            
            # Validate intent
            valid_intents = ["factual", "conceptual", "procedural", "analytical", "comparison"]
            if result.get("detected_intent") not in valid_intents:
                result["detected_intent"] = "factual"
            
            return result
            
        except json.JSONDecodeError as e:
            print(f"[WARNING] Failed to parse LLM response: {e}")
            print(f"Raw response: {response.content[:200]}")
            return self._rule_based_analysis(query)
        except Exception as e:
            print(f"[WARNING] LLM analysis failed: {e}")
            return self._rule_based_analysis(query)
    
    def _rule_based_analysis(self, query: str) -> Dict[str, Any]:
        """Fallback rule-based analysis."""
        query_lower = query.lower()
        
        # Intent detection (keywords)
        intent = "factual"
        if any(word in query_lower for word in ["what is", "define", "who is", "when"]):
            intent = "factual"
        elif any(word in query_lower for word in ["explain", "why", "concept", "understand"]):
            intent = "conceptual"
        elif any(word in query_lower for word in ["how to", "steps", "procedure", "process"]):
            intent = "procedural"
        elif any(word in query_lower for word in ["analyze", "pattern", "trend", "insight"]):
            intent = "analytical"
        elif any(word in query_lower for word in ["compare", "difference", "versus", "vs"]):
            intent = "comparison"
        
        # Basic expansion (just the query itself)
        return {
            "reformulated_query": query,
            "detected_intent": intent,
            "detected_filters": {},
            "expansion_terms": [],
            "confidence": 0.6
        }
    
    def extract_entities(self, query: str) -> List[Dict[str, str]]:
        """Extract named entities from query (dates, names, etc.)."""
        # This would use NER models in production
        # For now, simple heuristics
        entities = []
        
        # Extract years
        import re
        years = re.findall(r'\b(19|20)\d{2}\b', query)
        for year in years:
            entities.append({"type": "year", "value": year})
        
        return entities
    
    def suggest_related_queries(
        self,
        original_query: str,
        search_results: List[Dict[str, Any]]
    ) -> List[str]:
        """Suggest follow-up queries based on results."""
        if not self.llm:
            return []
        
        # Extract key terms from results
        result_texts = [r.get("content", "")[:200] for r in search_results[:3]]
        
        prompt = f"""Given the original query and search results, suggest 3 related follow-up questions.

Original Query: "{original_query}"

Search Results:
{chr(10).join(result_texts)}

Suggest questions that:
1. Dive deeper into the topic
2. Explore related concepts
3. Ask for practical applications

Return JSON array of strings:
["Question 1?", "Question 2?", "Question 3?"]
"""
        
        try:
            response = self.llm.invoke(prompt)
            suggestions = json.loads(response.content)
            return suggestions[:3]
        except:
            return []
