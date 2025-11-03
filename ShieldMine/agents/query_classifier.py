"""
Query Classifier Agent - Determines query type and extracts metadata filters.
"""
from typing import Dict, Any
import re


class QueryClassifier:
    """Classifies queries to determine optimal retrieval strategy."""
    
    def classify(self, question: str) -> Dict[str, Any]:
        """Classify query and extract metadata filters.
        
        Args:
            question: User question
            
        Returns:
            Dictionary with query type, filters, and recommended parameters
        """
        question_lower = question.lower()
        
        # Detect query type
        aggregation_keywords = ['all', 'list', 'how many', 'total', 'count', 'every', 'each']
        analytical_keywords = ['why', 'trend', 'pattern', 'common', 'analysis', 'compare', 'most frequent']
        
        is_aggregation = any(keyword in question_lower for keyword in aggregation_keywords)
        is_analytical = any(keyword in question_lower for keyword in analytical_keywords)
        
        # Extract metadata filters
        filters = self._extract_filters(question)
        
        # Determine query type and parameters
        if is_aggregation:
            query_type = 'aggregation'
            recommended_k = 150  # Increased for maximum coverage
        elif is_analytical:
            query_type = 'analytical'
            recommended_k = 50  # Increased for better analysis
        else:
            query_type = 'specific'
            recommended_k = 15  # Increased for better specific results
        
        return {
            'type': query_type,
            'filters': filters,
            'recommended_k': recommended_k,
            'is_aggregation': is_aggregation,
            'is_analytical': is_analytical
        }
    
    def _extract_filters(self, question: str) -> Dict[str, str]:
        """Extract metadata filters from query."""
        filters = {}
        question_lower = question.lower()
        
        # Extract year
        year_match = re.search(r'\b(19\d{2}|20\d{2})\b', question)
        if year_match:
            filters['year'] = year_match.group(1)
        
        # Extract state names (Australian mining states)
        states = ['queensland', 'new south wales', 'victoria', 'western australia', 
                 'south australia', 'tasmania', 'northern territory']
        for state in states:
            if state in question_lower:
                filters['state'] = state.title()
                break
        
        return filters
