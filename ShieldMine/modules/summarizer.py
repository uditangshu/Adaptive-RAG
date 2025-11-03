"""
Summarization Module
Provides summarization capabilities for mining accident descriptions.
"""
import spacy
import pandas as pd
import json
import re


class AccidentSummarizer:
    """Summarizes mining accident descriptions using NER and keyphrase extraction."""
    
    def __init__(self):
        """Initialize the summarizer."""
        try:
            self.nlp = spacy.load("en_core_web_lg")
        except OSError:
            print("Warning: spaCy English model not found. Install with: python -m spacy download en_core_web_lg")
            self.nlp = None
    
    def extract_entities(self, text):
        """
        Extract named entities from text.
        
        Args:
            text: Input text
            
        Returns:
            list: List of (entity, label) tuples
        """
        if not self.nlp:
            return []
        
        try:
            doc = self.nlp(text)
            entities = [(ent.text, ent.label_) for ent in doc.ents]
            return entities
        except Exception as e:
            print(f"Error extracting entities: {e}")
            return []
    
    def extract_key_info(self, description):
        """
        Extract key information from accident description.
        
        Args:
            description: Accident description text
            
        Returns:
            dict: Extracted key information
        """
        if not description or pd.isna(description):
            return {}
        
        entities = self.extract_entities(description)
        
        # Categorize entities
        key_info = {
            "persons": [ent[0] for ent in entities if ent[1] == "PERSON"],
            "locations": [ent[0] for ent in entities if ent[1] in ["LOC", "GPE", "FAC"]],
            "organizations": [ent[0] for ent in entities if ent[1] == "ORG"],
            "quantities": [ent[0] for ent in entities if ent[1] == "QUANTITY"],
            "dates": [ent[0] for ent in entities if ent[1] == "DATE"]
        }
        
        # Extract common mining terms
        mining_keywords = self._extract_mining_keywords(description)
        key_info["mining_operations"] = mining_keywords
        
        return key_info
    
    def _extract_mining_keywords(self, text):
        """Extract mining-specific keywords."""
        text_lower = str(text).lower()
        
        # Common mining operations and equipment
        mining_keywords = []
        
        operations = [
            "blasting", "drilling", "excavation", "transportation", 
            "winding", "support", "roof bolting", "depillaring"
        ]
        
        equipment = [
            "dumper", "tipper", "conveyor", "shovel", "drill", 
            "SDT", "SDL", "rope", "cable", "grader", "dozer"
        ]
        
        locations = [
            "gallery", "pillar", "goaf", "face", "bench", 
            "overburden", "overburden dump"
        ]
        
        hazards = [
            "roof fall", "side fall", "collapse", "explosion", 
            "fire", "gas leak", "flooding"
        ]
        
        all_terms = operations + equipment + locations + hazards
        
        for term in all_terms:
            if term in text_lower:
                mining_keywords.append(term)
        
        return list(set(mining_keywords))
    
    def create_summary(self, description, max_length=150):
        """
        Create a summary of the accident description.
        
        Args:
            description: Full accident description
            max_length: Maximum length of summary
            
        Returns:
            str: Summarized text
        """
        if not description or pd.isna(description):
            return ""
        
        # Extract key information
        key_info = self.extract_key_info(description)
        
        # Build summary from key info
        summary_parts = []
        
        if key_info.get("locations"):
            summary_parts.append(f"Location: {', '.join(key_info['locations'][:2])}")
        
        if key_info.get("mining_operations"):
            summary_parts.append(f"Operations: {', '.join(key_info['mining_operations'][:3])}")
        
        # Extract first sentence (usually contains main event)
        sentences = re.split(r'[.!?]+', str(description))
        if sentences:
            main_event = sentences[0].strip()
            if len(main_event) > 20:
                summary_parts.append(main_event[:max_length])
        
        summary = ". ".join(summary_parts)
        
        if len(summary) > max_length:
            summary = summary[:max_length] + "..."
        
        return summary

