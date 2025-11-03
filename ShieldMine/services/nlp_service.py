"""
NLP service - Handles topic modeling, classification, and summarization.
"""
from typing import Dict, Any, List
from fastapi import HTTPException
from schemas import TopicsRequest, ClassifyRequest, SummarizeRequest
from services.state import app_state
from modules import TopicModeler, AccidentClassifier, AccidentSummarizer


class NLPService:
    """Service for NLP operations."""
    
    @staticmethod
    def analyze_topics(req: TopicsRequest) -> Dict[str, Any]:
        """Perform topic modeling on accident descriptions.
        
        Args:
            req: Topic analysis request
            
        Returns:
            Discovered topics with keywords
        """
        if app_state.df is None:
            raise HTTPException(status_code=400, detail="No dataset uploaded")
        
        if "Description" not in app_state.df.columns:
            raise HTTPException(status_code=400, detail="Column 'Description' not found")
        
        model = TopicModeler()
        docs = app_state.df["Description"].dropna().tolist()
        topics = model.analyze_topics(
            docs, 
            method=req.method.lower(), 
            n_topics=req.n_topics
        )
        return topics
    
    @staticmethod
    def classify_texts(req: ClassifyRequest) -> Dict[str, List[str]]:
        """Classify accident texts.
        
        Args:
            req: Classification request
            
        Returns:
            Classification results
        """
        clf = AccidentClassifier()
        results = clf.classify_batch(req.texts)
        return {"results": results}
    
    @staticmethod
    def summarize_texts(req: SummarizeRequest) -> Dict[str, List[str]]:
        """Summarize accident texts.
        
        Args:
            req: Summarization request
            
        Returns:
            Summaries
        """
        sm = AccidentSummarizer()
        summaries = [sm.create_summary(t) for t in req.texts]
        return {"summaries": summaries}
