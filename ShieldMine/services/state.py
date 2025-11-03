"""
Application state management and shared services.
"""
from typing import Optional
import pandas as pd
from utils import DataProcessor, RAGBuilder, DocumentProcessor, SafetyReportGenerator
from agents import LangGraphRAG


class AppState:
    """Singleton application state."""
    
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialize()
        return cls._instance
    
    def _initialize(self):
        """Initialize state components."""
        self.df: Optional[pd.DataFrame] = None
        self.processor = DataProcessor()
        self.rag = RAGBuilder()  # Legacy system
        self.langgraph_rag = LangGraphRAG()  # LangGraph system
        self.doc_processor = DocumentProcessor()
        self.reporter = SafetyReportGenerator()


# Global state instance
app_state = AppState()
