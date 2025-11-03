"""
Routes initialization.
"""
from .data_routes import router as data_router
from .rag_routes import router as rag_router
from .analysis_routes import router as analysis_router
from .nlp_routes import router as nlp_router
from .report_routes import router as report_router

__all__ = [
    'data_router',
    'rag_router',
    'analysis_router',
    'nlp_router',
    'report_router'
]
