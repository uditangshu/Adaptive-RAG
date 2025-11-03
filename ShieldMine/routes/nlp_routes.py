"""
NLP analysis routes - Topic modeling, classification, summarization.
"""
from fastapi import APIRouter
from typing import Dict, Any, List
from schemas import TopicsRequest, ClassifyRequest, SummarizeRequest
from services import NLPService


router = APIRouter(prefix="/nlp", tags=["NLP Analysis"])


@router.post("/topics")
def analyze_topics(req: TopicsRequest) -> Dict[str, Any]:
    """
    Perform topic modeling on accident descriptions.
    
    Supported methods:
    - LDA (Latent Dirichlet Allocation)
    - LSA (Latent Semantic Analysis)
    - NMF (Non-negative Matrix Factorization)
    
    Parameters:
    - n_topics: Number of topics to extract (default: 5)
    - method: Topic modeling algorithm (default: "lda")
    
    Returns:
    - List of topics with top keywords
    - Topic coherence scores (if available)
    
    Use cases:
    - Discover common accident causes
    - Identify safety themes
    - Analyze incident patterns
    """
    return NLPService.analyze_topics(req)


@router.post("/classify")
def classify_texts(req: ClassifyRequest) -> Dict[str, List[str]]:
    """
    Classify accident texts into categories.
    
    Parameters:
    - texts: List of accident descriptions to classify
    
    Returns:
    - Classification results for each text
    
    Categories may include:
    - Incident type
    - Severity level
    - Root cause category
    """
    return NLPService.classify_texts(req)


@router.post("/summarize")
def summarize_texts(req: SummarizeRequest) -> Dict[str, List[str]]:
    """
    Generate summaries for accident texts.
    
    Parameters:
    - texts: List of accident descriptions to summarize
    
    Returns:
    - Concise summaries for each text
    
    Use cases:
    - Generate executive summaries
    - Create incident reports
    - Extract key information
    """
    return NLPService.summarize_texts(req)
