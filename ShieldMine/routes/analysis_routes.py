"""
Statistical analysis routes - Stats, clustering, chi-squared tests.
"""
from fastapi import APIRouter
from typing import Dict, Any
from services import AnalysisService


router = APIRouter(prefix="/analysis", tags=["Statistical Analysis"])


@router.get("/stats")
def get_stats() -> Dict[str, Any]:
    """
    Get basic statistics about the dataset.
    
    Returns:
    - Total incidents count
    - Temporal coverage (earliest/latest dates)
    - Geographic distribution (states, districts)
    - Demographic breakdowns (gender, age groups)
    - Severity metrics (fatalities, injuries)
    - Category distributions
    """
    return AnalysisService.basic_stats()


@router.get("/chi-squared")
def chi_squared_test() -> Dict[str, Any]:
    """
    Compute chi-squared p-value matrix for categorical variables.
    
    Tests independence between:
    - State vs Category
    - Gender vs Job Role
    - Shift vs Incident Type
    - etc.
    
    Returns:
    - Column names (categorical variables)
    - P-value matrix (NxN)
    
    Interpretation:
    - p < 0.05: Variables are dependent (associated)
    - p ≥ 0.05: Variables are independent (no association)
    """
    return AnalysisService.chi_squared()


@router.get("/clustering")
def cluster_analysis() -> Dict[str, Any]:
    """
    Run KMeans clustering on numerical features with PCA visualization.
    
    Features used:
    - Year
    - Death_Count
    - Other_People_Involved
    - Age
    - Fatalities
    
    Returns:
    - Cluster assignments (points with x, y coordinates)
    - Cluster centers (PCA-transformed)
    - Explained variance by PC1 and PC2
    - Cluster summary (mean values per cluster)
    
    Use for:
    - Identifying accident patterns
    - Segmenting incidents by severity
    - Discovering temporal trends
    """
    return AnalysisService.clustering()
