"""
Report generation routes.
"""
from fastapi import APIRouter
from typing import Dict, Any
from services import ReportService


router = APIRouter(prefix="/reports", tags=["Report Generation"])


@router.get("/safety-audit")
def generate_safety_report() -> Dict[str, Any]:
    """
    Generate comprehensive safety audit report.
    
    Includes:
    - Executive summary
    - Statistical overview
    - Temporal trends
    - Geographic distribution
    - Category analysis
    - Risk assessment
    - Recommendations
    
    Returns:
    - Formatted markdown report
    """
    return ReportService.generate_safety_report()
