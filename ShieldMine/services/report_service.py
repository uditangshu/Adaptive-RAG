"""
Report service - Generates comprehensive safety audit reports.
"""
from typing import Dict, Any
from fastapi import HTTPException
from services.state import app_state


class ReportService:
    """Service for report generation."""
    
    @staticmethod
    def generate_safety_report() -> Dict[str, Any]:
        """Generate comprehensive safety audit report.
        
        Returns:
            Generated report content
        """
        if app_state.df is None:
            raise HTTPException(
                status_code=400, 
                detail="No dataset uploaded. Use /upload or /load-local first."
            )
        
        content = app_state.reporter.generate_safety_audit_report(app_state.df)
        return {"report": content}
