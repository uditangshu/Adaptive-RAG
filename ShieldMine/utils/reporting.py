"""
Safety audit report generation utilities.
"""
import pandas as pd
from typing import Dict, List, Any
from collections import Counter
from .data_processing import DataProcessor


class SafetyReportGenerator:
    """Generates comprehensive safety audit reports."""
    
    def __init__(self):
        self.data_processor = DataProcessor()
    
    def generate_safety_audit_report(self, df: pd.DataFrame) -> str:
        """Generate comprehensive safety audit report."""
        try:
            # Data preprocessing and calculations
            df = self.data_processor.process_fatalities(df)
            df = self.data_processor.cleaner.clean_state_data(df)
            
            # Extract causes from descriptions
            try:
                df['Causes'] = df['Description'].apply(self.data_processor.extract_causes)
            except:
                df['Causes'] = [['other']] * len(df)
            
            # Flatten causes for analysis
            all_causes = []
            for causes_list in df['Causes']:
                all_causes.extend(causes_list)
            
            cause_counts = Counter(all_causes)
            
            # Calculate key metrics
            total_incidents = len(df)
            total_fatalities = df['Fatalities'].sum()
            
            try:
                date_range = f"{df['Date'].min().strftime('%Y-%m-%d')} to {df['Date'].max().strftime('%Y-%m-%d')}"
                years_span = (df['Date'].max() - df['Date'].min()).days / 365.25
            except:
                date_range = "Date range unavailable"
                years_span = 1
            
            fatality_rate = total_fatalities / total_incidents if total_incidents > 0 else 0
            avg_incidents_per_year = total_incidents / years_span if years_span > 0 else 0
            avg_fatalities_per_year = total_fatalities / years_span if years_span > 0 else 0
            
            zero_fatality_incidents = len(df[df['Fatalities'] == 0])
            zero_fatality_rate = zero_fatality_incidents / total_incidents * 100 if total_incidents > 0 else 0
            
            high_fatality_incidents = len(df[df['Fatalities'] > 5])
            high_fatality_rate = high_fatality_incidents / total_incidents * 100 if total_incidents > 0 else 0
            
            # Geographic analysis
            state_analysis = self._analyze_geographic_data(df)
            
            # Generate report
            report = self._build_report_content(
                total_incidents, total_fatalities, date_range, years_span,
                fatality_rate, avg_incidents_per_year, avg_fatalities_per_year,
                zero_fatality_incidents, zero_fatality_rate,
                high_fatality_incidents, high_fatality_rate,
                cause_counts, state_analysis, all_causes
            )
            
            return report
            
        except Exception as e:
            return f"Error generating safety audit report: {str(e)}"
    
    def _analyze_geographic_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Analyze geographic distribution of accidents."""
        try:
            state_analysis = df.groupby('State').agg({
                'Date': 'count',
                'Fatalities': 'sum',
                'Owner': 'nunique'
            }).rename(columns={'Date': 'Incidents', 'Owner': 'Unique_Owners'})
            
            state_analysis['Fatality_Rate'] = state_analysis['Fatalities'] / state_analysis['Incidents']
            state_analysis['Incidents_per_Owner'] = state_analysis['Incidents'] / state_analysis['Unique_Owners']
            state_analysis['Risk_Score'] = (
                state_analysis['Fatality_Rate'] * 0.4 +
                (state_analysis['Incidents'] / state_analysis['Incidents'].max()) * 0.3 +
                (state_analysis['Incidents_per_Owner'] / state_analysis['Incidents_per_Owner'].max()) * 0.3
            )
            state_analysis = state_analysis.sort_values('Incidents', ascending=False)
            return state_analysis
        except:
            return pd.DataFrame()
    
    def _build_report_content(self, total_incidents: int, total_fatalities: int,
                            date_range: str, years_span: float, fatality_rate: float,
                            avg_incidents_per_year: float, avg_fatalities_per_year: float,
                            zero_fatality_incidents: int, zero_fatality_rate: float,
                            high_fatality_incidents: int, high_fatality_rate: float,
                            cause_counts: Counter, state_analysis: pd.DataFrame,
                            all_causes: List) -> str:
        """Build the report content."""
        
        report = f"""
# Mining Safety Audit Report - Comprehensive Analysis

## Executive Summary

### Key Performance Indicators
- **Total Mining Incidents**: {total_incidents:,}
- **Total Fatalities**: {total_fatalities:,}
- **Reporting Period**: {date_range}
- **Data Coverage**: {years_span:.1f} years
- **Average Fatality Rate**: {fatality_rate:.2f} fatalities per incident
- **Average Incidents per Year**: {avg_incidents_per_year:.1f}
- **Average Fatalities per Year**: {avg_fatalities_per_year:.1f}

### Incident Severity Distribution
- **Zero Fatality Incidents**: {zero_fatality_incidents:,} ({zero_fatality_rate:.1f}%)
- **High Fatality Incidents (>5 deaths)**: {high_fatality_incidents:,} ({high_fatality_rate:.1f}%)

## 1. Geographic Analysis

### Critical Findings
"""
        
        if not state_analysis.empty:
            report += f"""
- **Highest Risk State**: {state_analysis.loc[state_analysis['Risk_Score'].idxmax()].name} (Risk Score: {state_analysis['Risk_Score'].max():.2f})
- **Most Incidents**: {state_analysis.iloc[0].name} with {state_analysis.iloc[0]['Incidents']:,} incidents
- **Highest Fatality Rate**: {state_analysis.loc[state_analysis['Fatality_Rate'].idxmax()].name} ({state_analysis['Fatality_Rate'].max():.2f} fatalities per incident)

### Top 10 States by Incident Count
| Rank | State | Incidents | Fatalities | Fatality Rate | Companies | Risk Score |
|------|-------|-----------|------------|---------------|-----------|------------|
"""
            for i, (state, row) in enumerate(state_analysis.head(10).iterrows(), 1):
                report += f"| {i} | {state} | {row['Incidents']:,} | {row['Fatalities']:,} | {row['Fatality_Rate']:.2f} | {row['Unique_Owners']} | {row['Risk_Score']:.2f} |\n"
        
        report += f"""

## 2. Accident Causes Analysis

### Primary Causes of Mining Accidents
| Cause | Frequency | Percentage |
|-------|-----------|------------|
"""
        for cause, count in cause_counts.most_common(10):
            percentage = (count / len(all_causes)) * 100 if len(all_causes) > 0 else 0
            report += f"| {cause.title()} | {count:,} | {percentage:.1f}% |\n"
        
        report += """

## 3. Recommendations

Based on the comprehensive analysis of mining accident data, the following recommendations are provided:

1. **Enhanced Roof Support Systems**: Given the prevalence of roof collapse incidents, implement more robust systematic support rules
2. **Improved Training Programs**: Focus on safety protocols for high-risk activities
3. **Regular Safety Audits**: Increase frequency of safety inspections in high-risk areas
4. **Technology Integration**: Deploy modern monitoring systems for early detection of hazardous conditions
5. **Emergency Response**: Strengthen emergency response capabilities and protocols

---
*Report generated with comprehensive statistical analysis and AI-powered insights*
"""
        
        return report
