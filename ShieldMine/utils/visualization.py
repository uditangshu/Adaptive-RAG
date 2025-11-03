import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple
import numpy as np


class PlotConfig:
    """Configuration for plot styling."""
    
    @staticmethod
    def get_default_colors():
        return px.colors.qualitative.Set3
    
    @staticmethod
    def get_continuous_scale():
        return 'Viridis'


class ChartGenerator:
    """Generates various charts for mining accident analysis."""
    
    def __init__(self):
        self.config = PlotConfig()
    
    def create_state_analysis_chart(self, df: pd.DataFrame) -> Optional[go.Figure]:
        """Create state-wise accident analysis chart."""
        try:
            if 'State' not in df.columns:
                return None
                
            df_cleaned = df[df['State'].str.match(r'^[A-Za-z\s]+$', na=False)]
            df_cleaned = df_cleaned[df_cleaned['State'].str.len() < 30]
            
            state_counts = df_cleaned['State'].value_counts().reset_index()
            state_counts.columns = ['State', 'Number of Accidents']
            
            fig = px.bar(
                state_counts.sort_values('Number of Accidents'),
                x='Number of Accidents', y='State',
                orientation='h', 
                title='Number of Accidents per State',
                labels={'Number of Accidents': 'Accidents'},
                color='Number of Accidents', 
                color_continuous_scale=self.config.get_continuous_scale()
            )
            return fig
        except Exception:
            return None
    
    def create_owner_distribution_chart(self, df: pd.DataFrame) -> Optional[go.Figure]:
        """Create owner company distribution chart."""
        try:
            if 'Owner' not in df.columns:
                return None
                
            df_owner = df.copy()
            df_owner['Owner'] = df_owner['Owner'].astype(str).fillna("Unknown")
            df_owner = df_owner[df_owner['Owner'].str.lower() != 'nan']
            
            fig = px.pie(
                df_owner, 
                names='Owner', 
                title='Accident Distribution by Owner Company'
            )
            return fig
        except Exception:
            return None
    
    def create_fatalities_trend_chart(self, df: pd.DataFrame) -> Optional[go.Figure]:
        """Create monthly fatalities trend chart."""
        try:
            if 'Date' not in df.columns or 'Fatalities' not in df.columns:
                return None
                
            fatal_by_month = df.groupby(df['Date'].dt.to_period("M"))['Fatalities'].sum().reset_index()
            fatal_by_month['Date'] = fatal_by_month['Date'].astype(str)
            
            fig = px.line(
                fatal_by_month, 
                x='Date', 
                y='Fatalities', 
                title='Monthly Fatalities Trend'
            )
            return fig
        except Exception:
            return None
    
    def create_district_analysis_chart(self, df: pd.DataFrame) -> Optional[go.Figure]:
        """Create top districts analysis chart."""
        try:
            if 'District' not in df.columns:
                return None
                
            top_districts = df['District'].value_counts().nlargest(10)
            fig = px.bar(
                x=top_districts.index, 
                y=top_districts.values,
                title="Top 10 Districts by Incident Count",
                labels={"x": "District", "y": "Incidents"}
            )
            return fig
        except Exception:
            return None
    
    def create_category_distribution_chart(self, df: pd.DataFrame) -> Optional[go.Figure]:
        """Create accident categories distribution chart."""
        try:
            if 'Category Name' not in df.columns:
                return None
                
            category_counts = df['Category Name'].value_counts().head(10)
            fig = px.pie(
                values=category_counts.values,
                names=category_counts.index,
                title="Top 10 Accident Categories"
            )
            return fig
        except Exception:
            return None
    
    def create_gender_analysis_chart(self, df: pd.DataFrame) -> Optional[go.Figure]:
        """Create gender distribution chart."""
        try:
            if 'Gender' not in df.columns:
                return None
                
            gender_counts = df['Gender'].value_counts()
            fig = px.bar(
                x=gender_counts.index, 
                y=gender_counts.values,
                title="Gender Distribution in Mining Accidents",
                labels={"x": "Gender", "y": "Count"}
            )
            return fig
        except Exception:
            return None
    
    def create_age_distribution_chart(self, df: pd.DataFrame) -> Optional[go.Figure]:
        """Create age distribution chart."""
        try:
            if 'Age_Numeric' not in df.columns:
                return None
                
            age_data = df['Age_Numeric'].dropna()
            if len(age_data) > 0:
                fig = px.histogram(
                    age_data, 
                    nbins=20, 
                    title="Age Distribution of Mining Accident Victims"
                )
                return fig
        except Exception:
            return None
    
    def create_job_role_chart(self, df: pd.DataFrame) -> Optional[go.Figure]:
        """Create job role distribution chart."""
        try:
            if 'Job' not in df.columns:
                return None
                
            job_counts = df['Job'].value_counts().head(15)
            fig = px.bar(
                x=job_counts.values, 
                y=job_counts.index,
                orientation='h',
                title="Top 15 Job Roles in Mining Accidents",
                labels={"x": "Count", "y": "Job Role"}
            )
            return fig
        except Exception:
            return None
    
    def create_shift_analysis_chart(self, df: pd.DataFrame) -> Optional[go.Figure]:
        """Create shift-wise analysis chart."""
        try:
            if 'Shift' not in df.columns:
                return None
                
            shift_counts = df['Shift'].value_counts()
            fig = px.pie(
                values=shift_counts.values,
                names=shift_counts.index,
                title="Distribution of Accidents by Shift"
            )
            return fig
        except Exception:
            return None
