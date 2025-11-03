"""
Data processing utilities for mining accident analysis.
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
import warnings

warnings.filterwarnings("ignore")


class DataCleaner:
    """Handles data cleaning operations for mining accident data."""
    
    @staticmethod
    def clean_state_data(df: pd.DataFrame) -> pd.DataFrame:
        """Clean and fix state/district/owner column data."""
        try:
            if 'State' in df.columns:
                df['State'] = df['State'].astype(str).str.strip()
            if 'District' in df.columns:
                df['District'] = df['District'].astype(str).str.strip()
            if 'Owner' in df.columns:
                df['Owner'] = df['Owner'].astype(str).str.strip()
            
            # Fix common typos
            fix_typos = {
                "Chhattisgar h": "Chhattisgarh",
                "Telangan a": "Telangana", 
                "Maharasht ra": "Maharashtra"
            }
            if 'State' in df.columns:
                df['State'] = df['State'].replace(fix_typos)
            
            return df
        except Exception:
            return df
    
    @staticmethod
    def extract_age_numeric(df: pd.DataFrame) -> pd.DataFrame:
        """Extract numeric age values from Age column."""
        try:
            if 'Age' in df.columns:
                df['Age_Numeric'] = pd.to_numeric(
                    df['Age'].astype(str).str.extract('(\d+)')[0], 
                    errors='coerce'
                )
        except Exception:
            pass
        return df
    
    @staticmethod
    def count_fatalities(val) -> int:
        """Count fatalities from Death_Count column."""
        try:
            if pd.isna(val):
                return 0
            return int(float(val))
        except Exception:
            return 0


class DataProcessor:
    """Main data processing class for mining accident analysis."""
    
    def __init__(self):
        self.cleaner = DataCleaner()
    
    def preprocess_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Cache expensive preprocessing operations."""
        df = self.cleaner.clean_state_data(df)
        df = self.process_fatalities(df)
        df = self.cleaner.extract_age_numeric(df)
        return df
    
    def process_fatalities(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add Fatalities column from Death_Count."""
        try:
            if 'Death_Count' in df.columns:
                df["Fatalities"] = df["Death_Count"].apply(self.cleaner.count_fatalities)
            else:
                df["Fatalities"] = 0
        except Exception:
            df["Fatalities"] = 0
        return df
    
    def extract_causes(self, description: str) -> List[str]:
        """Extract accident causes from description."""
        if pd.isna(description):
            return []
        
        causes = []
        description = str(description).lower()
        
        cause_patterns = {
            'roof collapse': ['roof', 'collapse', 'fall', 'caving'],
            'explosion': ['explosion', 'blast', 'detonation'],
            'fire': ['fire', 'burning', 'flame'],
            'flooding': ['flood', 'water', 'inundation'],
            'equipment failure': ['equipment', 'machinery', 'mechanical'],
            'electrical': ['electrical', 'electrocution', 'electric'],
            'gas leak': ['gas', 'methane', 'carbon monoxide'],
            'transportation': ['transport', 'vehicle', 'truck', 'conveyor'],
            'human error': ['negligence', 'human error', 'mistake'],
            'structural failure': ['structural', 'building', 'wall']
        }
        
        for cause, keywords in cause_patterns.items():
            if any(keyword in description for keyword in keywords):
                causes.append(cause)
        
        return causes if causes else ['other']
    
    def get_basic_stats(self, df: pd.DataFrame) -> Dict:
        """Get basic statistics from the dataset."""
        stats = {
            'total_records': len(df),
            'total_columns': len(df.columns),
            'date_range': "N/A"
        }
        
        try:
            if 'Date' in df.columns:
                stats['date_range'] = f"{df['Date'].min().strftime('%Y-%m-%d')} to {df['Date'].max().strftime('%Y-%m-%d')}"
        except Exception:
            pass
            
        return stats
