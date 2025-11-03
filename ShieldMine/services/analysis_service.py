"""
Analysis service - Handles statistical analysis, clustering, and chi-squared tests.
"""
from typing import Dict, Any
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from fastapi import HTTPException
from services.state import app_state


class AnalysisService:
    """Service for data analysis operations."""
    
    @staticmethod
    def basic_stats() -> Dict[str, Any]:
        """Get basic statistics."""
        if app_state.df is None:
            raise HTTPException(status_code=400, detail="No dataset uploaded")
        
        df = app_state.processor.preprocess_dataframe(app_state.df.copy())
        stats = app_state.processor.get_basic_stats(df)
        return {"stats": stats}
    
    @staticmethod
    def chi_squared() -> Dict[str, Any]:
        """Compute chi-squared p-value matrix."""
        if app_state.df is None:
            raise HTTPException(status_code=400, detail="No dataset uploaded")
        
        df = app_state.processor.preprocess_dataframe(app_state.df.copy())
        
        # Get categorical columns
        categorical_cols = []
        for col in ['State', 'District', 'Gender', 'Job', 'Shift', 
                   'Category Name', 'Subcategory Name']:
            if col in df.columns:
                categorical_cols.append(col)
        
        if len(categorical_cols) < 2:
            return {"p_values": None, "columns": []}
        
        # Compute p-values
        n_cols = len(categorical_cols)
        p_values = np.ones((n_cols, n_cols))
        
        for i, c1 in enumerate(categorical_cols):
            for j, c2 in enumerate(categorical_cols):
                if i == j:
                    continue
                try:
                    tab = pd.crosstab(
                        df[c1].fillna('Unknown'), 
                        df[c2].fillna('Unknown')
                    )
                    chi2, pval, dof, expected = chi2_contingency(tab)
                    p_values[i, j] = float(pval)
                except Exception:
                    p_values[i, j] = 1.0
        
        return {
            "columns": categorical_cols, 
            "p_values": p_values.tolist()
        }
    
    @staticmethod
    def clustering() -> Dict[str, Any]:
        """Run KMeans clustering with PCA visualization."""
        if app_state.df is None:
            raise HTTPException(status_code=400, detail="No dataset uploaded")
        
        df = app_state.processor.preprocess_dataframe(app_state.df.copy())
        
        # Get numerical columns
        numerical_cols = []
        for col in ['Year', 'Death_Count', 'Other_People_Involved', 'Age', 'Fatalities']:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
                if not df[col].isna().all():
                    numerical_cols.append(col)
        
        if len(numerical_cols) < 2:
            return {"clusters": None, "columns": []}
        
        data = df[numerical_cols].dropna()
        if len(data) < 10:
            return {"clusters": None, "columns": numerical_cols}
        
        # Standardize and cluster
        scaler = StandardScaler()
        X = scaler.fit_transform(data)
        n_clusters = max(2, min(5, len(data) // 5))
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X)
        
        # PCA for visualization
        pca = PCA(n_components=2)
        p = pca.fit_transform(X)
        
        # Build response
        points = [
            {"x": float(p[i, 0]), "y": float(p[i, 1]), "cluster": int(labels[i])}
            for i in range(len(labels))
        ]
        
        centers_p = pca.transform(kmeans.cluster_centers_)
        centers = [
            {"x": float(centers_p[i, 0]), "y": float(centers_p[i, 1]), "cluster": int(i)}
            for i in range(len(centers_p))
        ]
        
        col_means = data.assign(Cluster=labels).groupby('Cluster')[numerical_cols].mean().round(2).reset_index()
        cluster_summary = {
            int(row['Cluster']): {
                k: (float(row[k]) if isinstance(row[k], (int, float, np.floating)) else None) 
                for k in numerical_cols
            }
            for _, row in col_means.iterrows()
        }
        
        return {
            "columns": numerical_cols,
            "points": points,
            "centers": centers,
            "explained_variance": [
                float(pca.explained_variance_ratio_[0]), 
                float(pca.explained_variance_ratio_[1])
            ],
            "cluster_summary": cluster_summary
        }
