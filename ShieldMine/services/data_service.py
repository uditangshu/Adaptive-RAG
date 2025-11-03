"""
Data service - Handles data upload, loading, and preprocessing.
"""
import io
import os
from typing import Dict, Any
import pandas as pd
from fastapi import UploadFile, HTTPException
from services.state import app_state


class DataService:
    """Service for data operations."""
    
    @staticmethod
    async def upload_file(file: UploadFile) -> Dict[str, Any]:
        """Upload and process a file.
        
        Args:
            file: Uploaded file
            
        Returns:
            Upload status with row/column counts
        """
        try:
            content = await file.read()
            filename = file.filename or "uploaded"
            
            # Read file based on type
            if filename.endswith((".xlsx", ".xls")):
                df = pd.read_excel(io.BytesIO(content), engine="openpyxl")
            else:
                df = pd.read_csv(
                    io.StringIO(content.decode("utf-8", errors="ignore")), 
                    engine="python"
                )
            
            # Clean column names
            df.columns = [c.strip() for c in df.columns]
            
            # Process dates
            if "Date" in df.columns:
                df["Date"] = pd.to_datetime(df["Date"], errors="coerce", dayfirst=True)
                df = df[df["Date"].notna()]
            
            # Apply preprocessing
            df = app_state.processor.preprocess_dataframe(df)
            
            # Store in state
            app_state.df = df.convert_dtypes()
            
            return {
                "rows": int(len(app_state.df)), 
                "columns": list(app_state.df.columns),
                "preprocessed": True
            }
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Upload failed: {e}")
    
    @staticmethod
    def load_local() -> Dict[str, Any]:
        """Load dataset from predefined local paths.
        
        Returns:
            Load status with file path and stats
        """
        try:
            # Build candidate paths
            candidates = []
            env_path = os.getenv("SHIELDMINE_DATA_PATH")
            if env_path:
                candidates.append(env_path)
            
            candidates.extend([
                os.path.join("data", "accidents.xlsx"),
                os.path.join("data", "preprocessed_data.xlsx"),
                os.path.join("data", "new_preprocessed_data.xlsx"),
                "accidents.xlsx",
                "combined_mining_data.xlsx",
                "mining_accidents.xlsx",
                os.path.join("data", "processed", "accidents.json"),
                "parsed_mining_accidents.json",
            ])
            
            # Find file
            here = os.path.dirname(os.path.dirname(__file__))
            repo_root = os.path.abspath(os.path.join(here, os.pardir))
            tried = []
            selected = None
            
            for p in candidates:
                abs1 = os.path.abspath(p)
                abs2 = os.path.abspath(os.path.join(repo_root, p))
                for cand in (abs1, abs2):
                    tried.append(cand)
                    if os.path.exists(cand):
                        selected = cand
                        break
                if selected:
                    break
            
            if not selected:
                raise HTTPException(status_code=404, detail={
                    "error": "No default dataset found in known local paths",
                    "tried": tried
                })
            
            # Load file
            if selected.endswith((".xlsx", ".xls")):
                df = pd.read_excel(selected, engine="openpyxl")
            elif selected.endswith(".csv"):
                df = pd.read_csv(selected, engine="python")
            elif selected.endswith(".json"):
                df = pd.read_json(selected, orient="records")
            else:
                df = pd.read_csv(selected, engine="python")
            
            # Clean column names
            df.columns = [c.strip() for c in df.columns]
            
            # Process dates
            if "Date" in df.columns:
                df["Date"] = pd.to_datetime(df["Date"], errors="coerce", dayfirst=True)
                df = df[df["Date"].notna()]
            
            # Apply preprocessing
            df = app_state.processor.preprocess_dataframe(df)
            
            # Store in state
            app_state.df = df.convert_dtypes()
            
            return {
                "rows": int(len(app_state.df)), 
                "columns": list(app_state.df.columns), 
                "path": selected,
                "preprocessed": True
            }
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Load local failed: {e}")
