"""
Data upload and loading routes.
"""
from fastapi import APIRouter, UploadFile, File
from typing import Dict, Any
from services import DataService


router = APIRouter(prefix="/data", tags=["Data Management"])


@router.post("/upload")
async def upload_file(file: UploadFile = File(...)) -> Dict[str, Any]:
    """
    Upload and preprocess a dataset file (CSV, Excel).
    
    Supports:
    - CSV files
    - Excel files (.xlsx, .xls)
    
    Automatically:
    - Parses dates (dayfirst=True)
    - Cleans column names (strips whitespace)
    - Applies data preprocessing pipeline
    """
    return await DataService.upload_file(file)


@router.get("/load-local")
def load_local() -> Dict[str, Any]:
    """
    Load dataset from predefined local paths.
    
    Searches in order:
    1. SHIELDMINE_DATA_PATH environment variable
    2. data/accidents.xlsx
    3. data/processed/accidents.json
    4. parsed_mining_accidents.json
    5. Combined dataset files
    
    Returns:
    - Number of rows and columns
    - File path used
    - Preprocessing status
    """
    return DataService.load_local()
