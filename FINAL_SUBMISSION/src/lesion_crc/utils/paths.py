"""Shared project and external-data paths."""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_ROOT = Path(
    os.environ.get(
        "LESION_CRC_DATA_ROOT",
        r"D:\cs1503-data" if Path("D:\\").is_dir() else str(PROJECT_ROOT / "data"),
    )
).resolve()
RESULTS_ROOT = PROJECT_ROOT / "results"
MODEL_ROOT = DATA_ROOT / "models"
PREDICTION_ROOT = DATA_ROOT / "predictions"
