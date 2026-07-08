"""Central config: paths, MLflow URI, S3 bucket, drift thresholds. See PROJECT.md sections 3-4."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = ROOT_DIR / "data" / "raw" / "telco_churn.csv"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
INFERENCE_LOG_PATH = ROOT_DIR / "data" / "processed" / "inference_log.csv"

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MLFLOW_EXPERIMENT_NAME = "churn-prediction"
MLFLOW_REGISTERED_MODEL_NAME = "churn-classifier"

PSI_THRESHOLD = float(os.getenv("PSI_THRESHOLD", "0.2"))
SLACK_WEBHOOK_URL = os.getenv("SLACK_WEBHOOK_URL", "")

TARGET_COLUMN = "Churn"
