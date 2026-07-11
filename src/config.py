"""Central config: paths, MLflow URI, S3 bucket, drift thresholds. See PROJECT.md sections 3-4."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent.parent

# raw dataset (lasaljaywardena/real-world-churn on Kaggle)
RAW_DIR = ROOT_DIR / "data" / "raw"
USAGE_DATA_PATH = RAW_DIR / "main.csv"          # long format: customer_id, usage_type, Day_1..Day_90
TRAIN_LABELS_PATH = RAW_DIR / "train" / "train_cxid.csv"   # customer_id, churn
TEST_LABELS_PATH = RAW_DIR / "test" / "test_cxid.csv"      # customer_id, churn

PROCESSED_DIR = ROOT_DIR / "data" / "processed"
INFERENCE_LOG_PATH = ROOT_DIR / "data" / "processed" / "inference_log.csv"

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MLFLOW_EXPERIMENT_NAME = "churn-prediction"
MLFLOW_REGISTERED_MODEL_NAME = "churn-classifier"

PSI_THRESHOLD = float(os.getenv("PSI_THRESHOLD", "0.2"))
SLACK_WEBHOOK_URL = os.getenv("SLACK_WEBHOOK_URL", "")

TARGET_COLUMN = "churn"
CUSTOMER_ID_COLUMN = "customer_id"

USAGE_TYPES = [
    "usage_app_other",
    "usage_app_youtube_daily",
    "usage_app_facebook_daily",
    "usage_app_tiktok_daily",
    "usage_app_whatsapp_daily",
    "usage_app_helakuru_daily",
    "usage_voice_d2d_outgoing",
    "usage_voice_d2nd_outgoing",
    "usage_voice_d2d_incoming",
    "usage_voice_nd2d_incoming",
    "usage_pack_data",
    "usage_pack_vas",
]
NUM_USAGE_DAYS = 90
