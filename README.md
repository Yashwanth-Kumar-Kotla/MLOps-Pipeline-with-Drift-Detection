# MLOps Pipeline with Drift Detection

A small churn-prediction pipeline repository. Key pieces visible in the repository include configuration (src/config.py), shared feature engineering (src/features.py), orchestration/automation artifacts, and monitoring scripts.

This README documents the configuration and the feature engineering utilities (both edited in this change). It does not attempt to describe code that is not shown here; see the files listed under "Project structure" for additional components.

## What this repo contains (selected)
- src/config.py — central settings: data paths, MLflow defaults, drift threshold, and other constants (see file for exact values).
- src/features.py — shared feature engineering used by training and serving. Implements loading raw usage data, label loading, aggregation to per-customer features, dataset building, and a transform used at inference time.
- src/train.py — training entrypoint (file present in tree).
- serving/app.py — serving/inference code (file present in tree).
- monitoring/check_drift.py and monitoring/generate_report.py — monitoring utilities (files present in tree).
- docker/* — Dockerfiles for mlflow, serve, and train (files present).
- docker-compose.yml (file present).
- data/raw and data/processed directories (placeholders in tree).
- .env.example and requirements.txt (files present).

(See the repository tree for the full list of files.)

## Feature engineering (what src/features.py does)
The feature module assumes the raw usage table is long-format: one row per (customer_id, usage_type) and columns Day_1 .. Day_90 hold daily usage for that category. The module:

- load_usage_data(path=USAGE_DATA_PATH)
  - Loads the raw long-format usage CSV (docstring + function present).
- load_labels()
  - Loads and concatenates train and test labels, tagging rows with split=train/test (function present).
- aggregate_usage(usage_df)
  - For each (customer, usage_type) row collapses the 90 Day_* columns into summary statistics:
    - mean
    - std
    - total
    - pct_zero_days (fraction of days equal to 0)
    - trend (mean of second half minus mean of first half; positive means growth)
  - Pivots these statistics so the output is one row per customer with columns like "<usage_type>_mean", "<usage_type>_total", etc. (implementation present).
- build_dataset()
  - Loads usage and labels, aggregates features, merges labels, and returns train_df and test_df split by the original split column (implementation present).
- split_features_target(df)
  - Splits a dataframe into feature matrix X (drops customer_id and churn) and target y (the churn column) (implementation present).
- transform(customer_usage_df, feature_columns)
  - Aggregates raw usage rows for one or more customers and reindexes the resulting dataframe to the exact training feature columns, filling missing columns with 0 so serving and training columns align (implementation present and intended to be called from serving/app.py as documented in the module).

Key constants referenced by the feature code are defined in src/config.py (see next section).

## Configuration (src/config.py)
The repository's central configuration file (src/config.py) defines paths and runtime defaults. Notable values from that file:

- ROOT_DIR is the repository root (Path of parent of src).
- Raw and processed data paths:
  - RAW_DIR = data/raw
  - USAGE_DATA_PATH = data/raw/main.csv
  - TRAIN_LABELS_PATH = data/raw/train/train_cxid.csv
  - TEST_LABELS_PATH = data/raw/test/test_cxid.csv
  - PROCESSED_DIR = data/processed
  - INFERENCE_LOG_PATH = data/processed/inference_log.csv
- MLflow settings:
  - MLFLOW_TRACKING_URI defaults to "http://localhost:5000" when not set in the environment.
  - MLFLOW_EXPERIMENT_NAME = "churn-prediction"
  - MLFLOW_REGISTERED_MODEL_NAME = "churn-classifier"
- Drift/monitoring:
  - PSI_THRESHOLD defaults to 0.2 (float) if not set in the environment.
  - SLACK_WEBHOOK_URL is read from the environment (defaults to empty string).
- Columns and data shape:
  - TARGET_COLUMN = "churn"
  - CUSTOMER_ID_COLUMN = "customer_id"
  - NUM_USAGE_DAYS = 90
  - USAGE_TYPES is a list of per-category usage type names (defined in config.py).

All environment variables are loaded via python-dotenv (load_dotenv() is called).

## Installation
- Create a virtual environment and install dependencies:
  - pip install -r requirements.txt
  (requirements.txt is present in the repository.)

- Create a local .env from the example and set any environment values you need (a .env.example file is present).

## Quick usage examples
From a Python REPL or script you can use the feature utilities directly:

- Build train/test datasets:
  - from src.features import build_dataset
  - train_df, test_df = build_dataset()

- Split features and target:
  - from src.features import split_features_target
  - X_train, y_train = split_features_target(train_df)

- Transform raw customer usage for serving:
  - from src.features import transform
  - aggregated = transform(customer_usage_df, feature_columns)
  - transform will reindex to the supplied feature_columns and fill missing feature columns with 0 (see implementation).

## Important file locations (evidence)
- Feature engineering: src/features.py (full implementation and docstrings).
- Configuration and defaults: src/config.py (paths, MLflow defaults, PSI threshold, constants).
- Supporting files present in tree: src/train.py, serving/app.py, monitoring/check_drift.py, monitoring/generate_report.py, docker/, docker-compose.yml, requirements.txt, .env.example, data/raw, data/processed.

## Notes
- The feature engineering code is written so the same aggregation logic used during training is available to serving/inference (transform) to avoid train/serve feature drift (this intent is documented in src/features.py).
- Data file paths referenced by the code point to data/raw/main.csv and train/test label CSVs under data/raw (see src/config.py). Ensure those files exist before running build_dataset().

For more details, inspect src/features.py and src/config.py. The repository also contains orchestration and monitoring artifacts; consult those files directly for their behavior.