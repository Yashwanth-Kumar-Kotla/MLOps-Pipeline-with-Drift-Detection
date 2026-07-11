"""Shared feature engineering — used by both train.py and serving/app.py.

Raw data is long-format: one row per (customer_id, usage_type), with columns
Day_1..Day_90 holding that customer's daily usage for that category. This
module collapses that into one row per customer with summary-statistic
features per usage category, then joins the churn label.

Whatever this module produces from raw usage rows must be exactly what
serving/app.py calls at inference time too, so train/serve never drift apart.
"""
import pandas as pd

from src.config import (
    CUSTOMER_ID_COLUMN,
    NUM_USAGE_DAYS,
    TARGET_COLUMN,
    TEST_LABELS_PATH,
    TRAIN_LABELS_PATH,
    USAGE_DATA_PATH,
)

DAY_COLUMNS = [f"Day_{i}" for i in range(1, NUM_USAGE_DAYS + 1)]
FIRST_HALF_COLUMNS = DAY_COLUMNS[: NUM_USAGE_DAYS // 2]
SECOND_HALF_COLUMNS = DAY_COLUMNS[NUM_USAGE_DAYS // 2 :]


def load_usage_data(path=USAGE_DATA_PATH) -> pd.DataFrame:
    """Load the raw long-format usage table (customer_id, usage_type, Day_1..Day_90)."""
    return pd.read_csv(path)


def load_labels() -> pd.DataFrame:
    """Load and concatenate the official train/test churn labels, tagged by split."""
    train = pd.read_csv(TRAIN_LABELS_PATH).assign(split="train")
    test = pd.read_csv(TEST_LABELS_PATH).assign(split="test")
    return pd.concat([train, test], ignore_index=True)


def aggregate_usage(usage_df: pd.DataFrame) -> pd.DataFrame:
    """Collapse 90 daily values per (customer, category) row into summary stats,
    then pivot so each customer is one row with one column per stat per category.
    """
    stats = pd.DataFrame(
        {
            CUSTOMER_ID_COLUMN: usage_df[CUSTOMER_ID_COLUMN],
            "usage_type": usage_df["usage_type"],
            "mean": usage_df[DAY_COLUMNS].mean(axis=1),
            "std": usage_df[DAY_COLUMNS].std(axis=1),
            "total": usage_df[DAY_COLUMNS].sum(axis=1),
            "pct_zero_days": (usage_df[DAY_COLUMNS] == 0).mean(axis=1),
            # trend: positive means usage grew in the second half, negative means it's declining
            "trend": (
                usage_df[SECOND_HALF_COLUMNS].mean(axis=1)
                - usage_df[FIRST_HALF_COLUMNS].mean(axis=1)
            ),
        }
    )

    wide = stats.pivot(index=CUSTOMER_ID_COLUMN, columns="usage_type")
    wide.columns = [f"{usage_type}_{stat}" for stat, usage_type in wide.columns]
    return wide.reset_index()


def build_dataset():
    """Full pipeline: load raw usage + labels, aggregate, join. Returns train_df, test_df."""
    usage = load_usage_data()
    labels = load_labels()

    features = aggregate_usage(usage)
    merged = features.merge(labels, on=CUSTOMER_ID_COLUMN, how="inner")

    train_df = merged[merged["split"] == "train"].drop(columns=["split"])
    test_df = merged[merged["split"] == "test"].drop(columns=["split"])
    return train_df, test_df


def split_features_target(df: pd.DataFrame):
    """Return X (engineered feature columns) and y (0/1 churn label)."""
    feature_cols = [c for c in df.columns if c not in (CUSTOMER_ID_COLUMN, TARGET_COLUMN)]
    return df[feature_cols], df[TARGET_COLUMN]


def transform(customer_usage_df: pd.DataFrame, feature_columns: list) -> pd.DataFrame:
    """Apply the same aggregation to a raw usage slice for one (or more) customers
    at inference time — call this from serving/app.py, then reindex to the
    exact training feature columns so any missing category lines up as NaN.
    """
    aggregated = aggregate_usage(customer_usage_df)
    return aggregated.reindex(columns=[CUSTOMER_ID_COLUMN] + feature_columns, fill_value=0)
