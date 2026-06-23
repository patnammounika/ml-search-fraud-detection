"""Feature engineering for transaction fraud scoring.

Takes a raw transaction dict (as received by the ingest API) and produces
a numeric feature vector consumable by the ML models in inference.py.
"""
from datetime import datetime

import numpy as np
import pandas as pd

NUMERIC_FEATURES = [
    "amount",
    "hour_of_day",
    "day_of_week",
    "is_weekend",
    "amount_to_avg_ratio",
    "txn_count_last_24h",
]


def _parse_timestamp(ts: str) -> datetime:
    return datetime.fromisoformat(ts)


def engineer_features(transaction: dict, user_history: pd.DataFrame | None = None) -> np.ndarray:
    """Build a feature vector for a single transaction.

    Args:
        transaction: dict with keys amount, timestamp, user_id, merchant, etc.
        user_history: optional DataFrame of the user's recent transactions,
            used to compute rolling aggregates (avg spend, txn frequency).
    """
    ts = _parse_timestamp(transaction["timestamp"])
    amount = float(transaction["amount"])

    if user_history is not None and len(user_history) > 0:
        avg_amount = user_history["amount"].mean()
        txn_count_last_24h = int(
            (user_history["timestamp"] >= (ts - pd.Timedelta(hours=24))).sum()
        )
    else:
        avg_amount = amount
        txn_count_last_24h = 1

    amount_to_avg_ratio = amount / avg_amount if avg_amount > 0 else 1.0

    features = {
        "amount": amount,
        "hour_of_day": ts.hour,
        "day_of_week": ts.weekday(),
        "is_weekend": int(ts.weekday() >= 5),
        "amount_to_avg_ratio": amount_to_avg_ratio,
        "txn_count_last_24h": txn_count_last_24h,
    }

    return np.array([features[f] for f in NUMERIC_FEATURES], dtype=np.float32)


def engineer_batch(df: pd.DataFrame) -> pd.DataFrame:
    """Vectorized feature engineering for model training on historical data."""
    out = df.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"])
    out["hour_of_day"] = out["timestamp"].dt.hour
    out["day_of_week"] = out["timestamp"].dt.dayofweek
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)

    user_avg = out.groupby("user_id")["amount"].transform("mean")
    out["amount_to_avg_ratio"] = out["amount"] / user_avg.replace(0, np.nan)
    out["amount_to_avg_ratio"] = out["amount_to_avg_ratio"].fillna(1.0)

    out["txn_count_last_24h"] = out.groupby("user_id")["amount"].transform("count")

    return out[NUMERIC_FEATURES + ["label"]] if "label" in out.columns else out[NUMERIC_FEATURES]
