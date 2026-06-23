"""Loads the trained Scikit-learn, TensorFlow, and PyTorch models and
produces an ensemble fraud-risk score for a single transaction.
"""
import os

import joblib
import numpy as np
import tensorflow as tf
import torch

from ml.features import engineer_features
from ml.train import TorchClassifier

MODEL_DIR = os.path.join(os.path.dirname(__file__), "artifacts")

_scaler = None
_gbc = None
_tf_model = None
_torch_model = None


def _lazy_load():
    global _scaler, _gbc, _tf_model, _torch_model
    if _scaler is None:
        _scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.joblib"))
        _gbc = joblib.load(os.path.join(MODEL_DIR, "gbc.joblib"))
        _tf_model = tf.keras.models.load_model(os.path.join(MODEL_DIR, "tf_model.keras"))

        _torch_model = TorchClassifier(input_dim=6)
        _torch_model.load_state_dict(torch.load(os.path.join(MODEL_DIR, "torch_model.pt")))
        _torch_model.eval()


def score_transaction(transaction: dict, user_history=None) -> dict:
    """Return an ensemble fraud-risk score (0-1) plus per-model breakdown."""
    _lazy_load()

    features = engineer_features(transaction, user_history).reshape(1, -1)
    features_scaled = _scaler.transform(features)

    sklearn_score = float(_gbc.predict_proba(features_scaled)[0, 1])
    tf_score = float(_tf_model.predict(features_scaled, verbose=0)[0, 0])

    with torch.no_grad():
        torch_score = float(_torch_model(torch.tensor(features_scaled, dtype=torch.float32)).item())

    ensemble_score = round((sklearn_score + tf_score + torch_score) / 3, 4)

    return {
        "ensemble_score": ensemble_score,
        "is_flagged": ensemble_score >= 0.5,
        "breakdown": {
            "sklearn": round(sklearn_score, 4),
            "tensorflow": round(tf_score, 4),
            "pytorch": round(torch_score, 4),
        },
    }
