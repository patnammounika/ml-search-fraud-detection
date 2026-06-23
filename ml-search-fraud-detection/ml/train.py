"""Train a fraud-detection ensemble: a Scikit-learn baseline, a TensorFlow
deep model, and a PyTorch classifier, on labeled historical transactions.

Usage:
    python -m ml.train --data data/transactions_sample.csv
"""
import argparse
import os

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
import torch
import torch.nn as nn
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from ml.features import NUMERIC_FEATURES, engineer_batch

MODEL_DIR = os.path.join(os.path.dirname(__file__), "artifacts")


class TorchClassifier(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x)


def build_tf_model(input_dim: int) -> tf.keras.Model:
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_dim,)),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["AUC"])
    return model


def train_torch(X_train, y_train, X_val, y_val, epochs: int = 20) -> TorchClassifier:
    model = TorchClassifier(input_dim=X_train.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.BCELoss()

    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)

    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        preds = model(X_train_t)
        loss = loss_fn(preds, y_train_t)
        loss.backward()
        optimizer.step()
        if epoch % 5 == 0:
            print(f"[torch] epoch {epoch} loss={loss.item():.4f}")

    return model


def main(data_path: str):
    os.makedirs(MODEL_DIR, exist_ok=True)

    df = pd.read_csv(data_path)
    engineered = engineer_batch(df)
    X = engineered[NUMERIC_FEATURES].values
    y = engineered["label"].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.joblib"))

    X_train, X_val, y_train, y_val = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    # --- Scikit-learn baseline ---
    gbc = GradientBoostingClassifier(random_state=42)
    gbc.fit(X_train, y_train)
    sklearn_auc = roc_auc_score(y_val, gbc.predict_proba(X_val)[:, 1])
    print(f"[sklearn] validation AUC: {sklearn_auc:.4f}")
    print(classification_report(y_val, gbc.predict(X_val)))
    joblib.dump(gbc, os.path.join(MODEL_DIR, "gbc.joblib"))

    # --- TensorFlow deep model ---
    tf_model = build_tf_model(input_dim=X_train.shape[1])
    tf_model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=20, batch_size=64, verbose=0)
    tf_auc = tf_model.evaluate(X_val, y_val, verbose=0)[1]
    print(f"[tensorflow] validation AUC: {tf_auc:.4f}")
    tf_model.save(os.path.join(MODEL_DIR, "tf_model.keras"))

    # --- PyTorch classifier ---
    torch_model = train_torch(X_train, y_train, X_val, y_val)
    torch.save(torch_model.state_dict(), os.path.join(MODEL_DIR, "torch_model.pt"))

    print(f"\nAll models trained and saved to {MODEL_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the fraud-detection ensemble.")
    parser.add_argument("--data", required=True, help="Path to labeled transactions CSV")
    args = parser.parse_args()
    main(args.data)
