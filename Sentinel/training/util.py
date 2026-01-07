import os
import time
from typing import Tuple
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATA_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "transactions.csv")


def load_or_generate(n_samples: int = 50000, n_features: int = 30, imbalance_ratio: float = 0.02) -> Tuple[np.ndarray, np.ndarray, int]:
    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH)
        feature_cols = [c for c in df.columns if c.startswith("f")]
        X = df[feature_cols].values.astype(float)
        y = df["label"].values.astype(int)
        return X, y, len(feature_cols)
    # synthetic severe imbalance dataset
    rng = np.random.default_rng(42)
    X = rng.normal(0, 1, size=(n_samples, n_features))
    y = (rng.random(n_samples) < imbalance_ratio).astype(int)
    # make fraud class slightly separable
    fraud_noise = rng.normal(2.0, 1.0, size=(n_samples, n_features))
    X[y == 1] += fraud_noise[y == 1]
    return X, y, n_features


def train_val_split(X: np.ndarray, y: np.ndarray, test_size: float = 0.2):
    return train_test_split(X, y, test_size=test_size, random_state=7, stratify=y)


def standardize(train_X: np.ndarray, val_X: np.ndarray):
    scaler = StandardScaler()
    train_Xs = scaler.fit_transform(train_X)
    val_Xs = scaler.transform(val_X)
    return train_Xs, val_Xs, scaler


def version_id(prefix: str) -> str:
    return f"{prefix}-{int(time.time())}"

