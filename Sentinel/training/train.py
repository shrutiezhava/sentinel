import os
import json
import joblib
import numpy as np
from datetime import datetime
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import sys
# ensure project root on path
ROOT = os.path.dirname(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.append(ROOT)
import torch
from torch.utils.data import TensorDataset, DataLoader
import torch.nn.functional as F

try:
    from .util import load_or_generate, train_val_split, standardize, version_id
except ImportError:
    # allow running as script
    from training.util import load_or_generate, train_val_split, standardize, version_id
from service.model_registry import TorchMLP

MODELS_DIR = os.path.join(ROOT, "models")
os.makedirs(MODELS_DIR, exist_ok=True)


def save_meta(version: str, model_type: str, artifact: str, n_features: int, metrics: dict):
    path = os.path.join(MODELS_DIR, version)
    os.makedirs(path, exist_ok=True)
    meta = {
        "model_type": model_type,
        "version_id": version,
        "timestamp": datetime.utcnow().isoformat(),
        "artifact": artifact,
        "n_features": n_features,
        "metrics": metrics,
    }
    with open(os.path.join(path, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    return path


def train_logreg(X_train, y_train, X_val, y_val, n_features):
    version = version_id("logreg")
    model = LogisticRegression(max_iter=500)
    model.fit(X_train, y_train)
    val_proba = model.predict_proba(X_val)[:, 1]
    val_pred = (val_proba >= 0.5).astype(int)
    acc = float((val_pred == y_val).mean())
    artifact = "model.joblib"
    path = save_meta(version, "logreg", artifact, n_features, {"val_acc": acc})
    joblib.dump(model, os.path.join(path, artifact))
    return version


def train_rf(X_train, y_train, X_val, y_val, n_features):
    version = version_id("rf")
    model = RandomForestClassifier(n_estimators=200, max_depth=8, n_jobs=-1)
    model.fit(X_train, y_train)
    val_proba = np.array([p[1] for p in model.predict_proba(X_val)])
    val_pred = (val_proba >= 0.5).astype(int)
    acc = float((val_pred == y_val).mean())
    artifact = "model.joblib"
    path = save_meta(version, "randomforest", artifact, n_features, {"val_acc": acc})
    joblib.dump(model, os.path.join(path, artifact))
    return version


def train_mlp(X_train, y_train, X_val, y_val, n_features):
    version = version_id("mlp")
    model = TorchMLP(n_features)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    X_t = torch.tensor(X_train, dtype=torch.float32)
    y_t = torch.tensor(y_train.reshape(-1, 1), dtype=torch.float32)
    ds = TensorDataset(X_t, y_t)
    dl = DataLoader(ds, batch_size=256, shuffle=True)
    model.train()
    for epoch in range(5):
        for xb, yb in dl:
            pred = model(xb)
            loss = F.binary_cross_entropy(pred, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        val_pred = model(torch.tensor(X_val, dtype=torch.float32)).view(-1).numpy()
    val_bin = (val_pred >= 0.5).astype(int)
    acc = float((val_bin == y_val).mean())
    artifact = "model.pt"
    path = save_meta(version, "mlp", artifact, n_features, {"val_acc": acc})
    torch.save(model.state_dict(), os.path.join(path, artifact))
    return version


def main():
    X, y, n_features = load_or_generate()
    X_train, X_val, y_train, y_val = train_val_split(X, y)
    X_train_s, X_val_s, scaler = standardize(X_train, X_val)
    # Save scaler for consistency with sklearn models
    scaler_version = version_id("scaler")
    scaler_path = os.path.join(MODELS_DIR, scaler_version)
    os.makedirs(scaler_path, exist_ok=True)
    joblib.dump(scaler, os.path.join(scaler_path, "scaler.joblib"))
    # Train models
    v_logreg = train_logreg(X_train_s, y_train, X_val_s, y_val, n_features)
    v_rf = train_rf(X_train_s, y_train, X_val_s, y_val, n_features)
    # MLP will consume standardized features too
    v_mlp = train_mlp(X_train_s, y_train, X_val_s, y_val, n_features)
    # Set active and shadow defaults
    config_path = os.path.join(ROOT, "service", "config.json")
    with open(config_path, "w") as f:
        json.dump({"active_version": v_rf, "shadow_version": v_mlp}, f, indent=2)
    print("Trained versions:", v_logreg, v_rf, v_mlp)


if __name__ == "__main__":
    main()
