import os
import json
import time
from dataclasses import dataclass
from typing import Dict, Any, List, Optional
import joblib
import numpy as np
import torch


@dataclass
class InferenceResult:
    prediction: int
    confidence: float
    explanation: Dict[str, float]


class BaseModelWrapper:
    def __init__(self, version_id: str, model_type: str, n_features: int, artifact_path: str, meta: Dict[str, Any], scaler=None):
        self.version_id = version_id
        self.model_type = model_type
        self.n_features = n_features
        self.artifact_path = artifact_path
        self.meta = meta
        self.scaler = scaler

    def predict(self, features: List[float]) -> InferenceResult:
        raise NotImplementedError


class SklearnModelWrapper(BaseModelWrapper):
    def __init__(self, version_id, model_type, n_features, artifact_path, meta, scaler=None):
        super().__init__(version_id, model_type, n_features, artifact_path, meta, scaler)
        self.model = joblib.load(artifact_path)

    def predict(self, features: List[float]) -> InferenceResult:
        x = np.array(features, dtype=float).reshape(1, -1)
        if self.scaler is not None:
            x = self.scaler.transform(x)
        proba = getattr(self.model, "predict_proba")(x)[0][1]
        pred = int(proba >= 0.5)
        # simple explanation from coefficients or feature_importances
        explanation: Dict[str, float] = {}
        if hasattr(self.model, "coef_"):
            weights = self.model.coef_[0]
            contrib = weights * x.flatten()
            # top 5 absolute contributions
            idxs = np.argsort(np.abs(contrib))[-5:][::-1]
            for i in idxs:
                explanation[f"f{i}"] = float(contrib[i])
        elif hasattr(self.model, "feature_importances_"):
            fi = self.model.feature_importances_
            idxs = np.argsort(fi)[-5:][::-1]
            for i in idxs:
                explanation[f"f{i}"] = float(fi[i])
        return InferenceResult(prediction=pred, confidence=float(proba), explanation=explanation)


class TorchMLP(torch.nn.Module):
    def __init__(self, n_features: int):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(n_features, 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, 32),
            torch.nn.ReLU(),
            torch.nn.Linear(32, 1),
            torch.nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x)


class TorchModelWrapper(BaseModelWrapper):
    def __init__(self, version_id, model_type, n_features, artifact_path, meta, scaler=None):
        super().__init__(version_id, model_type, n_features, artifact_path, meta, scaler)
        self.model = TorchMLP(n_features)
        self.model.load_state_dict(torch.load(artifact_path, map_location="cpu"))
        self.model.eval()

    def predict(self, features: List[float]) -> InferenceResult:
        x_np = np.array(features, dtype=float).reshape(1, -1)
        if self.scaler is not None:
            x_np = self.scaler.transform(x_np)
        x = torch.tensor(x_np, dtype=torch.float32)
        with torch.no_grad():
            proba = float(self.model(x).item())
        pred = int(proba >= 0.5)
        # simple explanation proxy: absolute first layer weights * input
        first = next(self.model.net[0].parameters())
        contrib = torch.abs(first) @ x.view(-1, 1)
        contrib = contrib.view(-1).numpy()
        idxs = np.argsort(np.abs(contrib))[-5:][::-1]
        explanation = {f"f{i}": float(contrib[i]) for i in idxs}
        return InferenceResult(prediction=pred, confidence=proba, explanation=explanation)


class ModelRegistry:
    def __init__(self, models_dir: str, config_path: str):
        self.models_dir = models_dir
        self.config_path = config_path
        self.active_model: Optional[BaseModelWrapper] = None
        self.shadow_model: Optional[BaseModelWrapper] = None
        self.config: Dict[str, Any] = {}

    def load_config(self):
        if not os.path.exists(self.config_path):
            self.config = {"active_version": None, "shadow_version": None}
            with open(self.config_path, "w") as f:
                json.dump(self.config, f, indent=2)
        else:
            with open(self.config_path, "r") as f:
                self.config = json.load(f)

    def _load_wrapper(self, version_id: str) -> BaseModelWrapper:
        meta_path = os.path.join(self.models_dir, version_id, "meta.json")
        if not os.path.exists(meta_path):
            raise ValueError(f"Missing meta for version {version_id}")
        with open(meta_path, "r") as f:
            meta = json.load(f)
        model_type = meta["model_type"]
        n_features = meta["n_features"]
        artifact = os.path.join(self.models_dir, version_id, meta["artifact"])
        scaler = self._load_scaler()
        if model_type in ("logreg", "randomforest"):
            return SklearnModelWrapper(version_id, model_type, n_features, artifact, meta, scaler)
        elif model_type == "mlp":
            return TorchModelWrapper(version_id, model_type, n_features, artifact, meta, scaler)
        else:
            raise ValueError(f"Unknown model_type {model_type}")

    def load_models(self):
        active = self.config.get("active_version")
        shadow = self.config.get("shadow_version")
        self.active_model = self._load_wrapper(active) if active else None
        self.shadow_model = self._load_wrapper(shadow) if shadow else None

    def list_models(self) -> List[Dict[str, Any]]:
        out = []
        if not os.path.exists(self.models_dir):
            return out
        for name in os.listdir(self.models_dir):
            meta_path = os.path.join(self.models_dir, name, "meta.json")
            if os.path.exists(meta_path):
                with open(meta_path, "r") as f:
                    meta = json.load(f)
                out.append({"version_id": name, "model_type": meta.get("model_type"), "timestamp": meta.get("timestamp")})
        return sorted(out, key=lambda x: x["timestamp"])

    def switch_models(self, active_version: str, shadow_version: Optional[str]):
        # Validate versions exist
        candidates = [d for d in os.listdir(self.models_dir) if os.path.isdir(os.path.join(self.models_dir, d))]
        if active_version not in candidates:
            raise ValueError("Active version not found")
        if shadow_version and shadow_version not in candidates:
            raise ValueError("Shadow version not found")
        self.config["active_version"] = active_version
        self.config["shadow_version"] = shadow_version
        with open(self.config_path, "w") as f:
            json.dump(self.config, f, indent=2)
        self.load_models()

    def _load_scaler(self):
        if not os.path.exists(self.models_dir):
            return None
        candidates = [d for d in os.listdir(self.models_dir) if d.startswith("scaler-")]
        if not candidates:
            return None
        latest = sorted(candidates)[-1]
        path = os.path.join(self.models_dir, latest, "scaler.joblib")
        if os.path.exists(path):
            return joblib.load(path)
        return None
