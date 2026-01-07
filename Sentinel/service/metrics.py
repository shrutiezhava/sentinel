import os
import json
import time
from typing import Dict, Any, Optional, List


class MetricsStore:
    def __init__(self, metrics_json_path: str, disagreements_log_path: str):
        self.metrics_json_path = metrics_json_path
        self.disagreements_log_path = disagreements_log_path
        # ensure directories exist
        os.makedirs(os.path.dirname(metrics_json_path), exist_ok=True)
        os.makedirs(os.path.dirname(disagreements_log_path), exist_ok=True)
        if not os.path.exists(metrics_json_path):
            with open(metrics_json_path, "w") as f:
                json.dump({"latency_ms": {}}, f)

    def _load(self) -> Dict[str, Any]:
        with open(self.metrics_json_path, "r") as f:
            return json.load(f)

    def _save(self, data: Dict[str, Any]):
        with open(self.metrics_json_path, "w") as f:
            json.dump(data, f, indent=2)

    def record_latency(self, version_id: str, latency_ms: float):
        data = self._load()
        bucket = data.setdefault("latency_ms", {}).setdefault(version_id, [])
        bucket.append(latency_ms)
        # keep last 1000 entries
        if len(bucket) > 1000:
            bucket = bucket[-1000:]
            data["latency_ms"][version_id] = bucket
        self._save(data)

    def summary_latency(self) -> Dict[str, Dict[str, float]]:
        data = self._load()
        out: Dict[str, Dict[str, float]] = {}
        for vid, arr in data.get("latency_ms", {}).items():
            if not arr:
                continue
            sorted_arr = sorted(arr)
            avg = sum(arr) / len(arr)
            p95 = sorted_arr[int(0.95 * (len(sorted_arr) - 1))]
            out[vid] = {"avg_ms": avg, "p95_ms": p95}
        return out

    def log_disagreement(self, transaction_id: Optional[str], active_version: str, shadow_version: Optional[str], active_result, shadow_result):
        line = {
            "ts": int(time.time() * 1000),
            "transaction_id": transaction_id,
            "active": {"version": active_version, "prediction": active_result.prediction, "confidence": active_result.confidence},
            "shadow": {"version": shadow_version, "prediction": shadow_result.prediction, "confidence": shadow_result.confidence},
        }
        with open(self.disagreements_log_path, "a") as f:
            f.write(json.dumps(line) + "\n")
