Sentinel — Fraud & Anomaly Detection System

Overview
- Production-style fraud and anomaly detection comparing multiple models
- Real-time FastAPI inference with model versioning and shadow deployment
- Latency tracking (avg, P95) and disagreement metrics
- Polished React + Tailwind UI inspired by uiverse.io (dark, glassmorphism, micro-interactions)

Why this problem matters
- Fraud erodes user trust and incurs direct financial loss
- Correctly balancing accuracy, latency, and operational safety is essential for real products
- Demonstrates end-to-end ML, systems, and product thinking in a shipping mindset

Models and versioning
- Three models: Logistic Regression, RandomForest, MLP
- Each trained independently and saved under models/ with metadata (type, version_id, timestamp)
- Version switching is dynamic via service/config.json without retraining
- Shadow model runs alongside active model; disagreements are logged for analysis

Which model would be shipped and why
- RandomForest: strong accuracy and stability with moderate latency
- Logistic Regression: fastest, reliable baseline for fallbacks
- MLP: promising but less stable without extensive tuning; used as shadow candidate initially

What breaks first in production
- Latency spikes under concurrent load
- Data drift degrading confidence and calibration
- Shadow-active disagreement increasing without governance
- Operational issues: malformed payloads, model artifact mismatch, or version drift

What would be improved next
- Better calibration and thresholding
- Advanced explainability (e.g., SHAP for selected models)
- Robust streaming ingestion and backpressure
- CI/CD for model promotion with canarying and automated rollback
- Observability with tracing and dashboards

Run locally
1) Backend
- Requires Python 3.10+
- Create venv: python -m venv .venv && .\.venv\Scripts\activate
- Install: pip install -r service/requirements.txt
- Train models: python training/train.py
- Start API: uvicorn service.main:app --reload --port 8000

2) Frontend
- Requires Node 18+
- cd frontend
- npm install
- npm run dev
- Open the provided local preview URL

Endpoints
- POST /predict: returns prediction, confidence, model_version, latency_ms, explanation, shadow_disagreement
- GET /models: lists available models and indicates active + shadow
- POST /switch-model: switch active model safely

Data
- Uses public credit card fraud schema mimic; severe class imbalance simulated if dataset not present
- Place transactions.csv under data/ to use real data; otherwise training generates synthetic

Tradeoffs and decisions
- FastAPI for simplicity and strong typing
- Local model artifacts with explicit metadata for simple versioning
- Shadow deployment and disagreement logging to de-risk model changes
- Tailwind for rapid iteration and modern aesthetic
- Lightweight charts and micro-animations to prioritize clarity over clutter

