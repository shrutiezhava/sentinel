# Project: Sentinel — Fraud & Anomaly Detection System (MLOps Lite)

## One-liner
A production-style fraud and anomaly detection system that compares multiple ML models, serves real-time predictions via API, tracks latency, supports model versioning, and presents decisions through a polished, product-grade UI.

---

## Core Goals

- Demonstrate end-to-end ML systems thinking
- Compare accuracy vs latency vs stability tradeoffs
- Show safe model deployment patterns
- Deliver a visually polished, product-like interface

This is NOT a research demo.  
This is a **shipping mindset** project.

---

## Problem Statement

Detect fraudulent or anomalous transactions in near real-time while balancing:
- Prediction quality
- Inference latency
- Operational safety

The system must support:
- Multiple models
- Shadow evaluation
- Version switching
- Human-readable explanations

---

## Data

### Dataset
- Use a public credit card fraud or transaction anomaly dataset
- Must include:
  - Numerical features
  - Severe class imbalance
  - Binary label (fraud / non-fraud)

If needed, simulate realistic transaction streams from static data.

---

## Models (Minimum 3)

Train and compare:

1. **Logistic Regression** (baseline)
2. **Tree-based model** (RandomForest or XGBoost)
3. **Neural model** (simple MLP)

Each model must be:
- Trained independently
- Saved with explicit versioning
- Loadable at inference time

---

## Model Versioning

- Every model artifact must include:
  - Model type
  - Version ID
  - Training timestamp
- Stored under `/models/`
- Version switching must NOT require retraining

---

## Inference Service

### Backend
- FastAPI-based service

### Required Endpoints

- `POST /predict`
  - Accepts a transaction payload
  - Returns:
    - prediction (fraud / normal)
    - confidence score
    - model version used
    - inference latency (ms)

- `GET /models`
  - Lists available models
  - Indicates active + shadow models

- `POST /switch-model`
  - Switch active model safely

---

## Shadow Deployment

- One model is **active**
- One model runs in **shadow mode**
- Shadow model:
  - Does not affect output
  - Logs disagreement with active model
- Disagreement metrics must be tracked

---

## Latency Benchmarking

- Measure inference latency per model
- Display:
  - Average latency
  - P95 latency
- Use this data to justify which model is production-ready

---

## Failure Scenarios (Must Be Documented)

- False positives causing user friction
- False negatives causing risk exposure
- Model confidence collapse
- Latency spikes under load

---

## Frontend (UI/UX Is Critical)

### Design Principles

- Inspired by **uiverse.io**
- Dark mode by default
- Minimal, premium, product-grade aesthetic
- Motion > clutter
- Typography-first design
- Subtle gradients, soft shadows, glassmorphism where appropriate

### Pages / Views

#### 1. Dashboard
- Real-time transaction feed
- Fraud probability indicator (animated)
- Model currently in use
- Latency badge

#### 2. Model Comparison View
- Side-by-side model cards:
  - Accuracy
  - Latency
  - Stability score
- Active vs shadow clearly labeled

#### 3. Transaction Inspector
- Click a transaction
- See:
  - Model decision
  - Confidence
  - Feature contribution (simple explanation)
- Highlight disagreement between models

---

## UX Details That Matter

- Micro-animations on prediction
- Clear visual distinction between fraud / normal
- Latency shown as a subtle performance metric, not raw numbers
- Empty states should feel intentional, not broken

---

## Tech Stack

- Backend: Python, FastAPI
- ML: scikit-learn / PyTorch
- Frontend: React + Tailwind
- Charts: lightweight, minimal
- No heavy frameworks unless justified

---

## Folder Structure

sentinel/
├── data/
├── training/
├── models/
├── service/
├── evaluation/
├── frontend/
├── README.md
└── spec.md


---

## README Must Answer

- Why this problem matters
- Why multiple models exist
- Which model would be shipped and why
- What breaks first in production
- What would be improved next

---

## Success Criteria

If a recruiter opens this project, they should think:
> "This person understands ML, systems, and product."
