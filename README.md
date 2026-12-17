# ModelGuard AI

**Adaptive Machine Learning Deployment Framework with Continuous Monitoring and Self-Correction Using Cloud Watchdog.**

ModelGuard AI is a full-stack MLOps platform enabling end-to-end dataset validation and leakage-free preprocessing, one-click AutoML & advanced Scikit-learn model training & comparison, secure pre-trained Joblib model import (`SafeJoblibUnpickler` + SHA-256 verification), unified versioned model registry and deployment, real-time predictions with unexpected-data detection (schema checks, PSI/KS/Chi-square drift, `IsolationForest` anomaly detection, and probability confidence monitoring), label-strict performance monitoring, SHAP explainability, automated APScheduler Cloud Watchdog self-correction with Champion–Challenger gating, operational incident management, transparent model health scoring, and downloadable PDF & CSV audit reports.

---

## Architecture

- **Frontend (`frontend/`):** React 18, Vite 6, React Router 7, Axios, Lucide icons, and interactive Plotly charts (`plotly.js-dist-min`) across 15 dedicated pages (Command Center, Datasets, Model Training Studio, Import Existing Model, Model Registry, Deployments, Predictions, Drift Intelligence, Performance Analytics, Model Evolution Lab, Cloud Watchdog, Incident Center, Retraining History, Reports, Settings) with Dark/Light theme support.
- **Backend (`backend/app/`):** FastAPI REST API (`/api/v1/*`) with Swagger (`/docs`) and ReDoc (`/redoc`).
  - `core/` — Environment configuration (`config.py`), PBKDF2-SHA256 & HS256 JWT (`security.py`), lifecycle state machine (`lifecycle.py`).
  - `db/` — SQLAlchemy 2.x ORM (`models.py`, 15 tables), connection diagnostics with credential redaction (`session.py`), and Alembic migrations (`backend/alembic/`).
  - `services/` — Modular services for authentication, dataset profiling, leakage-free preprocessing (`IQRClipper`, scalers/encoders fit strictly on `X_train`), Quick AutoML & Advanced background training (`training_service.py`), trusted model artifact import (`import_service.py`), evaluation & SHAP explainability, unified registry, deployment & rollback, prediction logging, unexpected-data & Evidently/PSI/KS/Chi-square/IsolationForest monitoring (`unexpected_data_service.py`, `drift_service.py`), labeled performance monitoring, APScheduler Cloud Watchdog, Champion–Challenger retraining, transparent health scoring, alert management, and PDF/CSV audit reports (`report_service.py`).

---

## Prerequisites

- **Python** 3.11+ (tested on Python 3.14)
- **Node.js** 18+ and npm
- **PostgreSQL** 14+ (recommended for production) **or SQLite** (zero-setup local quickstart via `DATABASE_URL=sqlite:///./modelguard.db`)

---

## 1. Environment Configuration

Copy `.env.example` at the repository root to `.env` (or `backend/.env`) and update secrets before production use:

```bash
cp .env.example .env
```

Key environment variables:
- `DATABASE_URL` — PostgreSQL (`postgresql+psycopg://postgres:postgres@localhost:5432/modelguard_ai`) or local SQLite (`sqlite:///./modelguard.db`)
- `SECRET_KEY` — Strong random JWT signing key (never reuse the dev fallback in production)
- `AUTH_REQUIRED` — `true` (enforces JWT Bearer authentication on protected API endpoints)
- `STORAGE_DIR` — Directory for uploaded CSVs, processed splits, Joblib artifacts, and JSON drift snapshots
- `MAX_UPLOAD_SIZE_MB` — Maximum upload size in megabytes (default `50`)
- `WATCHDOG_ENABLED`, `WATCHDOG_INTERVAL_SECONDS`, `DRIFT_PSI_*`, `PERFORMANCE_DROP_THRESHOLD` — Cloud Watchdog defaults (modifiable live via Settings / Watchdog UI)

---

## 2. Database Setup

### Option A — Local Quickstart (SQLite, No External DB Server Required)
1. Set `DATABASE_URL=sqlite:///./modelguard.db` in `.env` (or `backend/.env`).
2. Create a Python virtual environment in `backend/`, install dependencies, and start Uvicorn (the lifespan hook initializes all 15 SQLite tables automatically, or run `alembic upgrade head`):
   ```powershell
   cd backend
   python -m venv .venv
   .\.venv\Scripts\activate
   pip install -r requirements.txt
   alembic upgrade head
   ```

### Option B — Production Setup (PostgreSQL + Alembic)

1. Create the PostgreSQL database:
   ```sql
   CREATE DATABASE modelguard_ai;
   ```
2. Install backend dependencies and apply Alembic migrations from `backend/`:
   ```powershell
   cd backend
   python -m venv .venv
   .\.venv\Scripts\activate
   pip install -r requirements.txt
   alembic upgrade head
   ```
   *(The FastAPI lifespan hook also runs `Base.metadata.create_all` if connecting to a fresh database.)*

---

## 3. Running Locally (Development)

### Backend (FastAPI + APScheduler Watchdog)
```powershell
cd backend
.\.venv\Scripts\uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```
- Swagger API Docs: `http://127.0.0.1:8000/docs`
- Health Endpoint: `http://127.0.0.1:8000/api/v1/health`

### Frontend (React + Vite)
```powershell
cd frontend
npm install
npm run dev
```
- Dashboard URL: `http://127.0.0.1:5173` (Vite proxies `/api/*` requests to `http://127.0.0.1:8000`).

---

## 4. Production Deployment Guide

1. **Build the Frontend Static Bundle:**
   ```powershell
   cd frontend
   npm ci
   npm run build
   ```
   Serve `frontend/dist/` behind Nginx, Caddy, or a CDN, proxying `/api/` and `/docs` to Uvicorn/Gunicorn.
2. **Run Backend API Server:**
   - Set `APP_ENV=production`, a strong `SECRET_KEY`, `AUTH_REQUIRED=true`, and your managed PostgreSQL `DATABASE_URL`.
   - Start FastAPI with a single Watchdog scheduler worker or externalize Watchdog scheduling if scaling horizontally:
     ```bash
     uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1
     ```
3. **Verify Startup & Migrations:**
   - Run `alembic upgrade head` in your release step.
   - Probe `/api/v1/health` and confirm `"status": "ok"` and `"database": {"connected": true}`.

---

## 5. Testing & End-to-End Verification

Run the automated backend test suite (functional, integration, security, reliability, and 12-step MLOps demonstration tests):

```powershell
cd backend
.\.venv\Scripts\python.exe -m pytest -v
```

Build-verify the frontend:
```powershell
cd frontend
npm run build
```

---

## 6. End-to-End Demonstration Workflow

1. **Register / Sign In** via the top header Auth modal (`/api/v1/auth/register` or `/login`).
2. **Datasets:** Upload a CSV, inspect rows/missing values/duplicates/outliers, validate & select the target column (`classification` or `regression`), and run leakage-free preprocessing & splitting.
3. **Model Training Studio (`Quick AutoML` & `Advanced`):** Use one-click AutoML to train & compare multiple Scikit-learn models automatically, or customize splits, hyperparameters, CV folds, and sampling; inspect confusion matrices, ROC-AUC/RMSE, and SHAP/feature importance.
4. **Import Existing Model:** Upload trusted `.joblib` Scikit-learn pipelines/bundles with `SafeJoblibUnpickler` security checks, SHA-256 checksums, schema verification, and smoke-test prediction validation into the unified Model Registry.
5. **Deployments & Predictions:** Deploy trained or imported `ModelVersion` artifacts to production, submit single/batch inference requests, and audit **Unexpected Data Events** (schema violations, PSI/KS/Chi-square drift, `IsolationForest` anomalies, low probability confidence).
6. **Drift Monitoring:** Ingest incoming CSV batches (or use clearly labeled demonstration tools) and inspect Evidently + PSI + KS/Chi-square feature distributions.
7. **Cloud Watchdog:** Set a short interval (e.g., `15s`) and click **Run Check Now** to observe automated drift checks, retraining triggers, and incident creation.
8. **Performance Monitoring:** Attach actual target labels (`POST /api/v1/predictions/{id}/feedback` or labeled incoming batch upload) and inspect baseline vs. live metric degradation.
9. **Retraining & Champion–Challenger:** Trigger retraining (or let Watchdog trigger it) to train a Challenger, compare against the Champion, verify automated promotion or rejection, and inspect rollback controls.
10. **Alerts, Health Score & Reports:** Inspect transparent 4-factor health scores on **Command Center**, resolve incidents on **Incident Center**, and download PDF audit reports or CSV exports on **Reports**.
