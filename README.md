# AnomaLens 3.0

**Multi-level anomaly detection for e-commerce data, with LLM-generated explanations.**

AnomaLens finds unusual orders, sellers and time periods in online-store data and explains each finding in plain language. It combines classical statistics, tree-based outlier detection, a variational autoencoder and graph analysis into one pipeline, served through a FastAPI backend and a React dashboard.

The system is built and evaluated on the public [Olist Brazilian E-Commerce dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) (~100k orders, 9 related tables).

## How it works

Detection runs on three levels. Each level has its own detectors; their scores are combined into a level score, and the level scores into a final weighted score.

| Level | Detectors | What it catches |
|---|---|---|
| **Transaction** | Variational autoencoder (PyTorch), category price outlier (z-score per category) | Orders whose price, freight cost or weight do not fit the rest of the data |
| **Behavior** | Graph detector (NetworkX: seller–customer–category graph), seller pricing behavior, seller category mix | Sellers with unusual reach, volatile pricing or an atypical product mix |
| **Time series** | Seasonal deviation, cumulative sum (CUSUM) drift | Sudden spikes and gradual drifts in daily activity |

```
            ┌──────────── Transaction level (weight 0.4) ────────────┐
order data ─┼──────────── Behavior level    (weight 0.3) ────────────┼─► final score ─► anomaly record ─► LLM explanation
            └──────────── Time-series level (weight 0.3) ────────────┘
```

All detectors share one interface (`AnomalyDetector`) and are created through a factory from `backend/config/config.yaml`, so weights, thresholds and detector sets can be changed without touching code. Standalone detectors (statistical z-score, Isolation Forest, plain autoencoder) can also be trained and run on their own.

**Explainability.** For each anomaly the backend can compute SHAP feature attributions (for the autoencoder) and ask a local LLM through [Ollama](https://ollama.com) to turn the detector output and feature values into a short human-readable explanation.

**Long-running jobs.** Training and detection run as background tasks with progress tracking, so the API and UI stay responsive.

## Features

- Train and run each detector separately or the whole multi-level pipeline
- Configurable weights and thresholds for every level
- Anomaly records with scores, detector details and SHAP values, stored in the database
- LLM explanation for any anomaly on demand
- Dashboard for orders, customers, sellers, products, reviews and geolocation
- Model monitoring and background task management

## Tech stack

- **ML:** PyTorch, scikit-learn, NetworkX, SHAP, pandas
- **Backend:** Python, FastAPI, SQLAlchemy, Pydantic
- **Frontend:** React 19, TypeScript, Vite, Ant Design, Recharts
- **LLM:** Ollama (local models)

## Project structure

```
backend/
  main.py                 FastAPI app
  api/                    REST endpoints (anomalies, multilevel, orders, tasks, ...)
  ml_service/
    detector.py           base detectors: statistical, Isolation Forest, autoencoder
    vae_detector.py       variational autoencoder detector
    transaction_detectors.py
    behavior_detectors.py
    graph_detector.py
    time_series_detectors.py
    multilevel_detector.py   combines the three levels
    llm_explainer.py      explanations through Ollama
  config/config.yaml      detector and threshold configuration
  scripts/load_data.py    loads the Olist CSV files into the database
frontend2/                React dashboard (current)
data/                     Olist dataset (CSV)
```

## Running locally

Requirements: Python 3.10+, Node.js 18+, and optionally Ollama for explanations.

```bash
# backend
python -m venv .venv && source .venv/bin/activate
pip install -r backend/requirements.txt
echo 'DATABASE_URL="sqlite:///./database.db"' > .env
python -m backend.scripts.load_data          # import the Olist CSV files
uvicorn backend.main:app --reload            # API at http://localhost:8000/docs

# frontend
cd frontend2
npm install
npm run dev                                  # UI at http://localhost:5173
```

For LLM explanations, start Ollama and pull a model, for example `ollama pull qwen3`.

## Related

- [testSim](https://github.com/AlexandrLm/testSim) — an online-store simulator I built to generate normal and anomalous user activity for testing the detectors.
