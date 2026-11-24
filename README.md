# CardioInsight AI v2.0 — Clinical Cardiovascular Intelligence & AI Agent

CardioInsight AI is a full-stack clinical cardiovascular risk analytics platform built around the 918-patient UCI Heart Disease dataset, updated to **scikit-learn 1.8.0** using the leakage-free validation pipeline from `CardioInsight_Ford_Validation.ipynb`.

## Key Upgrades in v2.0

- **Validated ML Pipelines (`sklearn 1.8.0`):**
  - Treats `RestingBP == 0` (1 row) and `Cholesterol == 0` (172 rows) as missing (`np.nan`), learned strictly inside the training fold with `SimpleImputer(strategy="mean")`, `StandardScaler()`, and `OneHotEncoder(drop="first")`.
  - **SVM (RBF, CV Winner):** `85.97%` 5-fold CV accuracy (`86.96%` held-out test, `0.9375` ROC-AUC).
  - **Logistic Regression:** `85.15%` 5-fold CV accuracy (`88.59%` held-out test, `89.86%` F1, `0.9338` ROC-AUC).
- **Explainable AI & What-If Automation:**
  - Batched local perturbation feature sensitivity for SVM + exact additive log-odds for Logistic Regression.
  - One-click **What-If Intervention Simulator** computing risk reductions across blood pressure, cholesterol, glucose, ST depression, and max heart rate targets.
- **Batch Clinical CSV Screening:**
  - Upload CSV files or paste patient cohorts (up to 2,000 rows) for simultaneous SVM + LR scoring, zero-imputation flagging, and CSV export.
- **1-on-1 CardioAgent AI (Pure LLM):**
  - Context-aware interactive agent grounded in live patient vitals, dual-model scores, XAI drivers, and What-If levers. Supports **Google Gemini** (`GEMINI_API_KEY`, `gemini-4-hydrogen` via Interactions API) and **OpenAI** (`OPENAI_API_KEY`).

## Running Locally

```bash
pip install -r requirements.txt
python train_heart.py   # Optional: artifacts are pre-generated
python app.py           # http://127.0.0.1:5002
```

## Deployment & Uptime

- **Render:** Configured via `render.yaml` (`gunicorn app:app --bind 0.0.0.0:$PORT`) with `healthCheckPath: /health`.
- **Vercel:** Configured via `vercel.json` + `api/index.py` with `/api/ping` cron keep-alive.
- **GitHub Actions Uptime:** `.github/workflows/uptime.yml` pings `/health` every 10 minutes (`CARDIOINSIGHT_HEALTH_URL` secret or default Render URL).

## Environment Variables

See `.env.example`:
- `GEMINI_API_KEY` (recommended, uses `gemini-4-hydrogen`)
- `OPENAI_API_KEY` (optional alternative)
- `LLM_PROVIDER` (`gemini` or `openai`)

> **Disclaimer:** Educational and research analytics tool only. Not an FDA/CE-cleared medical device.
