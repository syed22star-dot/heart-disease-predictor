# CardioInsight AI v3.0 — Clinical Cardiovascular Intelligence, A/B Suite & AI Agent

CardioInsight AI v3.0 is a modular senior-level clinical ML analytics platform built on the 918-patient UCI Heart Disease dataset (`scikit-learn 1.8.0`), pairing non-medical user accessibility with statistical hypothesis testing and leakage-free feature engineering.

## Architecture & Package Layout

```text
Heart/
├── app.py                     # Clean Flask controller routes
├── train_heart.py             # Leakage-free training, scaling ablation, A/B & DCA telemetry
├── core/
│   ├── features.py            # HeartClinicalFeatureEngineer (8 biomarkers + missingness flags)
│   ├── research_stats.py      # McNemar's test, 1000-sample paired bootstrap, ECE/Brier, DCA
│   ├── ml_service.py          # Multi-model inference, XAI perturbations, What-If, Batch screening
│   ├── agent_service.py       # Autonomous 2-pass CardioCoach AI driving live UI tools
│   └── llm_client.py          # Resilient Gemini (4 Hydrogen -> 3.5 Flash Lite) / OpenAI client
└── tests/
    └── test_heart_app.py      # Pytest integration suite
```

## Key ML & Statistical Upgrades in v3.0

- **Domain Feature Extraction (`HeartClinicalFeatureEngineer`):**
  - Captures explicit `Missing_Cholesterol` (`172` rows) & `Missing_RestingBP` (`1` row) before training-fold imputation.
  - Computes 6 clinical physiology indicators inside every CV fold: `HR_Reserve_Pct`, `Rate_Pressure_Product`, `Age_Oldpeak_Interaction`, `BP_Chol_Risk_Index`, `High_Oldpeak_Flag`, and `Exercise_Stress_Score`.
- **Scaling Ablation (`5-Fold StratifiedKFold`):**
  - Compares `StandardScaler`, `RobustScaler`, and `PowerTransformer(method="yeo-johnson")` across raw (11) vs engineered (19) features; Yeo-Johnson boosts SVM CV accuracy from `85.97%` to `86.38%` (`89.13%` test, `0.9425` AUC).
- **Hybrid Stacked Ensemble Champion:**
  - Blends Engineered SVM + Engineered LogReg + Calibrated Gradient Boosting to achieve **`90.22%` held-out accuracy**, **`0.9446` ROC-AUC**, and **`0.0814` Brier Score** (`95.6%` bootstrap Brier win rate over Baseline SVM).
- **Autonomous AI Concierge (`CardioCoach AI`):**
  - Proactive 3-second hesitation support for everyday users and 2-pass LLM automation (`/api/agent/chat`) executing vitals population, What-If targets, threshold sweeps, and live A/B comparisons on screen.

## Running Locally & Tests

```bash
pip install -r requirements.txt
pytest tests/test_heart_app.py -v
python app.py   # http://127.0.0.1:5002
```

## Environment Variables

Configure via `.env` locally (never committed) or Render/Vercel env vars (see `.env.example`):
- `GEMINI_API_KEY` (uses `GEMINI_MODEL=gemini-4-hydrogen` with automatic `GEMINI_FALLBACK_MODELS`)
- `OPENAI_API_KEY` (optional alternative)

> **Disclaimer:** Educational and research analytics tool only. Not an FDA/CE-cleared medical device.
