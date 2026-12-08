# HeartScore — Clinical Cardiovascular Intelligence, A/B Suite & AI Agent

**Live App:** [https://heartscore.onrender.com/](https://heartscore.onrender.com/)

**HeartScore** is a modular clinical ML analytics platform built on the **918-patient UCI Heart Disease dataset** (`734` train / `184` held-out test, `scikit-learn 1.8.0`), pairing plain-English heart risk screening (Heart Strain Age, brisk-walking pulse zone, Care Verdict Pie, and doctor-visit prep) with leakage-free feature engineering and statistical hypothesis testing.

## Architecture & Package Layout

```text
Heart/
├── app.py                     # Flask controller routes (/health, /api/predict, /api/ab-compare, /api/action-plan, ...)
├── train_heart.py             # Leakage-free training, scaling ablation, 8-model CV ranking, A/B & DCA telemetry
├── core/
│   ├── features.py            # HeartClinicalFeatureEngineer (6 clinical ratios + 2 missingness flags)
│   ├── research_stats.py      # McNemar's test, 1000-sample paired bootstrap, ECE/Brier, DCA
│   ├── ml_service.py          # Multi-model inference, XAI perturbations, What-If, Batch screening
│   ├── agent_service.py       # Autonomous 2-pass Heart Guide Copilot driving live UI tools
│   └── llm_client.py          # Resilient Gemini (3.5 Flash Lite fallback chain) / OpenAI client
└── tests/
    └── test_heart_app.py      # Pytest integration suite
```

## Key ML & Statistical Highlights

- **Leakage-Free Domain Feature Extraction (`HeartClinicalFeatureEngineer`):**
  - Captures explicit `Missing_Cholesterol` (`172` rows) & `Missing_RestingBP` (`1` row) before training-fold imputation.
  - Computes 6 clinical physiology indicators inside every CV fold: `HR_Reserve_Pct`, `Rate_Pressure_Product`, `Age_Oldpeak_Interaction`, `BP_Chol_Risk_Index`, `High_Oldpeak_Flag`, and `Exercise_Stress_Score`.
- **Anti-Leakage Champion Selection (`5-Fold StratifiedKFold` on `n = 734`):**
  - All scaling and model selection occur strictly on training folds before evaluating the untouched `n = 184` holdout split once.
  - Compares `StandardScaler`, `RobustScaler`, and `PowerTransformer(method="yeo-johnson")` across raw (11) vs engineered (19) features; Yeo-Johnson lifts SVM CV accuracy from `85.97%` to `86.38%` (`89.13%` held-out test, `0.9425` AUC).
- **CV-Selected Champion (`eng_et` — Engineered Calibrated ExtraTrees):**
  - **`0.9330` 5-Fold CV ROC-AUC** (`86.10%` ± `3.93%` CV Accuracy) and **`88.59%` held-out test accuracy** (95% Wilson CI `[83.18%, 92.41%]`), `0.9327` test ROC-AUC, `0.9372` PR-AUC, `0.900` F1, `0.0518` ECE, and `0.0950` Brier Score.
  - *Challengers logged without post-hoc test re-selection:* `ensemble` (Hybrid Stacked SVM+LR+GB) scored `85.97%` CV Accuracy / `0.9310` CV AUC (`90.22%` unranked held-out test, `0.9446` test AUC); `eng_svm` scored `86.38%` CV Accuracy / `0.9242` CV AUC (`89.13%` test).
- **Autonomous AI Concierge (`Heart Guide` Copilot):**
  - Docked side-by-side AI panel & 2-pass LLM automation (`/api/agent/chat`) executing vitals population, Action Plan / Heart Strain Age generation, What-If targets, threshold sweeps, and live A/B comparisons on screen.

## Running Locally & Tests

```bash
pip install -r requirements.txt
pytest tests/test_heart_app.py -v
python app.py   # http://127.0.0.1:5002
```

## Environment Variables

Configure via `.env` locally (never committed) or Render env vars (see `.env.example`):
- `GEMINI_API_KEY` (uses `gemini-3.5-flash-lite` with automatic fallback chain)
- `OPENAI_API_KEY` (optional alternative)

> **Disclaimer:** Educational and research analytics tool only (`n = 918` retrospective UCI cohort). Not an FDA/CE-cleared medical device.
