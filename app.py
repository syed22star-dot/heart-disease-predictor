"""
app.py
------
Production Flask backend for CardioInsight AI v2.
Features:
  - Dual validated sklearn 1.8.0 pipelines:
      * Primary CV Winner: SVM (RBF) with training-fold mean imputation for 0 BP/Cholesterol (85.97% CV / 86.96% Test / 0.9375 AUC)
      * Secondary Linear Model: Logistic Regression (85.15% CV / 88.59% Test / 0.9338 AUC)
  - Real-time local XAI (batched occlusion sensitivity for SVM + exact log-odds for Logistic Regression)
  - Automated counterfactual "What-If" intervention simulator
  - Automated batch CSV clinical cohort screening & downloadable CSV reporting
  - Interactive 1-on-1 Pure LLM CardioAgent AI (Gemini Interactions API / OpenAI Chat Completions)
  - Ready for Render (Gunicorn), Vercel (@vercel/python), and automated uptime monitoring (/health, /api/ping)
"""

import io
import json
import os
import random
import time
import warnings
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import requests
import sklearn
from dotenv import load_dotenv
from flask import Flask, Response, jsonify, render_template, request
from flask_cors import CORS

warnings.filterwarnings("ignore", category=UserWarning)

HEART_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(HEART_DIR, ".env"))

APP_START_TIME = time.time()

app = Flask(__name__, template_folder="templates")
CORS(app)

CSV_PATH = os.path.join(HEART_DIR, "heart.csv")
SVM_PATH = os.path.join(HEART_DIR, "svm_heart.pkl")
LR_PATH = os.path.join(HEART_DIR, "logistic_heart.pkl")
METRICS_PATH = os.path.join(HEART_DIR, "heart_metrics.json")

FEATURE_ORDER = [
    "Age",
    "Sex",
    "ChestPainType",
    "RestingBP",
    "Cholesterol",
    "FastingBS",
    "RestingECG",
    "MaxHR",
    "ExerciseAngina",
    "Oldpeak",
    "ST_Slope",
]

FRIENDLY_RAW_NAMES = {
    "Age": "Age",
    "Sex": "Biological Sex",
    "ChestPainType": "Chest Pain Type",
    "RestingBP": "Resting Blood Pressure",
    "Cholesterol": "Serum Cholesterol",
    "FastingBS": "Fasting Blood Sugar > 120",
    "RestingECG": "Resting ECG",
    "MaxHR": "Maximum Exercise HR",
    "ExerciseAngina": "Exercise-Induced Angina",
    "Oldpeak": "ST Depression (Oldpeak)",
    "ST_Slope": "ST Segment Slope",
}

FRIENDLY_TRANSFORMED_NAMES = {
    "Age": "Age",
    "RestingBP": "Resting Blood Pressure",
    "Cholesterol": "Serum Cholesterol",
    "FastingBS": "Fasting Blood Sugar > 120",
    "MaxHR": "Maximum Heart Rate",
    "Oldpeak": "ST Depression (Oldpeak)",
    "Sex_M": "Male Sex",
    "ChestPainType_ATA": "Atypical Angina (ATA)",
    "ChestPainType_NAP": "Non-Anginal Pain (NAP)",
    "ChestPainType_TA": "Typical Angina (TA)",
    "RestingECG_Normal": "Normal Resting ECG",
    "RestingECG_ST": "ST-T Wave Abnormality",
    "ExerciseAngina_Y": "Exercise-Induced Angina",
    "ST_Slope_Flat": "Flat ST Slope",
    "ST_Slope_Up": "Upsloping ST Slope",
}

# Load ML assets once at startup
svm_pipe = None
lr_pipe = None
metrics_cache = {}
df_raw = None

try:
    svm_pipe = joblib.load(SVM_PATH)
    lr_pipe = joblib.load(LR_PATH)
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        metrics_cache = json.load(f)
    print(f"Loaded SVM & Logistic Regression pipelines (sklearn {sklearn.__version__}).")
except Exception as exc:
    print(f"Error loading Heart ML assets: {exc}")

try:
    df_raw = pd.read_csv(CSV_PATH)
    print(f"Loaded heart.csv: {len(df_raw)} records.")
except Exception as exc:
    print(f"Error loading heart.csv: {exc}")


# ---------------------------------------------------------------------------
# Dataset Analytics Cache
# ---------------------------------------------------------------------------

def compute_dataset_stats():
    if df_raw is None:
        return {}

    total = len(df_raw)
    hd_count = int(df_raw["HeartDisease"].sum())
    normal_count = total - hd_count

    df_clean = df_raw.copy()
    zero_bp = int((df_clean["RestingBP"] == 0).sum())
    zero_chol = int((df_clean["Cholesterol"] == 0).sum())
    df_clean[["RestingBP", "Cholesterol"]] = df_clean[["RestingBP", "Cholesterol"]].replace(0, np.nan)

    stats = {
        "summary": {
            "total_patients": total,
            "heart_disease_count": hd_count,
            "normal_count": normal_count,
            "heart_disease_rate": round(float(df_raw["HeartDisease"].mean()) * 100, 2),
            "avg_age": round(float(df_clean["Age"].mean()), 1),
            "avg_cholesterol_raw": round(float(df_raw["Cholesterol"].mean()), 1),
            "avg_cholesterol_clean": round(float(df_clean["Cholesterol"].mean(skipna=True)), 1),
            "avg_resting_bp_clean": round(float(df_clean["RestingBP"].mean(skipna=True)), 1),
            "avg_max_hr": round(float(df_clean["MaxHR"].mean()), 1),
            "zero_bp_records": zero_bp,
            "zero_chol_records": zero_chol,
        }
    }

    age_bins = [0, 39, 49, 59, 69, 120]
    age_labels = ["<40", "40-49", "50-59", "60-69", "70+"]
    df_age = df_raw.copy()
    df_age["AgeGroup"] = pd.cut(df_age["Age"], bins=age_bins, labels=age_labels)
    age_hd = df_age[df_age["HeartDisease"] == 1].groupby("AgeGroup", observed=False).size().to_dict()
    age_norm = df_age[df_age["HeartDisease"] == 0].groupby("AgeGroup", observed=False).size().to_dict()
    stats["age_dist"] = {
        "labels": age_labels,
        "heart_disease": [int(age_hd.get(lbl, 0)) for lbl in age_labels],
        "normal": [int(age_norm.get(lbl, 0)) for lbl in age_labels],
    }

    sex_hd = df_raw[df_raw["HeartDisease"] == 1].groupby("Sex").size().to_dict()
    sex_norm = df_raw[df_raw["HeartDisease"] == 0].groupby("Sex").size().to_dict()
    stats["sex_dist"] = {
        "labels": ["Male", "Female"],
        "heart_disease": [int(sex_hd.get("M", 0)), int(sex_hd.get("F", 0))],
        "normal": [int(sex_norm.get("M", 0)), int(sex_norm.get("F", 0))],
    }

    cp_types = ["ASY", "ATA", "NAP", "TA"]
    cp_hd = df_raw[df_raw["HeartDisease"] == 1].groupby("ChestPainType").size().to_dict()
    cp_norm = df_raw[df_raw["HeartDisease"] == 0].groupby("ChestPainType").size().to_dict()
    stats["cp_dist"] = {
        "labels": ["Asymptomatic (ASY)", "Atypical Angina (ATA)", "Non-Anginal (NAP)", "Typical Angina (TA)"],
        "heart_disease": [int(cp_hd.get(t, 0)) for t in cp_types],
        "normal": [int(cp_norm.get(t, 0)) for t in cp_types],
    }

    slope_types = ["Up", "Flat", "Down"]
    slope_hd = df_raw[df_raw["HeartDisease"] == 1].groupby("ST_Slope").size().to_dict()
    slope_norm = df_raw[df_raw["HeartDisease"] == 0].groupby("ST_Slope").size().to_dict()
    stats["slope_dist"] = {
        "labels": ["Upsloping (Up)", "Flat", "Downsloping (Down)"],
        "heart_disease": [int(slope_hd.get(t, 0)) for t in slope_types],
        "normal": [int(slope_norm.get(t, 0)) for t in slope_types],
    }

    # Compute correlations on cleaned dataset (with 0 cholesterol/BP replaced by mean)
    df_corr = df_clean.copy()
    df_corr["RestingBP"] = df_corr["RestingBP"].fillna(df_corr["RestingBP"].mean())
    df_corr["Cholesterol"] = df_corr["Cholesterol"].fillna(df_corr["Cholesterol"].mean())
    df_enc = pd.DataFrame(
        {
            "Age": df_corr["Age"],
            "RestingBP": df_corr["RestingBP"],
            "Cholesterol": df_corr["Cholesterol"],
            "FastingBS": df_corr["FastingBS"],
            "MaxHR": df_corr["MaxHR"],
            "Oldpeak": df_corr["Oldpeak"],
            "Sex_M": (df_corr["Sex"] == "M").astype(int),
            "ChestPainType_ATA": (df_corr["ChestPainType"] == "ATA").astype(int),
            "ChestPainType_NAP": (df_corr["ChestPainType"] == "NAP").astype(int),
            "ChestPainType_TA": (df_corr["ChestPainType"] == "TA").astype(int),
            "RestingECG_Normal": (df_corr["RestingECG"] == "Normal").astype(int),
            "RestingECG_ST": (df_corr["RestingECG"] == "ST").astype(int),
            "ExerciseAngina_Y": (df_corr["ExerciseAngina"] == "Y").astype(int),
            "ST_Slope_Flat": (df_corr["ST_Slope"] == "Flat").astype(int),
            "ST_Slope_Up": (df_corr["ST_Slope"] == "Up").astype(int),
            "HeartDisease": df_corr["HeartDisease"],
        }
    )

    corrs = df_enc.corr()["HeartDisease"].drop("HeartDisease")
    corrs_sorted = corrs.abs().sort_values(ascending=False)
    corrs_vals = corrs[corrs_sorted.index]

    stats["correlations"] = {
        "features": [FRIENDLY_TRANSFORMED_NAMES.get(f, f) for f in corrs_vals.index],
        "values": [round(float(v), 3) for v in corrs_vals.values],
    }

    return stats


stats_cache = compute_dataset_stats()


# ---------------------------------------------------------------------------
# Inference, Explainability & What-If Simulation Helpers
# ---------------------------------------------------------------------------

def _safe_float(val, default):
    if val is None or val == "" or (isinstance(val, float) and np.isnan(val)):
        return float(default)
    return float(val)


def normalize_patient_payload(data):
    """Sanitize a single patient payload and flag 0-valued RestingBP/Cholesterol for mean imputation."""
    age = _safe_float(data.get("Age"), 50)
    sex = str(data.get("Sex", "M")).strip().upper()
    if sex not in ("M", "F"):
        sex = "M"

    cp = str(data.get("ChestPainType", "ASY")).strip().upper()
    if cp not in ("ASY", "ATA", "NAP", "TA"):
        cp = "ASY"

    raw_bp = data.get("RestingBP", 130)
    bp_val = np.nan if raw_bp is None or str(raw_bp).strip() == "" or float(raw_bp) <= 0 else float(raw_bp)

    raw_chol = data.get("Cholesterol", 240)
    chol_val = np.nan if raw_chol is None or str(raw_chol).strip() == "" or float(raw_chol) <= 0 else float(raw_chol)

    fbs = 1 if int(_safe_float(data.get("FastingBS"), 0)) == 1 else 0

    ecg = str(data.get("RestingECG", "Normal")).strip()
    if ecg not in ("Normal", "ST", "LVH"):
        ecg = "Normal"

    max_hr = _safe_float(data.get("MaxHR"), 140)
    ex_angina = str(data.get("ExerciseAngina", "N")).strip().upper()
    if ex_angina not in ("Y", "N"):
        ex_angina = "N"

    oldpeak = _safe_float(data.get("Oldpeak"), 0.0)
    st_slope = str(data.get("ST_Slope", "Flat")).strip()
    if st_slope not in ("Up", "Flat", "Down"):
        st_slope = "Flat"

    imputed_fields = []
    if np.isnan(bp_val):
        imputed_fields.append("RestingBP")
    if np.isnan(chol_val):
        imputed_fields.append("Cholesterol")

    clean_dict = {
        "Age": age,
        "Sex": sex,
        "ChestPainType": cp,
        "RestingBP": bp_val,
        "Cholesterol": chol_val,
        "FastingBS": fbs,
        "RestingECG": ecg,
        "MaxHR": max_hr,
        "ExerciseAngina": ex_angina,
        "Oldpeak": oldpeak,
        "ST_Slope": st_slope,
    }

    warnings_list = []
    if imputed_fields:
        means = metrics_cache.get("dataset", {}).get("imputed_train_means", {})
        details = ", ".join(f"{f} -> {means.get(f, 'mean')}" for f in imputed_fields)
        warnings_list.append(f"Zero/missing vitals imputed with training-fold mean ({details}).")
    if age < 28 or age > 77:
        warnings_list.append(
            f"Age {int(age)} is outside the UCI training cohort range (28-77 yrs); interpret with caution."
        )

    return clean_dict, imputed_fields, warnings_list


def classify_risk(prob_float):
    if prob_float < 0.35:
        return (
            "Low",
            "teal",
            "Clinical indicators align with a lower cardiovascular risk profile. Maintain balanced nutrition, regular aerobic activity, and routine preventive checkups.",
        )
    if prob_float < 0.70:
        return (
            "Moderate",
            "amber",
            "Markers indicate a moderate cardiovascular risk signature. Consider scheduling a physician review to monitor blood pressure, lipids, and stress ECG response.",
        )
    return (
        "High",
        "rose",
        "Parameters reflect an elevated cardiovascular risk signature. Please consult a qualified physician or cardiologist promptly for formal clinical evaluation.",
    )


def compute_lr_impacts(df_patient):
    """Exact additive log-odds feature contributions from the Logistic Regression pipeline."""
    pre = lr_pipe.named_steps["preprocess"]
    lr_model = lr_pipe.named_steps["model"]
    num_cols = ["Age", "RestingBP", "Cholesterol", "FastingBS", "MaxHR", "Oldpeak"]
    cat_cols = ["Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"]

    ohe = pre.named_transformers_["categorical"]
    feat_names = num_cols + list(ohe.get_feature_names_out(cat_cols))

    X_trans = pre.transform(df_patient)[0]
    coefs = lr_model.coef_[0]
    contribs = X_trans * coefs

    # Reconstruct raw imputed values for display
    imputed_means = metrics_cache.get("dataset", {}).get("imputed_train_means", {})
    row = df_patient.iloc[0]

    impacts = []
    for i, feat in enumerate(feat_names):
        val_trans = float(X_trans[i])
        cont = float(contribs[i])
        if feat in cat_cols or "_" in feat:
            # One-hot feature: skip inactive 0 dummies to keep explanation focused
            if val_trans == 0.0:
                continue
            raw_display = 1.0
        else:
            raw_val = row[feat]
            raw_display = float(imputed_means.get(feat, 0.0)) if pd.isna(raw_val) else float(raw_val)

        impacts.append(
            {
                "feature": feat,
                "friendly_name": FRIENDLY_TRANSFORMED_NAMES.get(feat, feat),
                "raw_value": round(raw_display, 2),
                "contribution": round(cont, 4),
                "unit_label": "log-odds",
                "direction": "increase" if cont > 0 else "decrease",
                "importance": round(abs(cont), 4),
            }
        )

    impacts.sort(key=lambda x: x["importance"], reverse=True)
    return impacts


def compute_svm_impacts(clean_dict, svm_prob):
    """
    Exact local perturbation sensitivity for the SVM pipeline across all 11 clinical inputs.
    Evaluates all 11 counterfactual single-feature baselines in one batched predict_proba call.
    """
    means = metrics_cache.get("dataset", {}).get("imputed_train_means", {})
    neutral_baseline = {
        "Age": means.get("Age", 53.85),
        "RestingBP": means.get("RestingBP", 132.87),
        "Cholesterol": means.get("Cholesterol", 246.56),
        "FastingBS": 0,
        "MaxHR": means.get("MaxHR", 136.38),
        "Oldpeak": means.get("Oldpeak", 0.87),
        "Sex": "F",
        "ChestPainType": "ATA",
        "RestingECG": "Normal",
        "ExerciseAngina": "N",
        "ST_Slope": "Up",
    }

    perturbed_rows = []
    for feat in FEATURE_ORDER:
        mod = clean_dict.copy()
        mod[feat] = neutral_baseline[feat]
        perturbed_rows.append(mod)

    perturbed_df = pd.DataFrame(perturbed_rows)[FEATURE_ORDER]
    base_probs = svm_pipe.predict_proba(perturbed_df)[:, 1]

    impacts = []
    for idx, feat in enumerate(FEATURE_ORDER):
        delta_pct = float(svm_prob - base_probs[idx]) * 100.0
        raw_val = clean_dict[feat]
        if isinstance(raw_val, float) and np.isnan(raw_val):
            display_val = f"{means.get(feat, 'Mean')} (imputed)"
        else:
            display_val = raw_val

        impacts.append(
            {
                "feature": feat,
                "friendly_name": FRIENDLY_RAW_NAMES.get(feat, feat),
                "raw_value": display_val,
                "contribution": round(delta_pct, 2),
                "unit_label": "% risk delta",
                "direction": "increase" if delta_pct > 0 else "decrease",
                "importance": round(abs(delta_pct), 2),
            }
        )

    impacts.sort(key=lambda x: x["importance"], reverse=True)
    return impacts


def run_prediction(data, selected_model="svm"):
    clean_dict, imputed_fields, warnings_list = normalize_patient_payload(data)
    df_patient = pd.DataFrame([clean_dict])[FEATURE_ORDER]

    svm_prob = float(svm_pipe.predict_proba(df_patient)[0][1])
    lr_prob = float(lr_pipe.predict_proba(df_patient)[0][1])

    selected_model = str(selected_model or "svm").lower()
    if selected_model not in ("svm", "logistic"):
        selected_model = "svm"

    primary_prob = svm_prob if selected_model == "svm" else lr_prob
    risk_level, risk_color, risk_desc = classify_risk(primary_prob)

    svm_impacts = compute_svm_impacts(clean_dict, svm_prob)
    lr_impacts = compute_lr_impacts(df_patient)
    active_impacts = svm_impacts if selected_model == "svm" else lr_impacts

    svm_pred = int(svm_prob >= 0.5)
    lr_pred = int(lr_prob >= 0.5)

    # Display sanitized values (including imputed numeric values)
    means = metrics_cache.get("dataset", {}).get("imputed_train_means", {})
    resolved_inputs = {
        k: (means.get(k, None) if isinstance(v, float) and np.isnan(v) else v)
        for k, v in clean_dict.items()
    }

    return {
        "active_model": selected_model,
        "active_model_label": "SVM (RBF · CV Winner)" if selected_model == "svm" else "Logistic Regression (Linear)",
        "probability": round(primary_prob * 100, 1),
        "prediction": int(primary_prob >= 0.5),
        "risk_level": risk_level,
        "risk_color": risk_color,
        "risk_description": risk_desc,
        "feature_impacts": active_impacts,
        "lr_impacts": lr_impacts,
        "svm_impacts": svm_impacts,
        "comparison": {
            "svm": {
                "probability": round(svm_prob * 100, 1),
                "prediction": svm_pred,
                "risk_level": classify_risk(svm_prob)[0],
                "cv_accuracy": 85.97,
                "test_accuracy": 86.96,
            },
            "logistic": {
                "probability": round(lr_prob * 100, 1),
                "prediction": lr_pred,
                "risk_level": classify_risk(lr_prob)[0],
                "cv_accuracy": 85.15,
                "test_accuracy": 88.59,
            },
            "agree": svm_pred == lr_pred,
            "probability_gap": round(abs(svm_prob - lr_prob) * 100, 1),
        },
        "imputed_fields": imputed_fields,
        "warnings": warnings_list,
        "resolved_inputs": resolved_inputs,
    }


def compute_whatif_scenarios(data, selected_model="svm"):
    clean_dict, _, _ = normalize_patient_payload(data)
    means = metrics_cache.get("dataset", {}).get("imputed_train_means", {})
    curr_bp = means["RestingBP"] if np.isnan(clean_dict["RestingBP"]) else clean_dict["RestingBP"]
    curr_chol = means["Cholesterol"] if np.isnan(clean_dict["Cholesterol"]) else clean_dict["Cholesterol"]
    curr_maxhr = clean_dict["MaxHR"]
    curr_oldpeak = clean_dict["Oldpeak"]
    curr_fbs = clean_dict["FastingBS"]

    scenarios = []
    if curr_bp > 120:
        s = clean_dict.copy()
        s["RestingBP"] = 118.0
        scenarios.append(("bp_optimal", "Lower Resting BP to 118 mmHg", {"RestingBP": 118}, s))
    if curr_chol > 200 or np.isnan(clean_dict["Cholesterol"]):
        s = clean_dict.copy()
        s["Cholesterol"] = 185.0
        scenarios.append(("chol_optimal", "Optimize Cholesterol to 185 mg/dl", {"Cholesterol": 185}, s))
    if curr_maxhr < 170:
        target_hr = min(185, round(curr_maxhr + 15))
        s = clean_dict.copy()
        s["MaxHR"] = float(target_hr)
        scenarios.append(("maxhr_boost", f"Improve Peak Exercise HR to {target_hr} bpm", {"MaxHR": target_hr}, s))
    if curr_fbs == 1:
        s = clean_dict.copy()
        s["FastingBS"] = 0
        scenarios.append(("fbs_normal", "Normalize Fasting Blood Sugar (<=120)", {"FastingBS": 0}, s))
    if curr_oldpeak > 0.3:
        s = clean_dict.copy()
        s["Oldpeak"] = 0.0
        scenarios.append(("oldpeak_zero", "Resolve Exercise ST Depression (0.0)", {"Oldpeak": 0.0}, s))

    # Combined optimal lifestyle target
    combo = clean_dict.copy()
    combo["RestingBP"] = min(curr_bp, 118.0)
    combo["Cholesterol"] = min(curr_chol, 185.0)
    combo["FastingBS"] = 0
    combo["Oldpeak"] = min(curr_oldpeak, 0.2)
    combo["MaxHR"] = max(curr_maxhr, min(180.0, curr_maxhr + 15.0))
    scenarios.append(
        (
            "combined_target",
            "Combined Optimal Cardiovascular Targets",
            {
                "RestingBP": round(combo["RestingBP"]),
                "Cholesterol": round(combo["Cholesterol"]),
                "FastingBS": 0,
                "Oldpeak": round(combo["Oldpeak"], 1),
                "MaxHR": round(combo["MaxHR"]),
            },
            combo,
        )
    )

    base_df = pd.DataFrame([clean_dict])[FEATURE_ORDER]
    pipe = svm_pipe if str(selected_model).lower() != "logistic" else lr_pipe
    base_prob = float(pipe.predict_proba(base_df)[0][1]) * 100.0

    mod_df = pd.DataFrame([item[3] for item in scenarios])[FEATURE_ORDER]
    mod_probs = pipe.predict_proba(mod_df)[:, 1] * 100.0

    results = []
    for idx, (sid, label, patch, _) in enumerate(scenarios):
        after = float(mod_probs[idx])
        results.append(
            {
                "id": sid,
                "label": label,
                "patch": patch,
                "before_prob": round(base_prob, 1),
                "after_prob": round(after, 1),
                "delta_pct": round(after - base_prob, 1),
            }
        )

    results.sort(key=lambda r: r["delta_pct"])
    return round(base_prob, 1), results


# ---------------------------------------------------------------------------
# Pure LLM 1-on-1 CardioAgent AI Helper
# ---------------------------------------------------------------------------

def _extract_gemini_text(payload):
    if not isinstance(payload, dict):
        return ""
    # Interactions API returns steps[] with type == "model_output"
    steps = payload.get("steps") or []
    texts = []
    for step in steps:
        if step.get("type") == "model_output":
            for part in step.get("content") or []:
                if part.get("type") == "text" and part.get("text"):
                    texts.append(part["text"])
    if texts:
        return "\n".join(texts).strip()
    if payload.get("output_text"):
        return str(payload["output_text"]).strip()
    # Fallback for outputs list if returned by API revision
    for out in payload.get("outputs") or []:
        if isinstance(out, dict) and out.get("text"):
            texts.append(out["text"])
    return "\n".join(texts).strip()


def _format_cardio_system_prompt(patient_context, prediction_snapshot, whatif_summary):
    return (
        "You are CardioAgent AI, the 1-on-1 interactive clinical AI assistant embedded inside CardioInsight AI.\n"
        "Strict Role & Safety Rules:\n"
        "- You are an educational cardiovascular analytics companion trained around the UCI Heart Disease dataset (918 records, ages 28-77) "
        "and the CardioInsight sklearn 1.8.0 pipelines (SVM CV winner: 85.97% CV / 86.96% test / 0.9375 AUC; Logistic Regression: 85.15% CV / 88.59% test / 0.9338 AUC).\n"
        "- NEVER claim to be a doctor or provide a medical diagnosis. Always advise consulting a licensed cardiologist/physician for medical decisions.\n"
        "- Be warm, crisp, structured, and directly reference the user's LIVE numbers below (do not invent vitals!).\n"
        "- When explaining why risk is high/moderate/low, cite the top positive/negative drivers and the what-if levers computed below.\n"
        "- Help guide the user step-by-step through any vital they ask about (RestingECG, ST_Slope, Oldpeak, ChestPainType, MaxHR, BP, Cholesterol).\n\n"
        f"LIVE PATIENT VITALS:\n{json.dumps(patient_context, indent=2)}\n\n"
        f"LIVE ML PREDICTION & XAI DRIVERS:\n{json.dumps(prediction_snapshot, indent=2)}\n\n"
        f"AUTOMATED WHAT-IF SIMULATIONS:\n{json.dumps(whatif_summary, indent=2)}"
    )


def call_llm_provider(provider, api_key, system_prompt, user_message, history, previous_interaction_id=None):
    provider = (provider or "").lower().strip()

    if provider == "gemini":
        model_name = os.environ.get("GEMINI_MODEL", "gemini-4-hydrogen")
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
            "Api-Revision": "2026-05-20",
        }
        url = "https://generativelanguage.googleapis.com/v1/interactions"

        def _post_interaction(input_val, prev_id=None):
            body = {
                "model": model_name,
                "system_instruction": system_prompt,
                "input": input_val,
            }
            if prev_id:
                body["previous_interaction_id"] = prev_id
            return requests.post(url, headers=headers, json=body, timeout=45)

        if previous_interaction_id:
            resp = _post_interaction(user_message, prev_id=previous_interaction_id)
            if resp.status_code in (400, 404):
                # Fallback cleanly if previous interaction expired or server restarted
                previous_interaction_id = None
            elif not resp.ok:
                raise RuntimeError(f"Gemini API error ({resp.status_code}): {resp.text[:400]}")
            else:
                data = resp.json()
                text = _extract_gemini_text(data)
                if not text:
                    raise RuntimeError("Gemini returned an empty response.")
                return text, data.get("id"), model_name

        # Build compact conversational transcript when starting or recovering thread
        if history:
            transcript = "\n".join(
                f"{'User' if m.get('role') == 'user' else 'Assistant'}: {m.get('content', '')}"
                for m in history[-8:]
            )
            full_input = f"Recent conversation:\n{transcript}\n\nUser: {user_message}"
        else:
            full_input = user_message

        resp = _post_interaction(full_input)
        if not resp.ok:
            raise RuntimeError(f"Gemini API error ({resp.status_code}): {resp.text[:400]}")
        data = resp.json()
        text = _extract_gemini_text(data)
        if not text:
            raise RuntimeError("Gemini returned an empty response.")
        return text, data.get("id"), model_name

    if provider == "openai":
        model_name = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        messages = [{"role": "system", "content": system_prompt}]
        for m in (history or [])[-10:]:
            role = "assistant" if m.get("role") == "assistant" else "user"
            messages.append({"role": role, "content": str(m.get("content", ""))})
        messages.append({"role": "user", "content": user_message})

        resp = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            json={"model": model_name, "messages": messages},
            timeout=45,
        )
        if not resp.ok:
            raise RuntimeError(f"OpenAI API error ({resp.status_code}): {resp.text[:400]}")
        data = resp.json()
        text = data["choices"][0]["message"]["content"].strip()
        return text, None, model_name

    raise ValueError(f"Unsupported LLM provider: {provider}")


def resolve_llm_credentials(req_data):
    req_provider = (req_data.get("provider") or os.environ.get("LLM_PROVIDER") or "").lower().strip()
    session_key = (
        request.headers.get("X-LLM-API-Key")
        or req_data.get("api_key")
        or ""
    ).strip()

    env_gemini = os.environ.get("GEMINI_API_KEY", "").strip()
    env_openai = os.environ.get("OPENAI_API_KEY", "").strip()

    if req_provider == "openai":
        key = session_key or env_openai
        return ("openai", key) if key else ("openai", "")
    if req_provider == "gemini":
        key = session_key or env_gemini
        return ("gemini", key) if key else ("gemini", "")

    # Auto-detect when provider omitted
    if session_key:
        guessed = "openai" if session_key.startswith("sk-") else "gemini"
        return guessed, session_key
    if env_gemini:
        return "gemini", env_gemini
    if env_openai:
        return "openai", env_openai
    return "gemini", ""


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/health", methods=["GET"])
@app.route("/api/ping", methods=["GET"])
def health():
    env_gemini = bool(os.environ.get("GEMINI_API_KEY", "").strip())
    env_openai = bool(os.environ.get("OPENAI_API_KEY", "").strip())
    return (
        jsonify(
            {
                "status": "healthy" if svm_pipe is not None and lr_pipe is not None else "degraded",
                "service": "CardioInsight AI",
                "version": "2.0.0",
                "sklearn_version": sklearn.__version__,
                "models_loaded": {
                    "svm": svm_pipe is not None,
                    "logistic_regression": lr_pipe is not None,
                },
                "dataset_records": len(df_raw) if df_raw is not None else 0,
                "llm_agent": {
                    "configured": env_gemini or env_openai,
                    "gemini_configured": env_gemini,
                    "openai_configured": env_openai,
                    "default_gemini_model": os.environ.get("GEMINI_MODEL", "gemini-4-hydrogen"),
                },
                "uptime_seconds": round(time.time() - APP_START_TIME, 1),
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        ),
        200,
    )


@app.route("/robots.txt", methods=["GET"])
def robots_txt():
    base = request.url_root.rstrip("/")
    body = f"User-agent: *\nAllow: /\nSitemap: {base}/sitemap.xml\n"
    return Response(body, mimetype="text/plain")


@app.route("/sitemap.xml", methods=["GET"])
def sitemap_xml():
    base = request.url_root.rstrip("/")
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        "  <url>\n"
        f"    <loc>{base}/</loc>\n"
        f"    <lastmod>{today}</lastmod>\n"
        "    <changefreq>weekly</changefreq>\n"
        "    <priority>1.0</priority>\n"
        "  </url>\n"
        "</urlset>\n"
    )
    return Response(xml, mimetype="application/xml")


@app.route("/api/stats", methods=["GET"])
def get_stats():
    return jsonify(stats_cache)


@app.route("/api/benchmarks", methods=["GET"])
def get_benchmarks():
    return jsonify(metrics_cache)


@app.route("/api/predict", methods=["POST"])
def predict():
    if svm_pipe is None or lr_pipe is None:
        return jsonify({"error": "ML pipelines are not loaded."}), 500
    try:
        data = request.get_json(silent=True) or {}
        selected_model = data.get("model", "svm")
        result = run_prediction(data, selected_model=selected_model)
        return jsonify(result)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/whatif", methods=["POST"])
def whatif():
    if svm_pipe is None or lr_pipe is None:
        return jsonify({"error": "ML pipelines are not loaded."}), 500
    try:
        data = request.get_json(silent=True) or {}
        selected_model = data.get("model", "svm")
        baseline_prob, scenarios = compute_whatif_scenarios(data, selected_model=selected_model)
        return jsonify({"baseline_prob": baseline_prob, "scenarios": scenarios})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/batch", methods=["POST"])
def batch_predict():
    if svm_pipe is None or lr_pipe is None:
        return jsonify({"error": "ML pipelines are not loaded."}), 500
    try:
        df_input = None
        if "file" in request.files:
            file_obj = request.files["file"]
            df_input = pd.read_csv(io.BytesIO(file_obj.read()))
        else:
            payload = request.get_json(silent=True) or {}
            if payload.get("csv_text"):
                df_input = pd.read_csv(io.StringIO(payload["csv_text"]))
            elif isinstance(payload.get("rows"), list):
                df_input = pd.DataFrame(payload["rows"])

        if df_input is None or df_input.empty:
            return jsonify({"error": "Please upload a non-empty CSV file or provide patient rows."}), 400

        df_input.columns = [str(c).strip() for c in df_input.columns]
        missing_cols = [c for c in FEATURE_ORDER if c not in df_input.columns]
        if missing_cols:
            return (
                jsonify(
                    {
                        "error": f"CSV is missing required columns: {', '.join(missing_cols)}",
                        "required_columns": FEATURE_ORDER,
                    }
                ),
                400,
            )

        if len(df_input) > 2000:
            df_input = df_input.head(2000).copy()

        normalized_rows = []
        imputed_counts = 0
        row_imputed_flags = []
        for _, row in df_input.iterrows():
            clean_dict, imp_fields, _ = normalize_patient_payload(row.to_dict())
            normalized_rows.append(clean_dict)
            if imp_fields:
                imputed_counts += 1
            row_imputed_flags.append(", ".join(imp_fields) if imp_fields else "None")

        batch_df = pd.DataFrame(normalized_rows)[FEATURE_ORDER]
        svm_probs = svm_pipe.predict_proba(batch_df)[:, 1] * 100.0
        lr_probs = lr_pipe.predict_proba(batch_df)[:, 1] * 100.0

        results = []
        high_cnt = mod_cnt = low_cnt = agree_cnt = 0

        for idx in range(len(batch_df)):
            sp = round(float(svm_probs[idx]), 1)
            lp = round(float(lr_probs[idx]), 1)
            tier, _, _ = classify_risk(sp / 100.0)
            if tier == "High":
                high_cnt += 1
            elif tier == "Moderate":
                mod_cnt += 1
            else:
                low_cnt += 1

            s_pred = int(sp >= 50.0)
            l_pred = int(lp >= 50.0)
            if s_pred == l_pred:
                agree_cnt += 1

            orig_row = df_input.iloc[idx].to_dict()
            entry = {
                "row_id": idx + 1,
                "Age": int(batch_df.iloc[idx]["Age"]),
                "Sex": batch_df.iloc[idx]["Sex"],
                "ChestPainType": batch_df.iloc[idx]["ChestPainType"],
                "RestingBP": orig_row.get("RestingBP"),
                "Cholesterol": orig_row.get("Cholesterol"),
                "FastingBS": int(batch_df.iloc[idx]["FastingBS"]),
                "RestingECG": batch_df.iloc[idx]["RestingECG"],
                "MaxHR": int(batch_df.iloc[idx]["MaxHR"]),
                "ExerciseAngina": batch_df.iloc[idx]["ExerciseAngina"],
                "Oldpeak": float(batch_df.iloc[idx]["Oldpeak"]),
                "ST_Slope": batch_df.iloc[idx]["ST_Slope"],
                "svm_probability": sp,
                "lr_probability": lp,
                "risk_tier": tier,
                "models_agree": s_pred == l_pred,
                "imputed_fields": row_imputed_flags[idx],
            }
            if "HeartDisease" in orig_row and pd.notna(orig_row["HeartDisease"]):
                entry["actual_label"] = int(orig_row["HeartDisease"])
            results.append(entry)

        export_df = pd.DataFrame(results)
        csv_export = export_df.to_csv(index=False)

        total = len(results)
        return jsonify(
            {
                "summary": {
                    "total_patients": total,
                    "high_risk_count": high_cnt,
                    "moderate_risk_count": mod_cnt,
                    "low_risk_count": low_cnt,
                    "avg_svm_risk": round(float(np.mean(svm_probs)), 1),
                    "avg_lr_risk": round(float(np.mean(lr_probs)), 1),
                    "model_agreement_rate": round((agree_cnt / total) * 100.0, 1),
                    "imputed_rows_count": imputed_counts,
                },
                "rows": results,
                "csv_export": csv_export,
            }
        )
    except Exception as exc:
        return jsonify({"error": f"Batch screening failed: {exc}"}), 400


@app.route("/api/sample", methods=["GET"])
def get_sample():
    if df_raw is None:
        return jsonify([])

    limit = min(max(int(request.args.get("limit", 918)), 1), 918)
    samples = df_raw.head(limit).to_dict(orient="records")

    first_names = [
        "John", "Emily", "Michael", "Sarah", "David", "Jessica", "James", "Sophia",
        "Robert", "Isabella", "William", "Mia", "Joseph", "Olivia", "Daniel", "Charlotte",
        "Matthew", "Amelia", "Andrew", "Harper",
    ]
    last_names = [
        "Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller", "Davis",
        "Rodriguez", "Martinez", "Hernandez", "Lopez", "Gonzalez", "Wilson", "Anderson",
        "Thomas", "Taylor", "Moore", "Jackson", "Martin",
    ]

    for i, s in enumerate(samples):
        rng = random.Random(i)
        s["RecordID"] = f"UCI-{i + 1:04d}"
        s["Name"] = f"{rng.choice(first_names)} {rng.choice(last_names)}"

    return jsonify(samples)


@app.route("/api/agent/chat", methods=["POST"])
def agent_chat():
    data = request.get_json(silent=True) or {}
    message = str(data.get("message", "")).strip()
    if not message:
        return jsonify({"error": "Message cannot be empty."}), 400
    if len(message) > 4000:
        return jsonify({"error": "Message is too long (max 4000 characters)."}), 400

    provider, api_key = resolve_llm_credentials(data)
    if not api_key:
        return (
            jsonify(
                {
                    "setup_required": True,
                    "provider": provider,
                    "error": (
                        "No LLM API key is configured yet. Set GEMINI_API_KEY or OPENAI_API_KEY in your "
                        "Render/Vercel environment variables (or .env), or paste a temporary session key in Agent Settings."
                    ),
                }
            ),
            503,
        )

    patient_data = data.get("patient") or {}
    selected_model = data.get("model", "svm")
    history = data.get("history") or []
    prev_id = data.get("previous_interaction_id")

    prediction_snapshot = {}
    whatif_summary = []
    if svm_pipe is not None and lr_pipe is not None and patient_data:
        try:
            pred = run_prediction(patient_data, selected_model=selected_model)
            prediction_snapshot = {
                "active_model": pred["active_model_label"],
                "probability_pct": pred["probability"],
                "risk_level": pred["risk_level"],
                "comparison": pred["comparison"],
                "top_drivers": pred["feature_impacts"][:6],
                "imputed_fields": pred["imputed_fields"],
                "warnings": pred["warnings"],
            }
            _, scenarios = compute_whatif_scenarios(patient_data, selected_model=selected_model)
            whatif_summary = scenarios[:4]
        except Exception:
            prediction_snapshot = {"note": "Patient form incomplete; guide user through Smart Assessment."}

    system_prompt = _format_cardio_system_prompt(patient_data, prediction_snapshot, whatif_summary)

    try:
        reply_text, interaction_id, model_used = call_llm_provider(
            provider=provider,
            api_key=api_key,
            system_prompt=system_prompt,
            user_message=message,
            history=history,
            previous_interaction_id=prev_id,
        )
        return jsonify(
            {
                "reply": reply_text,
                "provider": provider,
                "model": model_used,
                "interaction_id": interaction_id,
                "telemetry": prediction_snapshot,
            }
        )
    except Exception as exc:
        return jsonify({"error": str(exc), "provider": provider}), 502


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5002))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(host="0.0.0.0", port=port, debug=debug)
