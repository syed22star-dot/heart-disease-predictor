"""
app.py
------
Production Flask backend for CardioInsight AI v2.1.
Features:
  - Dual validated sklearn 1.8.0 pipelines:
      * Primary CV Winner: SVM (RBF) with training-fold mean imputation (85.97% CV / 86.96% Test / 0.9375 AUC)
      * Secondary Linear Model: Logistic Regression (85.15% CV / 88.59% Test / 0.9338 AUC)
  - Plain-English non-medical guidance + Data Scientist ML Research Lab telemetry
  - Real-time local XAI (SVM perturbation + LR exact log-odds) & What-If simulator
  - Batch CSV screening automation + CSV export
  - Interactive 1-on-1 CardioAgent AI:
      * Live LLM mode via Gemini Interactions API (gemini-4-hydrogen) or OpenAI when key is configured
      * Built-in Guided Medical Triage & ML Explainer (works 100% out-of-the-box with clickable form patches!)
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
    "Age": "Your Age",
    "Sex": "Biological Sex",
    "ChestPainType": "Chest Comfort / Pain Pattern",
    "RestingBP": "Resting Blood Pressure",
    "Cholesterol": "Cholesterol Level",
    "FastingBS": "Morning Blood Sugar",
    "RestingECG": "Resting Heart ECG",
    "MaxHR": "Peak Exercise Heart Rate",
    "ExerciseAngina": "Chest Tightness on Exertion",
    "Oldpeak": "Exercise ECG Stress Shift",
    "ST_Slope": "Post-Exercise Heart Recovery",
}

FRIENDLY_TRANSFORMED_NAMES = {
    "Age": "Age",
    "RestingBP": "Resting Blood Pressure",
    "Cholesterol": "Cholesterol Level",
    "FastingBS": "Fasting Blood Sugar > 120",
    "MaxHR": "Peak Exercise Heart Rate",
    "Oldpeak": "Exercise ECG Shift (Oldpeak)",
    "Sex_M": "Male Sex",
    "ChestPainType_ATA": "Mild / Atypical Chest Discomfort",
    "ChestPainType_NAP": "Sharp / Non-Heart Chest Pain",
    "ChestPainType_TA": "Classic Squeezing Chest Pain",
    "RestingECG_Normal": "Normal Resting ECG",
    "RestingECG_ST": "Mild ECG Wave Change",
    "ExerciseAngina_Y": "Chest Tightness During Exercise",
    "ST_Slope_Flat": "Flat Heart Recovery (Stress ECG)",
    "ST_Slope_Up": "Healthy Upsloping Recovery",
}

svm_pipe = None
lr_pipe = None
metrics_cache = {}
df_raw = None


def load_assets():
    global svm_pipe, lr_pipe, metrics_cache, df_raw
    try:
        svm_pipe = joblib.load(SVM_PATH)
        lr_pipe = joblib.load(LR_PATH)
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            metrics_cache = json.load(f)
        print(f"Loaded SVM & LR pipelines (sklearn {sklearn.__version__}).")
    except Exception as exc:
        print(f"Error loading Heart ML assets: {exc}")
    try:
        df_raw = pd.read_csv(CSV_PATH)
    except Exception as exc:
        print(f"Error loading heart.csv: {exc}")


load_assets()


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

    cp_types = ["ASY", "ATA", "NAP", "TA"]
    cp_hd = df_raw[df_raw["HeartDisease"] == 1].groupby("ChestPainType").size().to_dict()
    cp_norm = df_raw[df_raw["HeartDisease"] == 0].groupby("ChestPainType").size().to_dict()
    stats["cp_dist"] = {
        "labels": ["No Pain (ASY)", "Mild / Atypical (ATA)", "Sharp / Non-Heart (NAP)", "Squeezing (TA)"],
        "heart_disease": [int(cp_hd.get(t, 0)) for t in cp_types],
        "normal": [int(cp_norm.get(t, 0)) for t in cp_types],
    }

    slope_types = ["Up", "Flat", "Down"]
    slope_hd = df_raw[df_raw["HeartDisease"] == 1].groupby("ST_Slope").size().to_dict()
    slope_norm = df_raw[df_raw["HeartDisease"] == 0].groupby("ST_Slope").size().to_dict()
    stats["slope_dist"] = {
        "labels": ["Healthy Rise (Up)", "Flat Line (Flat)", "Dropping (Down)"],
        "heart_disease": [int(slope_hd.get(t, 0)) for t in slope_types],
        "normal": [int(slope_norm.get(t, 0)) for t in slope_types],
    }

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


def _safe_float(val, default):
    if val is None or val == "" or (isinstance(val, float) and np.isnan(val)):
        return float(default)
    return float(val)


def normalize_patient_payload(data):
    age = _safe_float(data.get("Age"), 50)
    sex = str(data.get("Sex", "M")).strip().upper()
    if sex not in ("M", "F"):
        sex = "M"

    cp = str(data.get("ChestPainType", "ATA")).strip().upper()
    if cp not in ("ASY", "ATA", "NAP", "TA"):
        cp = "ATA"

    raw_bp = data.get("RestingBP", 120)
    bp_val = np.nan if raw_bp is None or str(raw_bp).strip() == "" or float(raw_bp) <= 0 else float(raw_bp)

    raw_chol = data.get("Cholesterol", 200)
    chol_val = np.nan if raw_chol is None or str(raw_chol).strip() == "" or float(raw_chol) <= 0 else float(raw_chol)

    fbs = 1 if int(_safe_float(data.get("FastingBS"), 0)) == 1 else 0
    ecg = str(data.get("RestingECG", "Normal")).strip()
    if ecg not in ("Normal", "ST", "LVH"):
        ecg = "Normal"

    max_hr = _safe_float(data.get("MaxHR"), 150)
    ex_angina = str(data.get("ExerciseAngina", "N")).strip().upper()
    if ex_angina not in ("Y", "N"):
        ex_angina = "N"

    oldpeak = _safe_float(data.get("Oldpeak"), 0.0)
    st_slope = str(data.get("ST_Slope", "Up")).strip()
    if st_slope not in ("Up", "Flat", "Down"):
        st_slope = "Up"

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
        details = ", ".join(f"{FRIENDLY_RAW_NAMES.get(f, f)} -> avg {means.get(f, 'mean')}" for f in imputed_fields)
        warnings_list.append(f"Missing readings were safely filled using dataset averages ({details}).")
    if age < 28 or age > 77:
        warnings_list.append(
            f"Note: Our medical dataset spans ages 28-77 (yours is {int(age)}), so treat this as a rough guide only."
        )

    return clean_dict, imputed_fields, warnings_list


def classify_risk(prob_float):
    if prob_float < 0.35:
        return (
            "Low",
            "emerald",
            "Your indicators look reassuring and align with lower statistical risk. Keep up healthy movement, balanced meals, and annual checkups.",
        )
    if prob_float < 0.70:
        return (
            "Moderate",
            "amber",
            "Some readings point to moderate strain. Booking a routine checkup to verify blood pressure, cholesterol, and heart checkups is a smart next step.",
        )
    return (
        "High",
        "rose",
        "Multiple indicators resemble patterns seen in higher-risk cases. Please share these readings with a doctor or cardiologist for an accurate medical review.",
    )


def compute_lr_impacts(df_patient):
    pre = lr_pipe.named_steps["preprocess"]
    lr_model = lr_pipe.named_steps["model"]
    num_cols = ["Age", "RestingBP", "Cholesterol", "FastingBS", "MaxHR", "Oldpeak"]
    cat_cols = ["Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"]
    ohe = pre.named_transformers_["categorical"]
    feat_names = num_cols + list(ohe.get_feature_names_out(cat_cols))

    X_trans = pre.transform(df_patient)[0]
    coefs = lr_model.coef_[0]
    contribs = X_trans * coefs
    imputed_means = metrics_cache.get("dataset", {}).get("imputed_train_means", {})
    row = df_patient.iloc[0]

    impacts = []
    for i, feat in enumerate(feat_names):
        val_trans = float(X_trans[i])
        cont = float(contribs[i])
        if feat in cat_cols or "_" in feat:
            if val_trans == 0.0:
                continue
            raw_display = "Selected"
        else:
            raw_val = row[feat]
            raw_display = float(imputed_means.get(feat, 0.0)) if pd.isna(raw_val) else float(raw_val)

        impacts.append(
            {
                "feature": feat,
                "friendly_name": FRIENDLY_TRANSFORMED_NAMES.get(feat, feat),
                "raw_value": raw_display,
                "contribution": round(cont, 4),
                "unit_label": "log-odds",
                "direction": "increase" if cont > 0 else "decrease",
                "importance": round(abs(cont), 4),
            }
        )

    impacts.sort(key=lambda x: x["importance"], reverse=True)
    return impacts


def compute_svm_impacts(clean_dict, svm_prob):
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
            display_val = f"{means.get(feat, 'Mean')} (avg)"
        else:
            display_val = raw_val

        impacts.append(
            {
                "feature": feat,
                "friendly_name": FRIENDLY_RAW_NAMES.get(feat, feat),
                "raw_value": display_val,
                "contribution": round(delta_pct, 2),
                "unit_label": "% risk impact",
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
    means = metrics_cache.get("dataset", {}).get("imputed_train_means", {})
    resolved_inputs = {
        k: (means.get(k, None) if isinstance(v, float) and np.isnan(v) else v)
        for k, v in clean_dict.items()
    }

    return {
        "active_model": selected_model,
        "active_model_label": "SVM (CV Winner · 85.97% CV)" if selected_model == "svm" else "Logistic Regression (88.59% Test)",
        "probability": round(primary_prob * 100, 1),
        "prediction": int(primary_prob >= 0.5),
        "risk_level": risk_level,
        "risk_color": risk_color,
        "risk_description": risk_desc,
        "feature_impacts": active_impacts,
        "lr_impacts": lr_impacts,
        "svm_impacts": svm_impacts,
        "comparison": {
            "svm": {"probability": round(svm_prob * 100, 1), "prediction": svm_pred, "risk_level": classify_risk(svm_prob)[0]},
            "logistic": {"probability": round(lr_prob * 100, 1), "prediction": lr_pred, "risk_level": classify_risk(lr_prob)[0]},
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
        scenarios.append(("bp_optimal", "Bring Blood Pressure into Healthy Range (118 mmHg)", {"RestingBP": 118}, s))
    if curr_chol > 200 or np.isnan(clean_dict["Cholesterol"]):
        s = clean_dict.copy()
        s["Cholesterol"] = 185.0
        scenarios.append(("chol_optimal", "Lower Cholesterol to Healthy Target (185 mg/dL)", {"Cholesterol": 185}, s))
    if curr_maxhr < 170:
        target_hr = min(185, round(curr_maxhr + 15))
        s = clean_dict.copy()
        s["MaxHR"] = float(target_hr)
        scenarios.append(("maxhr_boost", f"Boost Cardio Fitness Peak Heart Rate (+15 -> {target_hr} bpm)", {"MaxHR": target_hr}, s))
    if curr_fbs == 1:
        s = clean_dict.copy()
        s["FastingBS"] = 0
        scenarios.append(("fbs_normal", "Keep Fasting Blood Sugar <= 120 mg/dL", {"FastingBS": 0}, s))
    if curr_oldpeak > 0.3:
        s = clean_dict.copy()
        s["Oldpeak"] = 0.0
        scenarios.append(("oldpeak_zero", "Improve Stress ECG Recovery (Oldpeak 0.0)", {"Oldpeak": 0.0}, s))

    combo = clean_dict.copy()
    combo["RestingBP"] = min(curr_bp, 118.0)
    combo["Cholesterol"] = min(curr_chol, 185.0)
    combo["FastingBS"] = 0
    combo["Oldpeak"] = min(curr_oldpeak, 0.2)
    combo["MaxHR"] = max(curr_maxhr, min(180.0, curr_maxhr + 15.0))
    scenarios.append(
        (
            "combined_target",
            "All Healthy Lifestyle Targets Combined",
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
# Interactive CardioAgent AI (Gemini/OpenAI LLM + Guided Medical Triage)
# ---------------------------------------------------------------------------

def _extract_gemini_text(payload):
    if not isinstance(payload, dict):
        return ""
    texts = []
    for step in payload.get("steps") or []:
        if step.get("type") == "model_output":
            for part in step.get("content") or []:
                if part.get("type") == "text" and part.get("text"):
                    texts.append(part["text"])
    if texts:
        return "\n".join(texts).strip()
    if payload.get("output_text"):
        return str(payload["output_text"]).strip()
    return ""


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

        def _post(inp, prev_id=None):
            body = {"model": model_name, "system_instruction": system_prompt, "input": inp}
            if prev_id:
                body["previous_interaction_id"] = prev_id
            return requests.post(url, headers=headers, json=body, timeout=45)

        if previous_interaction_id:
            resp = _post(user_message, prev_id=previous_interaction_id)
            if resp.ok:
                data = resp.json()
                txt = _extract_gemini_text(data)
                if txt:
                    return txt, data.get("id"), model_name
            elif resp.status_code not in (400, 404):
                raise RuntimeError(f"Gemini error ({resp.status_code}): {resp.text[:300]}")

        transcript = "\n".join(
            f"{'User' if m.get('role') == 'user' else 'Assistant'}: {m.get('content', '')}"
            for m in (history or [])[-8:]
        )
        full_inp = f"Recent conversation:\n{transcript}\n\nUser: {user_message}" if transcript else user_message
        resp = _post(full_inp)
        if not resp.ok:
            raise RuntimeError(f"Gemini error ({resp.status_code}): {resp.text[:300]}")
        data = resp.json()
        txt = _extract_gemini_text(data)
        if not txt:
            raise RuntimeError("Gemini returned an empty response.")
        return txt, data.get("id"), model_name

    if provider == "openai":
        model_name = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        messages = [{"role": "system", "content": system_prompt}]
        for m in (history or [])[-10:]:
            messages.append({"role": "assistant" if m.get("role") == "assistant" else "user", "content": str(m.get("content", ""))})
        messages.append({"role": "user", "content": user_message})
        resp = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
            json={"model": model_name, "messages": messages},
            timeout=45,
        )
        if not resp.ok:
            raise RuntimeError(f"OpenAI error ({resp.status_code}): {resp.text[:300]}")
        data = resp.json()
        return data["choices"][0]["message"]["content"].strip(), None, model_name

    raise ValueError(f"Unsupported provider: {provider}")


def resolve_llm_credentials(req_data):
    req_provider = (req_data.get("provider") or os.environ.get("LLM_PROVIDER") or "").lower().strip()
    session_key = (request.headers.get("X-LLM-API-Key") or req_data.get("api_key") or "").strip()
    env_gemini = os.environ.get("GEMINI_API_KEY", "").strip()
    env_openai = os.environ.get("OPENAI_API_KEY", "").strip()
    if req_provider == "openai":
        return "openai", (session_key or env_openai)
    if req_provider == "gemini":
        return "gemini", (session_key or env_gemini)
    if session_key:
        return ("openai" if session_key.startswith("sk-") else "gemini"), session_key
    if env_gemini:
        return "gemini", env_gemini
    if env_openai:
        return "openai", env_openai
    return "gemini", ""


def guided_heart_coach_reply(message, patient_data, prediction_snapshot, whatif_summary):
    """
    Built-in interactive non-medical concierge + ML explainer so the agent NEVER fails
    when visitors ask questions or pause on medical terms (BP, Sugar, ECG, Chest Pain, Risk).
    """
    q = message.lower()
    actions = []
    quick_replies = []

    if any(w in q for w in ["blood pressure", "bp", "systolic", "mmhg", "dizzy", "hypertension"]):
        reply = (
            "**Let's find your Blood Pressure reading together!**\n"
            "Blood Pressure measures how hard blood pushes against your arteries (the top number in e.g. `120/80`).\n"
            "- If your doctor says it's normal or you feel great with no BP meds -> **118 mmHg**\n"
            "- Slightly elevated / stressful lifestyle -> **134 mmHg**\n"
            "- Diagnosed high BP or on BP medication -> **150 mmHg**\n"
            "- Never checked it -> tap **Use Typical Average (133 mmHg)** below!"
        )
        actions = [
            {"label": "Apply Normal (118 mmHg)", "patch": {"RestingBP": 118}},
            {"label": "Apply Borderline (134 mmHg)", "patch": {"RestingBP": 134}},
            {"label": "Apply High BP (150 mmHg)", "patch": {"RestingBP": 150}},
            {"label": "Don't know (Use 0 / Avg)", "patch": {"RestingBP": 0}},
        ]
    elif any(w in q for w in ["sugar", "glucose", "diabetes", "fasting", "fbs"]):
        reply = (
            "**Let's figure out Morning Blood Sugar (FastingBS):**\n"
            "Have you ever been told you have diabetes, prediabetes, or morning fasting sugar over **120 mg/dL**?\n"
            "- **No / Healthy diet / No diabetes history** -> Choose `<= 120 mg/dL (Normal)`\n"
            "- **Yes / Prediabetes / Diabetes meds** -> Choose `> 120 mg/dL (Elevated)`"
        )
        actions = [
            {"label": "Normal Sugar (<=120)", "patch": {"FastingBS": 0}},
            {"label": "Elevated / Diabetes (>120)", "patch": {"FastingBS": 1}},
        ]
    elif any(w in q for w in ["ecg", "ekg", "slope", "oldpeak", "scan", "treadmill", "stress test", "dont have", "don't have"]):
        reply = (
            "**No ECG or Treadmill Scan Report? That's completely okay!**\n"
            "Most everyday visitors don't carry a stress ECG printout. Answer based on how your heart feels during normal activity:\n"
            "- **Feel fine climbing 2 flights of stairs, no known heart issue:** I'll set safe baseline values (`Normal ECG`, `Healthy Rise Slope`, `Oldpeak 0.0`, `MaxHR 155`).\n"
            "- **Get easily winded or have known BP strain / mild chest fatigue:** Choose `Mild Strain Estimate`."
        )
        actions = [
            {
                "label": "No Scan · I Feel Healthy (Apply Safe Baseline)",
                "patch": {"RestingECG": "Normal", "ST_Slope": "Up", "Oldpeak": 0.0, "MaxHR": 158},
            },
            {
                "label": "Get Winded Easily (Apply Mild Strain Estimate)",
                "patch": {"RestingECG": "ST", "ST_Slope": "Flat", "Oldpeak": 1.2, "MaxHR": 122},
            },
        ]
    elif any(w in q for w in ["cholesterol", "chol", "lipid", "fat"]):
        reply = (
            "**Cholesterol Guide (No Lab Report Needed):**\n"
            "- **Normal / Healthy diet / No high cholesterol history** -> **185 mg/dL**\n"
            "- **Mildly elevated / borderline** -> **225 mg/dL**\n"
            "- **High cholesterol or taking statins** -> **275 mg/dL**\n"
            "- **Never tested** -> Select **Auto-Impute Average** (the model safely uses the cohort mean `246.6 mg/dL`)."
        )
        actions = [
            {"label": "Healthy (<200 -> 185)", "patch": {"Cholesterol": 185}},
            {"label": "Borderline (225)", "patch": {"Cholesterol": 225}},
            {"label": "High (275)", "patch": {"Cholesterol": 275}},
            {"label": "Never Tested (Auto-Impute)", "patch": {"Cholesterol": 0}},
        ]
    elif any(w in q for w in ["chest", "pain", "angina", "tightness"]):
        reply = (
            "**Picking the Right Chest Comfort Option:**\n"
            "- **No chest pain at all** -> `No Chest Pain (ASY)`\n"
            "- **Mild brief discomfort (stress/indigestion-like)** -> `Mild / Atypical (ATA)`\n"
            "- **Sharp poking pain when breathing or moving** -> `Sharp / Non-Heart (NAP)`\n"
            "- **Heavy squeezing pressure during walking/exercise** -> `Typical Angina (TA)`"
        )
        actions = [
            {"label": "No Chest Pain", "patch": {"ChestPainType": "ASY", "ExerciseAngina": "N"}},
            {"label": "Mild Discomfort", "patch": {"ChestPainType": "ATA", "ExerciseAngina": "N"}},
            {"label": "Squeezing on Exertion", "patch": {"ChestPainType": "TA", "ExerciseAngina": "Y"}},
        ]
    elif any(w in q for w in ["explain", "risk", "score", "driver", "why", "svm", "logistic", "what-if", "lower", "reduce"]):
        if prediction_snapshot and "probability_pct" in prediction_snapshot:
            prob = prediction_snapshot["probability_pct"]
            tier = prediction_snapshot["risk_level"]
            svm_p = prediction_snapshot["comparison"]["svm"]["probability"]
            lr_p = prediction_snapshot["comparison"]["logistic"]["probability"]
            drivers = prediction_snapshot.get("top_drivers", [])[:3]
            driver_lines = "\n".join(
                f"- **{d['friendly_name']}** (`{d['raw_value']}`): {'pushed risk UP' if d['direction']=='increase' else 'helped LOWER risk'} (`{'+' if d['contribution']>0 else ''}{d['contribution']}`)"
                for d in drivers
            )
            best_wi = whatif_summary[0] if whatif_summary else None
            wi_line = (
                f"\n\n**Top Actionable Lever:** *{best_wi['label']}* drops risk from **{best_wi['before_prob']}%** to **{best_wi['after_prob']}%** (`{best_wi['delta_pct']}%`)."
                if best_wi else ""
            )
            reply = (
                f"Your current assessment is **{prob}% ({tier} Risk)**.\n"
                f"- **SVM (CV Winner):** `{svm_p}%` vs **Logistic Regression:** `{lr_p}%` ({'both models agree' if prediction_snapshot['comparison']['agree'] else 'slight boundary difference'}).\n\n"
                f"**Top 3 Factors Driving This Score:**\n{driver_lines}{wi_line}\n\n"
                "_Remember: this is an educational statistical indicator, not a medical diagnosis._"
            )
            if best_wi and best_wi.get("patch"):
                actions = [{"label": f"Simulate: {best_wi['label']}", "patch": best_wi["patch"]}]
        else:
            reply = "Complete the 4 quick steps on the left (or tap **I'm a New User — Guide Me**) and I'll walk through your risk score and top factors in plain English!"
            quick_replies = ["Help me with Blood Pressure", "I don't have an ECG report", "Explain Cholesterol options"]
    else:
        reply = (
            "I'm **CardioCoach AI**! I can help you fill out any confusing health question in plain everyday English, estimate ECG/scan defaults if you don't have lab reports, or explain your ML score.\n\n"
            "What would you like help with right now?"
        )
        quick_replies = [
            "Help me with Blood Pressure",
            "I don't have an ECG / scan report",
            "Help with Fasting Blood Sugar",
            "Explain my current risk score",
        ]

    return reply, actions, quick_replies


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
                "version": "2.1.0",
                "sklearn_version": sklearn.__version__,
                "models_loaded": {"svm": svm_pipe is not None, "logistic_regression": lr_pipe is not None},
                "dataset_records": len(df_raw) if df_raw is not None else 0,
                "llm_agent": {
                    "configured": env_gemini or env_openai,
                    "guided_triage_ready": True,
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
    return Response(f"User-agent: *\nAllow: /\nSitemap: {base}/sitemap.xml\n", mimetype="text/plain")


@app.route("/sitemap.xml", methods=["GET"])
def sitemap_xml():
    base = request.url_root.rstrip("/")
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        f"  <url><loc>{base}/</loc><lastmod>{today}</lastmod><priority>1.0</priority></url>\n"
        "</urlset>\n"
    )
    return Response(xml, mimetype="application/xml")


@app.route("/api/stats", methods=["GET"])
def get_stats():
    return jsonify(stats_cache)


@app.route("/api/benchmarks", methods=["GET"])
def get_benchmarks():
    return jsonify(metrics_cache)


@app.route("/api/threshold", methods=["POST"])
def simulate_threshold():
    """Research Lab: compute exact confusion matrix & metrics at any classification threshold on held-out test set."""
    data = request.get_json(silent=True) or {}
    threshold = min(0.95, max(0.05, float(data.get("threshold", 0.5))))
    model_key = str(data.get("model", "svm")).lower()
    eval_data = metrics_cache.get("heldout_eval") or {}
    y_true = np.array(eval_data.get("y_true", []))
    probs = np.array(eval_data.get("logistic_probs" if model_key == "logistic" else "svm_probs", []))
    if len(y_true) == 0 or len(probs) == 0:
        return jsonify({"error": "Held-out evaluation arrays unavailable."}), 404

    y_pred = (probs >= threshold).astype(int)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    acc = (tp + tn) / len(y_true)
    sens = tp / max(1, tp + fn)
    spec = tn / max(1, tn + fp)
    prec = tp / max(1, tp + fp)
    f1 = (2 * prec * sens) / max(1e-9, prec + sens)

    return jsonify(
        {
            "threshold": round(threshold, 2),
            "model": model_key,
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "accuracy": round(acc * 100, 2),
            "sensitivity_recall": round(sens * 100, 2),
            "specificity": round(spec * 100, 2),
            "precision": round(prec * 100, 2),
            "f1": round(f1 * 100, 2),
        }
    )


@app.route("/api/predict", methods=["POST"])
def predict():
    if svm_pipe is None or lr_pipe is None:
        return jsonify({"error": "ML pipelines not loaded."}), 500
    try:
        data = request.get_json(silent=True) or {}
        return jsonify(run_prediction(data, selected_model=data.get("model", "svm")))
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/whatif", methods=["POST"])
def whatif():
    if svm_pipe is None or lr_pipe is None:
        return jsonify({"error": "ML pipelines not loaded."}), 500
    try:
        data = request.get_json(silent=True) or {}
        baseline_prob, scenarios = compute_whatif_scenarios(data, selected_model=data.get("model", "svm"))
        return jsonify({"baseline_prob": baseline_prob, "scenarios": scenarios})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/batch", methods=["POST"])
def batch_predict():
    if svm_pipe is None or lr_pipe is None:
        return jsonify({"error": "ML pipelines not loaded."}), 500
    try:
        df_input = None
        if "file" in request.files:
            df_input = pd.read_csv(io.BytesIO(request.files["file"].read()))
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
            return jsonify({"error": f"Missing required columns: {', '.join(missing_cols)}"}), 400

        if len(df_input) > 2000:
            df_input = df_input.head(2000).copy()

        normalized_rows, row_imputed_flags = [], []
        imputed_counts = 0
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
            if int(sp >= 50.0) == int(lp >= 50.0):
                agree_cnt += 1

            orig_row = df_input.iloc[idx].to_dict()
            results.append(
                {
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
                    "models_agree": int(sp >= 50.0) == int(lp >= 50.0),
                    "imputed_fields": row_imputed_flags[idx],
                }
            )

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
                "csv_export": pd.DataFrame(results).to_csv(index=False),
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
    first_names = ["John", "Emily", "Michael", "Sarah", "David", "Jessica", "James", "Sophia", "Robert", "Isabella", "William", "Mia", "Joseph", "Olivia", "Daniel", "Charlotte"]
    last_names = ["Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller", "Davis", "Rodriguez", "Martinez", "Wilson", "Anderson", "Taylor", "Moore", "Jackson", "Martin"]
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
            pass

    provider, api_key = resolve_llm_credentials(data)
    if api_key:
        system_prompt = (
            "You are CardioCoach AI, a warm, empathetic, crystal-clear 1-on-1 heart health assistant inside CardioInsight AI.\n"
            "Rules:\n"
            "- Explain everything in simple everyday language FIRST so someone with zero medical background understands immediately, then briefly add the technical detail if relevant.\n"
            "- Never diagnose disease; always remind users to consult a licensed physician for clinical care.\n"
            "- Use the exact live vitals, SVM/LR probabilities, drivers, and What-If scenarios below.\n"
            "- If the user doesn't know their BP, Cholesterol, Sugar, or ECG, ask 1-2 simple everyday lifestyle questions and suggest exact realistic numbers they can enter.\n\n"
            f"PATIENT VITALS:\n{json.dumps(patient_data, indent=2)}\n\n"
            f"ML PREDICTION:\n{json.dumps(prediction_snapshot, indent=2)}\n\n"
            f"WHAT-IF LEVERS:\n{json.dumps(whatif_summary, indent=2)}"
        )
        try:
            reply_text, interaction_id, model_used = call_llm_provider(
                provider=provider,
                api_key=api_key,
                system_prompt=system_prompt,
                user_message=message,
                history=history,
                previous_interaction_id=prev_id,
            )
            _, actions, quick_replies = guided_heart_coach_reply(message, patient_data, prediction_snapshot, whatif_summary)
            return jsonify(
                {
                    "reply": reply_text,
                    "mode": "llm",
                    "provider": provider,
                    "model": model_used,
                    "interaction_id": interaction_id,
                    "actions": actions,
                    "quick_replies": quick_replies,
                    "telemetry": prediction_snapshot,
                }
            )
        except Exception as exc:
            # Fall back smoothly to built-in guided concierge if external key fails
            reply_text, actions, quick_replies = guided_heart_coach_reply(message, patient_data, prediction_snapshot, whatif_summary)
            return jsonify(
                {
                    "reply": f"{reply_text}\n\n_(Note: External LLM call returned `{exc}` — switched seamlessly to built-in CardioCoach Triage.)_",
                    "mode": "guided-triage",
                    "provider": "built-in",
                    "model": "CardioCoach Guided Engine",
                    "actions": actions,
                    "quick_replies": quick_replies,
                    "telemetry": prediction_snapshot,
                }
            )

    # Built-in Interactive Guided Triage & ML Explainer (works out-of-the-box with zero API key!)
    reply_text, actions, quick_replies = guided_heart_coach_reply(message, patient_data, prediction_snapshot, whatif_summary)
    return jsonify(
        {
            "reply": reply_text,
            "mode": "guided-triage",
            "provider": "built-in",
            "model": "CardioCoach Guided Engine (Add Gemini Key for Open Chat)",
            "actions": actions,
            "quick_replies": quick_replies,
            "telemetry": prediction_snapshot,
        }
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5002))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(host="0.0.0.0", port=port, debug=debug)
