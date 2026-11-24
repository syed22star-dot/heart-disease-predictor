"""
app.py
------
Production Flask backend for CardioInsight AI v2.2.
Features:
  - Dual validated sklearn 1.8.0 pipelines (SVM CV Winner 85.97% CV / 86.96% Test, Logistic Regression 88.59% Test)
  - Real-time XAI, What-If Counterfactual Simulator, Batch CSV Screening, Decision Threshold Simulator
  - Autonomous 2-Pass Tool-Calling Medical LLM Agent (Gemini 4 Hydrogen / OpenAI):
      * Understands conversational medical descriptions
      * Executes real ML backend tools (predict, whatif, threshold, batch)
      * Dispatches live UI automation commands (`ui_commands`) to drive the website on screen
      * Includes smart NLP slot-parser autopilot fallback when no LLM API key is attached yet
"""

import io
import json
import os
import random
import re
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
    "Age", "Sex", "ChestPainType", "RestingBP", "Cholesterol",
    "FastingBS", "RestingECG", "MaxHR", "ExerciseAngina", "Oldpeak", "ST_Slope",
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
    df_clean = df_raw.copy()
    zero_bp = int((df_clean["RestingBP"] == 0).sum())
    zero_chol = int((df_clean["Cholesterol"] == 0).sum())
    df_clean[["RestingBP", "Cholesterol"]] = df_clean[["RestingBP", "Cholesterol"]].replace(0, np.nan)

    stats = {
        "summary": {
            "total_patients": total,
            "heart_disease_count": hd_count,
            "normal_count": total - hd_count,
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

    df_corr = df_clean.copy()
    df_corr["RestingBP"] = df_corr["RestingBP"].fillna(df_corr["RestingBP"].mean())
    df_corr["Cholesterol"] = df_corr["Cholesterol"].fillna(df_corr["Cholesterol"].mean())
    df_enc = pd.DataFrame(
        {
            "Age": df_corr["Age"], "RestingBP": df_corr["RestingBP"], "Cholesterol": df_corr["Cholesterol"],
            "FastingBS": df_corr["FastingBS"], "MaxHR": df_corr["MaxHR"], "Oldpeak": df_corr["Oldpeak"],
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
        "Age": age, "Sex": sex, "ChestPainType": cp, "RestingBP": bp_val, "Cholesterol": chol_val,
        "FastingBS": fbs, "RestingECG": ecg, "MaxHR": max_hr, "ExerciseAngina": ex_angina,
        "Oldpeak": oldpeak, "ST_Slope": st_slope,
    }

    warnings_list = []
    if imputed_fields:
        means = metrics_cache.get("dataset", {}).get("imputed_train_means", {})
        details = ", ".join(f"{FRIENDLY_RAW_NAMES.get(f, f)} -> avg {means.get(f, 'mean')}" for f in imputed_fields)
        warnings_list.append(f"Missing readings were safely filled using dataset averages ({details}).")
    if age < 28 or age > 77:
        warnings_list.append(f"Note: Our medical dataset spans ages 28-77 (yours is {int(age)}), so treat this as a rough guide only.")
    return clean_dict, imputed_fields, warnings_list


def classify_risk(prob_float):
    if prob_float < 0.35:
        return ("Low", "emerald", "Your indicators look reassuring and align with lower statistical risk. Keep up healthy movement, balanced meals, and annual checkups.")
    if prob_float < 0.70:
        return ("Moderate", "amber", "Some readings point to moderate strain. Booking a routine checkup to verify blood pressure, cholesterol, and heart checkups is a smart next step.")
    return ("High", "rose", "Multiple indicators resemble patterns seen in higher-risk cases. Please share these readings with a doctor or cardiologist for an accurate medical review.")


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
        impacts.append({
            "feature": feat,
            "friendly_name": FRIENDLY_TRANSFORMED_NAMES.get(feat, feat),
            "raw_value": raw_display,
            "contribution": round(cont, 4),
            "unit_label": "log-odds",
            "direction": "increase" if cont > 0 else "decrease",
            "importance": round(abs(cont), 4),
        })
    impacts.sort(key=lambda x: x["importance"], reverse=True)
    return impacts


def compute_svm_impacts(clean_dict, svm_prob):
    means = metrics_cache.get("dataset", {}).get("imputed_train_means", {})
    neutral_baseline = {
        "Age": means.get("Age", 53.85), "RestingBP": means.get("RestingBP", 132.87),
        "Cholesterol": means.get("Cholesterol", 246.56), "FastingBS": 0,
        "MaxHR": means.get("MaxHR", 136.38), "Oldpeak": means.get("Oldpeak", 0.87),
        "Sex": "F", "ChestPainType": "ATA", "RestingECG": "Normal", "ExerciseAngina": "N", "ST_Slope": "Up",
    }
    perturbed_df = pd.DataFrame([{**clean_dict, feat: neutral_baseline[feat]} for feat in FEATURE_ORDER])[FEATURE_ORDER]
    base_probs = svm_pipe.predict_proba(perturbed_df)[:, 1]
    impacts = []
    for idx, feat in enumerate(FEATURE_ORDER):
        delta_pct = float(svm_prob - base_probs[idx]) * 100.0
        raw_val = clean_dict[feat]
        display_val = f"{means.get(feat, 'Mean')} (avg)" if isinstance(raw_val, float) and np.isnan(raw_val) else raw_val
        impacts.append({
            "feature": feat, "friendly_name": FRIENDLY_RAW_NAMES.get(feat, feat),
            "raw_value": display_val, "contribution": round(delta_pct, 2),
            "unit_label": "% risk impact", "direction": "increase" if delta_pct > 0 else "decrease",
            "importance": round(abs(delta_pct), 2),
        })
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
    means = metrics_cache.get("dataset", {}).get("imputed_train_means", {})
    resolved_inputs = {k: (means.get(k, None) if isinstance(v, float) and np.isnan(v) else v) for k, v in clean_dict.items()}
    return {
        "active_model": selected_model,
        "active_model_label": "SVM (CV Winner · 85.97% CV)" if selected_model == "svm" else "Logistic Regression (88.59% Test)",
        "probability": round(primary_prob * 100, 1),
        "prediction": int(primary_prob >= 0.5),
        "risk_level": risk_level,
        "risk_color": risk_color,
        "risk_description": risk_desc,
        "feature_impacts": svm_impacts if selected_model == "svm" else lr_impacts,
        "lr_impacts": lr_impacts,
        "svm_impacts": svm_impacts,
        "comparison": {
            "svm": {"probability": round(svm_prob * 100, 1), "prediction": int(svm_prob >= 0.5), "risk_level": classify_risk(svm_prob)[0]},
            "logistic": {"probability": round(lr_prob * 100, 1), "prediction": int(lr_prob >= 0.5), "risk_level": classify_risk(lr_prob)[0]},
            "agree": int(svm_prob >= 0.5) == int(lr_prob >= 0.5),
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
        scenarios.append(("bp_optimal", "Bring Blood Pressure into Healthy Range (118 mmHg)", {"RestingBP": 118}, {**clean_dict, "RestingBP": 118.0}))
    if curr_chol > 200 or np.isnan(clean_dict["Cholesterol"]):
        scenarios.append(("chol_optimal", "Lower Cholesterol to Healthy Target (185 mg/dL)", {"Cholesterol": 185}, {**clean_dict, "Cholesterol": 185.0}))
    if curr_maxhr < 170:
        target_hr = min(185, round(curr_maxhr + 15))
        scenarios.append(("maxhr_boost", f"Boost Cardio Fitness Peak Heart Rate (+15 -> {target_hr} bpm)", {"MaxHR": target_hr}, {**clean_dict, "MaxHR": float(target_hr)}))
    if curr_fbs == 1:
        scenarios.append(("fbs_normal", "Keep Fasting Blood Sugar <= 120 mg/dL", {"FastingBS": 0}, {**clean_dict, "FastingBS": 0}))
    if curr_oldpeak > 0.3:
        scenarios.append(("oldpeak_zero", "Improve Stress ECG Recovery (Oldpeak 0.0)", {"Oldpeak": 0.0}, {**clean_dict, "Oldpeak": 0.0}))

    combo = {
        **clean_dict,
        "RestingBP": min(curr_bp, 118.0),
        "Cholesterol": min(curr_chol, 185.0),
        "FastingBS": 0,
        "Oldpeak": min(curr_oldpeak, 0.2),
        "MaxHR": max(curr_maxhr, min(180.0, curr_maxhr + 15.0)),
    }
    scenarios.append(("combined_target", "All Healthy Lifestyle Targets Combined", {
        "RestingBP": round(combo["RestingBP"]), "Cholesterol": round(combo["Cholesterol"]),
        "FastingBS": 0, "Oldpeak": round(combo["Oldpeak"], 1), "MaxHR": round(combo["MaxHR"]),
    }, combo))

    base_df = pd.DataFrame([clean_dict])[FEATURE_ORDER]
    pipe = svm_pipe if str(selected_model).lower() != "logistic" else lr_pipe
    base_prob = float(pipe.predict_proba(base_df)[0][1]) * 100.0
    mod_df = pd.DataFrame([item[3] for item in scenarios])[FEATURE_ORDER]
    mod_probs = pipe.predict_proba(mod_df)[:, 1] * 100.0
    results = [{
        "id": sid, "label": label, "patch": patch,
        "before_prob": round(base_prob, 1), "after_prob": round(float(mod_probs[idx]), 1),
        "delta_pct": round(float(mod_probs[idx]) - base_prob, 1),
    } for idx, (sid, label, patch, _) in enumerate(scenarios)]
    results.sort(key=lambda r: r["delta_pct"])
    return round(base_prob, 1), results


def compute_threshold_metrics(threshold=0.5, model_key="svm"):
    threshold = min(0.95, max(0.05, float(threshold)))
    eval_data = metrics_cache.get("heldout_eval") or {}
    y_true = np.array(eval_data.get("y_true", []))
    probs = np.array(eval_data.get("logistic_probs" if model_key == "logistic" else "svm_probs", []))
    if len(y_true) == 0 or len(probs) == 0:
        return {}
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
    return {
        "threshold": round(threshold, 2), "model": model_key,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "accuracy": round(acc * 100, 2), "sensitivity_recall": round(sens * 100, 2),
        "specificity": round(spec * 100, 2), "precision": round(prec * 100, 2), "f1": round(f1 * 100, 2),
    }


# ---------------------------------------------------------------------------
# Autonomous 2-Pass Medical LLM Agent + Smart Slot Autopilot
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
    return str(payload.get("output_text") or "").strip()


def _parse_json_envelope(raw_text):
    """Safely extract JSON object from LLM response (handles ```json fences or inline JSON)."""
    cleaned = raw_text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if m:
        cleaned = m.group(1)
    else:
        brace_start = cleaned.find("{")
        brace_end = cleaned.rfind("}")
        if brace_start != -1 and brace_end > brace_start:
            cleaned = cleaned[brace_start:brace_end + 1]
    return json.loads(cleaned)


def call_llm_raw(provider, api_key, system_prompt, prompt_text):
    provider = (provider or "").lower().strip()
    if provider == "gemini":
        model_name = os.environ.get("GEMINI_MODEL", "gemini-4-hydrogen")
        headers = {"Content-Type": "application/json", "x-goog-api-key": api_key, "Api-Revision": "2026-05-20"}
        resp = requests.post(
            "https://generativelanguage.googleapis.com/v1/interactions",
            headers=headers,
            json={"model": model_name, "system_instruction": system_prompt, "input": prompt_text},
            timeout=45,
        )
        if not resp.ok:
            raise RuntimeError(f"Gemini error ({resp.status_code}): {resp.text[:300]}")
        return _extract_gemini_text(resp.json()), model_name
    if provider == "openai":
        model_name = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        resp = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
            json={
                "model": model_name,
                "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": prompt_text}],
            },
            timeout=45,
        )
        if not resp.ok:
            raise RuntimeError(f"OpenAI error ({resp.status_code}): {resp.text[:300]}")
        return resp.json()["choices"][0]["message"]["content"].strip(), model_name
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


def execute_heart_tools(tool_calls, patient_state, active_model):
    """Execute backend ML tools requested by the LLM and build live UI automation commands."""
    ui_commands = []
    tool_outputs = {}
    updated_patient = dict(patient_state or {})
    target_model = active_model or "svm"

    for tc in tool_calls:
        name = str(tc.get("tool", "")).strip()
        args = tc.get("args") or {}

        if name == "switch_tab":
            tab = args.get("tab", "predictor")
            ui_commands.append({"type": "switch_tab", "tab": tab})
            tool_outputs["switch_tab"] = {"tab": tab}

        elif name == "switch_mode":
            mode = args.get("mode", "clinical")
            ui_commands.append({"type": "switch_mode", "mode": mode})
            tool_outputs["switch_mode"] = {"mode": mode}

        elif name == "set_vitals_and_predict":
            vitals = args.get("vitals") or {}
            updated_patient.update(vitals)
            target_model = args.get("model", target_model)
            pred = run_prediction(updated_patient, selected_model=target_model)
            _, whatif = compute_whatif_scenarios(updated_patient, selected_model=target_model)
            ui_commands.append({"type": "switch_tab", "tab": "predictor"})
            ui_commands.append({"type": "set_vitals", "vitals": updated_patient, "model": target_model})
            ui_commands.append({"type": "run_prediction"})
            tool_outputs["prediction"] = {
                "probability": pred["probability"],
                "risk_level": pred["risk_level"],
                "comparison": pred["comparison"],
                "top_drivers": pred["feature_impacts"][:5],
                "imputed_fields": pred["imputed_fields"],
                "warnings": pred["warnings"],
            }
            tool_outputs["whatif"] = whatif[:4]

        elif name == "run_whatif_simulation":
            _, whatif = compute_whatif_scenarios(updated_patient, selected_model=target_model)
            ui_commands.append({"type": "switch_tab", "tab": "predictor"})
            ui_commands.append({"type": "run_whatif"})
            tool_outputs["whatif"] = whatif[:5]

        elif name == "simulate_research_threshold":
            th = float(args.get("threshold", 0.5))
            m_key = str(args.get("model", target_model))
            th_res = compute_threshold_metrics(th, m_key)
            ui_commands.append({"type": "switch_tab", "tab": "research"})
            ui_commands.append({"type": "set_threshold", "threshold": th, "model": m_key})
            tool_outputs["threshold_simulation"] = th_res

        elif name == "run_batch_demo":
            ui_commands.append({"type": "switch_tab", "tab": "batch"})
            ui_commands.append({"type": "run_batch_demo"})
            tool_outputs["batch_demo"] = {"triggered": True, "count": 30}

    return ui_commands, tool_outputs, updated_patient


def natural_slot_autopilot(message, current_patient, active_model):
    """
    Natural-language slot extractor + autonomous UI driver when no external LLM API key
    is connected yet (and handles explicit multi-field statements cleanly!).
    """
    q = message.lower().strip()
    extracted = {}

    # Age extraction
    m_age = re.search(r"\b(?:i am|i'm|age|aged)?\s*(\d{2})\s*(?:years?\s*old|yo|y/o|yrs|year)?\b", q)
    if m_age:
        val = int(m_age.group(1))
        if 20 <= val <= 95:
            extracted["Age"] = val

    # Sex extraction
    if any(w in q for w in ["female", "woman", "lady", "girl"]):
        extracted["Sex"] = "F"
    elif any(w in q for w in ["male", "man", "guy", "boy"]):
        extracted["Sex"] = "M"

    # Blood pressure extraction
    m_bp = re.search(r"(?:bp|blood pressure|systolic)\s*(?:is|of|around|at|=|:)?\s*(\d{2,3})", q)
    if m_bp:
        extracted["RestingBP"] = int(m_bp.group(1))
    elif "normal bp" in q or "healthy bp" in q:
        extracted["RestingBP"] = 118
    elif "high bp" in q or "hypertension" in q:
        extracted["RestingBP"] = 150
    elif any(k in q for k in ["don't know bp", "no bp", "never checked bp", "unknown bp"]):
        extracted["RestingBP"] = 0

    # Cholesterol extraction
    m_ch = re.search(r"(?:chol|cholesterol)\s*(?:is|of|around|at|=|:)?\s*(\d{2,3})", q)
    if m_ch:
        extracted["Cholesterol"] = int(m_ch.group(1))
    elif any(k in q for k in ["never checked cholesterol", "no cholesterol", "don't know cholesterol", "never checked chol"]):
        extracted["Cholesterol"] = 0
    elif "high cholesterol" in q:
        extracted["Cholesterol"] = 265
    elif "normal cholesterol" in q:
        extracted["Cholesterol"] = 185

    # Blood sugar
    if any(k in q for k in ["diabetic", "diabetes", "high sugar", "high blood sugar", "sugar > 120", "prediabetes"]):
        extracted["FastingBS"] = 1
    elif any(k in q for k in ["normal sugar", "sugar is fine", "sugar fine", "no diabetes", "healthy sugar"]):
        extracted["FastingBS"] = 0

    # Chest pain & exercise angina
    if any(k in q for k in ["tightness on stairs", "pain during exercise", "pain when climbing", "chest tightness", "angina", "squeezing"]):
        extracted["ExerciseAngina"] = "Y"
        extracted["ChestPainType"] = "TA"
    elif any(k in q for k in ["no chest pain", "no pain"]):
        extracted["ExerciseAngina"] = "N"
        extracted["ChestPainType"] = "ASY"

    # ECG / scan / MaxHR
    m_hr = re.search(r"(?:max hr|heart rate|maxhr|bpm)\s*(?:is|of|around|=|:)?\s*(\d{2,3})", q)
    if m_hr:
        extracted["MaxHR"] = int(m_hr.group(1))
    if any(k in q for k in ["no ecg", "never had ecg", "no scan", "no stress test", "never checked ecg", "never checked cholesterol or ecg"]):
        extracted.setdefault("RestingECG", "Normal")
        extracted.setdefault("ST_Slope", "Up")
        extracted.setdefault("Oldpeak", 0.0)
        extracted.setdefault("MaxHR", 150)

    # Navigation / Research triggers
    if any(k in q for k in ["research lab", "roc", "threshold", "model comparison", "data scientist"]):
        m_th = re.search(r"0?\.\d+", q)
        th = float(m_th.group(0)) if m_th else 0.45
        ui_cmds, outs, _ = execute_heart_tools([{"tool": "simulate_research_threshold", "args": {"threshold": th, "model": active_model}}], current_patient, active_model)
        th_d = outs.get("threshold_simulation", {})
        return (
            f"I opened the **ML Research Lab** and evaluated the held-out test set (`n=184`) at threshold `{th_d.get('threshold', th)}`:\n"
            f"- **Accuracy:** `{th_d.get('accuracy')}%` | **Sensitivity (Recall):** `{th_d.get('sensitivity_recall')}%` | **Specificity:** `{th_d.get('specificity')}%`\n\n"
            "Adjust the threshold slider on screen anytime (or connect a Gemini key in `🔑` for full conversational ML Q&A).",
            ui_cmds,
            ["Run 30-patient batch demo", "Back to Heart Checkup"],
        )

    if any(k in q for k in ["batch", "screen 30", "demo batch"]):
        ui_cmds, _, _ = execute_heart_tools([{"tool": "run_batch_demo", "args": {}}], current_patient, active_model)
        return (
            "I switched to **Batch CSV** and launched the 30-patient cohort screening automatically on screen!",
            ui_cmds,
            ["Back to Heart Checkup", "Open ML Research Lab"],
        )

    if extracted or any(k in q for k in ["run", "check my heart", "calculate", "show result", "predict", "lower it", "what if"]):
        merged = {**(current_patient or {}), **extracted}
        ui_cmds, outs, _ = execute_heart_tools(
            [{"tool": "switch_mode", "args": {"mode": "clinical"}}, {"tool": "set_vitals_and_predict", "args": {"vitals": merged, "model": active_model}}],
            merged,
            active_model,
        )
        pred = outs.get("prediction", {})
        wi = outs.get("whatif", [])
        top_wi = f"\n- **Top Improvement Lever:** {wi[0]['label']} -> drops score to **{wi[0]['after_prob']}%** (`{wi[0]['delta_pct']}%`)." if wi else ""
        drivers = ", ".join(f"{d['friendly_name']} ({d['contribution']:+})" for d in pred.get("top_drivers", [])[:3])
        filled_txt = ", ".join(f"`{k}={v}`" for k, v in extracted.items()) if extracted else "current form values"
        return (
            f"Done! I updated the website automatically ({filled_txt}) and ran both ML models on screen:\n"
            f"- **Result:** **{pred.get('probability')}% ({pred.get('risk_level')} Risk)**\n"
            f"- **SVM vs Logistic Regression:** `{pred.get('comparison', {}).get('svm', {}).get('probability')}%` vs `{pred.get('comparison', {}).get('logistic', {}).get('probability')}%`\n"
            f"- **Key Drivers:** {drivers}{top_wi}\n\n"
            "_(Note: Running in local slot-parser mode — connect a Gemini key in `🔑` for full open-ended Medical LLM reasoning.)_",
            ui_cmds,
            ["What if my BP improves to 118?", "Open ML Research Lab", "Run 30-patient batch demo"],
        )

    # Pure conversational fallback when user just says "hi" / general text without API key
    return (
        "Hi! Tell me about yourself naturally — for example: *\"I'm a 56 year old male, BP 145, chest tightness on stairs, sugar normal, never checked cholesterol or ECG — check my risk\"* — and I'll automatically fill the site and show your live score on screen!\n\n"
        "*(For full conversational Medical LLM intelligence, click the **🔑 Key** icon above and paste a `GEMINI_API_KEY` or `OPENAI_API_KEY`.)*",
        [],
        [
            "I'm 56 male, BP 145, chest tightness on stairs, no ECG test — check my risk",
            "Open ML Research Lab at 0.35 threshold",
            "Run 30-patient batch demo",
        ],
    )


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
    return jsonify({
        "status": "healthy" if svm_pipe is not None and lr_pipe is not None else "degraded",
        "service": "CardioInsight AI", "version": "2.2.0", "sklearn_version": sklearn.__version__,
        "models_loaded": {"svm": svm_pipe is not None, "logistic_regression": lr_pipe is not None},
        "dataset_records": len(df_raw) if df_raw is not None else 0,
        "llm_agent": {"configured": env_gemini or env_openai, "autonomous_tools": True, "default_gemini_model": os.environ.get("GEMINI_MODEL", "gemini-4-hydrogen")},
        "uptime_seconds": round(time.time() - APP_START_TIME, 1),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }), 200


@app.route("/robots.txt", methods=["GET"])
def robots_txt():
    base = request.url_root.rstrip("/")
    return Response(f"User-agent: *\nAllow: /\nSitemap: {base}/sitemap.xml\n", mimetype="text/plain")


@app.route("/sitemap.xml", methods=["GET"])
def sitemap_xml():
    base = request.url_root.rstrip("/")
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    return Response(
        f'<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n  <url><loc>{base}/</loc><lastmod>{today}</lastmod><priority>1.0</priority></url>\n</urlset>\n',
        mimetype="application/xml",
    )


@app.route("/api/stats", methods=["GET"])
def get_stats():
    return jsonify(stats_cache)


@app.route("/api/benchmarks", methods=["GET"])
def get_benchmarks():
    return jsonify(metrics_cache)


@app.route("/api/threshold", methods=["POST"])
def simulate_threshold():
    data = request.get_json(silent=True) or {}
    res = compute_threshold_metrics(data.get("threshold", 0.5), data.get("model", "svm"))
    if not res:
        return jsonify({"error": "Held-out evaluation arrays unavailable."}), 404
    return jsonify(res)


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
            sp, lp = round(float(svm_probs[idx]), 1), round(float(lr_probs[idx]), 1)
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
            results.append({
                "row_id": idx + 1, "Age": int(batch_df.iloc[idx]["Age"]), "Sex": batch_df.iloc[idx]["Sex"],
                "ChestPainType": batch_df.iloc[idx]["ChestPainType"], "RestingBP": orig_row.get("RestingBP"),
                "Cholesterol": orig_row.get("Cholesterol"), "FastingBS": int(batch_df.iloc[idx]["FastingBS"]),
                "RestingECG": batch_df.iloc[idx]["RestingECG"], "MaxHR": int(batch_df.iloc[idx]["MaxHR"]),
                "ExerciseAngina": batch_df.iloc[idx]["ExerciseAngina"], "Oldpeak": float(batch_df.iloc[idx]["Oldpeak"]),
                "ST_Slope": batch_df.iloc[idx]["ST_Slope"], "svm_probability": sp, "lr_probability": lp,
                "risk_tier": tier, "models_agree": int(sp >= 50.0) == int(lp >= 50.0), "imputed_fields": row_imputed_flags[idx],
            })
        total = len(results)
        return jsonify({
            "summary": {
                "total_patients": total, "high_risk_count": high_cnt, "moderate_risk_count": mod_cnt,
                "low_risk_count": low_cnt, "avg_svm_risk": round(float(np.mean(svm_probs)), 1),
                "avg_lr_risk": round(float(np.mean(lr_probs)), 1),
                "model_agreement_rate": round((agree_cnt / total) * 100.0, 1), "imputed_rows_count": imputed_counts,
            },
            "rows": results,
            "csv_export": pd.DataFrame(results).to_csv(index=False),
        })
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
    active_model = data.get("model", "svm")
    history = data.get("history") or []
    provider, api_key = resolve_llm_credentials(data)

    if not api_key:
        reply_text, ui_commands, quick_replies = natural_slot_autopilot(message, patient_data, active_model)
        return jsonify({
            "reply": reply_text,
            "mode": "autopilot-fallback",
            "provider": "local-parser",
            "model": "Slot Autopilot (Add Gemini Key for Full Medical LLM)",
            "ui_commands": ui_commands,
            "quick_replies": quick_replies,
        })

    # Pass 1: Autonomous Medical LLM decides conversation + backend/UI tool calls
    history_txt = "\n".join(f"{'User' if m.get('role') == 'user' else 'Assistant'}: {m.get('content', '')}" for m in history[-8:])
    planner_system = (
        "You are CardioCoach AI, a warm, natural, autonomous Medical Educator & Website Automation Agent inside CardioInsight AI.\n"
        "NEVER sound scripted or canned. Respond naturally like a knowledgeable medical guide.\n"
        "You can ALSO control and automate the website live by emitting `tool_calls`!\n"
        "Available tools:\n"
        "1. `set_vitals_and_predict`: args={\"vitals\": {\"Age\": int, \"Sex\": \"M\"|\"F\", \"ChestPainType\": \"ASY\"|\"ATA\"|\"NAP\"|\"TA\", \"RestingBP\": number (0=auto-impute), \"Cholesterol\": number (0=auto-impute), \"FastingBS\": 0|1, \"RestingECG\": \"Normal\"|\"ST\"|\"LVH\", \"MaxHR\": number, \"ExerciseAngina\": \"Y\"|\"N\", \"Oldpeak\": number, \"ST_Slope\": \"Up\"|\"Flat\"|\"Down\"}, \"model\": \"svm\"|\"logistic\"}. Use whenever the user shares ANY new vitals/symptoms OR asks to run/check their risk (estimate safe defaults like RestingECG=Normal, ST_Slope=Up, Oldpeak=0.0, Cholesterol=0 if user doesn't have labs/scans and wants a result now!).\n"
        "2. `run_whatif_simulation`: args={} — simulates modifiable lifestyle risk reductions.\n"
        "3. `simulate_research_threshold`: args={\"threshold\": 0.1..0.9, \"model\": \"svm\"|\"logistic\"} — opens ML Research Lab and updates threshold.\n"
        "4. `run_batch_demo`: args={} — opens Batch CSV and runs 30-patient cohort screening.\n"
        "5. `switch_tab`: args={\"tab\": \"predictor\"|\"research\"|\"batch\"|\"explorer\"}.\n\n"
        "Respond ONLY with valid JSON matching:\n"
        "{\"needs_tools\": true|false, \"tool_calls\": [{\"tool\": \"...\", \"args\": {...}}], \"direct_reply\": \"...\", \"follow_up_chips\": [\"...\", \"...\"]}\n"
        "If the user already gave enough info or asks to run/analyze/navigate, set needs_tools=true and specify tool_calls. If they just said hi or asked a conceptual medical question, set needs_tools=false and write a helpful natural direct_reply (educational disclaimer included naturally when giving personal advice)."
    )
    planner_input = f"Current Form State:\n{json.dumps(patient_data)}\n\nConversation:\n{history_txt}\n\nUser: {message}"

    try:
        raw_plan, model_used = call_llm_raw(provider, api_key, planner_system, planner_input)
        plan = _parse_json_envelope(raw_plan)
    except Exception as exc:
        reply_text, ui_commands, quick_replies = natural_slot_autopilot(message, patient_data, active_model)
        return jsonify({
            "reply": f"{reply_text}\n\n_(LLM error `{exc}` — executed locally.)_",
            "mode": "autopilot-fallback",
            "provider": provider,
            "model": "Fallback",
            "ui_commands": ui_commands,
            "quick_replies": quick_replies,
        })

    tool_calls = plan.get("tool_calls") or []
    if not plan.get("needs_tools") or not tool_calls:
        return jsonify({
            "reply": plan.get("direct_reply") or raw_plan,
            "mode": "llm",
            "provider": provider,
            "model": model_used,
            "ui_commands": [],
            "quick_replies": plan.get("follow_up_chips") or [],
        })

    # Execute real ML tools and gather exact ground-truth metrics
    ui_commands, tool_outputs, _ = execute_heart_tools(tool_calls, patient_data, active_model)

    # Pass 2: LLM synthesizes exact computed outputs cleanly
    synth_system = (
        "You are CardioCoach AI. The website automation tools just executed on screen and returned REAL ML results below.\n"
        "Explain the exact result warmly in plain English (plus clinical clarity, top drivers, and What-If improvements). "
        "Remember: NEVER invent numbers — use ONLY the computed tool outputs below, and remind the user it's an educational statistical tool, not a medical diagnosis.\n"
        "Respond with valid JSON: {\"reply\": \"...\", \"follow_up_chips\": [\"...\", \"...\"]}"
    )
    synth_input = f"User Message: {message}\n\nExecuted UI Commands:\n{json.dumps(ui_commands)}\n\nReal ML Tool Outputs:\n{json.dumps(tool_outputs, indent=2)}"

    try:
        raw_final, model_used = call_llm_raw(provider, api_key, synth_system, synth_input)
        final_obj = _parse_json_envelope(raw_final)
        final_reply = final_obj.get("reply") or raw_final
        chips = final_obj.get("follow_up_chips") or plan.get("follow_up_chips") or []
    except Exception:
        pred = tool_outputs.get("prediction", {})
        final_reply = f"I've updated the site and ran the assessment on screen: **{pred.get('probability', '--')}% ({pred.get('risk_level', '')} Risk)**."
        chips = plan.get("follow_up_chips") or []

    return jsonify({
        "reply": final_reply,
        "mode": "llm-autonomous",
        "provider": provider,
        "model": model_used,
        "ui_commands": ui_commands,
        "quick_replies": chips,
        "tool_outputs": tool_outputs,
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5002))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(host="0.0.0.0", port=port, debug=debug)
