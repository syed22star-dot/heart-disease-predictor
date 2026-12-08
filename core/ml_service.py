"""
core/ml_service.py
------------------
Model loading, multi-model inference (Baseline SVM, Baseline LR, Engineered SVM/LR/ExtraTrees, Hybrid Ensemble),
Counterfactual What-If simulation, Live A/B Variant Comparator, Decision Threshold simulation,
and Batch Cohort Screening for HeartScore v3.0.
"""

from datetime import datetime, timezone
import io
import json
import os
import random
import joblib
import numpy as np
import pandas as pd

from core.features import (
    CAT_COLS,
    FRIENDLY_RAW_NAMES,
    FRIENDLY_TRANSFORMED_NAMES,
    RAW_FEATURE_ORDER,
    RAW_NUM_COLS,
    HeartClinicalFeatureEngineer,
)


class HeartMLService:
    """Encapsulates all HeartScore ML assets, statistics, and inference workflows."""

    MODEL_FILES = {
        "svm": ("svm_heart.pkl", "SVM (Baseline 11 Feats)"),
        "logistic": ("logistic_heart.pkl", "Logistic Regression (Baseline)"),
        "eng_svm": ("engineered_svm_heart.pkl", "Engineered SVM (19 Feats)"),
        "eng_lr": ("engineered_lr_heart.pkl", "Engineered LR (19 Feats)"),
        "eng_et": ("engineered_et_heart.pkl", "Engineered Calibrated ExtraTrees"),
        "ensemble": ("ensemble_heart.pkl", "Hybrid Stacked Ensemble"),
    }

    def __init__(self, base_dir: str):
        self.base_dir = base_dir
        self.csv_path = os.path.join(base_dir, "heart.csv")
        self.metrics_path = os.path.join(base_dir, "heart_metrics.json")
        self.pipelines = {}
        self.metrics_cache = {}
        self.df_raw = None
        self.stats_cache = {}
        self.reload()

    def reload(self):
        self.pipelines = {}
        for key, (fname, _) in self.MODEL_FILES.items():
            fpath = os.path.join(self.base_dir, fname)
            if os.path.exists(fpath):
                try:
                    self.pipelines[key] = joblib.load(fpath)
                except Exception as exc:
                    print(f"[HeartMLService] Warning loading {fname}: {exc}")

        if os.path.exists(self.metrics_path):
            try:
                with open(self.metrics_path, "r", encoding="utf-8") as f:
                    self.metrics_cache = json.load(f)
            except Exception as exc:
                print(f"[HeartMLService] Warning loading heart_metrics.json: {exc}")

        if os.path.exists(self.csv_path):
            try:
                self.df_raw = pd.read_csv(self.csv_path)
            except Exception as exc:
                print(f"[HeartMLService] Warning loading heart.csv: {exc}")

        self.cohort_scores_df = self._build_cohort_reference()
        self.stats_cache = self._compute_dataset_stats()

    def _build_cohort_reference(self):
        if self.df_raw is None or not self.is_ready:
            return None
        try:
            ref_pipe = self.pipelines.get("ensemble") or self.pipelines.get("eng_svm") or self.pipelines["svm"]
            df_norm = self.df_raw[RAW_FEATURE_ORDER].copy()
            df_norm["RestingBP"] = pd.to_numeric(df_norm["RestingBP"], errors="coerce").replace(0, np.nan)
            df_norm["Cholesterol"] = pd.to_numeric(df_norm["Cholesterol"], errors="coerce").replace(0, np.nan)
            probs = ref_pipe.predict_proba(df_norm)[:, 1] * 100.0
            return pd.DataFrame({
                "Age": pd.to_numeric(self.df_raw["Age"], errors="coerce"),
                "Sex": self.df_raw["Sex"].astype(str),
                "HeartDisease": pd.to_numeric(self.df_raw["HeartDisease"], errors="coerce"),
                "pred_prob": probs,
            })
        except Exception as exc:
            print(f"[HeartMLService] Warning building cohort reference: {exc}")
            return None

    @property
    def is_ready(self) -> bool:
        return "svm" in self.pipelines and "logistic" in self.pipelines

    def get_primary_key(self) -> str:
        k = self.metrics_cache.get("selected_primary_key", "eng_et")
        if k in self.pipelines:
            return k
        return "eng_et" if "eng_et" in self.pipelines else ("ensemble" if "ensemble" in self.pipelines else "svm")

    def _compute_dataset_stats(self) -> dict:
        if self.df_raw is None:
            return {}
        df_raw = self.df_raw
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
        df_enc = pd.DataFrame({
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
        })
        corrs = df_enc.corr()["HeartDisease"].drop("HeartDisease")
        corrs_sorted = corrs.abs().sort_values(ascending=False)
        corrs_vals = corrs[corrs_sorted.index]
        stats["correlations"] = {
            "features": [FRIENDLY_TRANSFORMED_NAMES.get(f, f) for f in corrs_vals.index],
            "values": [round(float(v), 3) for v in corrs_vals.values],
        }
        return stats

    @staticmethod
    def _safe_float(val, default):
        if val is None or val == "" or (isinstance(val, float) and np.isnan(val)):
            return float(default)
        return float(val)

    def normalize_patient_payload(self, data: dict):
        age = self._safe_float(data.get("Age"), 50)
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
        fbs = 1 if int(self._safe_float(data.get("FastingBS"), 0)) == 1 else 0
        ecg = str(data.get("RestingECG", "Normal")).strip()
        if ecg not in ("Normal", "ST", "LVH"):
            ecg = "Normal"
        max_hr = self._safe_float(data.get("MaxHR"), 150)
        ex_angina = str(data.get("ExerciseAngina", "N")).strip().upper()
        if ex_angina not in ("Y", "N"):
            ex_angina = "N"
        oldpeak = self._safe_float(data.get("Oldpeak"), 0.0)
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
            means = self.metrics_cache.get("dataset", {}).get("imputed_train_means", {})
            details = ", ".join(f"{FRIENDLY_RAW_NAMES.get(f, f)} -> avg {means.get(f, 'mean')}" for f in imputed_fields)
            warnings_list.append(f"Missing readings were safely filled using dataset averages ({details}) while preserving explicit Missing-Flag indicators.")
        if age < 28 or age > 77:
            warnings_list.append(f"Note: Training cohort spans ages 28-77 (yours is {int(age)}), so interpret as an educational estimate.")
        return clean_dict, imputed_fields, warnings_list

    @staticmethod
    def classify_risk(prob_float: float):
        if prob_float < 0.35:
            return ("Low", "emerald", "Your indicators align with lower cardiovascular strain in the cohort. Keep up regular exercise, balanced meals, and preventive checkups.")
        if prob_float < 0.70:
            return ("Moderate", "amber", "Some indicators show moderate elevation. Reviewing blood pressure, cholesterol, and exercise recovery with a doctor is a smart next step.")
        return ("High", "rose", "Multiple indicators match patterns frequently seen in elevated-risk profiles. Please share these numbers with a qualified physician or cardiologist.")

    def _compute_lr_impacts(self, df_patient: pd.DataFrame):
        lr_pipe = self.pipelines["logistic"]
        pre = lr_pipe.named_steps["preprocess"]
        lr_model = lr_pipe.named_steps["model"]
        ohe = pre.named_transformers_["categorical"]
        feat_names = RAW_NUM_COLS + list(ohe.get_feature_names_out(CAT_COLS))
        X_trans = pre.transform(df_patient)[0]
        contribs = X_trans * lr_model.coef_[0]
        imputed_means = self.metrics_cache.get("dataset", {}).get("imputed_train_means", {})
        row = df_patient.iloc[0]

        impacts = []
        for i, feat in enumerate(feat_names):
            val_trans = float(X_trans[i])
            cont = float(contribs[i])
            if feat in CAT_COLS or "_" in feat:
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

    def _compute_perturbation_impacts(self, pipe, clean_dict: dict, base_prob: float):
        means = self.metrics_cache.get("dataset", {}).get("imputed_train_means", {})
        neutral_baseline = {
            "Age": means.get("Age", 53.85), "RestingBP": means.get("RestingBP", 132.87),
            "Cholesterol": means.get("Cholesterol", 246.56), "FastingBS": 0,
            "MaxHR": means.get("MaxHR", 136.38), "Oldpeak": means.get("Oldpeak", 0.87),
            "Sex": "F", "ChestPainType": "ATA", "RestingECG": "Normal", "ExerciseAngina": "N", "ST_Slope": "Up",
        }
        perturbed_df = pd.DataFrame([{**clean_dict, feat: neutral_baseline[feat]} for feat in RAW_FEATURE_ORDER])[RAW_FEATURE_ORDER]
        base_probs = pipe.predict_proba(perturbed_df)[:, 1]
        impacts = []
        for idx, feat in enumerate(RAW_FEATURE_ORDER):
            delta_pct = float(base_prob - base_probs[idx]) * 100.0
            raw_val = clean_dict[feat]
            display_val = f"{means.get(feat, 'Mean')} (avg)" if isinstance(raw_val, float) and np.isnan(raw_val) else raw_val
            impacts.append({
                "feature": feat,
                "friendly_name": FRIENDLY_RAW_NAMES.get(feat, feat),
                "raw_value": display_val,
                "contribution": round(delta_pct, 2),
                "unit_label": "% risk impact",
                "direction": "increase" if delta_pct > 0 else "decrease",
                "importance": round(abs(delta_pct), 2),
            })
        impacts.sort(key=lambda x: x["importance"], reverse=True)
        return impacts

    def run_prediction(self, data: dict, selected_model=None) -> dict:
        clean_dict, imputed_fields, warnings_list = self.normalize_patient_payload(data)
        df_patient = pd.DataFrame([clean_dict])[RAW_FEATURE_ORDER]

        model_scores = {}
        for key, (_, display) in self.MODEL_FILES.items():
            pipe = self.pipelines.get(key)
            if pipe is not None:
                p = float(pipe.predict_proba(df_patient)[0][1])
                bench = next((b for b in self.metrics_cache.get("benchmarks", []) if b.get("key") == key), {})
                model_scores[key] = {
                    "key": key,
                    "label": display,
                    "probability": round(p * 100, 1),
                    "prediction": int(p >= 0.5),
                    "risk_level": self.classify_risk(p)[0],
                    "cv_accuracy": round(float(bench["cv_accuracy"]) * 100, 2) if bench.get("cv_accuracy") else None,
                    "test_roc_auc": round(float(bench["test_roc_auc"]), 4) if bench.get("test_roc_auc") else None,
                    "brier_score": bench.get("brier_score"),
                }

        chosen = str(selected_model or self.get_primary_key()).lower()
        if chosen not in self.pipelines:
            chosen = self.get_primary_key()

        primary_pipe = self.pipelines[chosen]
        primary_prob = float(primary_pipe.predict_proba(df_patient)[0][1])
        risk_level, risk_color, risk_desc = self.classify_risk(primary_prob)

        if chosen == "logistic":
            active_impacts = self._compute_lr_impacts(df_patient)
        else:
            active_impacts = self._compute_perturbation_impacts(primary_pipe, clean_dict, primary_prob)

        svm_impacts = self._compute_perturbation_impacts(self.pipelines["svm"], clean_dict, model_scores["svm"]["probability"] / 100.0)
        lr_impacts = self._compute_lr_impacts(df_patient)

        means = self.metrics_cache.get("dataset", {}).get("imputed_train_means", {})
        resolved_inputs = {k: (means.get(k) if isinstance(v, float) and np.isnan(v) else v) for k, v in clean_dict.items()}
        engineered_biomarkers = HeartClinicalFeatureEngineer.summarize_patient_biomarkers(clean_dict, means)

        ctrl_score = model_scores.get("svm", {})
        var_key = self.get_primary_key()
        var_score = model_scores.get(var_key, {})

        all_preds = [m["prediction"] for m in model_scores.values()]
        agree_all = len(set(all_preds)) <= 1 if all_preds else True
        svm_prob_val = ctrl_score.get("probability", 0.0)
        lr_prob_val = model_scores.get("logistic", {}).get("probability", 0.0)

        bench_chosen = next((b for b in self.metrics_cache.get("benchmarks", []) if b.get("key") == chosen), {})
        cv_str = f"{round(float(bench_chosen['cv_accuracy'])*100, 2)}% CV" if bench_chosen.get("cv_accuracy") else "Validated"
        auc_str = f"{round(float(bench_chosen['test_roc_auc']), 3)} AUC" if bench_chosen.get("test_roc_auc") else ""
        active_label = f"{self.MODEL_FILES[chosen][1]} · {cv_str}" + (f" · {auc_str}" if auc_str else "")
        cohort_insight = self.compute_heart_age_and_cohort(clean_dict, primary_prob)
        verdict_pie, care_suitability, input_reliability = self.compute_heart_verdict_bundle(clean_dict, imputed_fields, primary_prob)

        return {
            "active_model": chosen,
            "active_model_label": active_label,
            "probability": round(primary_prob * 100, 1),
            "prediction": int(primary_prob >= 0.5),
            "risk_level": risk_level,
            "risk_color": risk_color,
            "risk_description": risk_desc,
            "heart_age": cohort_insight,
            "care_verdict_pie": verdict_pie,
            "care_suitability": care_suitability,
            "input_reliability": input_reliability,
            "feature_impacts": active_impacts,
            "lr_impacts": lr_impacts,
            "svm_impacts": svm_impacts,
            "engineered_biomarkers": engineered_biomarkers,
            "models": model_scores,
            "ab_live": {
                "control_key": "svm",
                "control": ctrl_score,
                "variant_key": var_key,
                "variant": var_score,
                "delta_prob": round(float(var_score.get("probability", 0.0) - ctrl_score.get("probability", 0.0)), 1),
                "decision_flip": bool(var_score.get("prediction") != ctrl_score.get("prediction")),
                "all_models_agree": agree_all,
            },
            "comparison": {
                "svm": ctrl_score,
                "logistic": model_scores.get("logistic", {}),
                "agree": int(ctrl_score.get("prediction", 0)) == int(model_scores.get("logistic", {}).get("prediction", 0)),
                "probability_gap": round(abs(svm_prob_val - lr_prob_val), 1),
            },
            "imputed_fields": imputed_fields,
            "warnings": warnings_list,
            "resolved_inputs": resolved_inputs,
        }

    def run_ab_compare(self, data: dict, control_key="svm", variant_key="eng_et") -> dict:
        pred = self.run_prediction(data, selected_model=variant_key)
        c_key = control_key if control_key in pred["models"] else "svm"
        v_key = variant_key if variant_key in pred["models"] else self.get_primary_key()
        ctrl = pred["models"][c_key]
        var = pred["models"][v_key]
        stat_key = (
            "control_vs_cv_champion"
            if v_key == "eng_et"
            else ("control_vs_ensemble" if v_key == "ensemble" else ("control_vs_engineered_svm" if v_key == "eng_svm" else "baseline_svm_vs_lr"))
        )
        cohort_ab = (self.metrics_cache.get("ab_tests") or {}).get(stat_key, {})
        return {
            "control": ctrl,
            "variant": var,
            "delta_pct": round(var["probability"] - ctrl["probability"], 1),
            "decision_flip": bool(var["prediction"] != ctrl["prediction"]),
            "engineered_biomarkers": pred["engineered_biomarkers"],
            "cohort_statistics": cohort_ab,
            "all_models": pred["models"],
        }

    def compute_whatif_scenarios(self, data: dict, selected_model=None):
        clean_dict, _, _ = self.normalize_patient_payload(data)
        means = self.metrics_cache.get("dataset", {}).get("imputed_train_means", {})
        curr_bp = means.get("RestingBP", 132.87) if np.isnan(clean_dict["RestingBP"]) else clean_dict["RestingBP"]
        curr_chol = means.get("Cholesterol", 246.56) if np.isnan(clean_dict["Cholesterol"]) else clean_dict["Cholesterol"]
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

        chosen = str(selected_model or self.get_primary_key()).lower()
        pipe = self.pipelines.get(chosen) or self.pipelines["svm"]
        base_df = pd.DataFrame([clean_dict])[RAW_FEATURE_ORDER]
        base_prob = float(pipe.predict_proba(base_df)[0][1]) * 100.0
        mod_df = pd.DataFrame([item[3] for item in scenarios])[RAW_FEATURE_ORDER]
        mod_probs = pipe.predict_proba(mod_df)[:, 1] * 100.0
        results = [{
            "id": sid, "label": label, "patch": patch,
            "before_prob": round(base_prob, 1), "after_prob": round(float(mod_probs[idx]), 1),
            "delta_pct": round(float(mod_probs[idx]) - base_prob, 1),
        } for idx, (sid, label, patch, _) in enumerate(scenarios)]
        results.sort(key=lambda r: r["delta_pct"])
        return round(base_prob, 1), results

    def compute_threshold_metrics(self, threshold=0.5, model_key="ensemble") -> dict:
        threshold = min(0.95, max(0.05, float(threshold)))
        eval_data = self.metrics_cache.get("heldout_eval") or {}
        y_true = np.array(eval_data.get("y_true", []))
        prob_key_map = {
            "svm": "svm_probs",
            "logistic": "logistic_probs",
            "eng_svm": "eng_svm_probs",
            "eng_lr": "eng_lr_probs",
            "ensemble": "ensemble_probs",
        }
        m_key = str(model_key or "ensemble").lower()
        probs = np.array(eval_data.get(prob_key_map.get(m_key, "svm_probs"), eval_data.get("svm_probs", [])))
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
        odds = threshold / max(1e-6, 1.0 - threshold)
        net_benefit = (tp / len(y_true)) - (fp / len(y_true)) * odds
        return {
            "threshold": round(threshold, 2), "model": m_key,
            "tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "accuracy": round(acc * 100, 2), "sensitivity_recall": round(sens * 100, 2),
            "specificity": round(spec * 100, 2), "precision": round(prec * 100, 2),
            "f1": round(f1 * 100, 2), "net_benefit": round(float(net_benefit), 4),
        }

    def run_batch(self, df_input: pd.DataFrame) -> dict:
        df_input.columns = [str(c).strip() for c in df_input.columns]
        missing_cols = [c for c in RAW_FEATURE_ORDER if c not in df_input.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {', '.join(missing_cols)}")
        if len(df_input) > 2000:
            df_input = df_input.head(2000).copy()

        normalized_rows, row_imputed_flags = [], []
        imputed_counts = 0
        for _, row in df_input.iterrows():
            clean_dict, imp_fields, _ = self.normalize_patient_payload(row.to_dict())
            normalized_rows.append(clean_dict)
            if imp_fields:
                imputed_counts += 1
            row_imputed_flags.append(", ".join(imp_fields) if imp_fields else "None")

        batch_df = pd.DataFrame(normalized_rows)[RAW_FEATURE_ORDER]
        svm_probs = self.pipelines["svm"].predict_proba(batch_df)[:, 1] * 100.0
        lr_probs = self.pipelines["logistic"].predict_proba(batch_df)[:, 1] * 100.0
        ens_pipe = self.pipelines.get(self.get_primary_key()) or self.pipelines.get("eng_svm") or self.pipelines["svm"]
        ens_probs = ens_pipe.predict_proba(batch_df)[:, 1] * 100.0

        results = []
        high_cnt = mod_cnt = low_cnt = agree_cnt = 0
        for idx in range(len(batch_df)):
            sp = round(float(svm_probs[idx]), 1)
            lp = round(float(lr_probs[idx]), 1)
            ep = round(float(ens_probs[idx]), 1)
            tier, _, _ = self.classify_risk(ep / 100.0)
            if tier == "High":
                high_cnt += 1
            elif tier == "Moderate":
                mod_cnt += 1
            else:
                low_cnt += 1
            if int(ep >= 50.0) == int(sp >= 50.0):
                agree_cnt += 1
            orig_row = df_input.iloc[idx].to_dict()
            results.append({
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
                "ensemble_probability": ep,
                "ab_delta": round(ep - sp, 1),
                "risk_tier": tier,
                "models_agree": int(ep >= 50.0) == int(sp >= 50.0),
                "imputed_fields": row_imputed_flags[idx],
            })
        total = len(results)
        return {
            "summary": {
                "total_patients": total,
                "high_risk_count": high_cnt,
                "moderate_risk_count": mod_cnt,
                "low_risk_count": low_cnt,
                "avg_svm_risk": round(float(np.mean(svm_probs)), 1),
                "avg_lr_risk": round(float(np.mean(lr_probs)), 1),
                "avg_ensemble_risk": round(float(np.mean(ens_probs)), 1),
                "model_agreement_rate": round((agree_cnt / total) * 100.0, 1),
                "imputed_rows_count": imputed_counts,
            },
            "rows": results,
            "csv_export": pd.DataFrame(results).to_csv(index=False),
        }

    def get_samples(self, limit=918) -> list:
        if self.df_raw is None:
            return []
        limit = min(max(int(limit), 1), 918)
        samples = self.df_raw.head(limit).to_dict(orient="records")
        first_names = ["John", "Emily", "Michael", "Sarah", "David", "Jessica", "James", "Sophia", "Robert", "Isabella", "William", "Mia", "Joseph", "Olivia", "Daniel", "Charlotte"]
        last_names = ["Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller", "Davis", "Rodriguez", "Martinez", "Wilson", "Anderson", "Taylor", "Moore", "Jackson", "Martin"]
        for i, s in enumerate(samples):
            rng = random.Random(i)
            s["RecordID"] = f"UCI-{i + 1:04d}"
            s["Name"] = f"{rng.choice(first_names)} {rng.choice(last_names)}"
        return samples

    def compute_heart_age_and_cohort(self, clean_dict: dict, primary_prob: float) -> dict:
        age = int(round(clean_dict.get("Age", 50)))
        sex = str(clean_dict.get("Sex", "M"))
        prob_pct = round(float(primary_prob) * 100.0, 1)
        band_low, band_high = max(20, age - 5), min(90, age + 5)

        if getattr(self, "cohort_scores_df", None) is None or self.cohort_scores_df.empty:
            return {
                "calendar_age": age,
                "estimated_heart_age": age,
                "age_gap_years": 0,
                "peer_count": 0,
                "peer_avg_risk": prob_pct,
                "lower_than_peers_pct": 50,
                "band_label": f"Ages {band_low}-{band_high}",
                "summary": "Cohort benchmark unavailable.",
            }

        df_c = self.cohort_scores_df
        same_age_sex = df_c[(df_c["Age"] >= band_low) & (df_c["Age"] <= band_high) & (df_c["Sex"] == sex)]
        if len(same_age_sex) >= 25:
            peers = same_age_sex
            scope = f"{'Men' if sex == 'M' else 'Women'} aged {band_low}-{band_high}"
        else:
            same_age = df_c[(df_c["Age"] >= band_low) & (df_c["Age"] <= band_high)]
            if len(same_age) >= 20:
                peers = same_age
                scope = f"Adults aged {band_low}-{band_high}"
            else:
                peers = df_c
                scope = "All 918 cohort adults"

        peer_avg = round(float(peers["pred_prob"].mean()), 1)
        higher_cnt = int((peers["pred_prob"] > prob_pct).sum())
        lower_than_pct = int(round((higher_cnt / max(len(peers), 1)) * 100))
        gap_years = int(round(np.clip((prob_pct - peer_avg) * 0.22, -12, 18)))
        heart_age = int(np.clip(age + gap_years, 22, 88))

        if gap_years <= -2:
            summary = f"Estimated heart strain age {heart_age} ({abs(gap_years)} yrs younger than {age}) — lower modeled risk than {lower_than_pct}% of {scope.lower()} (peer avg {peer_avg}%)."
        elif gap_years >= 3:
            summary = f"Estimated heart strain age {heart_age} (+{gap_years} yrs above {age}) — higher modeled strain than {100 - lower_than_pct}% of {scope.lower()} (peer avg {peer_avg}%)."
        else:
            summary = f"Estimated heart strain age {heart_age} closely matches your calendar age ({age}), tracking near the peer average ({peer_avg}% across n={len(peers)})."

        return {
            "calendar_age": age,
            "estimated_heart_age": heart_age,
            "age_gap_years": gap_years,
            "peer_count": int(len(peers)),
            "peer_avg_risk": peer_avg,
            "lower_than_peers_pct": lower_than_pct,
            "band_label": scope,
            "summary": summary,
        }

    def compute_heart_verdict_bundle(self, clean_dict: dict, imputed_fields: list, primary_prob: float) -> tuple[dict, dict, dict]:
        """Return 4-tier Care Verdict Pie, Self-Care vs Doctor Clearance badge, and Data Purity score."""
        p_pct = round(float(primary_prob) * 100.0, 1)
        ex_ang = str(clean_dict.get("ExerciseAngina", "N"))
        bp = float(clean_dict.get("RestingBP", 125)) if not (isinstance(clean_dict.get("RestingBP"), float) and np.isnan(clean_dict.get("RestingBP"))) else 130.0
        oldpeak = float(clean_dict.get("Oldpeak", 0.0))

        centers = [
            ("low_keep", "Keep Healthy Routine", "#059669", 14.0),
            ("tune_habits", "Lifestyle Tune-Up", "#0284c7", 36.0),
            ("checkup", "Schedule Checkup", "#d97706", 60.0),
            ("doctor_now", "Prompt Doctor Review", "#e11d48", 85.0),
        ]
        raw_w = [(k, lbl, col, 100.0 / (1.0 + ((p_pct - ctr) / 18.0) ** 2)) for k, lbl, col, ctr in centers]
        tot = sum(x[3] for x in raw_w) or 1.0
        slices = []
        acc = 0
        for idx, (k, lbl, col, w) in enumerate(raw_w):
            pct = round((w / tot) * 100) if idx < len(raw_w) - 1 else max(0, 100 - acc)
            acc += pct
            slices.append({"key": k, "label": lbl, "pct": int(pct), "color": col})
        win = max(slices, key=lambda s: s["pct"])
        headlines = {
            "low_keep": ("Healthy Range — Keep Going!", "Modeled strain is low; regular walking & routine preventive checks fit well."),
            "tune_habits": ("Good Time for Lifestyle Tune-Up", "Modifiable pressure, fitness, or sugar tweaks can noticeably lower modeled strain."),
            "checkup": ("Book a Routine Clinic Checkup", "Moderate strain signals detected — worth reviewing blood pressure & fasting labs with a doctor."),
            "doctor_now": ("Prompt Doctor Consultation Advised", "Strong risk cues aligned in the model; share this report with a qualified physician soon."),
        }
        hl, rsn = headlines[win["key"]]
        verdict_pie = {"winning_key": win["key"], "winning_label": win["winning_label"] if "winning_label" in win else win["label"], "headline": hl, "reason": rsn, "slices": slices}

        if ex_ang == "Y" or p_pct >= 65.0 or oldpeak >= 2.0:
            care_suitability = {
                "tier": "doctor_first",
                "short_badge": "Medical Clearance First",
                "emoji": "🩺",
                "reason": "Exertion chest discomfort or high modeled strain is present — get clinician clearance before vigorous exercise.",
            }
        elif p_pct >= 35.0 or bp >= 136 or len(imputed_fields) >= 1:
            care_suitability = {
                "tier": "guided_care",
                "short_badge": "Gentle Habits + Checkup",
                "emoji": "⚠️",
                "reason": "Safe for light daily walks; schedule standard cuff/lipid checks to confirm exact baselines.",
            }
        else:
            care_suitability = {
                "tier": "self_care",
                "short_badge": "Safe Home Fitness & Prevention",
                "emoji": "🏃",
                "reason": "No high-strain exertion red flags detected — ideal for brisk daily walking and heart-healthy meals.",
            }

        total_fields = 11
        direct_cnt = total_fields - len(imputed_fields)
        purity_pct = round((direct_cnt / total_fields) * 100.0, 1)
        input_reliability = {
            "direct_count": direct_cnt,
            "total_fields": total_fields,
            "imputed_count": len(imputed_fields),
            "cleanliness_pct": purity_pct,
            "summary": f"{direct_cnt}/{total_fields} direct clinical readings · {len(imputed_fields)} cohort-imputed" if imputed_fields else f"{total_fields}/{total_fields} direct clinical readings (100% direct)",
        }
        return verdict_pie, care_suitability, input_reliability

    def build_action_plan(self, data: dict, target_risk_pct: float = 25.0, selected_model=None) -> dict:
        pred = self.run_prediction(data, selected_model=selected_model)
        chosen = pred["active_model"]
        pipe = self.pipelines[chosen]
        clean_dict, imputed_fields, _ = self.normalize_patient_payload(data)
        resolved = dict(pred["resolved_inputs"])
        base_prob = float(pred["probability"])
        age = int(round(resolved.get("Age", 50)))
        bp = float(resolved.get("RestingBP", 130))
        chol = float(resolved.get("Cholesterol", 220))
        fbs = int(resolved.get("FastingBS", 0))
        max_hr = float(resolved.get("MaxHR", 140))
        ex_ang = str(resolved.get("ExerciseAngina", "N"))
        oldpeak = float(resolved.get("Oldpeak", 0.0))
        st_slope = str(resolved.get("ST_Slope", "Up"))
        cp = str(resolved.get("ChestPainType", "ASY"))

        target_hr = min(176, int(round(0.84 * max(110, 220 - age))))
        candidates = []
        if bp > 124:
            candidates.append({
                "key": "bp_control",
                "title": f"Steadier Blood Pressure (118 mmHg vs {int(round(bp))})",
                "category": "lifestyle",
                "why_it_helps": "Lower resting systolic pressure reduces daily arterial strain and Rate-Pressure workload.",
                "patch": {"RestingBP": 118},
            })
        if max_hr < target_hr - 6:
            candidates.append({
                "key": "aerobic_fitness",
                "title": f"Gradual Cardio Stamina (+{int(round(min(22, target_hr - max_hr)))} bpm peak capacity)",
                "category": "lifestyle",
                "why_it_helps": "Consistent brisk walking improves heart-rate reserve during exertion.",
                "patch": {"MaxHR": int(round(min(target_hr, max_hr + 20)))},
            })
        if fbs == 1:
            candidates.append({
                "key": "sugar_control",
                "title": "Normalize Fasting Blood Sugar (<120 mg/dL)",
                "category": "lifestyle",
                "why_it_helps": "Stable glucose reduces long-term vascular stiffness and endothelial irritation.",
                "patch": {"FastingBS": 0},
            })
        if "Cholesterol" not in imputed_fields and chol > 205:
            candidates.append({
                "key": "lipid_care",
                "title": f"Lower LDL/Cholesterol Toward 185 mg/dL (from {int(round(chol))})",
                "category": "lifestyle",
                "why_it_helps": "Improving blood lipids reduces plaque buildup pressure over time.",
                "patch": {"Cholesterol": 185},
            })
        if ex_ang == "Y" or st_slope != "Up" or oldpeak >= 1.2:
            patch_clin = {}
            if ex_ang == "Y":
                patch_clin["ExerciseAngina"] = "N"
            if st_slope != "Up":
                patch_clin["ST_Slope"] = "Up"
            if oldpeak >= 1.2:
                patch_clin["Oldpeak"] = 0.4
            candidates.append({
                "key": "clinical_followup",
                "title": "Resolve Exertion Symptoms / Stress-Recovery With Doctor",
                "category": "clinical_followup",
                "why_it_helps": "Tracks the combined impact if medical care resolves chest tightness or flat ECG recovery.",
                "patch": patch_clin,
            })

        def _score_state(state_dict):
            c_d, _, _ = self.normalize_patient_payload(state_dict)
            df_s = pd.DataFrame([c_d])[RAW_FEATURE_ORDER]
            return round(float(pipe.predict_proba(df_s)[0][1]) * 100.0, 1)

        steps = []
        running_state = dict(data)
        running_prob = base_prob
        combined_patch = {}
        remaining = list(candidates)
        while remaining and (running_prob > target_risk_pct or not steps):
            scored = []
            for cand in remaining:
                trial = {**running_state, **cand["patch"]}
                after_p = _score_state(trial)
                scored.append((after_p - running_prob, after_p, cand))
            scored.sort(key=lambda item: item[0])
            best_delta, best_after, best_cand = scored[0]
            if best_delta >= -0.3 and steps:
                break
            steps.append({
                "step": len(steps) + 1,
                "key": best_cand["key"],
                "title": best_cand["title"],
                "category": best_cand["category"],
                "why_it_helps": best_cand["why_it_helps"],
                "before_pct": running_prob,
                "after_pct": best_after,
                "step_delta_pct": round(best_after - running_prob, 1),
                "patch": best_cand["patch"],
            })
            running_state.update(best_cand["patch"])
            combined_patch.update(best_cand["patch"])
            running_prob = best_after
            remaining.remove(best_cand)

        max_hr_theory = max(115, 220 - age)
        if ex_ang == "Y" or base_prob >= 70.0:
            zone_low = int(round(0.45 * max_hr_theory))
            zone_high = int(round(0.60 * max_hr_theory))
            zone_note = "Because chest tightness or elevated strain is flagged, stay at a gentle conversational pace until cleared by a clinician."
        else:
            zone_low = int(round(0.55 * max_hr_theory))
            zone_high = int(round(0.70 * max_hr_theory))
            zone_note = "Target comfortable brisk-walk heart rate where you can still speak full sentences easily."

        # Playful everyday habit stress tests (all scored with real active pipeline)
        habit_specs = [
            {
                "id": "walk_90d",
                "label": "Walk 30m Daily (12 Weeks)",
                "badge": "Daily Habit",
                "tone": "positive",
                "patch": {"RestingBP": max(112, int(round(bp - 8))), "MaxHR": min(185, int(round(max_hr + 12)))},
            },
            {
                "id": "dash_meals",
                "label": "Heart-Smart Meals & Low Salt",
                "badge": "Nutrition",
                "tone": "positive",
                "patch": {
                    "RestingBP": max(114, int(round(bp - 10))),
                    **({"Cholesterol": max(170, int(round(chol - 25)))} if "Cholesterol" not in imputed_fields else {}),
                },
            },
            {
                "id": "stress_week",
                "label": "High-Stress / Poor Sleep Week",
                "badge": "Stress Test",
                "tone": "caution",
                "patch": {"RestingBP": min(190, int(round(bp + 14))), "MaxHR": max(85, int(round(max_hr - 8)))},
            },
        ]
        life_scenarios = []
        for spec in habit_specs:
            sim_prob = _score_state({**data, **spec["patch"]})
            sim_age = self.compute_heart_age_and_cohort({**clean_dict, **spec["patch"]}, sim_prob / 100.0)["estimated_heart_age"]
            life_scenarios.append({
                "id": spec["id"],
                "label": spec["label"],
                "badge": spec["badge"],
                "tone": spec["tone"],
                "before_pct": base_prob,
                "after_pct": sim_prob,
                "delta_pct": round(sim_prob - base_prob, 1),
                "projected_heart_age": sim_age,
                "patch": spec["patch"],
            })

        weekly_plan = [
            {"days": "Mon · Wed · Fri", "habit": f"25-30 min walk keeping pulse near {zone_low}-{zone_high} bpm", "focus": "Cardio Reserve"},
            {"days": "Tue · Thu", "habit": "Swap salty packaged snacks for potassium-rich fruit, oats, or unsalted nuts" if bp >= 128 else "15 min post-dinner stroll + stretch break to keep vessels supple", "focus": "Blood Pressure & Vessels"},
            {"days": "Sat", "habit": "Log morning resting BP twice while seated quietly for 5 minutes", "focus": "Baseline Tracking"},
            {"days": "Sun", "habit": "Prep balanced high-fiber lunches + prioritize 7.5 hrs recovery sleep", "focus": "Stress & Lipids"},
        ]

        doctor_questions = []
        if "Cholesterol" in imputed_fields or "RestingBP" in imputed_fields:
            doctor_questions.append("Since lab BP or cholesterol values were missing today, can we schedule a simple fasting lipid and cuff check?")
        if bp >= 130:
            doctor_questions.append(f"My resting systolic BP is around {int(round(bp))} mmHg — what home blood-pressure goal works best for my age ({age})?")
        if ex_ang == "Y" or cp in ("TA", "ASY") and base_prob >= 45:
            doctor_questions.append("I noted exertion chest discomfort or atypical signals — would a supervised exercise stress ECG help rule out coronary strain?")
        if st_slope != "Up" or oldpeak >= 1.0:
            doctor_questions.append(f"My ECG recovery showed ST slope '{st_slope}' and {oldpeak} mm shift — should we review those trace details together?")
        if fbs == 1:
            doctor_questions.append("With fasting blood sugar flagged >120 mg/dL, should we check HbA1c for a 3-month average?")
        if len(doctor_questions) < 3:
            doctor_questions.append("Based on my current labs and lifestyle, how often should I repeat routine heart checkups?")

        clinic_summary_text = (
            f"HeartScore Screening Note (Educational ML Summary - Not a Diagnosis)\n"
            f"Profile: {age}y {'Male' if resolved.get('Sex') == 'M' else 'Female'} | Modeled Risk: {base_prob}% ({pred['risk_level']})\n"
            f"Cohort Heart-Strain Age: {pred['heart_age']['estimated_heart_age']} yrs (Peer Avg {pred['heart_age']['peer_avg_risk']}%)\n"
            f"Key Inputs: BP {int(round(bp))} mmHg{' (avg imputed)' if 'RestingBP' in imputed_fields else ''}, "
            f"Chol {int(round(chol))} mg/dL{' (avg imputed)' if 'Cholesterol' in imputed_fields else ''}, "
            f"Peak HR {int(round(max_hr))} bpm, Fasting Sugar {'>120' if fbs == 1 else '<=120'}\n"
            f"Questions for Clinician:\n" + "\n".join(f"- {q}" for q in doctor_questions)
        )

        return {
            "active_model": pred["active_model_label"],
            "baseline_prob": base_prob,
            "target_risk_pct": round(float(target_risk_pct), 1),
            "projected_final_prob": running_prob,
            "total_drop_pct": round(running_prob - base_prob, 1),
            "reached_target": bool(running_prob <= target_risk_pct),
            "heart_age": pred["heart_age"],
            "care_verdict_pie": pred["care_verdict_pie"],
            "care_suitability": pred["care_suitability"],
            "input_reliability": pred["input_reliability"],
            "steps": steps,
            "combined_patch": combined_patch,
            "walking_zone": {
                "low_bpm": zone_low,
                "high_bpm": zone_high,
                "note": zone_note,
            },
            "life_scenarios": life_scenarios,
            "weekly_plan": weekly_plan,
            "doctor_questions": doctor_questions,
            "clinic_summary_text": clinic_summary_text,
        }

    def save_feedback(self, data: dict) -> dict:
        rating = int(data.get("rating", 0))
        if rating < 1 or rating > 5:
            raise ValueError("Rating must be between 1 and 5.")
        role = str(data.get("role", "Visitor")).strip()[:40] or "Visitor"
        helpful = bool(data.get("helpful", True))
        comment = str(data.get("comment", "")).strip()[:500]
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "rating": rating,
            "role": role,
            "helpful": helpful,
            "comment": comment,
        }
        fb_path = os.path.join(self.base_dir, "feedback_log.jsonl")
        with open(fb_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
        return self.get_feedback_summary()

    def get_feedback_summary(self) -> dict:
        fb_path = os.path.join(self.base_dir, "feedback_log.jsonl")
        items = []
        if os.path.exists(fb_path):
            with open(fb_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        try:
                            items.append(json.loads(line))
                        except Exception:
                            pass
        cnt = len(items)
        avg = round(sum(i.get("rating", 5) for i in items) / cnt, 2) if cnt else None
        clinician_cnt = sum(1 for i in items if "clinician" in str(i.get("role", "")).lower() or "doctor" in str(i.get("role", "")).lower())
        return {
            "total_reviews": cnt,
            "avg_rating": avg,
            "clinician_reviews": clinician_cnt,
            "recent": items[-5:][::-1],
        }
