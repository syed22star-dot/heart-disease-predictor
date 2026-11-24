"""
core/features.py
----------------
Leakage-free clinical domain feature engineering and transformation utilities
for CardioInsight AI (scikit-learn 1.8.0 compatible).
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

RAW_FEATURE_ORDER = [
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

RAW_NUM_COLS = ["Age", "RestingBP", "Cholesterol", "FastingBS", "MaxHR", "Oldpeak"]
CAT_COLS = ["Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"]

ENGINEERED_ADDED_NUM_COLS = [
    "Missing_Cholesterol",
    "Missing_RestingBP",
    "HR_Reserve_Pct",
    "Rate_Pressure_Product",
    "Age_Oldpeak_Interaction",
    "BP_Chol_Risk_Index",
    "High_Oldpeak_Flag",
    "Exercise_Stress_Score",
]

ALL_ENGINEERED_NUM_COLS = RAW_NUM_COLS + ENGINEERED_ADDED_NUM_COLS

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
    "Missing_Cholesterol": "Missing Cholesterol Lab Flag",
    "Missing_RestingBP": "Missing Blood Pressure Flag",
    "HR_Reserve_Pct": "Chronotropic HR Reserve (% of 220-Age)",
    "Rate_Pressure_Product": "Rate-Pressure Product (BP x MaxHR / 1000)",
    "Age_Oldpeak_Interaction": "Age x Exercise ECG Shift",
    "BP_Chol_Risk_Index": "Combined BP-Cholesterol Burden",
    "High_Oldpeak_Flag": "Significant ST Depression (>= 1.0 mm)",
    "Exercise_Stress_Score": "Composite Functional Ischemia Score",
}

FRIENDLY_TRANSFORMED_NAMES = {
    "Age": "Age",
    "RestingBP": "Resting Blood Pressure",
    "Cholesterol": "Cholesterol Level",
    "FastingBS": "Fasting Blood Sugar > 120",
    "MaxHR": "Peak Exercise Heart Rate",
    "Oldpeak": "Exercise ECG Shift (Oldpeak)",
    "Missing_Cholesterol": "Missing Cholesterol Lab Flag",
    "Missing_RestingBP": "Missing Blood Pressure Flag",
    "HR_Reserve_Pct": "Chronotropic HR Reserve (%)",
    "Rate_Pressure_Product": "Rate-Pressure Product (Myocardial Load)",
    "Age_Oldpeak_Interaction": "Age x ST Depression Interaction",
    "BP_Chol_Risk_Index": "Vascular-Lipid Burden Index",
    "High_Oldpeak_Flag": "Elevated ST Shift Flag (>= 1.0 mm)",
    "Exercise_Stress_Score": "Composite Ischemia Stress Score",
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


class HeartClinicalFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Extracts validated cardiology & missingness-indicator features inside a scikit-learn
    Pipeline so fold imputation statistics are learned strictly on training folds.
    """

    def __init__(self, include_missing_flags=True, include_interactions=True):
        self.include_missing_flags = include_missing_flags
        self.include_interactions = include_interactions

    def fit(self, X, y=None):
        df = pd.DataFrame(X).copy()
        for col, default in [("RestingBP", 132.0), ("Cholesterol", 246.0), ("Age", 54.0), ("MaxHR", 136.0), ("Oldpeak", 0.9)]:
            s = pd.to_numeric(df[col], errors="coerce") if col in df.columns else pd.Series([default])
            if col in ("RestingBP", "Cholesterol"):
                s = s.mask(s <= 0, np.nan)
            mean_val = float(s.dropna().mean()) if not s.dropna().empty else default
            setattr(self, f"{col.lower()}_mean_", mean_val)
        return self

    def transform(self, X):
        df = pd.DataFrame(X).copy()

        raw_bp = pd.to_numeric(df["RestingBP"], errors="coerce")
        raw_chol = pd.to_numeric(df["Cholesterol"], errors="coerce")
        raw_age = pd.to_numeric(df["Age"], errors="coerce").fillna(getattr(self, "age_mean_", 54.0))
        raw_maxhr = pd.to_numeric(df["MaxHR"], errors="coerce").fillna(getattr(self, "maxhr_mean_", 136.0))
        raw_oldpeak = pd.to_numeric(df["Oldpeak"], errors="coerce").fillna(getattr(self, "oldpeak_mean_", 0.9))

        miss_chol = ((raw_chol.isna()) | (raw_chol <= 0)).astype(float)
        miss_bp = ((raw_bp.isna()) | (raw_bp <= 0)).astype(float)

        bp_clean = raw_bp.mask(raw_bp <= 0, np.nan)
        chol_clean = raw_chol.mask(raw_chol <= 0, np.nan)
        df["RestingBP"] = bp_clean
        df["Cholesterol"] = chol_clean

        bp_filled = bp_clean.fillna(getattr(self, "restingbp_mean_", 132.0))
        chol_filled = chol_clean.fillna(getattr(self, "cholesterol_mean_", 246.0))

        if self.include_missing_flags:
            df["Missing_Cholesterol"] = miss_chol
            df["Missing_RestingBP"] = miss_bp

        if self.include_interactions:
            predicted_max_hr = np.maximum(60.0, 220.0 - raw_age)
            df["HR_Reserve_Pct"] = raw_maxhr / predicted_max_hr
            df["Rate_Pressure_Product"] = (bp_filled * raw_maxhr) / 1000.0
            df["Age_Oldpeak_Interaction"] = raw_age * np.maximum(0.0, raw_oldpeak)
            df["BP_Chol_Risk_Index"] = (bp_filled / 120.0) * (chol_filled / 200.0)
            df["High_Oldpeak_Flag"] = (raw_oldpeak >= 1.0).astype(float)

            angina_score = (df["ExerciseAngina"].astype(str).str.upper() == "Y").astype(float)
            slope_map = {"Up": 0.0, "Down": 1.0, "Flat": 2.0}
            slope_score = df["ST_Slope"].astype(str).map(slope_map).fillna(0.0).astype(float)
            asy_score = (df["ChestPainType"].astype(str).str.upper() == "ASY").astype(float) * 1.5
            df["Exercise_Stress_Score"] = angina_score + slope_score + asy_score

        return df

    @staticmethod
    def summarize_patient_biomarkers(patient_dict, imputed_means=None):
        """Return human-readable engineered biomarker telemetry for a single patient."""
        means = imputed_means or {"RestingBP": 132.9, "Cholesterol": 246.6}
        age = float(patient_dict.get("Age", 50))
        raw_bp = patient_dict.get("RestingBP")
        raw_chol = patient_dict.get("Cholesterol")
        bp_missing = raw_bp is None or (isinstance(raw_bp, float) and np.isnan(raw_bp)) or float(raw_bp) <= 0
        chol_missing = raw_chol is None or (isinstance(raw_chol, float) and np.isnan(raw_chol)) or float(raw_chol) <= 0
        bp_val = float(means.get("RestingBP", 132.9)) if bp_missing else float(raw_bp)
        chol_val = float(means.get("Cholesterol", 246.6)) if chol_missing else float(raw_chol)
        max_hr = float(patient_dict.get("MaxHR", 150))
        oldpeak = float(patient_dict.get("Oldpeak", 0.0))

        hr_reserve = round((max_hr / max(60.0, 220.0 - age)) * 100.0, 1)
        rpp = round((bp_val * max_hr) / 1000.0, 1)
        bp_chol_idx = round((bp_val / 120.0) * (chol_val / 200.0), 2)
        age_oldpeak = round(age * max(0.0, oldpeak), 1)
        slope_score = {"Up": 0.0, "Down": 1.0, "Flat": 2.0}.get(str(patient_dict.get("ST_Slope", "Up")), 0.0)
        stress_score = round(
            (1.0 if str(patient_dict.get("ExerciseAngina", "N")).upper() == "Y" else 0.0)
            + slope_score
            + (1.5 if str(patient_dict.get("ChestPainType", "ATA")).upper() == "ASY" else 0.0),
            1,
        )

        return [
            {
                "key": "HR_Reserve_Pct",
                "label": "Chronotropic HR Reserve",
                "value": f"{hr_reserve}%",
                "numeric": hr_reserve,
                "status": "Healthy (>=85%)" if hr_reserve >= 85 else ("Borderline (75-84%)" if hr_reserve >= 75 else "Blunted (<75%)"),
                "note": "Peak HR vs age-predicted maximum (220 - Age).",
            },
            {
                "key": "Rate_Pressure_Product",
                "label": "Rate-Pressure Product (RPP)",
                "value": f"{rpp} k",
                "numeric": rpp,
                "status": "High Workload (>=22k)" if rpp >= 22.0 else "Moderate / Normal",
                "note": "Myocardial oxygen demand proxy: (RestingBP x MaxHR) / 1000.",
            },
            {
                "key": "BP_Chol_Risk_Index",
                "label": "Vascular-Lipid Burden Index",
                "value": f"{bp_chol_idx}x",
                "numeric": bp_chol_idx,
                "status": "Elevated (>=1.35x)" if bp_chol_idx >= 1.35 else "Within Target",
                "note": "Joint ratio vs 120 mmHg BP and 200 mg/dL cholesterol baseline.",
            },
            {
                "key": "Exercise_Stress_Score",
                "label": "Functional Ischemia Score",
                "value": f"{stress_score} / 4.5",
                "numeric": stress_score,
                "status": "Elevated Strain (>=2.0)" if stress_score >= 2.0 else "Low Stress Signal",
                "note": "Combines exertion angina, ST slope flatness, and silent symptom pattern.",
            },
            {
                "key": "Age_Oldpeak_Interaction",
                "label": "Age x ST Shift Load",
                "value": f"{age_oldpeak}",
                "numeric": age_oldpeak,
                "status": "Monitor (>=75)" if age_oldpeak >= 75 else "Low Load",
                "note": "Interaction between chronological age and exercise ECG depression.",
            },
            {
                "key": "Missingness_Flags",
                "label": "Missing-Lab Indicators",
                "value": f"Chol={int(chol_missing)}, BP={int(bp_missing)}",
                "numeric": int(chol_missing) + int(bp_missing),
                "status": "Imputed Signal Preserved" if (chol_missing or bp_missing) else "Complete Labs",
                "note": "Explicit missing-not-at-random flags preserved before mean imputation.",
            },
        ]
