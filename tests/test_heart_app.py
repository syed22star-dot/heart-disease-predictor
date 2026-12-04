"""Tests for HeartScore v3.0 ML feature engineering, API routes, and autonomous agent."""

import sys
import os
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import app, ml_service
from core.features import HeartClinicalFeatureEngineer, RAW_FEATURE_ORDER


def test_feature_engineer_preserves_missing_flags_without_leakage():
    df = pd.DataFrame([
        {"Age": 55, "Sex": "M", "ChestPainType": "ASY", "RestingBP": 0, "Cholesterol": 0, "FastingBS": 1, "RestingECG": "Normal", "MaxHR": 130, "ExerciseAngina": "Y", "Oldpeak": 2.0, "ST_Slope": "Flat"},
        {"Age": 42, "Sex": "F", "ChestPainType": "ATA", "RestingBP": 120, "Cholesterol": 210, "FastingBS": 0, "RestingECG": "Normal", "MaxHR": 170, "ExerciseAngina": "N", "Oldpeak": 0.0, "ST_Slope": "Up"},
    ])[RAW_FEATURE_ORDER]
    eng = HeartClinicalFeatureEngineer().fit(df)
    out = eng.transform(df)
    assert out.loc[0, "Missing_Cholesterol"] == 1.0
    assert out.loc[0, "Missing_RestingBP"] == 1.0
    assert out.loc[1, "Missing_Cholesterol"] == 0.0
    assert pd.isna(out.loc[0, "Cholesterol"])
    assert out.loc[0, "High_Oldpeak_Flag"] == 1.0
    assert out.loc[0, "Exercise_Stress_Score"] == 4.5


def test_health_and_benchmarks_endpoints():
    client = app.test_client()
    r = client.get("/health")
    assert r.status_code == 200
    d = r.get_json()
    assert d["status"] == "healthy"
    assert d["version"] == "3.0.0"
    assert d["models_loaded"]["ensemble"] is True

    rb = client.get("/api/benchmarks")
    assert rb.status_code == 200
    bm = rb.get_json()
    assert len(bm["benchmarks"]) >= 6
    assert len(bm["scaling_ablation"]) >= 6
    assert "control_vs_ensemble" in bm["ab_tests"]
    assert "thresholds" in bm["decision_curve"]


def test_predict_ab_compare_whatif_threshold_and_batch():
    client = app.test_client()
    patient = {
        "Age": 58, "Sex": "M", "ChestPainType": "ASY", "RestingBP": 148,
        "Cholesterol": 0, "FastingBS": 1, "RestingECG": "ST", "MaxHR": 122,
        "ExerciseAngina": "Y", "Oldpeak": 2.0, "ST_Slope": "Flat", "model": "ensemble",
    }
    rp = client.post("/api/predict", json=patient)
    assert rp.status_code == 200
    pd_res = rp.get_json()
    assert "engineered_biomarkers" in pd_res and len(pd_res["engineered_biomarkers"]) == 6
    assert "ab_live" in pd_res
    assert "ensemble" in pd_res["models"]

    rab = client.post("/api/ab-compare", json={**patient, "control": "svm", "variant": "ensemble"})
    assert rab.status_code == 200
    ab = rab.get_json()
    assert ab["control"]["key"] == "svm"
    assert ab["variant"]["key"] == "ensemble"

    rw = client.post("/api/whatif", json=patient)
    assert rw.status_code == 200
    assert len(rw.get_json()["scenarios"]) >= 3

    rt = client.post("/api/threshold", json={"threshold": 0.35, "model": "ensemble"})
    assert rt.status_code == 200
    assert "net_benefit" in rt.get_json()

    rbat = client.post("/api/batch", json={"rows": [patient, {**patient, "Age": 39, "Sex": "F", "ChestPainType": "ATA", "ExerciseAngina": "N", "ST_Slope": "Up", "Oldpeak": 0.0}]})
    assert rbat.status_code == 200
    assert rbat.get_json()["summary"]["total_patients"] == 2


def test_heart_age_and_action_plan_endpoint():
    client = app.test_client()
    patient = {
        "Age": 58, "Sex": "M", "ChestPainType": "ASY", "RestingBP": 150,
        "Cholesterol": 270, "FastingBS": 1, "RestingECG": "ST", "MaxHR": 118,
        "ExerciseAngina": "Y", "Oldpeak": 1.8, "ST_Slope": "Flat", "model": "ensemble",
    }
    rp = client.post("/api/predict", json=patient)
    assert rp.status_code == 200
    pr_json = rp.get_json()
    ha = pr_json.get("heart_age", {})
    assert ha.get("calendar_age") == 58
    assert isinstance(ha.get("estimated_heart_age"), int)
    assert ha.get("peer_count", 0) > 0
    assert len(pr_json["care_verdict_pie"]["slices"]) == 4
    assert sum(s["pct"] for s in pr_json["care_verdict_pie"]["slices"]) == 100
    assert pr_json["care_suitability"]["tier"] == "doctor_first"
    assert pr_json["input_reliability"]["cleanliness_pct"] == 100.0

    rap = client.post("/api/action-plan", json={**patient, "target_risk_pct": 25.0})
    assert rap.status_code == 200
    ap = rap.get_json()
    assert len(ap.get("steps", [])) >= 1
    assert len(ap.get("life_scenarios", [])) == 3
    assert len(ap.get("weekly_plan", [])) == 4
    assert len(ap.get("doctor_questions", [])) >= 3
    assert ap["walking_zone"]["low_bpm"] < ap["walking_zone"]["high_bpm"]
    assert "Screening Note" in ap["clinic_summary_text"]


def test_cv_only_selection_feedback_and_live_gemini_key_e2e():
    import os
    bm = app.test_client().get("/api/benchmarks").get_json()
    assert bm["selected_primary_key"] == "eng_et"
    assert "selection_protocol" in bm and "5-fold" in bm["selection_protocol"].lower()
    assert "wilson_95_ci" in str(bm["benchmarks"][0])

    # Feedback endpoint (written cleanly and cleaned up after test)
    fb_path = os.path.join(ml_service.base_dir, "feedback_log.jsonl")
    existed = os.path.exists(fb_path)
    orig_fb = open(fb_path, "r", encoding="utf-8").read() if existed else None
    try:
        rf = app.test_client().post("/api/feedback", json={"rating": 5, "role": "Clinician", "helpful": True, "comment": "pytest check"})
        assert rf.status_code == 200
        assert rf.get_json()["total_reviews"] >= 1
    finally:
        if existed:
            open(fb_path, "w", encoding="utf-8").write(orig_fb)
        elif os.path.exists(fb_path):
            os.remove(fb_path)

    # Real Gemini key E2E test (uses verified gemini-3.5-flash-lite from .env)
    if os.environ.get("GEMINI_API_KEY", "").strip():
        rc = app.test_client().post("/api/agent/chat", json={
            "message": "I am 56 male, BP 145, chest tightness on stairs, no ECG — please run my risk check",
            "model": "eng_et",
        })
        assert rc.status_code == 200
        data = rc.get_json()
        assert data["mode"] == "llm-autonomous"
        assert data["telemetry"]["attempts"] == 1
        assert "gemini-3.5-flash-lite" in data["model"]
        assert len(data.get("ui_commands", [])) >= 1
