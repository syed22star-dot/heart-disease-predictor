"""
app.py
------
Clean modular Flask entry point for HeartScore v3.0.
Delegates ML inference, A/B experimentation, and LLM orchestration cleanly to `core/`.
"""

import io
import os
import time
import warnings
from datetime import datetime, timezone

import pandas as pd
import sklearn
from dotenv import load_dotenv
from flask import Flask, Response, jsonify, render_template, request
from flask_cors import CORS

from core.agent_service import HeartAgentService
from core.ml_service import HeartMLService

warnings.filterwarnings("ignore", category=UserWarning)

HEART_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(HEART_DIR, ".env"))

APP_START_TIME = time.time()

app = Flask(__name__, template_folder="templates", static_folder="static")
CORS(app)

ml_service = HeartMLService(HEART_DIR)
agent_service = HeartAgentService(ml_service)


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/health", methods=["GET"])
@app.route("/api/ping", methods=["GET"])
def health():
    env_gemini = bool(os.environ.get("GEMINI_API_KEY", "").strip())
    env_openai = bool(os.environ.get("OPENAI_API_KEY", "").strip())
    return jsonify({
        "status": "healthy" if ml_service.is_ready else "degraded",
        "service": "HeartScore",
        "version": "3.0.0",
        "sklearn_version": sklearn.__version__,
        "models_loaded": {k: (k in ml_service.pipelines) for k in ml_service.MODEL_FILES},
        "primary_model": ml_service.get_primary_key(),
        "dataset_records": len(ml_service.df_raw) if ml_service.df_raw is not None else 0,
        "llm_agent": {
            "configured": env_gemini or env_openai,
            "autonomous_tools": True,
            "default_gemini_model": os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite"),
            "fallback_models": os.environ.get("GEMINI_FALLBACK_MODELS", "gemini-3.1-flash-lite,gemini-3.5-flash,gemini-flash-lite-latest"),
        },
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
    return jsonify(ml_service.stats_cache)


@app.route("/api/benchmarks", methods=["GET"])
def get_benchmarks():
    return jsonify(ml_service.metrics_cache)


@app.route("/api/threshold", methods=["POST"])
def simulate_threshold():
    data = request.get_json(silent=True) or {}
    res = ml_service.compute_threshold_metrics(data.get("threshold", 0.5), data.get("model", ml_service.get_primary_key()))
    if not res:
        return jsonify({"error": "Held-out evaluation arrays unavailable."}), 404
    return jsonify(res)


@app.route("/api/predict", methods=["POST"])
def predict():
    if not ml_service.is_ready:
        return jsonify({"error": "ML pipelines not loaded."}), 500
    try:
        data = request.get_json(silent=True) or {}
        return jsonify(ml_service.run_prediction(data, selected_model=data.get("model")))
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/ab-compare", methods=["POST"])
def ab_compare():
    if not ml_service.is_ready:
        return jsonify({"error": "ML pipelines not loaded."}), 500
    try:
        data = request.get_json(silent=True) or {}
        return jsonify(ml_service.run_ab_compare(
            data,
            control_key=data.get("control", "svm"),
            variant_key=data.get("variant") or ml_service.get_primary_key(),
        ))
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/whatif", methods=["POST"])
def whatif():
    if not ml_service.is_ready:
        return jsonify({"error": "ML pipelines not loaded."}), 500
    try:
        data = request.get_json(silent=True) or {}
        baseline_prob, scenarios = ml_service.compute_whatif_scenarios(data, selected_model=data.get("model"))
        return jsonify({"baseline_prob": baseline_prob, "scenarios": scenarios})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/batch", methods=["POST"])
def batch_predict():
    if not ml_service.is_ready:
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
        return jsonify(ml_service.run_batch(df_input))
    except Exception as exc:
        return jsonify({"error": f"Batch screening failed: {exc}"}), 400


@app.route("/api/action-plan", methods=["POST"])
def action_plan():
    if not ml_service.is_ready:
        return jsonify({"error": "ML models not loaded."}), 500
    data = request.get_json(force=True, silent=True) or {}
    target_pct = float(data.get("target_risk_pct", 25.0))
    return jsonify(ml_service.build_action_plan(data, target_risk_pct=target_pct, selected_model=data.get("model")))


@app.route("/api/sample", methods=["GET"])
def get_sample():
    return jsonify(ml_service.get_samples(limit=request.args.get("limit", 918)))


@app.route("/api/feedback", methods=["POST"])
def submit_feedback():
    try:
        data = request.get_json(silent=True) or {}
        return jsonify(ml_service.save_feedback(data))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/feedback/summary", methods=["GET"])
def feedback_summary():
    return jsonify(ml_service.get_feedback_summary())


@app.route("/api/agent/chat", methods=["POST"])
def agent_chat():
    try:
        data = request.get_json(silent=True) or {}
        return jsonify(agent_service.handle_chat(data, request.headers))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5002))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(host="0.0.0.0", port=port, debug=debug)
