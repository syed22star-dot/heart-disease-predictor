"""
core/agent_service.py
---------------------
Autonomous 2-pass Tool-Calling Medical Educator & Website Automation Agent
for HeartScore v3.0 (Gemini 4 Hydrogen -> Gemini 3.5 Flash Lite resilient chain + OpenAI).
"""

import json
import re
from core.llm_client import call_llm_raw, parse_json_envelope, resolve_llm_credentials
from core.ml_service import HeartMLService


class HeartAgentService:
    def __init__(self, ml_service: HeartMLService):
        self.ml = ml_service

    def execute_tools(self, tool_calls: list, patient_state: dict, active_model: str):
        ui_commands = []
        tool_outputs = {}
        updated_patient = dict(patient_state or {})
        target_model = active_model or self.ml.get_primary_key()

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
                pred = self.ml.run_prediction(updated_patient, selected_model=target_model)
                _, whatif = self.ml.compute_whatif_scenarios(updated_patient, selected_model=target_model)
                ui_commands.append({"type": "switch_tab", "tab": "predictor"})
                ui_commands.append({"type": "set_vitals", "vitals": updated_patient, "model": target_model})
                ui_commands.append({"type": "run_prediction"})
                tool_outputs["prediction"] = {
                    "active_model": pred["active_model_label"],
                    "probability": pred["probability"],
                    "risk_level": pred["risk_level"],
                    "care_verdict_pie": pred["care_verdict_pie"],
                    "care_suitability": pred["care_suitability"],
                    "input_reliability": pred["input_reliability"],
                    "ab_live": pred["ab_live"],
                    "top_drivers": pred["feature_impacts"][:5],
                    "engineered_biomarkers": pred["engineered_biomarkers"][:4],
                    "imputed_fields": pred["imputed_fields"],
                    "warnings": pred["warnings"],
                }
                tool_outputs["whatif"] = whatif[:4]

            elif name == "run_ab_comparison":
                vitals = args.get("vitals") or {}
                if vitals:
                    updated_patient.update(vitals)
                    ui_commands.append({"type": "set_vitals", "vitals": updated_patient, "model": target_model})
                ab = self.ml.run_ab_compare(
                    updated_patient,
                    control_key=args.get("control", "svm"),
                    variant_key=args.get("variant") or self.ml.get_primary_key(),
                )
                ui_commands.append({"type": "switch_tab", "tab": "research"})
                ui_commands.append({"type": "run_ab_arena"})
                tool_outputs["ab_comparison"] = {
                    "control": ab["control"],
                    "variant": ab["variant"],
                    "delta_pct": ab["delta_pct"],
                    "decision_flip": ab["decision_flip"],
                    "cohort_mcnemar_p": (ab.get("cohort_statistics") or {}).get("mcnemar", {}).get("p_value"),
                }

            elif name == "run_whatif_simulation":
                _, whatif = self.ml.compute_whatif_scenarios(updated_patient, selected_model=target_model)
                ui_commands.append({"type": "switch_tab", "tab": "predictor"})
                ui_commands.append({"type": "run_whatif"})
                tool_outputs["whatif"] = whatif[:5]

            elif name == "simulate_research_threshold":
                th = float(args.get("threshold", 0.5))
                m_key = str(args.get("model", target_model))
                th_res = self.ml.compute_threshold_metrics(th, m_key)
                ui_commands.append({"type": "switch_tab", "tab": "research"})
                ui_commands.append({"type": "set_threshold", "threshold": th, "model": m_key})
                tool_outputs["threshold_simulation"] = th_res

            elif name == "run_batch_demo":
                ui_commands.append({"type": "switch_tab", "tab": "batch"})
                ui_commands.append({"type": "run_batch_demo"})
                tool_outputs["batch_demo"] = {"triggered": True, "count": 30}

            elif name == "generate_heart_action_plan":
                vitals = args.get("vitals") or {}
                if vitals:
                    updated_patient.update(vitals)
                    ui_commands.append({"type": "set_vitals", "vitals": updated_patient, "model": target_model})
                plan_out = self.ml.build_action_plan(
                    updated_patient,
                    target_risk_pct=float(args.get("target_risk_pct", 25.0)),
                    selected_model=target_model,
                )
                ui_commands.append({"type": "switch_tab", "tab": "predictor"})
                ui_commands.append({"type": "show_action_plan", "plan": plan_out})
                tool_outputs["action_plan"] = {
                    "baseline_prob": plan_out["baseline_prob"],
                    "projected_final_prob": plan_out["projected_final_prob"],
                    "heart_age": plan_out["heart_age"],
                    "care_verdict_pie": plan_out["care_verdict_pie"],
                    "care_suitability": plan_out["care_suitability"],
                    "input_reliability": plan_out["input_reliability"],
                    "steps": plan_out["steps"][:4],
                    "walking_zone": plan_out["walking_zone"],
                    "doctor_questions": plan_out["doctor_questions"][:3],
                }

        return ui_commands, tool_outputs, updated_patient

    def natural_slot_autopilot(self, message: str, current_patient: dict, active_model: str):
        q = message.lower().strip()
        extracted = {}

        m_age = re.search(r"\b(?:i am|i'm|age|aged)?\s*(\d{2})\s*(?:years?\s*old|yo|y/o|yrs|year)?\b", q)
        if m_age and 20 <= int(m_age.group(1)) <= 95:
            extracted["Age"] = int(m_age.group(1))

        if any(w in q for w in ["female", "woman", "lady", "girl"]):
            extracted["Sex"] = "F"
        elif any(w in q for w in ["male", "man", "guy", "boy"]):
            extracted["Sex"] = "M"

        m_bp = re.search(r"(?:bp|blood pressure|systolic)\s*(?:is|of|around|at|=|:)?\s*(\d{2,3})", q)
        if m_bp:
            extracted["RestingBP"] = int(m_bp.group(1))
        elif any(k in q for k in ["high bp", "high blood pressure", "hypertension"]):
            extracted["RestingBP"] = 148
        elif any(k in q for k in ["normal bp", "normal blood pressure"]):
            extracted["RestingBP"] = 118

        m_chol = re.search(r"(?:chol|cholesterol)\s*(?:is|of|around|at|=|:)?\s*(\d{2,3})", q)
        if m_chol:
            extracted["Cholesterol"] = int(m_chol.group(1))
        elif any(k in q for k in ["high cholesterol", "borderline cholesterol"]):
            extracted["Cholesterol"] = 255
        elif any(k in q for k in ["never checked cholesterol", "don't know cholesterol", "unknown cholesterol", "no cholesterol"]):
            extracted["Cholesterol"] = 0

        if any(k in q for k in ["high sugar", "diabetes", "diabetic", "sugar is high", "blood sugar > 120"]):
            extracted["FastingBS"] = 1
        elif any(k in q for k in ["normal sugar", "sugar is fine", "sugar fine", "no diabetes", "healthy sugar"]):
            extracted["FastingBS"] = 0

        if any(k in q for k in ["tightness on stairs", "pain during exercise", "pain when climbing", "chest tightness", "angina", "squeezing"]):
            extracted["ExerciseAngina"] = "Y"
            extracted["ChestPainType"] = "TA"
        elif any(k in q for k in ["no chest pain", "no pain"]):
            extracted["ExerciseAngina"] = "N"
            extracted["ChestPainType"] = "ASY"

        m_hr = re.search(r"(?:max hr|heart rate|maxhr|bpm)\s*(?:is|of|around|=|:)?\s*(\d{2,3})", q)
        if m_hr:
            extracted["MaxHR"] = int(m_hr.group(1))
        if any(k in q for k in ["no ecg", "never had ecg", "no scan", "no stress test", "never checked ecg", "never checked cholesterol or ecg"]):
            extracted.setdefault("RestingECG", "Normal")
            extracted.setdefault("ST_Slope", "Up")
            extracted.setdefault("Oldpeak", 0.0)
            extracted.setdefault("MaxHR", 150)

        if any(k in q for k in ["action plan", "heart age", "walking zone", "doctor question", "7-day", "pathfinder", "how do i lower"]):
            ui_cmds, outs, _ = self.execute_tools([{"tool": "generate_heart_action_plan", "args": {"target_risk_pct": 25}}], current_patient, active_model)
            ap = outs.get("action_plan", {})
            ha = ap.get("heart_age", {})
            wz = ap.get("walking_zone", {})
            steps = ap.get("steps", [])
            top_step = f"\n- **#1 Step:** {steps[0]['title']} (`{steps[0]['before_pct']}%` -> `{steps[0]['after_pct']}%`)" if steps else ""
            return (
                f"I generated your live **Action Plan & Doctor Visit Card** on screen:\n"
                f"- **Estimated Heart Strain Age:** `{ha.get('estimated_heart_age')} yrs` vs Calendar Age `{ha.get('calendar_age')} yrs` (peer avg `{ha.get('peer_avg_risk')}%`)\n"
                f"- **Safe Brisk-Walk HR Zone:** `{wz.get('low_bpm')}–{wz.get('high_bpm')} bpm`{top_step}",
                ui_cmds,
                ["Simulate 30-min daily walk", "Copy questions for my doctor", "What if my BP improves to 118?"],
                ap.get("care_verdict_pie"),
            )

        if any(k in q for k in ["a/b test", "ab test", "mcnemar", "bootstrap", "scaling ablation", "compare champion"]):
            ui_cmds, outs, _ = self.execute_tools([{"tool": "run_ab_comparison", "args": {}}], current_patient, active_model)
            ab = outs.get("ab_comparison", {})
            ab_var_name = ab.get("variant", {}).get("model", "CV Champion ExtraTrees")
            return (
                f"I opened the **A/B Testing & Research Lab** and compared **Control ({ab.get('control', {}).get('probability')}% )** vs **{ab_var_name} ({ab.get('variant', {}).get('probability')}% )**: delta `{ab.get('delta_pct')}%`, held-out McNemar `p = {ab.get('cohort_mcnemar_p')}`.",
                ui_cmds,
                ["Simulate 0.35 clinical threshold", "Run 30-patient batch demo", "Back to Heart Checkup"],
                None,
            )

        if any(k in q for k in ["research lab", "roc", "threshold", "model comparison", "data scientist"]):
            m_th = re.search(r"0?\.\d+", q)
            th = float(m_th.group(0)) if m_th else 0.45
            ui_cmds, outs, _ = self.execute_tools([{"tool": "simulate_research_threshold", "args": {"threshold": th, "model": active_model}}], current_patient, active_model)
            th_d = outs.get("threshold_simulation", {})
            return (
                f"I opened the **ML Research Lab** at threshold `{th_d.get('threshold', th)}` (`n=184`):\n"
                f"- **Accuracy:** `{th_d.get('accuracy')}%` | **Sensitivity:** `{th_d.get('sensitivity_recall')}%` | **Specificity:** `{th_d.get('specificity')}%` | **Net Benefit:** `{th_d.get('net_benefit')}`",
                ui_cmds,
                ["Compare Control SVM vs ExtraTrees A/B", "Run 30-patient batch demo"],
                None,
            )

        if any(k in q for k in ["batch", "screen 30", "demo batch"]):
            ui_cmds, _, _ = self.execute_tools([{"tool": "run_batch_demo", "args": {}}], current_patient, active_model)
            return (
                "I switched to **Batch CSV** and launched the 30-patient multi-model cohort screening automatically on screen!",
                ui_cmds,
                ["Back to Heart Checkup", "Open ML Research Lab"],
                None,
            )

        if extracted or any(k in q for k in ["run", "check my heart", "calculate", "show result", "predict", "lower it", "what if"]):
            merged = {**(current_patient or {}), **extracted}
            ui_cmds, outs, _ = self.execute_tools(
                [{"tool": "switch_mode", "args": {"mode": "clinical"}}, {"tool": "set_vitals_and_predict", "args": {"vitals": merged, "model": active_model}}],
                merged,
                active_model,
            )
            pred = outs.get("prediction", {})
            wi = outs.get("whatif", [])
            top_wi = f"\n- **Top Improvement Lever:** {wi[0]['label']} -> `{wi[0]['after_prob']}%` (`{wi[0]['delta_pct']}%`)." if wi else ""
            ab = pred.get("ab_live", {})
            return (
                f"Done! I updated the form live and evaluated all models:\n"
                f"- **Result:** **{pred.get('probability')}% ({pred.get('risk_level')} Risk)** · **{(pred.get('care_verdict_pie') or {}).get('headline', '')}**\n"
                f"- **Care Mode:** {(pred.get('care_suitability') or {}).get('emoji', '')} **{(pred.get('care_suitability') or {}).get('short_badge', '')}**\n"
                f"- **A/B Live Spread:** Control SVM `{ab.get('control', {}).get('probability')}%` vs Variant `{ab.get('variant', {}).get('probability')}%`{top_wi}",
                ui_cmds,
                ["What if my BP improves to 118?", "Compare Control SVM vs ExtraTrees A/B", "Open ML Research Lab"],
                pred.get("care_verdict_pie"),
            )

        return (
            "Hi! Tell me naturally about yourself (e.g., *\"I'm a 56 year old male, BP 145, chest tightness on stairs, no ECG — check my heart\"*) or ask about blood pressure, cholesterol, or the ML A/B benchmarks!",
            [],
            [
                "I'm 56 male, BP 145, chest tightness on stairs, no ECG test — check my risk",
                "Compare Control SVM vs ExtraTrees A/B",
                "Open ML Research Lab at 0.35 threshold",
            ],
            None,
        )

    def handle_chat(self, data: dict, request_headers) -> dict:
        message = str(data.get("message", "")).strip()
        if not message:
            raise ValueError("Message cannot be empty.")

        patient_data = data.get("patient") or {}
        active_model = str(data.get("model") or self.ml.get_primary_key())
        history = data.get("history") or []
        provider, api_key = resolve_llm_credentials(data, request_headers)

        if not api_key:
            reply_text, ui_commands, quick_replies, pie_chart = self.natural_slot_autopilot(message, patient_data, active_model)
            return {
                "reply": reply_text,
                "mode": "autopilot-fallback",
                "provider": "local-parser",
                "model": "Slot Autopilot",
                "ui_commands": ui_commands,
                "quick_replies": quick_replies,
                "pie_chart": pie_chart,
            }

        history_txt = "\n".join(f"{'User' if m.get('role') == 'user' else 'Assistant'}: {m.get('content', '')}" for m in history[-8:])
        planner_system = (
            "You are Heart Guide, a warm, empathetic, autonomous Medical Educator & Website Automation Agent inside HeartScore v3.0.\n"
            "Explain medical ideas simply for everyday users AND translate statistical A/B & biomarker telemetry accurately for data scientists.\n"
            "Whenever the user shares vitals/symptoms or asks to test/navigate/compare models, emit `tool_calls` to automate the live UI!\n"
            "Available tools:\n"
            "1. `set_vitals_and_predict`: args={\"vitals\": {\"Age\": int, \"Sex\": \"M\"|\"F\", \"ChestPainType\": \"ASY\"|\"ATA\"|\"NAP\"|\"TA\", \"RestingBP\": number (0=impute), \"Cholesterol\": number (0=impute), \"FastingBS\": 0|1, \"RestingECG\": \"Normal\"|\"ST\"|\"LVH\", \"MaxHR\": number, \"ExerciseAngina\": \"Y\"|\"N\", \"Oldpeak\": number, \"ST_Slope\": \"Up\"|\"Flat\"|\"Down\"}, \"model\": \"ensemble\"|\"eng_svm\"|\"svm\"|\"logistic\"}\n"
            "2. `run_ab_comparison`: args={\"control\": \"svm\", \"variant\": \"ensemble\"|\"eng_svm\"} — opens A/B & Research Lab and compares Baseline Control vs Engineered Champion live.\n"
            "3. `run_whatif_simulation`: args={} — evaluates modifiable lifestyle targets.\n"
            "4. `simulate_research_threshold`: args={\"threshold\": 0.1..0.9, \"model\": \"ensemble\"|\"svm\"|\"logistic\"} — switches to Research Lab and updates decision cutoff.\n"
            "5. `run_batch_demo`: args={} — opens Batch CSV and runs 30-patient cohort screening.\n"
            "6. `generate_heart_action_plan`: args={\"target_risk_pct\": 25} — computes Heart Strain Age, shortest step-by-step path to lower risk, safe walking HR zone, and doctor-visit questions.\n"
            "7. `switch_tab`: args={\"tab\": \"predictor\"|\"research\"|\"batch\"|\"explorer\"}.\n\n"
            "Respond ONLY with valid JSON: {\"needs_tools\": true|false, \"tool_calls\": [{\"tool\": \"...\", \"args\": {...}}], \"direct_reply\": \"...\", \"follow_up_chips\": [\"...\"]}"
        )
        planner_input = f"Active Model: {active_model}\nCurrent Form:\n{json.dumps(patient_data)}\n\nConversation:\n{history_txt}\n\nUser: {message}"

        try:
            raw_plan, model_used, telemetry = call_llm_raw(provider, api_key, planner_system, planner_input)
            plan = parse_json_envelope(raw_plan)
        except Exception as exc:
            reply_text, ui_commands, quick_replies, pie_chart = self.natural_slot_autopilot(message, patient_data, active_model)
            return {
                "reply": f"{reply_text}\n\n_(LLM notice `{exc}` — completed automatically with local ML engine.)_",
                "mode": "autopilot-fallback",
                "provider": provider,
                "model": "Local Fallback",
                "ui_commands": ui_commands,
                "quick_replies": quick_replies,
                "pie_chart": pie_chart,
            }

        tool_calls = plan.get("tool_calls") or []
        if not plan.get("needs_tools") or not tool_calls:
            return {
                "reply": plan.get("direct_reply") or raw_plan,
                "mode": "llm",
                "provider": provider,
                "model": model_used,
                "telemetry": telemetry,
                "ui_commands": [],
                "quick_replies": plan.get("follow_up_chips") or [],
            }

        ui_commands, tool_outputs, _ = self.execute_tools(tool_calls, patient_data, active_model)

        synth_system = (
            "You are Heart Guide. Real backend ML pipelines just executed on screen with the exact numbers below.\n"
            "Summarize the patient's real score, engineered biomarkers (like HR Reserve or RPP if relevant), key risk drivers, and top What-If lever clearly and warmly using ONLY those computed numbers (educational screening only, not medical diagnosis).\n"
            "Respond ONLY with valid JSON: {\"reply\": \"...\", \"follow_up_chips\": [\"...\"]}"
        )
        synth_input = f"User Message: {message}\n\nUI Actions:\n{json.dumps(ui_commands)}\n\nReal ML Outputs:\n{json.dumps(tool_outputs, indent=2)}"

        try:
            raw_final, model_used, tel2 = call_llm_raw(provider, api_key, synth_system, synth_input)
            final_obj = parse_json_envelope(raw_final)
            final_reply = final_obj.get("reply") or raw_final
            chips = final_obj.get("follow_up_chips") or plan.get("follow_up_chips") or []
            telemetry = tel2
        except Exception:
            pred = tool_outputs.get("prediction", {})
            ab = tool_outputs.get("ab_comparison", {})
            if pred:
                final_reply = f"I updated the checkup form and ran the live models: **{pred.get('probability')}% ({pred.get('risk_level')} Risk)**."
            elif ab:
                final_reply = f"A/B comparison updated live: Control `{ab.get('control', {}).get('probability')}%` vs Variant `{ab.get('variant', {}).get('probability')}%`."
            else:
                final_reply = "Executed your request live on screen!"
            chips = plan.get("follow_up_chips") or []

        return {
            "reply": final_reply,
            "mode": "llm-autonomous",
            "provider": provider,
            "model": model_used,
            "telemetry": telemetry,
            "ui_commands": ui_commands,
            "quick_replies": chips,
            "pie_chart": (tool_outputs.get("action_plan") or {}).get("care_verdict_pie") or (tool_outputs.get("prediction") or {}).get("care_verdict_pie"),
            "tool_outputs": tool_outputs,
        }
