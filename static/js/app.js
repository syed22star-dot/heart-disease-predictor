'use strict';

const BACKEND_URL = window.location.origin && window.location.protocol.startsWith('http')
  ? window.location.origin
  : 'http://127.0.0.1:5002';

let currentQuizStep = 1;
const totalQuizSteps = 4;
let quizCalculated = false;
let debounceTimer = null;
let hesitationTimer = null;
const nudgedTopics = new Set();

let lastPrediction = null;
let datasetStats = null;
let benchmarksData = null;
let datasetSamples = [];
let filteredSamples = [];
let batchCsvExport = '';
let currentPage = 1;
const rowsPerPage = 12;

let agentHistory = [];
const charts = {};
let heartFoldsMode = 'top';
let heartRocMode = 'ab';
let currentDcaThreshold = 0.50;

window.addEventListener('DOMContentLoaded', async () => {
  lucide.createIcons();
  initDraggableChatbot('agent-drawer', 'agent-drag-handle', 'agent-fab-btn', 'cardio_chat_pos');
  loadSavedAgentSettings();
  resetAllInputs(false);
  await Promise.all([checkHealth(), loadStats(), loadBenchmarks(), loadSamples(), loadHeartFeedbackSummary()]);

  setTimeout(() => {
    const drawer = document.getElementById('agent-drawer');
    if (drawer.classList.contains('closed')) drawer.classList.remove('closed');
    resetAgentGreeting();
    armHesitation('welcome_step1');
  }, 1100);
});

/* ---------------- Proactive Concierge + 3-Second Hesitation ---------------- */
function armHesitation(topic) {
  clearTimeout(hesitationTimer);
  if (nudgedTopics.has(topic)) return;
  hesitationTimer = setTimeout(() => {
    if (nudgedTopics.has(topic)) return;
    nudgedTopics.add(topic);
    triggerProactiveNudge(topic);
  }, 3200);
}

function triggerProactiveNudge(topic) {
  document.getElementById('agent-drawer').classList.remove('closed');
  if (topic === 'welcome_step1' && !document.getElementById('quiz-Age').value) {
    appendCoachMessage(
      'Taking a moment on **Step 1**? You can type your age above, OR just tell me your health story right here (e.g., *"I am 56 male, BP 145, chest tightness on stairs, no ECG"*) and I will fill & run the whole website on screen for you!',
      [],
      ["I'm 56 male, BP 145, chest tightness on stairs, no ECG test — check my risk"]
    );
  } else if (topic === 'step_2' || topic === 'chest') {
    appendCoachMessage(
      'Paused on **Chest Comfort**? Tell me what you feel (e.g., *"tightness walking upstairs"* or *"no pain"*) or tap below:',
      [
        { label: 'No Chest Pain & Comfortable', patch: { ChestPainType: 'ASY', ExerciseAngina: 'N' } },
        { label: 'Mild Discomfort', patch: { ChestPainType: 'ATA', ExerciseAngina: 'N' } },
      ],
      []
    );
  } else if (topic === 'bp' || topic === 'step_3') {
    appendCoachMessage(
      'Paused on **Blood Pressure / Cholesterol / Sugar**? Tell me in plain words (e.g., *"BP is around 135, never checked cholesterol, sugar fine"*) or apply a preset:',
      [
        { label: 'Healthy BP (118) & Normal Sugar', patch: { RestingBP: 118, FastingBS: 0 } },
        { label: 'Never Tested Chol (Use Avg)', patch: { Cholesterol: 0 } },
      ],
      []
    );
  } else if (topic === 'ecg' || topic === 'step_4') {
    appendCoachMessage(
      'No **ECG / Treadmill Scan**? Just tell me *"never had an ECG"* or click below to auto-fill safe everyday baseline values and run your risk:',
      [{ label: 'Apply Safe Everyday ECG Baseline & Run', patch: { RestingECG: 'Normal', ST_Slope: 'Up', Oldpeak: 0.0, MaxHR: 158 }, run: true }],
      []
    );
  }
}

function resetAgentGreeting() {
  agentHistory = [];
  document.getElementById('agent-messages').innerHTML = '';
  const hasKey = Boolean(sessionStorage.getItem('cardio_agent_apikey')) || document.getElementById('agent-key-badge').textContent.includes('LLM');
  const keyHint = hasKey ? '' : '\n\n💡 _Tip: Click the **🔑 Key** icon above to plug in your `GEMINI_API_KEY` for full open-ended Medical LLM intelligence._';
  appendCoachMessage(
    'Hi! 👋 I’m **Heart Guide**, your interactive site agent.\n\nJust describe your age, blood pressure, sugar, or symptoms in plain English — I can **automatically fill out the website, run the ML models, and show your results & What-If targets live on screen!**' + keyHint,
    [],
    [
      "I'm 56 male, BP 145, chest tightness on stairs, no ECG test — check my risk",
      'Open ML Research Lab at 0.35 threshold',
      'Run 30-patient batch demo',
    ]
  );
}

/* ---------------- Autonomous Website Automation Executor ---------------- */
async function executeUiCommands(commands) {
  if (!Array.isArray(commands) || !commands.length) return;
  const ctxPill = document.getElementById('agent-context-pill').firstElementChild;
  const prevText = ctxPill.textContent;
  ctxPill.textContent = '🤖 Agent operating website live...';

  for (const cmd of commands) {
    if (cmd.type === 'switch_tab' && cmd.tab) {
      switchTab(cmd.tab);
      await sleep(160);
    } else if (cmd.type === 'switch_mode' && cmd.mode) {
      switchMode(cmd.mode);
      await sleep(160);
    } else if (cmd.type === 'set_vitals' && cmd.vitals) {
      if (cmd.model) document.getElementById('active-model-select').value = cmd.model;
      const merged = { ...getFormData(), ...cmd.vitals };
      applyPatientObject(merged, true, false);
      await sleep(220);
    } else if (cmd.type === 'run_prediction') {
      quizCalculated = true;
      await triggerPrediction();
      await sleep(180);
    } else if (cmd.type === 'run_whatif') {
      await runWhatIf(getFormData());
      await sleep(150);
    } else if (cmd.type === 'set_threshold') {
      if (cmd.model) document.getElementById('thresh-model').value = cmd.model;
      if (cmd.threshold !== undefined) document.getElementById('thresh-slider').value = cmd.threshold;
      await updateThresholdSim();
      await sleep(150);
    } else if (cmd.type === 'run_batch_demo') {
      await runCohortSampleBatch();
      await sleep(150);
    } else if (cmd.type === 'run_ab_arena') {
      await runAbArena();
      await sleep(150);
    } else if (cmd.type === 'show_action_plan' && cmd.plan) {
      renderActionPlan(cmd.plan);
      await sleep(120);
    }
  }
  if (ctxPill.textContent.includes('operating website')) ctxPill.textContent = prevText;
}

function sleep(ms) { return new Promise(r => setTimeout(r, ms)); }

/* ---------------- Health & Metadata ---------------- */
async function checkHealth() {
  const pill = document.getElementById('header-health-pill');
  const badge = document.getElementById('agent-key-badge');
  try {
    const res = await fetch(`${BACKEND_URL}/health`);
    const data = await res.json();
    const serverLlm = Boolean(data?.llm_agent?.configured);
    const hasSession = Boolean(sessionStorage.getItem('cardio_agent_apikey'));
    pill.innerHTML = `<span class="w-2 h-2 rounded-full bg-emerald-500 animate-pulse"></span><span>CV Champion: ExtraTrees (0.933 CV AUC · 88.59% Test) · sklearn ${data.sklearn_version}</span>`;

    if (serverLlm || hasSession) {
      badge.textContent = 'Medical LLM Active';
      badge.className = 'text-[10px] px-2 py-0.5 rounded bg-emerald-50 border border-emerald-200 text-emerald-800 font-bold';
    } else {
      badge.textContent = 'Autopilot (Add 🔑)';
      badge.className = 'text-[10px] px-2 py-0.5 rounded bg-amber-50 border border-amber-200 text-amber-800 font-bold';
    }
  } catch {
    pill.innerHTML = `<span class="w-2 h-2 rounded-full bg-rose-500"></span><span>Backend Offline</span>`;
  }
}

/* ---------------- Tabs & Modes ---------------- */
function switchTab(tabId) {
  clearTimeout(hesitationTimer);
  ['predictor', 'research', 'batch', 'explorer'].forEach(id => {
    document.getElementById(`tab-${id}`).classList.toggle('hidden', id !== tabId);
    document.getElementById(`tab-btn-${id}`).classList.toggle('active', id === tabId);
  });
  if (tabId === 'research') setTimeout(renderResearchLab, 80);
  if (tabId === 'explorer') setTimeout(renderExplorerCharts, 80);
}

function switchMode(mode) {
  const isQuiz = mode === 'quiz';
  document.getElementById('quiz-container').classList.toggle('hidden', !isQuiz);
  document.getElementById('clinical-container').classList.toggle('hidden', isQuiz);
  document.getElementById('mode-quiz-btn').classList.toggle('active', isQuiz);
  document.getElementById('mode-clinical-btn').classList.toggle('active', !isQuiz);
  if (!isQuiz) triggerPrediction();
}

/* ---------------- Sync & Quick Helpers ---------------- */
function setRadio(name, val) { document.getElementsByName(name).forEach(el => { el.checked = el.value === String(val); }); }
function getRadio(name) { const f = Array.from(document.getElementsByName(name)).find(el => el.checked); return f ? f.value : ''; }

function quickSetVital(field, val) {
  if (field === 'Cholesterol') {
    document.getElementById('quiz-chol-unknown').checked = (val === 0);
    document.getElementById('quiz-Chol').disabled = (val === 0);
    document.getElementById('quiz-Chol').value = val;
    document.getElementById('input-Cholesterol').value = val;
    document.getElementById('val-Cholesterol').textContent = val === 0 ? '0 (Avg)' : val;
    updateCholBadge(val);
  } else if (field === 'RestingBP') {
    document.getElementById('quiz-BP').value = val;
    document.getElementById('input-RestingBP').value = val;
    document.getElementById('val-RestingBP').textContent = val === 0 ? '0 (Avg)' : val;
    updateBpBadge(val);
  }
  updateQuizStepUI();
  debouncedPredict();
}

function applyNoScanDefaults() {
  applyPatchObject({ RestingECG: 'Normal', ST_Slope: 'Up', Oldpeak: 0.0, MaxHR: 158 }, true);
  showToast('Applied healthy everyday baseline for heart rate & ECG.');
}

function applyPatchObject(patch, runNow = false) {
  const merged = { ...getFormData(), ...patch };
  applyPatientObject(merged, runNow, true);
}

function syncFromQuiz(field, val) {
  clearTimeout(hesitationTimer);
  if (['Age', 'RestingBP', 'Cholesterol', 'MaxHR', 'Oldpeak'].includes(field)) {
    if (val !== '') {
      document.getElementById(`input-${field}`).value = val;
      document.getElementById(`val-${field}`).textContent = val;
    }
    if (field === 'RestingBP' && val !== '') updateBpBadge(Number(val));
    if (field === 'Cholesterol' && val !== '') updateCholBadge(Number(val));
    if (field === 'MaxHR' && val !== '') updateMaxHrBadge(Number(val));
  } else {
    setRadio(field, val);
  }
  updateQuizStepUI();
  debouncedPredict();
}

function syncFromClinical(field, val) {
  if (['Age', 'RestingBP', 'Cholesterol', 'MaxHR', 'Oldpeak'].includes(field)) {
    document.getElementById(`val-${field}`).textContent = val;
    const map = { Age: 'quiz-Age', RestingBP: 'quiz-BP', Cholesterol: 'quiz-Chol', MaxHR: 'quiz-MaxHR', Oldpeak: 'quiz-Oldpeak' };
    if (document.getElementById(map[field])) document.getElementById(map[field]).value = val;
    if (field === 'Cholesterol') {
      document.getElementById('quiz-chol-unknown').checked = Number(val) === 0;
      document.getElementById('quiz-Chol').disabled = Number(val) === 0;
      updateCholBadge(Number(val));
    }
    if (field === 'RestingBP') updateBpBadge(Number(val));
    if (field === 'MaxHR') updateMaxHrBadge(Number(val));
  } else {
    setRadio(`quiz-${field}`, val);
  }
  updateQuizStepUI();
  debouncedPredict();
}

function toggleCholUnknown(checked) { quickSetVital('Cholesterol', checked ? 0 : 200); }
function updateBpBadge(bp) {
  const el = document.getElementById('quiz-bp-desc');
  if (!el) return;
  el.textContent = bp <= 0 ? 'Using Avg (132.9)' : bp < 120 ? 'Healthy' : bp < 130 ? 'Slightly Elevated' : bp < 140 ? 'Borderline High' : 'High Range';
}
function updateCholBadge(chol) {
  const el = document.getElementById('quiz-chol-desc');
  if (!el) return;
  el.textContent = chol <= 0 ? 'Using Dataset Average (246.6 mg/dL)' : chol < 200 ? 'Healthy Range (<200)' : chol < 240 ? 'Borderline High' : 'Elevated Range';
}
function updateMaxHrBadge(hr) {
  const el = document.getElementById('quiz-maxhr-desc');
  if (!el) return;
  const age = Number(document.getElementById('input-Age').value || 50);
  el.textContent = `${Math.round((hr / Math.max(100, 220 - age)) * 100)}% of age max`;
}

/* ---------------- Quiz Navigation ---------------- */
function checkStepValid() {
  if (currentQuizStep === 1) { const a = Number(document.getElementById('quiz-Age').value); return a >= 20 && a <= 100 && getRadio('quiz-Sex') !== ''; }
  if (currentQuizStep === 2) return getRadio('quiz-ChestPainType') !== '' && getRadio('quiz-ExerciseAngina') !== '';
  if (currentQuizStep === 3) {
    const bp = document.getElementById('quiz-BP').value;
    const cholUnk = document.getElementById('quiz-chol-unknown').checked;
    const chol = document.getElementById('quiz-Chol').value;
    return bp !== '' && (cholUnk || chol !== '') && getRadio('quiz-FastingBS') !== '';
  }
  if (currentQuizStep === 4) {
    return document.getElementById('quiz-MaxHR').value !== '' && document.getElementById('quiz-Oldpeak').value !== '' && getRadio('quiz-RestingECG') !== '' && getRadio('quiz-ST_Slope') !== '';
  }
  return true;
}

function updateQuizStepUI() {
  for (let i = 1; i <= totalQuizSteps; i++) {
    document.getElementById(`quiz-step-${i}`).classList.toggle('hidden', i !== currentQuizStep);
    const dot = document.getElementById(`dot-${i}`);
    dot.classList.remove('active', 'completed');
    if (i < currentQuizStep) dot.classList.add('completed'); else if (i === currentQuizStep) dot.classList.add('active');
    const line = document.getElementById(`line-${i}`);
    if (line) line.style.backgroundColor = i < currentQuizStep ? '#10b981' : '#e2e8f0';
  }
  document.getElementById('quiz-step-text').textContent = `Step ${currentQuizStep} of ${totalQuizSteps}`;
  document.getElementById('quiz-btn-prev').disabled = currentQuizStep === 1;
  const nextBtn = document.getElementById('quiz-btn-next');
  const valid = checkStepValid();
  nextBtn.disabled = !valid;
  nextBtn.style.opacity = valid ? '1' : '0.45';
  nextBtn.innerHTML = currentQuizStep === totalQuizSteps ? 'See My Risk Score <i data-lucide="check" class="w-4 h-4"></i>' : 'Next Step <i data-lucide="chevron-right" class="w-4 h-4"></i>';
  lucide.createIcons();
}

function nextQuizStep() {
  if (currentQuizStep < totalQuizSteps) { currentQuizStep++; updateQuizStepUI(); armHesitation(`step_${currentQuizStep}`); }
  else { quizCalculated = true; triggerPrediction(); }
}
function prevQuizStep() { if (currentQuizStep > 1) { currentQuizStep--; updateQuizStepUI(); } }

function resetAllInputs(trigger = true) {
  document.getElementById('input-Age').value = 50; document.getElementById('val-Age').textContent = '50';
  document.getElementById('input-RestingBP').value = 120; document.getElementById('val-RestingBP').textContent = '120';
  document.getElementById('input-Cholesterol').value = 200; document.getElementById('val-Cholesterol').textContent = '200';
  document.getElementById('input-MaxHR').value = 155; document.getElementById('val-MaxHR').textContent = '155';
  document.getElementById('input-Oldpeak').value = 0.0; document.getElementById('val-Oldpeak').textContent = '0.0';
  ['quiz-Age', 'quiz-BP', 'quiz-Chol', 'quiz-MaxHR', 'quiz-Oldpeak'].forEach(id => { document.getElementById(id).value = ''; });
  document.getElementById('quiz-chol-unknown').checked = false; document.getElementById('quiz-Chol').disabled = false;
  ['Sex', 'FastingBS', 'ExerciseAngina', 'ChestPainType', 'RestingECG', 'ST_Slope', 'quiz-Sex', 'quiz-FastingBS', 'quiz-ExerciseAngina', 'quiz-ChestPainType', 'quiz-RestingECG', 'quiz-ST_Slope'].forEach(name => {
    document.getElementsByName(name).forEach(el => { el.checked = false; });
  });
  setRadio('Sex', 'M'); setRadio('FastingBS', '0'); setRadio('ExerciseAngina', 'N'); setRadio('ChestPainType', 'ATA'); setRadio('RestingECG', 'Normal'); setRadio('ST_Slope', 'Up');
  quizCalculated = false; currentQuizStep = 1; updateQuizStepUI();
  if (trigger) showToast('Inputs reset.');
}

function loadPresetCase(type) {
  const row = type === 'sample_high'
    ? { Age: 61, Sex: 'M', ChestPainType: 'ASY', RestingBP: 152, Cholesterol: 295, FastingBS: 1, RestingECG: 'ST', MaxHR: 112, ExerciseAngina: 'Y', Oldpeak: 2.4, ST_Slope: 'Flat' }
    : { Age: 41, Sex: 'F', ChestPainType: 'ATA', RestingBP: 116, Cholesterol: 190, FastingBS: 0, RestingECG: 'Normal', MaxHR: 174, ExerciseAngina: 'N', Oldpeak: 0.0, ST_Slope: 'Up' };
  applyPatientObject(row, true, true);
  showToast(type === 'sample_high' ? 'Loaded High-Risk Example' : 'Loaded Healthy Example');
}

function applyPatientObject(row, jumpStep4 = true, shouldPredict = true) {
  document.getElementById('input-Age').value = row.Age; document.getElementById('val-Age').textContent = row.Age;
  document.getElementById('input-RestingBP').value = row.RestingBP; document.getElementById('val-RestingBP').textContent = row.RestingBP;
  document.getElementById('input-Cholesterol').value = row.Cholesterol; document.getElementById('val-Cholesterol').textContent = row.Cholesterol;
  document.getElementById('input-MaxHR').value = row.MaxHR; document.getElementById('val-MaxHR').textContent = row.MaxHR;
  document.getElementById('input-Oldpeak').value = row.Oldpeak; document.getElementById('val-Oldpeak').textContent = row.Oldpeak;

  setRadio('Sex', row.Sex); setRadio('ChestPainType', row.ChestPainType); setRadio('ExerciseAngina', row.ExerciseAngina);
  setRadio('FastingBS', String(row.FastingBS)); setRadio('RestingECG', row.RestingECG); setRadio('ST_Slope', row.ST_Slope);

  document.getElementById('quiz-Age').value = row.Age; document.getElementById('quiz-BP').value = row.RestingBP;
  document.getElementById('quiz-Chol').value = row.Cholesterol; document.getElementById('quiz-Chol').disabled = row.Cholesterol === 0;
  document.getElementById('quiz-chol-unknown').checked = row.Cholesterol === 0;
  document.getElementById('quiz-MaxHR').value = row.MaxHR; document.getElementById('quiz-Oldpeak').value = row.Oldpeak;
  setRadio('quiz-Sex', row.Sex); setRadio('quiz-ChestPainType', row.ChestPainType); setRadio('quiz-ExerciseAngina', row.ExerciseAngina);
  setRadio('quiz-FastingBS', String(row.FastingBS)); setRadio('quiz-RestingECG', row.RestingECG); setRadio('quiz-ST_Slope', row.ST_Slope);

  updateBpBadge(Number(row.RestingBP)); updateCholBadge(Number(row.Cholesterol)); updateMaxHrBadge(Number(row.MaxHR));
  if (jumpStep4) { quizCalculated = true; currentQuizStep = 4; }
  updateQuizStepUI();
  if (shouldPredict) triggerPrediction();
}

function getFormData() {
  return {
    Age: Number(document.getElementById('input-Age').value),
    RestingBP: Number(document.getElementById('input-RestingBP').value),
    Cholesterol: Number(document.getElementById('input-Cholesterol').value),
    MaxHR: Number(document.getElementById('input-MaxHR').value),
    Oldpeak: Number(document.getElementById('input-Oldpeak').value),
    FastingBS: Number(getRadio('FastingBS') || 0),
    Sex: getRadio('Sex') || 'M', ExerciseAngina: getRadio('ExerciseAngina') || 'N',
    ChestPainType: getRadio('ChestPainType') || 'ATA', RestingECG: getRadio('RestingECG') || 'Normal',
    ST_Slope: getRadio('ST_Slope') || 'Up', model: document.getElementById('active-model-select').value,
  };
}

function debouncedPredict() { clearTimeout(debounceTimer); debounceTimer = setTimeout(triggerPrediction, 160); }

async function triggerPrediction() {
  const isQuiz = document.getElementById('mode-quiz-btn').classList.contains('active');
  if (isQuiz && !quizCalculated) return;
  const payload = getFormData();
  try {
    const res = await fetch(`${BACKEND_URL}/api/predict`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload),
    });
    const result = await res.json();
    if (!res.ok) throw new Error(result.error);
    lastPrediction = result;
    renderPrediction(result, payload);
    runWhatIf(payload);
    triggerActionPlan(payload);
  } catch (err) {
    console.error(err);
  }
}

function renderPrediction(res, payload) {
  document.getElementById('risk-percentage').textContent = `${res.probability}%`;
  document.getElementById('gauge-circle').style.strokeDashoffset = String(257.6 - (res.probability / 100) * 257.6);
  const colorMap = {
    Low: { stroke: '#059669', badge: 'bg-emerald-50 text-emerald-800 border-emerald-200', speed: '2s' },
    Moderate: { stroke: '#d97706', badge: 'bg-amber-50 text-amber-800 border-amber-200', speed: '1.1s' },
    High: { stroke: '#e11d48', badge: 'bg-rose-50 text-rose-800 border-rose-200', speed: '0.55s' },
  };
  const cfg = colorMap[res.risk_level] || colorMap.Low;
  document.getElementById('gauge-circle').style.stroke = cfg.stroke;
  const badge = document.getElementById('risk-badge');
  badge.textContent = `${res.risk_level} Risk`;
  badge.className = `mt-1 px-2.5 py-0.5 text-[10px] font-bold uppercase rounded-full border ${cfg.badge}`;
  const heart = document.getElementById('beating-heart');
  heart.style.color = cfg.stroke; heart.style.animation = `pulse-ring ${cfg.speed} infinite ease-in-out`;
  document.getElementById('risk-description').textContent = res.risk_description;

  const ha = res.heart_age || {};
  const haValEl = document.getElementById('heart-age-val');
  if (haValEl && ha.estimated_heart_age !== undefined) {
    haValEl.textContent = `${ha.estimated_heart_age} yrs`;
    const gap = Number(ha.age_gap_years || 0);
    haValEl.className = `text-2xl font-extrabold ${gap <= -2 ? 'text-emerald-700' : (gap >= 3 ? 'text-rose-700' : 'text-slate-900')}`;
    document.getElementById('calendar-age-vs').textContent = `vs Calendar Age ${ha.calendar_age} (${gap > 0 ? '+' : ''}${gap} yrs)`;
    document.getElementById('peer-rank-badge').textContent = `Lower than ${ha.lower_than_peers_pct}% of peers`;
    document.getElementById('heart-age-summary').textContent = ha.summary || '';
  }

  const cs = res.care_suitability || {};
  const ir = res.input_reliability || {};
  const csCard = document.getElementById('heartCareSuitabilityCard');
  if (csCard && cs.short_badge) {
    csCard.classList.remove('hidden');
    const cMap = {
      self_care: { card: 'mt-3 p-3.5 rounded-xl border border-emerald-200 bg-emerald-50/70 text-left space-y-1.5', badge: 'px-2.5 py-0.5 rounded-full text-[11px] font-extrabold bg-emerald-100 border border-emerald-300 text-emerald-900' },
      guided_care: { card: 'mt-3 p-3.5 rounded-xl border border-amber-200 bg-amber-50/70 text-left space-y-1.5', badge: 'px-2.5 py-0.5 rounded-full text-[11px] font-extrabold bg-amber-100 border border-amber-300 text-amber-900' },
      doctor_first: { card: 'mt-3 p-3.5 rounded-xl border border-rose-300 bg-rose-50/80 text-left space-y-1.5', badge: 'px-2.5 py-0.5 rounded-full text-[11px] font-extrabold bg-rose-100 border border-rose-300 text-rose-900' },
    };
    const st = cMap[cs.tier] || cMap.guided_care;
    csCard.className = st.card;
    const cb = document.getElementById('heartCareBadge');
    cb.className = st.badge;
    cb.textContent = `${cs.emoji || ''} ${cs.short_badge}`;
    document.getElementById('heartCareReason').textContent = cs.reason || '';
    document.getElementById('heartPurityNote').textContent = ir.summary ? `🛡️ Input Purity ${ir.cleanliness_pct}% · ${ir.summary}` : '';
  }

  const pie = res.care_verdict_pie || {};
  const pieCard = document.getElementById('heartVerdictPieCard');
  if (pieCard && Array.isArray(pie.slices) && pie.slices.length) {
    pieCard.classList.remove('hidden');
    document.getElementById('heartPieWinBadge').textContent = pie.winning_label || '';
    document.getElementById('heartPieReason').textContent = pie.reason || '';
    document.getElementById('heartPieLegend').innerHTML = pie.slices.map(s =>
      `<div class="flex items-center justify-between gap-2"><span class="flex items-center gap-1.5 font-semibold text-slate-700 truncate"><span class="w-2.5 h-2.5 rounded-full shrink-0" style="background:${s.color}"></span>${escapeHtml(s.label)}</span><span class="font-mono font-bold text-slate-900">${s.pct}%</span></div>`
    ).join('');
    if (charts.verdictPie) charts.verdictPie.destroy();
    charts.verdictPie = new Chart(document.getElementById('heartVerdictPieChart'), {
      type: 'doughnut',
      data: {
        labels: pie.slices.map(s => s.label),
        datasets: [{ data: pie.slices.map(s => s.pct), backgroundColor: pie.slices.map(s => s.color), borderWidth: 1, borderColor: '#ffffff' }],
      },
      options: { responsive: true, maintainAspectRatio: false, cutout: '56%', plugins: { legend: { display: false } } },
    });
  }

  const cmp = res.comparison;
  const abLive = res.ab_live || {};
  document.getElementById('active-engine-badge').textContent = res.active_model_label || 'Hybrid Ensemble';
  document.getElementById('cmp-svm-prob').textContent = `${cmp.svm.probability}%`;
  document.getElementById('cmp-lr-prob').textContent = `${cmp.logistic.probability}%`;
  const ensEl = document.getElementById('cmp-ens-prob');
  if (ensEl) ensEl.textContent = `${(res.models?.[abLive.variant_key || 'eng_et']?.probability ?? res.probability)}%`;
  const spreadEl = document.getElementById('ab-live-delta');
  if (spreadEl) {
    const delta = abLive.delta_prob || 0;
    spreadEl.textContent = `A/B Delta: ${delta > 0 ? '+' : ''}${delta}%${abLive.decision_flip ? ' (Tier Shift)' : ''}`;
  }
  const cBadge = document.getElementById('consensus-badge');
  cBadge.textContent = (abLive.all_models_agree ?? cmp.agree) ? `Models Agree (${cmp.probability_gap}% spread)` : `Borderline Split (${cmp.probability_gap}% gap)`;
  cBadge.className = (abLive.all_models_agree ?? cmp.agree)
    ? 'text-[10px] font-mono font-bold px-2.5 py-1 rounded-full bg-emerald-50 text-emerald-800 border border-emerald-200'
    : 'text-[10px] font-mono font-bold px-2.5 py-1 rounded-full bg-amber-50 text-amber-800 border border-amber-200';

  const warnBox = document.getElementById('prediction-warnings');
  if (res.warnings?.length) {
    warnBox.classList.remove('hidden');
    warnBox.innerHTML = res.warnings.map(w => `<div class="p-2.5 rounded-xl bg-amber-50 border border-amber-200 text-[11px] text-amber-900 flex items-start gap-2"><i data-lucide="info" class="w-3.5 h-3.5 shrink-0 mt-0.5 text-amber-600"></i><span>${escapeHtml(w)}</span></div>`).join('');
  } else {
    warnBox.classList.add('hidden');
  }

  const container = document.getElementById('impact-container');
  const maxImp = Math.max(...res.feature_impacts.map(i => i.importance), 1);
  container.innerHTML = res.feature_impacts.slice(0, 8).map(imp => {
    const isInc = imp.direction === 'increase';
    const width = Math.min(100, Math.round((imp.importance / maxImp) * 100));
    return `<div class="soft-card p-2.5 rounded-xl space-y-1"><div class="flex items-center justify-between text-xs"><span class="font-bold text-slate-800">${escapeHtml(imp.friendly_name)}</span><span class="px-2 py-0.5 rounded-full text-[10px] font-bold ${isInc ? 'bg-rose-50 text-rose-700' : 'bg-emerald-50 text-emerald-700'}">${isInc ? 'Pushed Up' : 'Kept Lower'} (${imp.contribution > 0 ? '+' : ''}${imp.contribution})</span></div><div class="w-full h-1.5 bg-slate-100 rounded-full overflow-hidden"><div class="h-full rounded-full ${isInc ? 'bg-rose-500' : 'bg-emerald-500'}" style="width:${width}%"></div></div></div>`;
  }).join('');

  const bioGrid = document.getElementById('engineered-biomarkers-grid');
  if (bioGrid && Array.isArray(res.engineered_biomarkers)) {
    bioGrid.innerHTML = res.engineered_biomarkers.map(b => {
      const warn = b.status.includes('High') || b.status.includes('Elevated') || b.status.includes('Blunted') || b.status.includes('Monitor');
      return `<div class="soft-card p-2.5 rounded-xl space-y-0.5" title="${escapeHtml(b.note)}"><div class="flex items-center justify-between"><span class="text-[10px] font-bold text-slate-600">${escapeHtml(b.label)}</span><span class="text-xs font-mono font-extrabold text-slate-900">${escapeHtml(b.value)}</span></div><div class="text-[10px] font-semibold ${warn ? 'text-amber-700' : 'text-teal-700'}">${escapeHtml(b.status)}</div></div>`;
    }).join('');
  }

  document.getElementById('agent-context-pill').firstElementChild.textContent = `Live Sync: ${payload.Age}y ${payload.Sex} · ${res.probability}% (${res.risk_level})`;
  lucide.createIcons();
}

async function runWhatIf(payload) {
  const container = document.getElementById('whatif-container');
  try {
    const res = await fetch(`${BACKEND_URL}/api/whatif`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
    const data = await res.json();
    container.innerHTML = (data.scenarios || []).map(sc => {
      const patchJson = encodeURIComponent(JSON.stringify(sc.patch));
      const improves = sc.delta_pct < 0;
      return `<div class="soft-card p-3 rounded-xl flex items-center justify-between gap-3"><div><div class="text-xs font-bold text-slate-900">${escapeHtml(sc.label)}</div><div class="text-[11px] font-mono text-slate-500">${sc.before_prob}% &rarr; <strong class="${improves ? 'text-emerald-700' : 'text-amber-700'}">${sc.after_prob}%</strong> (${sc.delta_pct > 0 ? '+' : ''}${sc.delta_pct}%)</div></div><button onclick="applyPatchFromUri('${patchJson}')" class="shrink-0 px-3 py-1.5 rounded-lg bg-teal-50 hover:bg-teal-100 border border-teal-200 text-teal-800 text-[11px] font-bold">Simulate</button></div>`;
    }).join('');
  } catch (err) { console.error(err); }
}

function applyPatchFromUri(encoded) { applyPatchObject(JSON.parse(decodeURIComponent(encoded)), true); switchMode('clinical'); showToast('Simulated healthy target in Clinical Sliders!'); }

let lastActionPlan = null;

async function triggerActionPlan(payloadOverride = null) {
  const payload = payloadOverride || getFormData();
  const targetEl = document.getElementById('plan-target-select');
  const targetRiskPct = targetEl ? Number(targetEl.value || 25) : 25;
  try {
    const res = await fetch(`${BACKEND_URL}/api/action-plan`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ...payload, target_risk_pct: targetRiskPct }),
    });
    const ap = await res.json();
    if (!res.ok) return;
    renderActionPlan(ap);
  } catch (err) { console.error(err); }
}

function renderActionPlan(ap) {
  if (!ap) return;
  lastActionPlan = ap;
  const stepsEl = document.getElementById('pathfinder-steps');
  const simAllBtn = document.getElementById('simulate-plan-btn');
  if (stepsEl) {
    if (!ap.steps?.length) {
      stepsEl.innerHTML = `<div class="p-3 rounded-xl bg-emerald-50 border border-emerald-200 text-emerald-900 font-semibold">Great news — your modeled score (<strong>${ap.baseline_prob}%</strong>) is already in a favorable range!</div>`;
      if (simAllBtn) simAllBtn.classList.add('hidden');
    } else {
      if (simAllBtn) simAllBtn.classList.remove('hidden');
      const foot = ap.reached_target
        ? `<div class="text-[11px] font-bold text-emerald-700 pt-1">Projected path reaches ${ap.projected_final_prob}% (meets &le;${ap.target_risk_pct}% goal)</div>`
        : `<div class="text-[11px] font-semibold text-amber-700 pt-1">Modifiable changes reach ${ap.projected_final_prob}% (${ap.total_drop_pct}% change from ${ap.baseline_prob}%)</div>`;
      stepsEl.innerHTML = ap.steps.map(st => {
        const pj = encodeURIComponent(JSON.stringify(st.patch || {}));
        const tagCls = st.category === 'clinical_followup' ? 'bg-sky-50 text-sky-800 border-sky-200' : 'bg-emerald-50 text-emerald-800 border-emerald-200';
        const tagTxt = st.category === 'clinical_followup' ? 'Doctor Goal' : 'Daily Action';
        return `<div class="p-2.5 rounded-xl bg-slate-50 border border-slate-200 space-y-1"><div class="flex items-start justify-between gap-2"><span class="text-xs font-bold text-slate-900">${st.step}. ${escapeHtml(st.title)}</span><button type="button" onclick="applyPatchFromUri('${pj}')" class="shrink-0 px-2 py-0.5 rounded bg-white border border-teal-300 text-teal-800 text-[10px] font-bold hover:bg-teal-50">Try</button></div><div class="flex items-center justify-between text-[11px] font-mono"><span class="px-1.5 py-0.5 rounded border text-[9px] font-sans font-bold ${tagCls}">${tagTxt}</span><span>${st.before_pct}% &rarr; <strong class="text-teal-800">${st.after_pct}%</strong> (${st.step_delta_pct > 0 ? '+' : ''}${st.step_delta_pct}%)</span></div></div>`;
      }).join('') + foot;
    }
  }

  const wz = ap.walking_zone || {};
  const bpmEl = document.getElementById('walking-bpm-badge');
  const noteEl = document.getElementById('walking-zone-note');
  if (bpmEl) bpmEl.textContent = `${wz.low_bpm ?? '--'}–${wz.high_bpm ?? '--'} bpm`;
  if (noteEl) noteEl.textContent = wz.note || '';

  const lifeEl = document.getElementById('life-scenarios-box');
  if (lifeEl && Array.isArray(ap.life_scenarios)) {
    lifeEl.innerHTML = ap.life_scenarios.map(sc => {
      const pj = encodeURIComponent(JSON.stringify(sc.patch || {}));
      const pos = sc.delta_pct <= 0;
      return `<div class="flex items-center justify-between gap-2 p-2 rounded-lg bg-slate-50 border border-slate-200"><div><div class="text-[11px] font-bold text-slate-800">${escapeHtml(sc.label)}</div><div class="text-[10px] font-mono text-slate-500">${sc.before_pct}% &rarr; <strong class="${pos ? 'text-emerald-700' : 'text-rose-700'}">${sc.after_pct}%</strong> · Heart Age ${sc.projected_heart_age}y</div></div><button type="button" onclick="applyPatchFromUri('${pj}')" class="px-2 py-1 rounded bg-white border border-slate-300 hover:border-teal-400 text-[10px] font-bold text-slate-700">Play</button></div>`;
    }).join('');
  }

  const weekEl = document.getElementById('weekly-plan-box');
  if (weekEl && Array.isArray(ap.weekly_plan)) {
    weekEl.innerHTML = ap.weekly_plan.map(w => `<div class="p-2 rounded-lg bg-slate-50 border border-slate-200"><div class="flex items-center justify-between text-[10px] font-bold text-teal-800 uppercase"><span>${escapeHtml(w.days)}</span><span>${escapeHtml(w.focus)}</span></div><div class="text-[11px] text-slate-700 mt-0.5">${escapeHtml(w.habit)}</div></div>`).join('');
  }

  const qList = document.getElementById('doctor-questions-list');
  if (qList && Array.isArray(ap.doctor_questions)) {
    qList.innerHTML = ap.doctor_questions.map(q => `<li>${escapeHtml(q)}</li>`).join('');
  }
}

function simulateCombinedActionPlan() {
  if (!lastActionPlan?.combined_patch) return;
  applyPatchObject(lastActionPlan.combined_patch, true);
  switchMode('clinical');
  showToast('Simulated full action plan in Clinical Sliders!');
}

async function copyClinicQuestions() {
  const txt = lastActionPlan?.clinic_summary_text;
  if (!txt) { showToast('Run your checkup first to build your clinic note.'); return; }
  try {
    await navigator.clipboard.writeText(txt);
    showToast('Copied personalized doctor-visit note!');
  } catch {
    showToast('Summary ready — use Print Summary if clipboard is blocked.');
  }
}

/* ---------------- ML Research & A/B Lab ---------------- */
const HEART_STORY_TEXT = {
  1: '<strong>Why Step 1 Matters:</strong> In raw UCI hospital logs, <code>172</code> patients have Cholesterol = <code>0</code> because no lipid lab was drawn. Naive AI treats &ldquo;0&rdquo; as ultra-low cholesterol; our transformer converts <code>0 &rarr; NaN</code>, imputes only from training folds, and adds a <code>Missing_Cholesterol</code> clue flag.',
  2: '<strong>Why Step 2 Matters:</strong> Instead of reading Resting BP (e.g. 150) and Peak Heart Rate (e.g. 130) separately, we compute cardiac physiology ratios like <code>Rate-Pressure Product (BP &times; MaxHR / 1000)</code> and <code>HR Reserve % = MaxHR / (220 - Age)</code>.',
  3: '<strong>Why Step 3 Matters:</strong> Cholesterol spans <code>100&ndash;600</code> while ST Shift (<code>Oldpeak</code>) spans <code>0&ndash;6</code>. <strong>Yeo-Johnson Power Scaling</strong> smooths skewed spikes inside training folds so distance-based SVM &amp; LogReg treat every clue fairly (evaluated on 5-fold CV, before touching test).',
  4: '<strong>Why Step 4 Matters:</strong> Ranked strictly on <strong>5-fold stratified training CV</strong> without peeking at the <code>n=184</code> test split, <strong>Calibrated ExtraTrees</strong> won CV ROC-AUC (<code>0.9330</code>) and held <strong>88.59%</strong> [<code>83.2%&ndash;92.4%</code>] accuracy with <strong>0.0518 ECE</strong>.',
};

const FEATURE_PLAIN_HELP = {
  ST_Slope: '<strong>ST Slope (Post-Exercise Recovery):</strong> Shows how quickly heart electrical waves bounce back after peak exertion. A &ldquo;Flat&rdquo; or &ldquo;Down&rdquo; recovery is the #1 pattern linked to coronary strain.',
  ChestPainType: '<strong>Chest Comfort Pattern:</strong> Silent (ASY) ischemia patterns or squeezing exertion pain (TA) carry sharply different risk weights than non-cardiac sharp discomfort (NAP).',
  ExerciseAngina: '<strong>Exercise Angina (Tightness During Activity):</strong> Chest tightness triggered by physical effort signals the heart muscle needs more oxygen than narrowed arteries easily supply.',
  Oldpeak: '<strong>ST Depression (Oldpeak):</strong> Millimeters the ECG ST-segment dips during stress testing &mdash; higher shifts track stronger exercise-induced strain.',
  Sex: '<strong>Biological Sex:</strong> Baseline cardiovascular risk curves differ between men and women at the same age in the 918-patient cohort.',
  Cholesterol: '<strong>Cholesterol Level (+ Missing Flag):</strong> Elevated lipids increase plaque likelihood over time; missing (0) labs are safely imputed without leakage.',
  MaxHR: '<strong>Peak Exercise Heart Rate:</strong> Reaching closer to age-expected peak heart rate (<code>220 - Age</code>) usually signals stronger cardiovascular reserve.',
  FastingBS: '<strong>Fasting Blood Sugar &gt; 120:</strong> Elevated morning sugar increases long-term blood vessel stiffness and strain.',
  Age: '<strong>Age:</strong> Older cardiovascular systems accumulate statistical risk steadily across decades.',
  RestingBP: '<strong>Resting Blood Pressure:</strong> Chronically elevated resting pressure increases daily workload on the heart muscle (<code>Rate-Pressure Product</code>).',
  RestingECG: '<strong>Resting Heart ECG:</strong> Captures baseline rhythm or ventricular enlargement clues before exercise begins.',
};

function selectHeartStoryStep(step) {
  [1, 2, 3, 4].forEach(i => {
    const el = document.getElementById(`hstep-${i}`);
    if (!el) return;
    el.className = i === step
      ? 'soft-card p-3.5 rounded-xl text-left border-2 border-teal-600 bg-teal-50/40'
      : 'soft-card p-3.5 rounded-xl text-left hover:border-teal-300';
  });
  const det = document.getElementById('heart-story-detail');
  if (det) {
    det.innerHTML = `<div>${HEART_STORY_TEXT[step] || ''}</div><button type="button" onclick="askAgentTopic('Explain in simple everyday words how HeartScore predicts heart risk step by step')" class="shrink-0 px-3 py-1.5 rounded-lg bg-white border border-teal-300 text-teal-800 font-bold hover:bg-teal-50">Ask AI Tutor</button>`;
  }
}

async function runLabSample(kind) {
  const presets = {
    healthy: { Age: 41, Sex: 'F', ChestPainType: 'ATA', RestingBP: 116, Cholesterol: 190, FastingBS: 0, RestingECG: 'Normal', MaxHR: 174, ExerciseAngina: 'N', Oldpeak: 0.0, ST_Slope: 'Up' },
    moderate: { Age: 54, Sex: 'M', ChestPainType: 'NAP', RestingBP: 138, Cholesterol: 0, FastingBS: 0, RestingECG: 'Normal', MaxHR: 142, ExerciseAngina: 'N', Oldpeak: 1.1, ST_Slope: 'Flat' },
    high: { Age: 61, Sex: 'M', ChestPainType: 'ASY', RestingBP: 152, Cholesterol: 295, FastingBS: 1, RestingECG: 'ST', MaxHR: 112, ExerciseAngina: 'Y', Oldpeak: 2.4, ST_Slope: 'Flat' },
  };
  const row = presets[kind] || presets.moderate;
  applyPatientObject(row, true, false);
  await triggerPrediction();
  await runAbArena();
}

function setHeartFoldsFilter(mode) {
  heartFoldsMode = mode;
  document.getElementById('hfold-btn-top').className = mode === 'top' ? 'px-2 py-1 rounded bg-white text-teal-800 shadow-sm' : 'px-2 py-1 rounded text-slate-600';
  document.getElementById('hfold-btn-all').className = mode === 'all' ? 'px-2 py-1 rounded bg-white text-teal-800 shadow-sm' : 'px-2 py-1 rounded text-slate-600';
  drawHeartFoldsChart();
}

function setHeartRocFilter(mode) {
  heartRocMode = mode;
  document.getElementById('hroc-btn-ab').className = mode === 'ab' ? 'px-2 py-1 rounded bg-white text-teal-800 shadow-sm' : 'px-2 py-1 rounded text-slate-600';
  document.getElementById('hroc-btn-all').className = mode === 'all' ? 'px-2 py-1 rounded bg-white text-teal-800 shadow-sm' : 'px-2 py-1 rounded text-slate-600';
  drawHeartRocChart();
}

async function loadBenchmarks() {
  try {
    const res = await fetch(`${BACKEND_URL}/api/benchmarks`);
    benchmarksData = await res.json();
    const tbody = document.getElementById('val-benchmark-tbody');
    if (benchmarksData?.benchmarks && tbody) {
      const simKeys = new Set(['svm', 'logistic', 'eng_svm', 'ensemble']);
      tbody.innerHTML = benchmarksData.benchmarks.map((b, i) => `
        <tr onclick="${simKeys.has(b.key) ? `document.getElementById('thresh-model').value='${b.key}';updateThresholdSim();showToast('Switched Cutoff Simulator to ${escapeHtml(b.model)}');` : `showToast('${escapeHtml(b.model)}: ${(b.test_accuracy*100).toFixed(2)}% Test Acc');`}" class="${b.key === 'ensemble' ? 'bg-teal-50/60' : ''} cursor-pointer hover:bg-teal-50/40 transition">
          <td class="p-3 font-bold text-slate-900">${escapeHtml(b.model)} ${b.tier_badge ? `<span class="ml-1 text-[10px] px-1.5 py-0.5 rounded bg-teal-100 text-teal-800">${escapeHtml(b.tier_badge)}</span>` : ''}</td>
          <td class="p-3 font-mono font-bold text-teal-800">${(b.cv_accuracy * 100).toFixed(2)}%</td>
          <td class="p-3 font-mono text-slate-500">&plusmn;${(b.cv_accuracy_sd * 100).toFixed(2)}%</td>
          <td class="p-3 font-mono">${b.cv_roc_auc.toFixed(4)}</td>
          <td class="p-3 font-mono font-bold text-sky-800">${(b.test_accuracy * 100).toFixed(2)}%</td>
          <td class="p-3 font-mono">${(b.test_f1 * 100).toFixed(2)}%</td>
          <td class="p-3 font-mono">${b.test_roc_auc.toFixed(4)}</td>
          <td class="p-3 font-mono">${(b.brier_score ?? 0).toFixed(4)}</td>
          <td class="p-3 font-mono">${(b.ece ?? 0).toFixed(4)}</td>
        </tr>
      `).join('');
    }
    const abTbody = document.getElementById('ablation-tbody');
    if (abTbody && Array.isArray(benchmarksData?.scaling_ablation)) {
      abTbody.innerHTML = benchmarksData.scaling_ablation.map((r, i) => `
        <tr class="${i === 0 ? 'bg-teal-50/50' : ''} hover:bg-slate-50 transition">
          <td class="p-2.5 font-bold text-slate-800">${escapeHtml(r.feature_set)}</td>
          <td class="p-2.5 text-slate-700">${escapeHtml(r.scaler)}</td>
          <td class="p-2.5 font-mono text-slate-700">${escapeHtml(r.estimator)}</td>
          <td class="p-2.5 font-mono font-bold text-teal-800">${r.cv_accuracy}%</td>
          <td class="p-2.5 font-mono">${typeof r.cv_roc_auc === 'number' ? r.cv_roc_auc.toFixed(4) : '--'}</td>
        </tr>
      `).join('');
    }
    renderAbStatsPanel();
  } catch (err) { console.error(err); }
}

function renderAbStatsPanel() {
  const box = document.getElementById('ab-stats-panel');
  const pairKey = document.getElementById('ab-pair-select')?.value || 'control_vs_cv_champion';
  const ab = benchmarksData?.ab_tests?.[pairKey];
  if (!box || !ab) return;
  const mc = ab.mcnemar || {};
  const bt = ab.bootstrap || {};
  const c = mc.contingency || {};
  box.innerHTML = `
    <div class="grid grid-cols-2 sm:grid-cols-4 gap-2.5 text-center">
      <div class="soft-card p-3 rounded-xl"><div class="text-[10px] font-mono text-slate-500">Accuracy Gain (95% CI)</div><div class="text-sm font-extrabold ${bt.accuracy_delta_pct?.mean >= 0 ? 'text-emerald-700' : 'text-rose-700'} mt-0.5">${bt.accuracy_delta_pct?.mean >= 0 ? '+' : ''}${bt.accuracy_delta_pct?.mean}%</div><div class="text-[10px] font-mono text-slate-500">[${bt.accuracy_delta_pct?.ci_low}%, +${bt.accuracy_delta_pct?.ci_high}%]</div></div>
      <div class="soft-card p-3 rounded-xl"><div class="text-[10px] font-mono text-slate-500">Error Drop (Brier)</div><div class="text-sm font-extrabold ${bt.brier_delta?.mean <= 0 ? 'text-emerald-700' : 'text-rose-700'} mt-0.5">${bt.brier_delta?.mean}</div><div class="text-[10px] font-mono text-slate-500">${bt.prob_variant_beats_control_brier}% Boot Win</div></div>
      <div class="soft-card p-3 rounded-xl"><div class="text-[10px] font-mono text-slate-500">McNemar Exact p-val</div><div class="text-sm font-extrabold text-slate-900 mt-0.5">p = ${mc.p_value}</div><div class="text-[10px] font-mono text-slate-500">${mc.net_wins_for_variant >= 0 ? '+' : ''}${mc.net_wins_for_variant} net head-to-head</div></div>
      <div class="soft-card p-3 rounded-xl"><div class="text-[10px] font-mono text-slate-500">AUC Beats Old Model</div><div class="text-sm font-extrabold text-teal-800 mt-0.5">${bt.prob_variant_beats_control_auc}%</div><div class="text-[10px] font-mono text-slate-500">In ${bt.n_bootstrap} random splits</div></div>
    </div>
    <div class="grid grid-cols-4 gap-2 text-center text-[11px] pt-1">
      <div class="p-2 rounded-lg bg-emerald-50 border border-emerald-200"><div class="font-mono font-bold text-emerald-800">${c.both_correct}</div><div class="text-slate-600">Both Got Right</div></div>
      <div class="p-2 rounded-lg bg-teal-50 border border-teal-200"><div class="font-mono font-bold text-teal-800">${c.variant_only_correct}</div><div class="text-slate-600">New AI Fixed</div></div>
      <div class="p-2 rounded-lg bg-amber-50 border border-amber-200"><div class="font-mono font-bold text-amber-800">${c.control_only_correct}</div><div class="text-slate-600">Old AI Only</div></div>
      <div class="p-2 rounded-lg bg-slate-100 border border-slate-200"><div class="font-mono font-bold text-slate-700">${c.both_wrong}</div><div class="text-slate-600">Both Missed</div></div>
    </div>
  `;
}

async function runAbArena() {
  const box = document.getElementById('live-ab-arena');
  const xray = document.getElementById('heart-live-xray');
  if (!box) return;
  try {
    const p = getFormData();
    const res = await fetch(`${BACKEND_URL}/api/ab-compare`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ...p, control: 'svm', variant: 'eng_et' }),
    });
    const d = await res.json();
    box.innerHTML = `
      <div class="grid grid-cols-2 gap-2.5">
        <div class="soft-card p-3 rounded-xl"><div class="text-[10px] font-mono text-slate-500 uppercase">Control (Baseline SVM)</div><div class="text-xl font-extrabold text-slate-900 mt-0.5">${d.control.probability}%</div><div class="text-[11px] font-bold text-slate-600">${d.control.risk_level} Risk</div></div>
        <div class="soft-card p-3 rounded-xl bg-teal-50/70 border-teal-200"><div class="text-[10px] font-mono text-teal-800 uppercase">CV Champion (ExtraTrees)</div><div class="text-xl font-extrabold text-teal-900 mt-0.5">${d.variant.probability}%</div><div class="text-[11px] font-bold text-teal-800">${d.variant.risk_level} Risk</div></div>
      </div>
      <div class="p-2.5 rounded-xl bg-slate-50 border border-slate-200 flex items-center justify-between text-[11px]">
        <span>Shift (B &minus; A): <strong class="font-mono text-slate-900">${d.delta_pct > 0 ? '+' : ''}${d.delta_pct}%</strong></span>
        <span class="font-bold ${d.decision_flip ? 'text-amber-700' : 'text-emerald-700'}">${d.decision_flip ? 'Classification Flip' : 'Unanimous Classification'}</span>
      </div>
    `;
    if (xray) {
      const bio = d.engineered_biomarkers || [];
      const hrr = bio.find(x => x.key === 'HR_Reserve_Pct')?.value || '--';
      const rpp = bio.find(x => x.key === 'Rate_Pressure_Product')?.value || '--';
      const str = bio.find(x => x.key === 'Exercise_Stress_Score')?.value || '--';
      const mis = p.Cholesterol === 0 || p.RestingBP === 0 ? 'Imputed 0-labs + Flagged' : 'All Labs Present';
      xray.innerHTML = `<div class="flex flex-wrap items-center gap-2 text-[11px]"><span class="font-extrabold text-teal-900">Live Trace:</span><span class="px-2 py-0.5 rounded bg-white border border-slate-200"><strong>1. Clean:</strong> ${p.Age}y ${p.Sex}, BP ${p.RestingBP || 'Avg'} (${mis})</span><span>&rarr;</span><span class="px-2 py-0.5 rounded bg-white border border-slate-200"><strong>2. Ratios:</strong> HR Reserve ${hrr}, RPP ${rpp}, Stress ${str}</span><span>&rarr;</span><span class="px-2 py-0.5 rounded bg-teal-100 text-teal-900 font-bold border border-teal-200"><strong>4. Verdict:</strong> Old ${d.control.probability}% vs New ${d.variant.probability}% (${d.variant.risk_level})</span></div>`;
    }
  } catch (err) { console.error(err); }
}

async function updateThresholdSim() {
  const th = Number(document.getElementById('thresh-slider').value);
  currentDcaThreshold = th;
  document.getElementById('thresh-val').textContent = th.toFixed(2);
  const cutoffPill = document.getElementById('dca-active-cutoff');
  if (cutoffPill) cutoffPill.textContent = `Cutoff ${th.toFixed(2)}`;
  try {
    const res = await fetch(`${BACKEND_URL}/api/threshold`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ threshold: th, model: document.getElementById('thresh-model').value }) });
    const d = await res.json();
    document.getElementById('th-acc').textContent = `${d.accuracy}%`; document.getElementById('th-sens').textContent = `${d.sensitivity_recall}%`;
    document.getElementById('th-spec').textContent = `${d.specificity}%`; document.getElementById('th-f1').textContent = `${d.f1}%`;
    document.getElementById('th-tptn').textContent = `${d.tp} / ${d.tn}`; document.getElementById('th-fpfn').textContent = `${d.fp} / ${d.fn}`;
    const nbEl = document.getElementById('th-nb'); if (nbEl) nbEl.textContent = d.net_benefit !== undefined ? d.net_benefit.toFixed(3) : '--';
    const sumEl = document.getElementById('th-plain-summary');
    if (sumEl) {
      sumEl.innerHTML = `<strong>Plain-English Effect at ${(th * 100).toFixed(0)}% Alarm Cutoff:</strong> Out of 184 test patients, our AI catches <strong>${d.tp}</strong> out of <strong>${d.tp + d.fn}</strong> heart disease cases (misses <strong>${d.fn}</strong>) and sends <strong>${d.fp}</strong> extra cautionary flags among <strong>${d.tn + d.fp}</strong> healthy people.`;
    }
    drawHeartDecisionChart();
  } catch (err) { console.error(err); }
}

function drawHeartFoldsChart() {
  if (!benchmarksData?.benchmarks) return;
  const rows = heartFoldsMode === 'top' ? benchmarksData.benchmarks.slice(0, 3) : benchmarksData.benchmarks.slice(0, 6);
  const colors = ['#0f766e', '#0284c7', '#059669', '#d97706', '#7c3aed', '#64748b'];
  if (charts.folds) charts.folds.destroy();
  charts.folds = new Chart(document.getElementById('chart-val-folds'), {
    type: 'line',
    data: { labels: ['Fold 1', 'Fold 2', 'Fold 3', 'Fold 4', 'Fold 5'], datasets: rows.map((b, idx) => ({ label: b.model.replace(' (PowerTransformer (Yeo-Johnson))', ' (Yeo-J)').replace(' (Baseline 11 Feats)', ' (Base)'), data: (b.cv_fold_accuracies || []).map(v => +(v * 100).toFixed(2)), borderColor: colors[idx % colors.length], backgroundColor: colors[idx % colors.length], borderWidth: 2, tension: 0.25 })) },
    options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { position: 'bottom', labels: { boxWidth: 10, font: { size: 10 } } } }, scales: { y: { min: 75, max: 95 } } },
  });
}

function drawHeartRocChart() {
  if (!benchmarksData?.benchmarks) return;
  const svm = benchmarksData.benchmarks.find(r => r.key === 'svm');
  const lr = benchmarksData.benchmarks.find(r => r.key === 'logistic');
  const eng = benchmarksData.benchmarks.find(r => r.key === 'eng_svm');
  const champ = benchmarksData.benchmarks.find(r => r.key === 'eng_et');
  const ens = benchmarksData.benchmarks.find(r => r.key === 'ensemble');
  if (charts.roc) charts.roc.destroy();
  const rocSets = [];
  if (champ) rocSets.push({ label: `CV Champion ExtraTrees (AUC ${champ.test_roc_auc.toFixed(4)})`, data: champ.roc_curve.map(p => ({ x: p.fpr, y: p.tpr })), borderColor: '#0f766e', borderWidth: 2.5, tension: 0.25, pointRadius: 1 });
  if (heartRocMode === 'all' && ens) rocSets.push({ label: `Ensemble Challenger (AUC ${ens.test_roc_auc.toFixed(4)})`, data: ens.roc_curve.map(p => ({ x: p.fpr, y: p.tpr })), borderColor: '#059669', tension: 0.25, pointRadius: 1 });
  if (heartRocMode === 'all' && eng) rocSets.push({ label: `Engineered SVM (AUC ${eng.test_roc_auc.toFixed(4)})`, data: eng.roc_curve.map(p => ({ x: p.fpr, y: p.tpr })), borderColor: '#0d9488', tension: 0.25, pointRadius: 1 });
  if (svm) rocSets.push({ label: `Old SVM (AUC ${svm.test_roc_auc.toFixed(4)})`, data: svm.roc_curve.map(p => ({ x: p.fpr, y: p.tpr })), borderColor: '#0284c7', borderDash: [5, 3], tension: 0.25, pointRadius: 1 });
  if (heartRocMode === 'all' && lr) rocSets.push({ label: `Baseline LogReg (AUC ${lr.test_roc_auc.toFixed(4)})`, data: lr.roc_curve.map(p => ({ x: p.fpr, y: p.tpr })), borderColor: '#d97706', tension: 0.25, pointRadius: 1 });
  rocSets.push({ label: 'Coin Flip', data: [{ x: 0, y: 0 }, { x: 1, y: 1 }], borderColor: '#cbd5e1', borderDash: [4, 4], pointRadius: 0 });
  charts.roc = new Chart(document.getElementById('chart-val-roc'), {
    type: 'line',
    data: { datasets: rocSets },
    options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { position: 'bottom', labels: { boxWidth: 10, font: { size: 10 } } } }, scales: { x: { type: 'linear', min: 0, max: 1 }, y: { min: 0, max: 1 } } },
  });
}

function drawHeartDecisionChart() {
  const dcaEl = document.getElementById('chart-val-decision');
  const dca = benchmarksData?.decision_curve;
  if (!dcaEl || !dca) return;
  const champSeries = dca.models['CV Champion (ExtraTrees)'] || dca.models['Hybrid Ensemble'];
  const activeIdx = dca.thresholds.reduce((bestIdx, val, idx) => Math.abs(val - currentDcaThreshold) < Math.abs(dca.thresholds[bestIdx] - currentDcaThreshold) ? idx : bestIdx, 0);
  const markerData = dca.thresholds.map((_, idx) => idx === activeIdx ? champSeries[idx] : null);
  if (charts.dca) charts.dca.destroy();
  charts.dca = new Chart(dcaEl, {
    type: 'line',
    data: {
      labels: dca.thresholds,
      datasets: [
        { label: `Selected Cutoff (${dca.thresholds[activeIdx].toFixed(2)})`, data: markerData, borderColor: '#e11d48', backgroundColor: '#e11d48', pointRadius: 7, pointHoverRadius: 9, showLine: false },
        { label: 'CV Champion (ExtraTrees)', data: champSeries, borderColor: '#0f766e', borderWidth: 2.5, tension: 0.2 },
        { label: 'Baseline SVM', data: dca.models['Baseline SVM'], borderColor: '#0284c7', tension: 0.2 },
        { label: 'Treat All', data: dca.treat_all, borderColor: '#f59e0b', borderDash: [5, 3], tension: 0.1, pointRadius: 0 },
        { label: 'Treat None', data: dca.treat_none, borderColor: '#94a3b8', borderDash: [2, 2], pointRadius: 0 },
      ],
    },
    options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { position: 'bottom', labels: { boxWidth: 10, font: { size: 10 } } } }, scales: { y: { min: -0.1, max: 0.55 } } },
  });
}

function renderResearchLab() {
  updateThresholdSim();
  runAbArena();
  if (!benchmarksData?.benchmarks) return;
  drawHeartFoldsChart();
  drawHeartRocChart();

  const svm = benchmarksData.benchmarks.find(r => r.key === 'svm');
  const champ = benchmarksData.benchmarks.find(r => r.key === 'eng_et') || benchmarksData.benchmarks.find(r => r.key === 'ensemble');
  if (charts.cal) charts.cal.destroy();
  const calEl = document.getElementById('chart-val-calibration');
  if (calEl && champ && svm) {
    charts.cal = new Chart(calEl, {
      type: 'line',
      data: {
        datasets: [
          { label: `CV Champion ExtraTrees (ECE ${champ.ece})`, data: champ.reliability_bins.map(b => ({ x: b.mean_pred, y: b.observed_rate })), borderColor: '#0f766e', backgroundColor: '#0f766e', tension: 0.2, pointRadius: 4 },
          { label: `Old SVM (Brier ${svm.brier_score})`, data: svm.reliability_bins.map(b => ({ x: b.mean_pred, y: b.observed_rate })), borderColor: '#0284c7', backgroundColor: '#0284c7', tension: 0.2, pointRadius: 3 },
          { label: 'Perfect Honesty', data: [{ x: 0, y: 0 }, { x: 1, y: 1 }], borderColor: '#cbd5e1', borderDash: [4, 4], pointRadius: 0 },
        ],
      },
      options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { position: 'bottom', labels: { boxWidth: 10, font: { size: 10 } } } }, scales: { x: { type: 'linear', min: 0, max: 1, title: { display: true, text: 'AI Predicted Risk' } }, y: { min: 0, max: 1, title: { display: true, text: 'Actual Positive Rate' } } } },
    });
  }

  drawHeartDecisionChart();

  const perm = benchmarksData.ensemble_permutation_importance || benchmarksData.svm_permutation_importance || [];
  if (charts.perm) charts.perm.destroy();
  charts.perm = new Chart(document.getElementById('chart-svm-perm'), {
    type: 'bar', data: { labels: perm.map(p => p.feature), datasets: [{ label: 'Importance %', data: perm.map(p => +(p.importance_mean * 100).toFixed(2)), backgroundColor: '#0f766e', borderRadius: 4 }] },
    options: {
      indexAxis: 'y', responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } },
      onClick: (_, elements) => {
        if (!elements?.length) return;
        const feat = perm[elements[0].index]?.feature;
        const box = document.getElementById('perm-click-explainer');
        if (box && feat) box.innerHTML = FEATURE_PLAIN_HELP[feat] || `<strong>${escapeHtml(feat)}:</strong> Key signal ranked across permutation trials.`;
      },
    },
  });
  const coefs = Object.entries(benchmarksData.lr_coefficients || {}).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
  if (charts.lrCoefs) charts.lrCoefs.destroy();
  charts.lrCoefs = new Chart(document.getElementById('chart-lr-coefs'), {
    type: 'bar', data: { labels: coefs.map(c => c[0]), datasets: [{ label: 'Standardized β', data: coefs.map(c => c[1]), backgroundColor: coefs.map(c => c[1] > 0 ? '#e11d48' : '#059669'), borderRadius: 4 }] },
    options: { indexAxis: 'y', responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } },
  });
}

/* ---------------- Batch & Explorer ---------------- */
function downloadSampleBatchCsv() {
  const csv = 'Age,Sex,ChestPainType,RestingBP,Cholesterol,FastingBS,RestingECG,MaxHR,ExerciseAngina,Oldpeak,ST_Slope\n40,M,ATA,140,289,0,Normal,172,N,0,Up\n61,M,ASY,150,0,1,ST,110,Y,2.5,Flat';
  const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([csv], { type: 'text/csv' })); a.download = 'heartscore_sample.csv'; a.click();
}
async function runCohortSampleBatch() { if (!datasetSamples.length) await loadSamples(); await submitBatchPayload({ rows: datasetSamples.slice(0, 30) }); }

async function loadHeartFeedbackSummary() {
  const badge = document.getElementById('heart-feedback-badge');
  if (!badge) return;
  try {
    const res = await fetch(`${BACKEND_URL}/api/feedback/summary`);
    if (!res.ok) return;
    const d = await res.json();
    badge.textContent = d.total_reviews > 0
      ? `${d.total_reviews} real review${d.total_reviews > 1 ? 's' : ''} (avg ${d.avg_rating}/5)`
      : '0 real reviews yet';
  } catch { /* ignore */ }
}

async function submitHeartFeedback(e) {
  e.preventDefault();
  const statusEl = document.getElementById('heart-feedback-status');
  const rating = Number(document.getElementById('fb-heart-rating').value || 5);
  const role = document.getElementById('fb-heart-role').value;
  const comment = document.getElementById('fb-heart-comment').value.trim();
  try {
    const res = await fetch(`${BACKEND_URL}/api/feedback`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ rating, role, helpful: rating >= 4, comment }),
    });
    const d = await res.json();
    if (!res.ok) throw new Error(d.error || 'Could not save feedback');
    document.getElementById('fb-heart-comment').value = '';
    if (statusEl) statusEl.innerHTML = `<span class="text-emerald-700 font-semibold">Saved! Total logged: ${d.total_reviews} (avg ${d.avg_rating}/5).</span>`;
    loadHeartFeedbackSummary();
  } catch (err) {
    if (statusEl) statusEl.innerHTML = `<span class="text-rose-600 font-semibold">${escapeHtml(err.message)}</span>`;
  }
}
function handleBatchFileUpload(file) { if (!file) return; const fd = new FormData(); fd.append('file', file); fetch(`${BACKEND_URL}/api/batch`, { method: 'POST', body: fd }).then(r => r.json()).then(renderBatchResults); }
function runPastedBatch() { const csv_text = document.getElementById('batch-csv-textarea').value.trim(); if (csv_text) submitBatchPayload({ csv_text }); }
async function submitBatchPayload(payload) { const res = await fetch(`${BACKEND_URL}/api/batch`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) }); renderBatchResults(await res.json()); }

function renderBatchResults(data) {
  if (data.error) { showToast(data.error); return; }
  document.getElementById('batch-results-panel').classList.remove('hidden');
  document.getElementById('batch-kpi-total').textContent = data.summary.total_patients;
  document.getElementById('batch-kpi-high').textContent = data.summary.high_risk_count;
  document.getElementById('batch-kpi-mod').textContent = data.summary.moderate_risk_count;
  document.getElementById('batch-kpi-agree').textContent = `${data.summary.model_agreement_rate}%`;
  document.getElementById('batch-kpi-imputed').textContent = data.summary.imputed_rows_count;
  batchCsvExport = data.csv_export || '';
  document.getElementById('batch-table-body').innerHTML = data.rows.map(r => {
    const enc = encodeURIComponent(JSON.stringify({ Age: r.Age, Sex: r.Sex, ChestPainType: r.ChestPainType, RestingBP: Number(r.RestingBP || 0), Cholesterol: Number(r.Cholesterol || 0), FastingBS: r.FastingBS, RestingECG: r.RestingECG, MaxHR: r.MaxHR, ExerciseAngina: r.ExerciseAngina, Oldpeak: r.Oldpeak, ST_Slope: r.ST_Slope }));
    return `<tr><td class="p-3 font-mono">${r.row_id}</td><td class="p-3 font-bold">${r.Age} / ${r.Sex}</td><td class="p-3 font-mono">${r.ChestPainType} · ${r.ST_Slope}</td><td class="p-3 font-mono">${r.RestingBP} / ${r.Cholesterol}</td><td class="p-3 font-mono font-bold text-teal-700">${r.svm_probability}%</td><td class="p-3 font-mono font-bold text-sky-700">${r.lr_probability}%</td><td class="p-3 font-bold">${r.risk_tier}</td><td class="p-3 text-amber-700">${escapeHtml(r.imputed_fields)}</td><td class="p-3 text-right"><button onclick="loadRowIntoStudio('${enc}')" class="px-2.5 py-1 rounded bg-teal-50 border border-teal-200 text-teal-800 text-[10px] font-bold">Load</button></td></tr>`;
  }).join('');
}

function downloadBatchResultsCsv() { if (!batchCsvExport) return; const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([batchCsvExport], { type: 'text/csv' })); a.download = 'heartscore_batch_screened.csv'; a.click(); }
async function loadStats() { const res = await fetch(`${BACKEND_URL}/api/stats`); datasetStats = await res.json(); document.getElementById('stat-total').textContent = datasetStats.summary.total_patients; document.getElementById('stat-rate').textContent = `${datasetStats.summary.heart_disease_rate}%`; document.getElementById('stat-age').textContent = `${datasetStats.summary.avg_age}y`; document.getElementById('stat-chol').textContent = `${datasetStats.summary.avg_cholesterol_clean}`; }
async function loadSamples() { const res = await fetch(`${BACKEND_URL}/api/sample?limit=918`); datasetSamples = await res.json(); filteredSamples = [...datasetSamples]; renderTable(); }
function filterTable() { const q = document.getElementById('db-search').value.toLowerCase().trim(); filteredSamples = !q ? [...datasetSamples] : datasetSamples.filter(r => `${r.RecordID} ${r.Name} ${r.Age} ${r.Sex} ${r.ChestPainType} ${r.ST_Slope}`.toLowerCase().includes(q)); currentPage = 1; renderTable(); }
function renderTable() {
  const tbody = document.getElementById('table-body');
  const start = (currentPage - 1) * rowsPerPage;
  const rows = filteredSamples.slice(start, start + rowsPerPage);
  tbody.innerHTML = rows.map(r => { const enc = encodeURIComponent(JSON.stringify(r)); return `<tr><td class="p-3 font-mono text-slate-500">${r.RecordID}</td><td class="p-3 font-bold text-slate-900">${escapeHtml(r.Name)}</td><td class="p-3">${r.Age} / ${r.Sex}</td><td class="p-3 font-mono">${r.ChestPainType}</td><td class="p-3 font-mono">${r.RestingBP}</td><td class="p-3 font-mono">${r.Cholesterol === 0 ? '0 (missing)' : r.Cholesterol}</td><td class="p-3 font-mono">${r.MaxHR}</td><td class="p-3 font-mono">${r.Oldpeak}</td><td class="p-3">${r.ST_Slope}</td><td class="p-3">${r.HeartDisease ? '<span class="text-rose-700 font-bold">Disease</span>' : '<span class="text-emerald-700 font-bold">Normal</span>'}</td><td class="p-3 text-right"><button onclick="loadRowIntoStudio('${enc}')" class="px-2.5 py-1 rounded bg-teal-50 border border-teal-200 text-teal-800 text-[10px] font-bold">Load</button></td></tr>`; }).join('');
  document.getElementById('table-info').textContent = `Showing ${start + 1}-${start + rows.length} of ${filteredSamples.length}`;
  document.getElementById('btn-prev').disabled = currentPage === 1;
  document.getElementById('btn-next').disabled = start + rows.length >= filteredSamples.length;
}
function prevPage() { if (currentPage > 1) { currentPage--; renderTable(); } }
function nextPage() { if (currentPage * rowsPerPage < filteredSamples.length) { currentPage++; renderTable(); } }
function loadRowIntoStudio(enc) { applyPatientObject(JSON.parse(decodeURIComponent(enc)), true, true); switchTab('predictor'); switchMode('clinical'); }

function renderExplorerCharts() {
  if (!datasetStats) return;
  if (charts.age) charts.age.destroy();
  charts.age = new Chart(document.getElementById('chart-age'), { type: 'bar', data: { labels: datasetStats.age_dist.labels, datasets: [{ label: 'Heart Disease', data: datasetStats.age_dist.heart_disease, backgroundColor: '#e11d48', borderRadius: 5 }, { label: 'Normal', data: datasetStats.age_dist.normal, backgroundColor: '#0d9488', borderRadius: 5 }] }, options: { responsive: true, maintainAspectRatio: false } });
  if (charts.corr) charts.corr.destroy();
  charts.corr = new Chart(document.getElementById('chart-correlation'), { type: 'bar', data: { labels: datasetStats.correlations.features, datasets: [{ label: 'Pearson r', data: datasetStats.correlations.values, backgroundColor: datasetStats.correlations.values.map(v => v > 0 ? '#e11d48' : '#0d9488'), borderRadius: 4 }] }, options: { indexAxis: 'y', responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } } });
}

/* ---------------- Autonomous Agent Drawer ---------------- */
function toggleAgentDrawer() { document.getElementById('agent-drawer').classList.toggle('closed'); }

function askAgentTopic(prompt) {
  document.getElementById('agent-drawer').classList.remove('closed');
  document.getElementById('agent-input').value = prompt;
  submitAgentChat(new Event('submit'));
}

function buildHeartInlinePieSvg(pieData) {
  if (!pieData || !Array.isArray(pieData.slices) || !pieData.slices.length) return '';
  let acc = 0;
  const r = 15.91549430918954;
  const circles = pieData.slices.map(s => {
    const dash = `${s.pct} ${100 - s.pct}`;
    const offset = 25 - acc;
    acc += s.pct;
    return `<circle cx="21" cy="21" r="${r}" fill="transparent" stroke="${s.color}" stroke-width="6.5" stroke-dasharray="${dash}" stroke-dashoffset="${offset}"></circle>`;
  }).join('');
  const legend = pieData.slices.map(s =>
    `<div class="flex items-center justify-between gap-2 text-[10px]"><span class="flex items-center gap-1.5 font-semibold text-slate-700"><span class="w-2 h-2 rounded-full inline-block" style="background:${s.color}"></span>${escapeHtml(s.label)}</span><span class="font-mono font-bold text-slate-900">${s.pct}%</span></div>`
  ).join('');
  return `<div class="mt-2 p-2.5 rounded-xl bg-teal-50/70 border border-teal-200 space-y-2"><div class="flex items-center justify-between text-[10px] font-extrabold text-teal-900"><span>📊 Care Verdict Pie</span><span>${escapeHtml(pieData.winning_label || '')}</span></div><div class="flex items-center gap-3"><svg viewBox="0 0 42 42" class="w-16 h-16 shrink-0"><circle cx="21" cy="21" r="${r}" fill="#fff"></circle>${circles}</svg><div class="flex-1 space-y-0.5">${legend}</div></div></div>`;
}

function appendCoachMessage(markdownText, actions = [], quickReplies = [], meta = '', pieChart = null) {
  const box = document.getElementById('agent-messages');
  const wrap = document.createElement('div');
  wrap.className = 'mr-4 p-3 rounded-2xl bg-white border border-slate-200 text-slate-800 shadow-sm space-y-2 agent-msg-prose';
  wrap.innerHTML = renderSimpleMarkdown(markdownText) + (pieChart ? buildHeartInlinePieSvg(pieChart) : '');

  if (actions?.length) {
    const actRow = document.createElement('div');
    actRow.className = 'flex flex-wrap gap-1.5 pt-1';
    actions.forEach(a => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'px-2.5 py-1 rounded-lg bg-teal-700 hover:bg-teal-800 text-white text-[11px] font-bold transition';
      btn.textContent = a.label;
      btn.onclick = () => { if (a.patch) { applyPatchObject(a.patch, Boolean(a.run)); showToast(`Applied: ${a.label}`); } };
      actRow.appendChild(btn);
    });
    wrap.appendChild(actRow);
  }
  if (quickReplies?.length) {
    const qrRow = document.createElement('div');
    qrRow.className = 'flex flex-wrap gap-1.5 pt-1';
    quickReplies.forEach(q => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'px-2.5 py-1 rounded-full bg-slate-100 hover:bg-teal-50 border border-slate-200 text-slate-700 text-[11px] font-semibold';
      btn.textContent = q;
      btn.onclick = () => askAgentTopic(q);
      qrRow.appendChild(btn);
    });
    wrap.appendChild(qrRow);
  }
  if (meta) {
    const m = document.createElement('div');
    m.className = 'text-[10px] font-mono text-slate-400 pt-1 border-t border-slate-100';
    m.textContent = meta;
    wrap.appendChild(m);
  }
  box.appendChild(wrap);
  box.scrollTop = box.scrollHeight;
  return wrap;
}

async function submitAgentChat(e) {
  e.preventDefault();
  clearTimeout(hesitationTimer);
  nudgedTopics.add('welcome_step1');
  const input = document.getElementById('agent-input');
  const msg = input.value.trim();
  if (!msg) return;
  input.value = '';

  const box = document.getElementById('agent-messages');
  const uDiv = document.createElement('div');
  uDiv.className = 'ml-8 p-2.5 rounded-2xl bg-teal-700 text-white font-medium shadow-sm';
  uDiv.textContent = msg;
  box.appendChild(uDiv);
  box.scrollTop = box.scrollHeight;

  const thinking = appendCoachMessage('Analyzing & checking website tools...');
  const provider = sessionStorage.getItem('cardio_agent_provider') || 'gemini';
  const apiKey = sessionStorage.getItem('cardio_agent_apikey') || '';

  try {
    const res = await fetch(`${BACKEND_URL}/api/agent/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...(apiKey ? { 'X-LLM-API-Key': apiKey } : {}) },
      body: JSON.stringify({ message: msg, provider, patient: getFormData(), model: document.getElementById('active-model-select').value, history: agentHistory }),
    });
    const data = await res.json();
    thinking.remove();

    if (data.ui_commands?.length) {
      await executeUiCommands(data.ui_commands);
    }

    agentHistory.push({ role: 'user', content: msg });
    agentHistory.push({ role: 'assistant', content: data.reply || data.error });
    appendCoachMessage(data.reply || data.error, data.actions || [], data.quick_replies || [], data.model || '', data.pie_chart || null);
  } catch (err) {
    thinking.remove();
    appendCoachMessage(`Connection issue: ${escapeHtml(err.message)}`);
  }
}

/* ---------------- Settings & Utilities ---------------- */
function openAgentSettings() { document.getElementById('agent-settings-modal').classList.replace('hidden', 'flex'); }
function closeAgentSettings() { document.getElementById('agent-settings-modal').classList.replace('flex', 'hidden'); }
function loadSavedAgentSettings() {
  document.getElementById('agent-provider-select').value = sessionStorage.getItem('cardio_agent_provider') || 'gemini';
  document.getElementById('agent-apikey-input').value = sessionStorage.getItem('cardio_agent_apikey') || '';
}
function saveAgentSettings() {
  sessionStorage.setItem('cardio_agent_provider', document.getElementById('agent-provider-select').value);
  const k = document.getElementById('agent-apikey-input').value.trim();
  if (k) sessionStorage.setItem('cardio_agent_apikey', k); else sessionStorage.removeItem('cardio_agent_apikey');
  closeAgentSettings();
  checkHealth();
  resetAgentGreeting();
}
function clearAgentKey() { sessionStorage.removeItem('cardio_agent_apikey'); document.getElementById('agent-apikey-input').value = ''; checkHealth(); }

function printClinicalReport() {
  if (!lastPrediction) { showToast('Complete your checkup first to print.'); return; }
  const p = getFormData();
  document.getElementById('print-date').textContent = `Date: ${new Date().toLocaleString()}`;
  document.getElementById('print-prob').textContent = `${lastPrediction.probability}%`;
  document.getElementById('print-badge').textContent = `${lastPrediction.risk_level.toUpperCase()} RISK`;
  document.getElementById('print-description').textContent = lastPrediction.risk_description;
  document.getElementById('print-consensus').textContent = `SVM: ${lastPrediction.comparison.svm.probability}% | Logistic Regression: ${lastPrediction.comparison.logistic.probability}%`;
  document.getElementById('print-vitals-table').innerHTML = [['Age / Sex', `${p.Age}y / ${p.Sex}`, 'Resting BP', `${p.RestingBP} mmHg`], ['Cholesterol', `${p.Cholesterol} mg/dL`, 'MaxHR', `${p.MaxHR} bpm`], ['Chest Pain', p.ChestPainType, 'ECG / Slope', `${p.RestingECG} / ${p.ST_Slope}`]].map(r => `<tr><td style="padding:5px 0;font-weight:700">${r[0]}</td><td>${r[1]}</td><td style="font-weight:700">${r[2]}</td><td>${r[3]}</td></tr>`).join('');
  const w = window.open('', '_blank', 'width=800,height=680');
  w.document.write(`<html><body>${document.getElementById('print-template').innerHTML}</body></html>`);
  w.document.close(); w.focus(); setTimeout(() => { w.print(); w.close(); }, 250);
}

function escapeHtml(s) { return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;'); }
function renderSimpleMarkdown(md) {
  let safe = escapeHtml(md).replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>').replace(/`([^`]+)`/g, '<code>$1</code>');
  const lines = safe.split('\n');
  let out = '', inList = false;
  for (const line of lines) {
    const t = line.trim();
    if (t.startsWith('- ') || t.startsWith('* ')) { if (!inList) { out += '<ul>'; inList = true; } out += `<li>${t.slice(2)}</li>`; }
    else { if (inList) { out += '</ul>'; inList = false; } if (t) out += `<p>${t}</p>`; }
  }
  if (inList) out += '</ul>';
  return out;
}
function showToast(msg) {
  let toast = document.getElementById('toast-box');
  if (!toast) { toast = document.createElement('div'); toast.id = 'toast-box'; toast.className = 'fixed bottom-5 left-5 z-50 px-4 py-2.5 rounded-xl bg-slate-900 text-white text-xs font-semibold shadow-xl transition-opacity duration-200'; document.body.appendChild(toast); }
  toast.textContent = msg; toast.style.opacity = '1'; clearTimeout(toast._t); toast._t = setTimeout(() => { toast.style.opacity = '0'; }, 3000);
}

/* ---------------- Moveable / Draggable Chatbot Engine ---------------- */
function initDraggableChatbot(drawerId, handleId, fabId, storageKey) {
  const drawer = document.getElementById(drawerId);
  const handle = document.getElementById(handleId);
  const fab = document.getElementById(fabId);
  if (!drawer || !handle) return;

  const clampDrawer = (left, top) => {
    const w = drawer.offsetWidth || 400;
    const h = drawer.offsetHeight || 520;
    return {
      left: Math.max(8, Math.min(window.innerWidth - w - 8, left)),
      top: Math.max(8, Math.min(window.innerHeight - h - 8, top)),
    };
  };

  try {
    const saved = JSON.parse(sessionStorage.getItem(storageKey) || 'null');
    if (saved && typeof saved.left === 'number' && typeof saved.top === 'number') {
      const pos = clampDrawer(saved.left, saved.top);
      drawer.style.left = `${pos.left}px`;
      drawer.style.top = `${pos.top}px`;
      drawer.style.right = 'auto';
      drawer.style.bottom = 'auto';
    }
  } catch { /* ignore */ }

  let dragState = null;
  handle.addEventListener('pointerdown', e => {
    if (e.target.closest('button')) return;
    const rect = drawer.getBoundingClientRect();
    drawer.classList.add('dragging');
    dragState = { startX: e.clientX, startY: e.clientY, origLeft: rect.left, origTop: rect.top };
    handle.setPointerCapture(e.pointerId);
  });
  handle.addEventListener('pointermove', e => {
    if (!dragState) return;
    const pos = clampDrawer(dragState.origLeft + (e.clientX - dragState.startX), dragState.origTop + (e.clientY - dragState.startY));
    drawer.style.left = `${pos.left}px`;
    drawer.style.top = `${pos.top}px`;
    drawer.style.right = 'auto';
    drawer.style.bottom = 'auto';
  });
  const endDrawerDrag = () => {
    if (!dragState) return;
    dragState = null;
    drawer.classList.remove('dragging');
    const r = drawer.getBoundingClientRect();
    sessionStorage.setItem(storageKey, JSON.stringify({ left: Math.round(r.left), top: Math.round(r.top) }));
  };
  handle.addEventListener('pointerup', endDrawerDrag);
  handle.addEventListener('pointercancel', endDrawerDrag);
  handle.addEventListener('dblclick', e => {
    if (e.target.closest('button')) return;
    drawer.style.left = ''; drawer.style.top = ''; drawer.style.right = ''; drawer.style.bottom = '';
    sessionStorage.removeItem(storageKey);
    showToast('Chatbot docked back to bottom-right.');
  });

  if (fab) {
    let fabDrag = null;
    fab.addEventListener('pointerdown', e => {
      const r = fab.getBoundingClientRect();
      fabDrag = { startX: e.clientX, startY: e.clientY, origLeft: r.left, origTop: r.top, moved: false };
      fab.setPointerCapture(e.pointerId);
    });
    fab.addEventListener('pointermove', e => {
      if (!fabDrag) return;
      const dx = e.clientX - fabDrag.startX;
      const dy = e.clientY - fabDrag.startY;
      if (Math.hypot(dx, dy) > 6) {
        fabDrag.moved = true;
        fab.classList.add('dragging');
        const left = Math.max(8, Math.min(window.innerWidth - fab.offsetWidth - 8, fabDrag.origLeft + dx));
        const top = Math.max(8, Math.min(window.innerHeight - fab.offsetHeight - 8, fabDrag.origTop + dy));
        fab.style.left = `${left}px`; fab.style.top = `${top}px`; fab.style.right = 'auto'; fab.style.bottom = 'auto';
      }
    });
    const endFab = () => {
      if (!fabDrag) return;
      const wasMoved = fabDrag.moved;
      fabDrag = null;
      fab.classList.remove('dragging');
      if (!wasMoved) toggleAgentDrawer();
    };
    fab.addEventListener('pointerup', endFab);
    fab.addEventListener('pointercancel', endFab);
    fab.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); toggleAgentDrawer(); } });
  }

  window.addEventListener('resize', () => {
    if (!drawer.style.left) return;
    const pos = clampDrawer(parseFloat(drawer.style.left), parseFloat(drawer.style.top));
    drawer.style.left = `${pos.left}px`;
    drawer.style.top = `${pos.top}px`;
  });
}
