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
let previousInteractionId = null;
const charts = {};

window.addEventListener('DOMContentLoaded', async () => {
  lucide.createIcons();
  loadSavedAgentSettings();
  resetAllInputs(false);
  await Promise.all([checkHealth(), loadStats(), loadBenchmarks(), loadSamples()]);

  // Proactive Welcome Concierge opens gently 1.2s after visiting
  setTimeout(() => {
    const drawer = document.getElementById('agent-drawer');
    if (drawer.classList.contains('closed')) {
      drawer.classList.remove('closed');
    }
    resetAgentGreeting();
    armHesitation('welcome_step1');
  }, 1100);
});

/* ---------------- Proactive Concierge + 3-Second Hesitation Logic ---------------- */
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
  const drawer = document.getElementById('agent-drawer');
  drawer.classList.remove('closed');

  if (topic === 'welcome_step1' && !document.getElementById('quiz-Age').value) {
    appendCoachMessage(
      'Taking a quick check on **Step 1**? Just type your age and pick Male or Female — or tap **Try Healthy Example** below the form to watch the live risk engine immediately!',
      [],
      ['Explain how age affects checkups', 'Walk me through step by step']
    );
  } else if (topic === 'step_2' || topic === 'chest') {
    appendCoachMessage(
      'Paused on **Chest Comfort**? Most healthy people with no symptoms select **No Chest Pain at All** and **No, I feel comfortable**. Want help deciding?',
      [
        { label: 'No Chest Pain & Comfortable', patch: { ChestPainType: 'ASY', ExerciseAngina: 'N' } },
        { label: 'Mild Brief Discomfort', patch: { ChestPainType: 'ATA', ExerciseAngina: 'N' } },
      ],
      ['Help me pick the right chest option']
    );
  } else if (topic === 'bp' || topic === 'step_3') {
    appendCoachMessage(
      'Paused on **Blood Pressure / Cholesterol / Sugar**? Don’t worry if you don’t remember your exact numbers! Tell me how your doctor usually describes them or tap an option:',
      [
        { label: 'Healthy BP (118) & Normal Sugar', patch: { RestingBP: 118, FastingBS: 0 } },
        { label: 'Borderline BP (134)', patch: { RestingBP: 134 } },
        { label: 'Never Tested Chol (Use Avg)', patch: { Cholesterol: 0 } },
      ],
      ['Help me with Blood Pressure', 'Help with Fasting Blood Sugar']
    );
  } else if (topic === 'chol') {
    appendCoachMessage(
      'Not sure of your **Cholesterol** number? Just click **Never Tested** or let me fill a healthy estimate (`185 mg/dL`).',
      [
        { label: 'Healthy (<200 -> 185)', patch: { Cholesterol: 185 } },
        { label: 'Never Tested (Use Avg)', patch: { Cholesterol: 0 } },
      ],
      []
    );
  } else if (topic === 'ecg' || topic === 'step_4') {
    appendCoachMessage(
      'Paused on **Heart Rate & ECG / Treadmill Scan**? Those sound technical because they come from clinic ECGs! If you haven’t had a scan, tap **Use Safe Everyday Estimate** right here:',
      [
        { label: 'No Scan · I Feel Healthy (Apply Safe Baseline)', patch: { RestingECG: 'Normal', ST_Slope: 'Up', Oldpeak: 0.0, MaxHR: 158 } },
        { label: 'Get Winded Easily (Apply Mild Strain Estimate)', patch: { RestingECG: 'ST', ST_Slope: 'Flat', Oldpeak: 1.2, MaxHR: 122 } },
      ],
      ['What is Oldpeak and RestingECG?']
    );
  }
}

function resetAgentGreeting() {
  agentHistory = [];
  previousInteractionId = null;
  document.getElementById('agent-messages').innerHTML = '';
  appendCoachMessage(
    'Hi there! 👋 Welcome to **CardioInsight AI**.\n\nAre you a **first-time visitor** checking your heart health in simple language, or a **Data Scientist / Researcher** exploring our SVM & Logistic Regression lab?',
    [],
    [
      "I'm a new user — guide me!",
      'I know my vitals — jump to Sliders',
      'I am a Data Scientist / Researcher',
    ]
  );
}

/* ---------------- Health & Metadata ---------------- */
async function checkHealth() {
  const pill = document.getElementById('header-health-pill');
  const badge = document.getElementById('agent-key-badge');
  try {
    const res = await fetch(`${BACKEND_URL}/health`);
    const data = await res.json();
    const serverLlm = Boolean(data?.llm_agent?.configured);
    const hasSession = Boolean(sessionStorage.getItem('cardio_agent_apikey'));
    pill.innerHTML = `<span class="w-2 h-2 rounded-full bg-emerald-500 animate-pulse"></span><span>SVM (85.97% CV) + LR (88.59% Test) Ready · sklearn ${data.sklearn_version}</span>`;

    if (serverLlm || hasSession) {
      badge.textContent = 'Gemini / LLM Active';
      badge.className = 'text-[10px] px-2 py-0.5 rounded bg-emerald-50 border border-emerald-200 text-emerald-800 font-bold';
    } else {
      badge.textContent = 'Guided Triage Active';
      badge.className = 'text-[10px] px-2 py-0.5 rounded bg-white border border-teal-200 text-teal-800 font-bold';
    }
  } catch {
    pill.innerHTML = `<span class="w-2 h-2 rounded-full bg-rose-500"></span><span>Backend Offline</span>`;
  }
}

/* ---------------- Tabs & Modes ---------------- */
function switchTab(tabId) {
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
function setRadio(name, val) {
  document.getElementsByName(name).forEach(el => { el.checked = el.value === String(val); });
}

function getRadio(name) {
  const f = Array.from(document.getElementsByName(name)).find(el => el.checked);
  return f ? f.value : '';
}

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
  applyPatchObject({ RestingECG: 'Normal', ST_Slope: 'Up', Oldpeak: 0.0, MaxHR: 158 });
  quizCalculated = true;
  triggerPrediction();
  showToast('Applied healthy everyday baseline for heart rate & ECG.');
}

function applyPatchObject(patch) {
  const curr = getFormData();
  const merged = { ...curr, ...patch };
  applyPatientObject(merged, false);
  if (currentQuizStep < 4 && checkStepValid()) {
    updateQuizStepUI();
  }
  if (quizCalculated || !document.getElementById('clinical-container').classList.contains('hidden')) {
    triggerPrediction();
  }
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

function toggleCholUnknown(checked) {
  quickSetVital('Cholesterol', checked ? 0 : 200);
}

function updateBpBadge(bp) {
  const el = document.getElementById('quiz-bp-desc');
  if (!el) return;
  if (bp <= 0) el.textContent = 'Using Avg (132.9)';
  else if (bp < 120) el.textContent = 'Healthy';
  else if (bp < 130) el.textContent = 'Slightly Elevated';
  else if (bp < 140) el.textContent = 'Borderline High';
  else el.textContent = 'High Range';
}

function updateCholBadge(chol) {
  const el = document.getElementById('quiz-chol-desc');
  if (!el) return;
  if (chol <= 0) el.textContent = 'Using Dataset Average (246.6 mg/dL)';
  else if (chol < 200) el.textContent = 'Healthy Range (<200)';
  else if (chol < 240) el.textContent = 'Borderline High';
  else el.textContent = 'Elevated Range';
}

function updateMaxHrBadge(hr) {
  const el = document.getElementById('quiz-maxhr-desc');
  if (!el) return;
  const age = Number(document.getElementById('input-Age').value || 50);
  const pct = Math.round((hr / Math.max(100, 220 - age)) * 100);
  el.textContent = `${pct}% of age max`;
}

/* ---------------- Quiz Navigation ---------------- */
function checkStepValid() {
  if (currentQuizStep === 1) {
    const a = Number(document.getElementById('quiz-Age').value);
    return a >= 20 && a <= 100 && getRadio('quiz-Sex') !== '';
  }
  if (currentQuizStep === 2) return getRadio('quiz-ChestPainType') !== '' && getRadio('quiz-ExerciseAngina') !== '';
  if (currentQuizStep === 3) {
    const bp = document.getElementById('quiz-BP').value;
    const cholUnk = document.getElementById('quiz-chol-unknown').checked;
    const chol = document.getElementById('quiz-Chol').value;
    return bp !== '' && (cholUnk || chol !== '') && getRadio('quiz-FastingBS') !== '';
  }
  if (currentQuizStep === 4) {
    return document.getElementById('quiz-MaxHR').value !== '' &&
           document.getElementById('quiz-Oldpeak').value !== '' &&
           getRadio('quiz-RestingECG') !== '' &&
           getRadio('quiz-ST_Slope') !== '';
  }
  return true;
}

function updateQuizStepUI() {
  for (let i = 1; i <= totalQuizSteps; i++) {
    document.getElementById(`quiz-step-${i}`).classList.toggle('hidden', i !== currentQuizStep);
    const dot = document.getElementById(`dot-${i}`);
    dot.classList.remove('active', 'completed');
    if (i < currentQuizStep) dot.classList.add('completed');
    else if (i === currentQuizStep) dot.classList.add('active');
    const line = document.getElementById(`line-${i}`);
    if (line) line.style.backgroundColor = i < currentQuizStep ? '#10b981' : '#e2e8f0';
  }
  document.getElementById('quiz-step-text').textContent = `Step ${currentQuizStep} of ${totalQuizSteps}`;
  document.getElementById('quiz-btn-prev').disabled = currentQuizStep === 1;
  const nextBtn = document.getElementById('quiz-btn-next');
  const valid = checkStepValid();
  nextBtn.disabled = !valid;
  nextBtn.style.opacity = valid ? '1' : '0.45';
  nextBtn.innerHTML = currentQuizStep === totalQuizSteps
    ? 'See My Risk Score <i data-lucide="check" class="w-4 h-4"></i>'
    : 'Next Step <i data-lucide="chevron-right" class="w-4 h-4"></i>';
  lucide.createIcons();
}

function nextQuizStep() {
  if (currentQuizStep < totalQuizSteps) {
    currentQuizStep++;
    updateQuizStepUI();
    armHesitation(`step_${currentQuizStep}`);
  } else {
    quizCalculated = true;
    triggerPrediction();
  }
}

function prevQuizStep() {
  if (currentQuizStep > 1) {
    currentQuizStep--;
    updateQuizStepUI();
  }
}

function resetAllInputs(trigger = true) {
  document.getElementById('input-Age').value = 50;
  document.getElementById('val-Age').textContent = '50';
  document.getElementById('input-RestingBP').value = 120;
  document.getElementById('val-RestingBP').textContent = '120';
  document.getElementById('input-Cholesterol').value = 200;
  document.getElementById('val-Cholesterol').textContent = '200';
  document.getElementById('input-MaxHR').value = 155;
  document.getElementById('val-MaxHR').textContent = '155';
  document.getElementById('input-Oldpeak').value = 0.0;
  document.getElementById('val-Oldpeak').textContent = '0.0';

  ['quiz-Age', 'quiz-BP', 'quiz-Chol', 'quiz-MaxHR', 'quiz-Oldpeak'].forEach(id => {
    document.getElementById(id).value = '';
  });
  document.getElementById('quiz-chol-unknown').checked = false;
  document.getElementById('quiz-Chol').disabled = false;

  ['Sex', 'FastingBS', 'ExerciseAngina', 'ChestPainType', 'RestingECG', 'ST_Slope',
   'quiz-Sex', 'quiz-FastingBS', 'quiz-ExerciseAngina', 'quiz-ChestPainType', 'quiz-RestingECG', 'quiz-ST_Slope'].forEach(name => {
    document.getElementsByName(name).forEach(el => { el.checked = false; });
  });

  setRadio('Sex', 'M');
  setRadio('FastingBS', '0');
  setRadio('ExerciseAngina', 'N');
  setRadio('ChestPainType', 'ATA');
  setRadio('RestingECG', 'Normal');
  setRadio('ST_Slope', 'Up');

  quizCalculated = false;
  currentQuizStep = 1;
  updateQuizStepUI();
  if (trigger) showToast('Inputs reset.');
}

function loadPresetCase(type) {
  const row = type === 'sample_high'
    ? { Age: 61, Sex: 'M', ChestPainType: 'ASY', RestingBP: 152, Cholesterol: 295, FastingBS: 1, RestingECG: 'ST', MaxHR: 112, ExerciseAngina: 'Y', Oldpeak: 2.4, ST_Slope: 'Flat' }
    : { Age: 41, Sex: 'F', ChestPainType: 'ATA', RestingBP: 116, Cholesterol: 190, FastingBS: 0, RestingECG: 'Normal', MaxHR: 174, ExerciseAngina: 'N', Oldpeak: 0.0, ST_Slope: 'Up' };
  applyPatientObject(row, true);
  showToast(type === 'sample_high' ? 'Loaded High-Risk Example' : 'Loaded Healthy Example');
}

function applyPatientObject(row, jumpStep4 = true) {
  document.getElementById('input-Age').value = row.Age;
  document.getElementById('val-Age').textContent = row.Age;
  document.getElementById('input-RestingBP').value = row.RestingBP;
  document.getElementById('val-RestingBP').textContent = row.RestingBP;
  document.getElementById('input-Cholesterol').value = row.Cholesterol;
  document.getElementById('val-Cholesterol').textContent = row.Cholesterol;
  document.getElementById('input-MaxHR').value = row.MaxHR;
  document.getElementById('val-MaxHR').textContent = row.MaxHR;
  document.getElementById('input-Oldpeak').value = row.Oldpeak;
  document.getElementById('val-Oldpeak').textContent = row.Oldpeak;

  setRadio('Sex', row.Sex);
  setRadio('ChestPainType', row.ChestPainType);
  setRadio('ExerciseAngina', row.ExerciseAngina);
  setRadio('FastingBS', String(row.FastingBS));
  setRadio('RestingECG', row.RestingECG);
  setRadio('ST_Slope', row.ST_Slope);

  document.getElementById('quiz-Age').value = row.Age;
  document.getElementById('quiz-BP').value = row.RestingBP;
  document.getElementById('quiz-Chol').value = row.Cholesterol;
  document.getElementById('quiz-Chol').disabled = row.Cholesterol === 0;
  document.getElementById('quiz-chol-unknown').checked = row.Cholesterol === 0;
  document.getElementById('quiz-MaxHR').value = row.MaxHR;
  document.getElementById('quiz-Oldpeak').value = row.Oldpeak;

  setRadio('quiz-Sex', row.Sex);
  setRadio('quiz-ChestPainType', row.ChestPainType);
  setRadio('quiz-ExerciseAngina', row.ExerciseAngina);
  setRadio('quiz-FastingBS', String(row.FastingBS));
  setRadio('quiz-RestingECG', row.RestingECG);
  setRadio('quiz-ST_Slope', row.ST_Slope);

  updateBpBadge(Number(row.RestingBP));
  updateCholBadge(Number(row.Cholesterol));
  updateMaxHrBadge(Number(row.MaxHR));

  if (jumpStep4) {
    quizCalculated = true;
    currentQuizStep = 4;
  }
  updateQuizStepUI();
  triggerPrediction();
}

function getFormData() {
  return {
    Age: Number(document.getElementById('input-Age').value),
    RestingBP: Number(document.getElementById('input-RestingBP').value),
    Cholesterol: Number(document.getElementById('input-Cholesterol').value),
    MaxHR: Number(document.getElementById('input-MaxHR').value),
    Oldpeak: Number(document.getElementById('input-Oldpeak').value),
    FastingBS: Number(getRadio('FastingBS') || 0),
    Sex: getRadio('Sex') || 'M',
    ExerciseAngina: getRadio('ExerciseAngina') || 'N',
    ChestPainType: getRadio('ChestPainType') || 'ATA',
    RestingECG: getRadio('RestingECG') || 'Normal',
    ST_Slope: getRadio('ST_Slope') || 'Up',
    model: document.getElementById('active-model-select').value,
  };
}

function debouncedPredict() {
  clearTimeout(debounceTimer);
  debounceTimer = setTimeout(triggerPrediction, 160);
}

async function triggerPrediction() {
  const isQuiz = document.getElementById('mode-quiz-btn').classList.contains('active');
  if (isQuiz && !quizCalculated) return;

  const payload = getFormData();
  try {
    const res = await fetch(`${BACKEND_URL}/api/predict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const result = await res.json();
    if (!res.ok) throw new Error(result.error);
    lastPrediction = result;
    renderPrediction(result, payload);
    runWhatIf(payload);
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
  heart.style.color = cfg.stroke;
  heart.style.animation = `pulse-ring ${cfg.speed} infinite ease-in-out`;
  document.getElementById('risk-description').textContent = res.risk_description;

  const cmp = res.comparison;
  document.getElementById('cmp-svm-prob').textContent = `${cmp.svm.probability}%`;
  document.getElementById('cmp-lr-prob').textContent = `${cmp.logistic.probability}%`;
  const cBadge = document.getElementById('consensus-badge');
  cBadge.textContent = cmp.agree ? `Models Agree (${cmp.probability_gap}% gap)` : `Borderline Split (${cmp.probability_gap}% gap)`;
  cBadge.className = cmp.agree
    ? 'text-[10px] font-mono font-bold px-2.5 py-1 rounded-full bg-emerald-50 text-emerald-800 border border-emerald-200'
    : 'text-[10px] font-mono font-bold px-2.5 py-1 rounded-full bg-amber-50 text-amber-800 border border-amber-200';

  const warnBox = document.getElementById('prediction-warnings');
  if (res.warnings?.length) {
    warnBox.classList.remove('hidden');
    warnBox.innerHTML = res.warnings.map(w => `
      <div class="p-2.5 rounded-xl bg-amber-50 border border-amber-200 text-[11px] text-amber-900 flex items-start gap-2">
        <i data-lucide="info" class="w-3.5 h-3.5 shrink-0 mt-0.5 text-amber-600"></i>
        <span>${escapeHtml(w)}</span>
      </div>
    `).join('');
  } else {
    warnBox.classList.add('hidden');
  }

  const container = document.getElementById('impact-container');
  const maxImp = Math.max(...res.feature_impacts.map(i => i.importance), 1);
  container.innerHTML = res.feature_impacts.slice(0, 8).map(imp => {
    const isInc = imp.direction === 'increase';
    const width = Math.min(100, Math.round((imp.importance / maxImp) * 100));
    return `
      <div class="soft-card p-2.5 rounded-xl space-y-1">
        <div class="flex items-center justify-between text-xs">
          <span class="font-bold text-slate-800">${escapeHtml(imp.friendly_name)}</span>
          <span class="px-2 py-0.5 rounded-full text-[10px] font-bold ${isInc ? 'bg-rose-50 text-rose-700' : 'bg-emerald-50 text-emerald-700'}">
            ${isInc ? 'Pushed Up' : 'Kept Lower'} (${imp.contribution > 0 ? '+' : ''}${imp.contribution})
          </span>
        </div>
        <div class="w-full h-1.5 bg-slate-100 rounded-full overflow-hidden">
          <div class="h-full rounded-full ${isInc ? 'bg-rose-500' : 'bg-emerald-500'}" style="width:${width}%"></div>
        </div>
      </div>
    `;
  }).join('');

  document.getElementById('agent-context-pill').firstElementChild.textContent =
    `Live Sync: ${payload.Age}y ${payload.Sex} · ${res.probability}% (${res.risk_level})`;
  lucide.createIcons();
}

async function runWhatIf(payload) {
  const container = document.getElementById('whatif-container');
  try {
    const res = await fetch(`${BACKEND_URL}/api/whatif`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    const rows = data.scenarios || [];
    container.innerHTML = rows.map(sc => {
      const patchJson = encodeURIComponent(JSON.stringify(sc.patch));
      const improves = sc.delta_pct < 0;
      return `
        <div class="soft-card p-3 rounded-xl flex items-center justify-between gap-3">
          <div>
            <div class="text-xs font-bold text-slate-900">${escapeHtml(sc.label)}</div>
            <div class="text-[11px] font-mono text-slate-500">${sc.before_prob}% &rarr; <strong class="${improves ? 'text-emerald-700' : 'text-amber-700'}">${sc.after_prob}%</strong> (${sc.delta_pct > 0 ? '+' : ''}${sc.delta_pct}%)</div>
          </div>
          <button onclick="applyPatchFromUri('${patchJson}')" class="shrink-0 px-3 py-1.5 rounded-lg bg-teal-50 hover:bg-teal-100 border border-teal-200 text-teal-800 text-[11px] font-bold">Simulate</button>
        </div>
      `;
    }).join('');
  } catch (err) {
    console.error(err);
  }
}

function applyPatchFromUri(encoded) {
  applyPatchObject(JSON.parse(decodeURIComponent(encoded)));
  switchMode('clinical');
  showToast('Simulated healthy target in Clinical Sliders!');
}

/* ---------------- ML Research Lab ---------------- */
async function loadBenchmarks() {
  try {
    const res = await fetch(`${BACKEND_URL}/api/benchmarks`);
    benchmarksData = await res.json();
    const tbody = document.getElementById('val-benchmark-tbody');
    if (benchmarksData?.benchmarks) {
      tbody.innerHTML = benchmarksData.benchmarks.map((b, i) => `
        <tr class="${i === 0 ? 'bg-teal-50/50' : ''}">
          <td class="p-3 font-bold text-slate-900">${escapeHtml(b.model)} ${i === 0 ? '<span class="ml-1 text-[10px] px-1.5 py-0.5 rounded bg-teal-100 text-teal-800">CV Winner</span>' : ''}</td>
          <td class="p-3 font-mono font-bold text-teal-800">${(b.cv_accuracy * 100).toFixed(2)}%</td>
          <td class="p-3 font-mono text-slate-500">&plusmn;${(b.cv_accuracy_sd * 100).toFixed(2)}%</td>
          <td class="p-3 font-mono">${(b.cv_f1 * 100).toFixed(2)}%</td>
          <td class="p-3 font-mono font-bold text-sky-800">${(b.test_accuracy * 100).toFixed(2)}%</td>
          <td class="p-3 font-mono">${(b.test_f1 * 100).toFixed(2)}%</td>
          <td class="p-3 font-mono">${(b.test_precision * 100).toFixed(2)}%</td>
          <td class="p-3 font-mono">${(b.test_recall * 100).toFixed(2)}%</td>
          <td class="p-3 font-mono">${b.test_roc_auc.toFixed(4)}</td>
          <td class="p-3 font-mono">${(b.test_pr_auc || 0).toFixed(4)}</td>
        </tr>
      `).join('');
    }
    const aud = benchmarksData?.dataset?.imputation_audit;
    if (aud) {
      document.getElementById('audit-chol-shift').textContent = `Raw ${aud.cholesterol_raw_mean} -> Clean ${aud.cholesterol_clean_mean} mg/dL`;
    }
  } catch (err) {
    console.error(err);
  }
}

async function updateThresholdSim() {
  const th = document.getElementById('thresh-slider').value;
  document.getElementById('thresh-val').textContent = Number(th).toFixed(2);
  const model = document.getElementById('thresh-model').value;
  try {
    const res = await fetch(`${BACKEND_URL}/api/threshold`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ threshold: Number(th), model }),
    });
    const d = await res.json();
    document.getElementById('th-acc').textContent = `${d.accuracy}%`;
    document.getElementById('th-sens').textContent = `${d.sensitivity_recall}%`;
    document.getElementById('th-spec').textContent = `${d.specificity}%`;
    document.getElementById('th-f1').textContent = `${d.f1}%`;
    document.getElementById('th-tptn').textContent = `${d.tp} / ${d.tn}`;
    document.getElementById('th-fpfn').textContent = `${d.fp} / ${d.fn}`;
  } catch (err) {
    console.error(err);
  }
}

function renderResearchLab() {
  updateThresholdSim();
  if (!benchmarksData?.benchmarks) return;
  const rows = benchmarksData.benchmarks;
  const colors = ['#0f766e', '#0284c7', '#d97706', '#64748b'];

  if (charts.folds) charts.folds.destroy();
  charts.folds = new Chart(document.getElementById('chart-val-folds'), {
    type: 'line',
    data: {
      labels: ['Fold 1', 'Fold 2', 'Fold 3', 'Fold 4', 'Fold 5'],
      datasets: rows.map((b, idx) => ({
        label: b.model,
        data: (b.cv_fold_accuracies || []).map(v => +(v * 100).toFixed(2)),
        borderColor: colors[idx],
        backgroundColor: colors[idx],
        tension: 0.25,
      })),
    },
    options: { responsive: true, maintainAspectRatio: false, scales: { y: { min: 75, max: 95 } } },
  });

  const svm = rows.find(r => r.model === 'SVM');
  const lr = rows.find(r => r.model === 'Logistic Regression');
  if (charts.roc) charts.roc.destroy();
  charts.roc = new Chart(document.getElementById('chart-val-roc'), {
    type: 'line',
    data: {
      datasets: [
        { label: `SVM (AUC ${svm.test_roc_auc.toFixed(4)})`, data: svm.roc_curve.map(p => ({ x: p.fpr, y: p.tpr })), borderColor: '#0f766e', tension: 0.25, pointRadius: 1.5 },
        { label: `Logistic Regression (AUC ${lr.test_roc_auc.toFixed(4)})`, data: lr.roc_curve.map(p => ({ x: p.fpr, y: p.tpr })), borderColor: '#0284c7', tension: 0.25, pointRadius: 1.5 },
        { label: 'Chance', data: [{ x: 0, y: 0 }, { x: 1, y: 1 }], borderColor: '#cbd5e1', borderDash: [4, 4], pointRadius: 0 },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: { x: { type: 'linear', min: 0, max: 1 }, y: { min: 0, max: 1 } },
    },
  });

  const perm = benchmarksData.svm_permutation_importance || [];
  if (charts.perm) charts.perm.destroy();
  charts.perm = new Chart(document.getElementById('chart-svm-perm'), {
    type: 'bar',
    data: {
      labels: perm.map(p => p.feature),
      datasets: [{ label: 'Accuracy Drop', data: perm.map(p => +(p.importance_mean * 100).toFixed(2)), backgroundColor: '#0f766e', borderRadius: 4 }],
    },
    options: { indexAxis: 'y', responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } },
  });

  const coefs = Object.entries(benchmarksData.lr_coefficients || {}).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
  if (charts.lrCoefs) charts.lrCoefs.destroy();
  charts.lrCoefs = new Chart(document.getElementById('chart-lr-coefs'), {
    type: 'bar',
    data: {
      labels: coefs.map(c => c[0]),
      datasets: [{
        label: 'Standardized β',
        data: coefs.map(c => c[1]),
        backgroundColor: coefs.map(c => c[1] > 0 ? '#e11d48' : '#059669'),
        borderRadius: 4,
      }],
    },
    options: { indexAxis: 'y', responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } },
  });
}

/* ---------------- Batch & Explorer ---------------- */
function downloadSampleBatchCsv() {
  const csv = 'Age,Sex,ChestPainType,RestingBP,Cholesterol,FastingBS,RestingECG,MaxHR,ExerciseAngina,Oldpeak,ST_Slope\n40,M,ATA,140,289,0,Normal,172,N,0,Up\n61,M,ASY,150,0,1,ST,110,Y,2.5,Flat';
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([csv], { type: 'text/csv' }));
  a.download = 'cardioinsight_sample.csv';
  a.click();
}

async function runCohortSampleBatch() {
  if (!datasetSamples.length) await loadSamples();
  await submitBatchPayload({ rows: datasetSamples.slice(0, 30) });
}

function handleBatchFileUpload(file) {
  if (!file) return;
  const fd = new FormData();
  fd.append('file', file);
  fetch(`${BACKEND_URL}/api/batch`, { method: 'POST', body: fd }).then(r => r.json()).then(renderBatchResults);
}

function runPastedBatch() {
  const csv_text = document.getElementById('batch-csv-textarea').value.trim();
  if (csv_text) submitBatchPayload({ csv_text });
}

async function submitBatchPayload(payload) {
  const res = await fetch(`${BACKEND_URL}/api/batch`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
  renderBatchResults(await res.json());
}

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

function downloadBatchResultsCsv() {
  if (!batchCsvExport) return;
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([batchCsvExport], { type: 'text/csv' }));
  a.download = 'cardioinsight_batch_screened.csv';
  a.click();
}

async function loadStats() {
  const res = await fetch(`${BACKEND_URL}/api/stats`);
  datasetStats = await res.json();
  document.getElementById('stat-total').textContent = datasetStats.summary.total_patients;
  document.getElementById('stat-rate').textContent = `${datasetStats.summary.heart_disease_rate}%`;
  document.getElementById('stat-age').textContent = `${datasetStats.summary.avg_age}y`;
  document.getElementById('stat-chol').textContent = `${datasetStats.summary.avg_cholesterol_clean}`;
}

async function loadSamples() {
  const res = await fetch(`${BACKEND_URL}/api/sample?limit=918`);
  datasetSamples = await res.json();
  filteredSamples = [...datasetSamples];
  renderTable();
}

function filterTable() {
  const q = document.getElementById('db-search').value.toLowerCase().trim();
  filteredSamples = !q ? [...datasetSamples] : datasetSamples.filter(r => `${r.RecordID} ${r.Name} ${r.Age} ${r.Sex} ${r.ChestPainType} ${r.ST_Slope}`.toLowerCase().includes(q));
  currentPage = 1;
  renderTable();
}

function renderTable() {
  const tbody = document.getElementById('table-body');
  const start = (currentPage - 1) * rowsPerPage;
  const rows = filteredSamples.slice(start, start + rowsPerPage);
  tbody.innerHTML = rows.map(r => {
    const enc = encodeURIComponent(JSON.stringify(r));
    return `<tr><td class="p-3 font-mono text-slate-500">${r.RecordID}</td><td class="p-3 font-bold text-slate-900">${escapeHtml(r.Name)}</td><td class="p-3">${r.Age} / ${r.Sex}</td><td class="p-3 font-mono">${r.ChestPainType}</td><td class="p-3 font-mono">${r.RestingBP}</td><td class="p-3 font-mono">${r.Cholesterol === 0 ? '0 (missing)' : r.Cholesterol}</td><td class="p-3 font-mono">${r.MaxHR}</td><td class="p-3 font-mono">${r.Oldpeak}</td><td class="p-3">${r.ST_Slope}</td><td class="p-3">${r.HeartDisease ? '<span class="text-rose-700 font-bold">Disease</span>' : '<span class="text-emerald-700 font-bold">Normal</span>'}</td><td class="p-3 text-right"><button onclick="loadRowIntoStudio('${enc}')" class="px-2.5 py-1 rounded bg-teal-50 border border-teal-200 text-teal-800 text-[10px] font-bold">Load</button></td></tr>`;
  }).join('');
  document.getElementById('table-info').textContent = `Showing ${start + 1}-${start + rows.length} of ${filteredSamples.length}`;
  document.getElementById('btn-prev').disabled = currentPage === 1;
  document.getElementById('btn-next').disabled = start + rows.length >= filteredSamples.length;
}

function prevPage() { if (currentPage > 1) { currentPage--; renderTable(); } }
function nextPage() { if (currentPage * rowsPerPage < filteredSamples.length) { currentPage++; renderTable(); } }
function loadRowIntoStudio(enc) { applyPatientObject(JSON.parse(decodeURIComponent(enc)), true); switchTab('predictor'); switchMode('clinical'); }

function renderExplorerCharts() {
  if (!datasetStats) return;
  if (charts.age) charts.age.destroy();
  charts.age = new Chart(document.getElementById('chart-age'), {
    type: 'bar',
    data: {
      labels: datasetStats.age_dist.labels,
      datasets: [
        { label: 'Heart Disease', data: datasetStats.age_dist.heart_disease, backgroundColor: '#e11d48', borderRadius: 5 },
        { label: 'Normal', data: datasetStats.age_dist.normal, backgroundColor: '#0d9488', borderRadius: 5 },
      ],
    },
    options: { responsive: true, maintainAspectRatio: false },
  });
  if (charts.corr) charts.corr.destroy();
  charts.corr = new Chart(document.getElementById('chart-correlation'), {
    type: 'bar',
    data: {
      labels: datasetStats.correlations.features,
      datasets: [{ label: 'Pearson r', data: datasetStats.correlations.values, backgroundColor: datasetStats.correlations.values.map(v => v > 0 ? '#e11d48' : '#0d9488'), borderRadius: 4 }],
    },
    options: { indexAxis: 'y', responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } },
  });
}

/* ---------------- Proactive CardioCoach AI Drawer ---------------- */
function toggleAgentDrawer() {
  document.getElementById('agent-drawer').classList.toggle('closed');
}

function askAgentTopic(prompt) {
  document.getElementById('agent-drawer').classList.remove('closed');
  if (prompt === 'I know my vitals — jump to Sliders') {
    switchMode('clinical');
    appendCoachMessage('Switched to **Clinical Sliders**! Adjust any vital on the left and I will keep tracking your live drivers.', [], []);
    return;
  }
  if (prompt === 'I am a Data Scientist / Researcher') {
    switchTab('research');
    appendCoachMessage('Opened the **ML Research Lab**! Explore 5-fold CV stability, ROC curves, SVM permutation importance, and the live Threshold Tradeoff Simulator.', [], []);
    return;
  }
  if (prompt === "I'm a new user — guide me!") {
    appendCoachMessage(
      'Welcome! Here is how simple it is:\n- Answer **Steps 1–4** on the left in everyday language.\n- If you don’t know your **Blood Pressure, Cholesterol, or ECG**, just pause for 3 seconds or ask me and I will give you safe one-tap estimates.\n\nWant to start with a healthy example or ask about any medical term?',
      [
        { label: 'Load Healthy Demo Profile', patch: { Age: 41, Sex: 'F', ChestPainType: 'ATA', RestingBP: 116, Cholesterol: 190, FastingBS: 0, RestingECG: 'Normal', MaxHR: 174, ExerciseAngina: 'N', Oldpeak: 0.0, ST_Slope: 'Up' } },
      ],
      ['Help me with Blood Pressure', 'I don\'t have an ECG / scan report']
    );
    return;
  }
  document.getElementById('agent-input').value = prompt;
  submitAgentChat(new Event('submit'));
}

function appendCoachMessage(markdownText, actions = [], quickReplies = [], meta = '') {
  const box = document.getElementById('agent-messages');
  const wrap = document.createElement('div');
  wrap.className = 'mr-4 p-3 rounded-2xl bg-white border border-slate-200 text-slate-800 shadow-sm space-y-2 agent-msg-prose';
  wrap.innerHTML = renderSimpleMarkdown(markdownText);

  if (actions?.length) {
    const actRow = document.createElement('div');
    actRow.className = 'flex flex-wrap gap-1.5 pt-1';
    actions.forEach(a => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'px-2.5 py-1 rounded-lg bg-teal-700 hover:bg-teal-800 text-white text-[11px] font-bold transition';
      btn.textContent = a.label;
      btn.onclick = () => {
        if (a.patch) {
          applyPatchObject(a.patch);
          showToast(`Applied: ${a.label}`);
        }
      };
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

  const thinking = appendCoachMessage('Thinking...');
  const provider = sessionStorage.getItem('cardio_agent_provider') || 'gemini';
  const apiKey = sessionStorage.getItem('cardio_agent_apikey') || '';

  try {
    const res = await fetch(`${BACKEND_URL}/api/agent/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...(apiKey ? { 'X-LLM-API-Key': apiKey } : {}) },
      body: JSON.stringify({
        message: msg,
        provider,
        patient: getFormData(),
        model: document.getElementById('active-model-select').value,
        history: agentHistory,
        previous_interaction_id: previousInteractionId,
      }),
    });
    const data = await res.json();
    thinking.remove();

    if (data.interaction_id) previousInteractionId = data.interaction_id;
    agentHistory.push({ role: 'user', content: msg });
    agentHistory.push({ role: 'assistant', content: data.reply || data.error });
    appendCoachMessage(data.reply || data.error, data.actions || [], data.quick_replies || [], data.model || '');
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
  document.getElementById('print-vitals-table').innerHTML = [
    ['Age / Sex', `${p.Age}y / ${p.Sex}`, 'Resting BP', `${p.RestingBP} mmHg`],
    ['Cholesterol', `${p.Cholesterol} mg/dL`, 'MaxHR', `${p.MaxHR} bpm`],
    ['Chest Pain', p.ChestPainType, 'ECG / Slope', `${p.RestingECG} / ${p.ST_Slope}`],
  ].map(r => `<tr><td style="padding:5px 0;font-weight:700">${r[0]}</td><td>${r[1]}</td><td style="font-weight:700">${r[2]}</td><td>${r[3]}</td></tr>`).join('');
  const w = window.open('', '_blank', 'width=800,height=680');
  w.document.write(`<html><body>${document.getElementById('print-template').innerHTML}</body></html>`);
  w.document.close();
  w.focus();
  setTimeout(() => { w.print(); w.close(); }, 250);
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
  if (!toast) {
    toast = document.createElement('div');
    toast.id = 'toast-box';
    toast.className = 'fixed bottom-5 left-5 z-50 px-4 py-2.5 rounded-xl bg-slate-900 text-white text-xs font-semibold shadow-xl transition-opacity duration-200';
    document.body.appendChild(toast);
  }
  toast.textContent = msg;
  toast.style.opacity = '1';
  clearTimeout(toast._t);
  toast._t = setTimeout(() => { toast.style.opacity = '0'; }, 3000);
}
