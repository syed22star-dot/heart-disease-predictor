'use strict';

const BACKEND_URL = window.location.origin && window.location.protocol.startsWith('http')
  ? window.location.origin
  : 'http://127.0.0.1:5002';

let currentQuizStep = 1;
const totalQuizSteps = 4;
let quizCalculated = false;
let debounceTimer = null;
let lastPrediction = null;
let lastWhatIf = [];
let datasetStats = null;
let benchmarksData = null;
let datasetSamples = [];
let filteredSamples = [];
let batchCsvExport = '';
let currentPage = 1;
const rowsPerPage = 12;

let agentHistory = [];
let previousInteractionId = null;
let serverLlmConfigured = false;

const charts = {};

window.addEventListener('DOMContentLoaded', async () => {
  lucide.createIcons();
  checkDisclaimer();
  loadSavedAgentSettings();
  resetAllInputs(false);
  await Promise.all([checkHealth(), loadStats(), loadBenchmarks(), loadSamples()]);
});

/* ---------------- Disclaimer ---------------- */
function checkDisclaimer() {
  const accepted = localStorage.getItem('cardio_disclaimer_v2');
  const modal = document.getElementById('disclaimer-modal');
  modal.style.display = accepted === 'true' ? 'none' : 'flex';
}

function openDisclaimer() {
  document.getElementById('disclaimer-modal').style.display = 'flex';
}

function acceptDisclaimer() {
  localStorage.setItem('cardio_disclaimer_v2', 'true');
  document.getElementById('disclaimer-modal').style.display = 'none';
  showToast('Clinical scope accepted.');
}

/* ---------------- Health & Metadata ---------------- */
async function checkHealth() {
  const pill = document.getElementById('header-health-pill');
  const agentDot = document.getElementById('agent-status-dot');
  const keyBadge = document.getElementById('agent-key-badge');
  try {
    const res = await fetch(`${BACKEND_URL}/health`);
    const data = await res.json();
    serverLlmConfigured = Boolean(data?.llm_agent?.configured);
    pill.innerHTML = `<span class="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-pulse"></span><span>SVM + LR Ready · sklearn ${data.sklearn_version}</span>`;

    const hasSessionKey = Boolean(sessionStorage.getItem('cardio_agent_apikey'));
    if (serverLlmConfigured || hasSessionKey) {
      agentDot.className = 'w-2 h-2 rounded-full bg-emerald-400';
      keyBadge.textContent = serverLlmConfigured ? 'Server Key Active' : 'Session Key Active';
      keyBadge.className = 'text-[10px] px-2 py-0.5 rounded bg-emerald-950 text-emerald-300 border border-emerald-500/30';
    } else {
      agentDot.className = 'w-2 h-2 rounded-full bg-amber-400';
      keyBadge.textContent = 'API Key Needed';
      keyBadge.className = 'text-[10px] px-2 py-0.5 rounded bg-amber-950 text-amber-300 border border-amber-500/30';
    }
  } catch {
    pill.innerHTML = `<span class="w-1.5 h-1.5 rounded-full bg-rose-500"></span><span>Backend Offline</span>`;
  }
}

/* ---------------- Tabs & Modes ---------------- */
function switchTab(tabId) {
  ['predictor', 'batch', 'validation', 'explorer'].forEach(id => {
    document.getElementById(`tab-${id}`).classList.toggle('hidden', id !== tabId);
    document.getElementById(`tab-btn-${id}`).classList.toggle('active', id === tabId);
  });
  if (tabId === 'validation') setTimeout(renderValidationCharts, 80);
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

function onModelChange() {
  triggerPrediction();
}

/* ---------------- State Sync (Quiz <-> Clinical) ---------------- */
function setRadio(name, val) {
  document.getElementsByName(name).forEach(el => {
    el.checked = el.value === String(val);
  });
}

function getRadio(name) {
  const found = Array.from(document.getElementsByName(name)).find(el => el.checked);
  return found ? found.value : '';
}

function syncFromQuiz(field, val) {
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
    const quizIdMap = {
      Age: 'quiz-Age',
      RestingBP: 'quiz-BP',
      Cholesterol: 'quiz-Chol',
      MaxHR: 'quiz-MaxHR',
      Oldpeak: 'quiz-Oldpeak',
    };
    const qEl = document.getElementById(quizIdMap[field]);
    if (qEl) qEl.value = val;
    if (field === 'Cholesterol') {
      document.getElementById('quiz-chol-unknown').checked = false;
      document.getElementById('quiz-Chol').disabled = false;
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
  const input = document.getElementById('quiz-Chol');
  if (checked) {
    input.value = 0;
    input.disabled = true;
    document.getElementById('input-Cholesterol').value = 0;
    document.getElementById('val-Cholesterol').textContent = '0 (Auto-Impute)';
    document.getElementById('quiz-chol-desc').textContent = 'Auto-Imputed (246.6)';
  } else {
    input.disabled = false;
    input.value = 220;
    document.getElementById('input-Cholesterol').value = 220;
    document.getElementById('val-Cholesterol').textContent = '220';
    updateCholBadge(220);
  }
  updateQuizStepUI();
  debouncedPredict();
}

function updateBpBadge(bp) {
  const el = document.getElementById('quiz-bp-desc');
  if (!el) return;
  if (bp <= 0) el.textContent = 'Auto-Imputed (132.9)';
  else if (bp < 120) el.textContent = 'Normal';
  else if (bp < 130) el.textContent = 'Elevated';
  else if (bp < 140) el.textContent = 'Stage 1 HTN';
  else el.textContent = 'Stage 2 HTN';
}

function updateCholBadge(chol) {
  const el = document.getElementById('quiz-chol-desc');
  if (!el) return;
  if (chol <= 0) el.textContent = 'Auto-Imputed (246.6)';
  else if (chol < 200) el.textContent = 'Desirable';
  else if (chol < 240) el.textContent = 'Borderline High';
  else el.textContent = 'Elevated';
}

function updateMaxHrBadge(hr) {
  const el = document.getElementById('quiz-maxhr-desc');
  if (!el) return;
  const age = Number(document.getElementById('input-Age').value || 52);
  const pct = Math.round((hr / Math.max(100, 220 - age)) * 100);
  el.textContent = `${pct}% est. max`;
}

/* ---------------- Quiz Wizard Navigation ---------------- */
function checkStepValid() {
  if (currentQuizStep === 1) {
    const a = Number(document.getElementById('quiz-Age').value);
    return a >= 20 && a <= 100 && getRadio('quiz-Sex') !== '';
  }
  if (currentQuizStep === 2) {
    return getRadio('quiz-ChestPainType') !== '' && getRadio('quiz-ExerciseAngina') !== '';
  }
  if (currentQuizStep === 3) {
    const bp = document.getElementById('quiz-BP').value;
    const cholUnknown = document.getElementById('quiz-chol-unknown').checked;
    const chol = document.getElementById('quiz-Chol').value;
    return bp !== '' && (cholUnknown || chol !== '') && getRadio('quiz-FastingBS') !== '';
  }
  if (currentQuizStep === 4) {
    const hr = document.getElementById('quiz-MaxHR').value;
    const oldpeak = document.getElementById('quiz-Oldpeak').value;
    return hr !== '' && oldpeak !== '' && getRadio('quiz-RestingECG') !== '' && getRadio('quiz-ST_Slope') !== '';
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
    if (line) line.style.backgroundColor = i < currentQuizStep ? '#14b8a6' : '#1e293b';
  }
  document.getElementById('quiz-step-text').textContent = `Step ${currentQuizStep} of ${totalQuizSteps}`;
  document.getElementById('quiz-btn-prev').disabled = currentQuizStep === 1;
  const nextBtn = document.getElementById('quiz-btn-next');
  const valid = checkStepValid();
  nextBtn.disabled = !valid;
  nextBtn.style.opacity = valid ? '1' : '0.45';
  nextBtn.innerHTML = currentQuizStep === totalQuizSteps
    ? 'Calculate Risk <i data-lucide="check" class="w-4 h-4"></i>'
    : 'Next Step <i data-lucide="chevron-right" class="w-4 h-4"></i>';
  lucide.createIcons();
}

function nextQuizStep() {
  if (currentQuizStep < totalQuizSteps) {
    currentQuizStep++;
    updateQuizStepUI();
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
  document.getElementById('input-Age').value = 52;
  document.getElementById('val-Age').textContent = '52';
  document.getElementById('input-RestingBP').value = 130;
  document.getElementById('val-RestingBP').textContent = '130';
  document.getElementById('input-Cholesterol').value = 240;
  document.getElementById('val-Cholesterol').textContent = '240';
  document.getElementById('input-MaxHR').value = 142;
  document.getElementById('val-MaxHR').textContent = '142';
  document.getElementById('input-Oldpeak').value = 1.0;
  document.getElementById('val-Oldpeak').textContent = '1.0';

  ['quiz-Age', 'quiz-BP', 'quiz-Chol', 'quiz-MaxHR', 'quiz-Oldpeak'].forEach(id => {
    document.getElementById(id).value = '';
  });
  document.getElementById('quiz-chol-unknown').checked = false;
  document.getElementById('quiz-Chol').disabled = false;

  ['Sex', 'FastingBS', 'ExerciseAngina', 'ChestPainType', 'RestingECG', 'ST_Slope',
   'quiz-Sex', 'quiz-FastingBS', 'quiz-ExerciseAngina', 'quiz-ChestPainType', 'quiz-RestingECG', 'quiz-ST_Slope'].forEach(name => {
    document.getElementsByName(name).forEach(el => { el.checked = false; });
  });

  // Pre-fill Clinical Sliders radios cleanly for clinical mode fallback
  setRadio('Sex', 'M');
  setRadio('FastingBS', '0');
  setRadio('ExerciseAngina', 'N');
  setRadio('ChestPainType', 'ATA');
  setRadio('RestingECG', 'Normal');
  setRadio('ST_Slope', 'Up');

  quizCalculated = false;
  currentQuizStep = 1;
  updateQuizStepUI();
  showAwaitingUI();
  if (trigger) showToast('Inputs reset.');
}

function loadPresetCase(presetType) {
  const row = presetType === 'sample_high'
    ? { Age: 61, Sex: 'M', ChestPainType: 'ASY', RestingBP: 152, Cholesterol: 295, FastingBS: 1, RestingECG: 'ST', MaxHR: 112, ExerciseAngina: 'Y', Oldpeak: 2.4, ST_Slope: 'Flat' }
    : { Age: 41, Sex: 'F', ChestPainType: 'ATA', RestingBP: 116, Cholesterol: 192, FastingBS: 0, RestingECG: 'Normal', MaxHR: 174, ExerciseAngina: 'N', Oldpeak: 0.0, ST_Slope: 'Up' };
  applyPatientObject(row);
  showToast(presetType === 'sample_high' ? 'Loaded High-Risk clinical profile' : 'Loaded Healthy clinical profile');
}

function applyPatientObject(row) {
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

  quizCalculated = true;
  currentQuizStep = 4;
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
    ChestPainType: getRadio('ChestPainType') || 'ASY',
    RestingECG: getRadio('RestingECG') || 'Normal',
    ST_Slope: getRadio('ST_Slope') || 'Flat',
    model: document.getElementById('active-model-select').value,
  };
}

function debouncedPredict() {
  clearTimeout(debounceTimer);
  debounceTimer = setTimeout(triggerPrediction, 160);
}

function showAwaitingUI() {
  document.getElementById('risk-percentage').textContent = '--%';
  document.getElementById('risk-badge').textContent = 'Awaiting';
  document.getElementById('gauge-circle').style.strokeDashoffset = '257.6';
  document.getElementById('cmp-svm-prob').textContent = '--%';
  document.getElementById('cmp-lr-prob').textContent = '--%';
  document.getElementById('consensus-badge').textContent = 'Awaiting Input';
  document.getElementById('impact-container').innerHTML = '<div class="text-xs text-slate-500 text-center py-6">Complete assessment or switch to Clinical Sliders.</div>';
  document.getElementById('whatif-container').innerHTML = '<div class="text-xs text-slate-500 text-center py-4">Complete assessment to simulate risk reduction levers.</div>';
}

async function triggerPrediction() {
  const isQuiz = document.getElementById('mode-quiz-btn').classList.contains('active');
  if (isQuiz && !quizCalculated) {
    showAwaitingUI();
    return;
  }

  const payload = getFormData();
  try {
    const res = await fetch(`${BACKEND_URL}/api/predict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const result = await res.json();
    if (!res.ok) throw new Error(result.error || 'Prediction failed');
    lastPrediction = result;
    renderPrediction(result, payload);
    runWhatIf(payload);
  } catch (err) {
    console.error(err);
  }
}

function renderPrediction(res, payload) {
  const pctEl = document.getElementById('risk-percentage');
  const badge = document.getElementById('risk-badge');
  const desc = document.getElementById('risk-description');
  const circle = document.getElementById('gauge-circle');
  const heart = document.getElementById('beating-heart');

  pctEl.textContent = `${res.probability}%`;
  circle.style.strokeDashoffset = String(257.6 - (res.probability / 100) * 257.6);

  const colorMap = {
    Low: { stroke: '#14b8a6', badge: 'bg-teal-500/15 text-teal-300 border-teal-500/40', speed: '2s' },
    Moderate: { stroke: '#f59e0b', badge: 'bg-amber-500/15 text-amber-300 border-amber-500/40', speed: '1.1s' },
    High: { stroke: '#f43f5e', badge: 'bg-rose-500/15 text-rose-300 border-rose-500/40', speed: '0.55s' },
  };
  const cfg = colorMap[res.risk_level] || colorMap.Low;
  circle.style.stroke = cfg.stroke;
  badge.textContent = `${res.risk_level} Risk`;
  badge.className = `mt-1 px-2.5 py-0.5 text-[10px] font-bold uppercase rounded-full border ${cfg.badge}`;
  heart.style.color = cfg.stroke;
  heart.style.animation = `pulse-ring ${cfg.speed} infinite ease-in-out`;
  desc.textContent = res.risk_description;

  document.getElementById('active-engine-badge').textContent = res.active_model === 'svm' ? 'SVM · CV Winner' : 'Logistic Regression';
  document.getElementById('xai-method-label').textContent = res.active_model === 'svm' ? 'SVM Perturbation Δ%' : 'LR Log-Odds';

  // Dual comparison strip
  const cmp = res.comparison;
  document.getElementById('cmp-svm-prob').textContent = `${cmp.svm.probability}%`;
  document.getElementById('cmp-lr-prob').textContent = `${cmp.logistic.probability}%`;
  const cBadge = document.getElementById('consensus-badge');
  if (cmp.agree) {
    cBadge.textContent = `Consensus (${cmp.probability_gap}% gap)`;
    cBadge.className = 'text-[10px] font-mono font-bold uppercase px-2.5 py-1 rounded-full bg-teal-500/15 text-teal-300 border border-teal-500/30';
  } else {
    cBadge.textContent = `Model Divergence (${cmp.probability_gap}% gap)`;
    cBadge.className = 'text-[10px] font-mono font-bold uppercase px-2.5 py-1 rounded-full bg-amber-500/15 text-amber-300 border border-amber-500/30';
  }

  // Warnings & Imputation flags
  const warnBox = document.getElementById('prediction-warnings');
  if (res.warnings && res.warnings.length > 0) {
    warnBox.classList.remove('hidden');
    warnBox.innerHTML = res.warnings.map(w => `
      <div class="p-2.5 rounded-xl bg-amber-500/10 border border-amber-500/30 text-[11px] text-amber-200 flex items-start gap-2">
        <i data-lucide="alert-triangle" class="w-3.5 h-3.5 shrink-0 mt-0.5 text-amber-400"></i>
        <span>${escapeHtml(w)}</span>
      </div>
    `).join('');
  } else {
    warnBox.classList.add('hidden');
    warnBox.innerHTML = '';
  }

  // Feature Impacts
  const container = document.getElementById('impact-container');
  const maxImp = Math.max(...res.feature_impacts.map(i => i.importance), 1);
  container.innerHTML = res.feature_impacts.slice(0, 9).map(imp => {
    const isInc = imp.direction === 'increase';
    const width = Math.min(100, Math.round((imp.importance / maxImp) * 100));
    const sign = imp.contribution > 0 ? '+' : '';
    const unit = imp.unit_label === '% risk delta' ? '%' : '';
    return `
      <div class="glass-card p-2.5 rounded-xl space-y-1.5">
        <div class="flex items-center justify-between text-xs">
          <span class="font-semibold text-slate-200">${escapeHtml(imp.friendly_name)}</span>
          <div class="flex items-center gap-1.5">
            <span class="text-[10px] font-mono text-slate-400">${escapeHtml(String(imp.raw_value))}</span>
            <span class="px-1.5 py-0.5 rounded text-[10px] font-mono font-bold ${isInc ? 'bg-rose-500/15 text-rose-300' : 'bg-teal-500/15 text-teal-300'}">${sign}${imp.contribution}${unit}</span>
          </div>
        </div>
        <div class="w-full h-1.5 bg-slate-900 rounded-full overflow-hidden flex ${isInc ? 'justify-start' : 'justify-end'}">
          <div class="h-full rounded-full ${isInc ? 'bg-rose-500' : 'bg-teal-400'}" style="width:${width}%"></div>
        </div>
      </div>
    `;
  }).join('');

  // Sync Agent live context banner
  document.getElementById('agent-context-pill').firstElementChild.textContent =
    `Synced: ${payload.Age}y ${payload.Sex} · SVM ${cmp.svm.probability}% | LR ${cmp.logistic.probability}% (${res.risk_level})`;

  lucide.createIcons();
}

/* ---------------- What-If Automation Simulator ---------------- */
async function runWhatIf(overridePayload) {
  const payload = overridePayload || getFormData();
  const container = document.getElementById('whatif-container');
  try {
    const res = await fetch(`${BACKEND_URL}/api/whatif`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    lastWhatIf = data.scenarios || [];
    if (lastWhatIf.length === 0) {
      container.innerHTML = '<div class="text-xs text-slate-500 py-3">All modifiable vitals are already near optimal targets!</div>';
      return;
    }
    container.innerHTML = lastWhatIf.map(sc => {
      const improves = sc.delta_pct < 0;
      const patchJson = encodeURIComponent(JSON.stringify(sc.patch));
      return `
        <div class="glass-card p-3 rounded-xl flex items-center justify-between gap-3">
          <div>
            <div class="text-xs font-bold text-white">${escapeHtml(sc.label)}</div>
            <div class="text-[11px] font-mono text-slate-400">${sc.before_prob}% &rarr; <strong class="${improves ? 'text-teal-300' : 'text-amber-300'}">${sc.after_prob}%</strong> (${sc.delta_pct > 0 ? '+' : ''}${sc.delta_pct}% delta)</div>
          </div>
          <button onclick="applyWhatIfPatch('${patchJson}')" class="shrink-0 px-3 py-1.5 rounded-lg bg-teal-600/20 hover:bg-teal-600/35 border border-teal-500/40 text-teal-200 text-[11px] font-bold transition">Simulate</button>
        </div>
      `;
    }).join('');
  } catch (err) {
    console.error(err);
  }
}

function applyWhatIfPatch(encodedPatch) {
  const patch = JSON.parse(decodeURIComponent(encodedPatch));
  const current = getFormData();
  const merged = { ...current, ...patch };
  applyPatientObject(merged);
  switchMode('clinical');
  showToast('Simulated What-If targets applied to Clinical Studio');
}

/* ---------------- Batch CSV Automation ---------------- */
function downloadSampleBatchCsv() {
  const sampleCsv = [
    'Age,Sex,ChestPainType,RestingBP,Cholesterol,FastingBS,RestingECG,MaxHR,ExerciseAngina,Oldpeak,ST_Slope',
    '40,M,ATA,140,289,0,Normal,172,N,0,Up',
    '49,F,NAP,160,180,0,Normal,156,N,1,Flat',
    '61,M,ASY,150,0,1,ST,110,Y,2.5,Flat',
    '54,M,TA,135,230,0,LVH,142,N,1.2,Down',
  ].join('\n');
  triggerCsvDownload('cardioinsight_sample_template.csv', sampleCsv);
}

async function runCohortSampleBatch() {
  if (!datasetSamples.length) await loadSamples();
  const subset = datasetSamples.slice(0, 30);
  await submitBatchPayload({ rows: subset });
}

function handleBatchFileUpload(file) {
  if (!file) return;
  const formData = new FormData();
  formData.append('file', file);
  submitBatchFormData(formData);
}

async function runPastedBatch() {
  const csvText = document.getElementById('batch-csv-textarea').value.trim();
  if (!csvText) {
    showToast('Please paste CSV rows first.');
    return;
  }
  await submitBatchPayload({ csv_text: csvText });
}

async function submitBatchFormData(formData) {
  try {
    const res = await fetch(`${BACKEND_URL}/api/batch`, { method: 'POST', body: formData });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Batch failed');
    renderBatchResults(data);
  } catch (err) {
    showToast(err.message);
  }
}

async function submitBatchPayload(payload) {
  try {
    const res = await fetch(`${BACKEND_URL}/api/batch`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Batch failed');
    renderBatchResults(data);
  } catch (err) {
    showToast(err.message);
  }
}

function renderBatchResults(data) {
  document.getElementById('batch-results-panel').classList.remove('hidden');
  document.getElementById('batch-kpi-total').textContent = data.summary.total_patients;
  document.getElementById('batch-kpi-high').textContent = data.summary.high_risk_count;
  document.getElementById('batch-kpi-mod').textContent = data.summary.moderate_risk_count;
  document.getElementById('batch-kpi-agree').textContent = `${data.summary.model_agreement_rate}%`;
  document.getElementById('batch-kpi-imputed').textContent = data.summary.imputed_rows_count;
  batchCsvExport = data.csv_export || '';

  const tbody = document.getElementById('batch-table-body');
  tbody.innerHTML = data.rows.map(r => {
    const tierCls = r.risk_tier === 'High'
      ? 'bg-rose-500/15 text-rose-300 border-rose-500/30'
      : r.risk_tier === 'Moderate'
        ? 'bg-amber-500/15 text-amber-300 border-amber-500/30'
        : 'bg-teal-500/15 text-teal-300 border-teal-500/30';
    const rowEncoded = encodeURIComponent(JSON.stringify({
      Age: r.Age, Sex: r.Sex, ChestPainType: r.ChestPainType, RestingBP: Number(r.RestingBP || 0),
      Cholesterol: Number(r.Cholesterol || 0), FastingBS: r.FastingBS, RestingECG: r.RestingECG,
      MaxHR: r.MaxHR, ExerciseAngina: r.ExerciseAngina, Oldpeak: r.Oldpeak, ST_Slope: r.ST_Slope,
    }));
    return `
      <tr class="hover:bg-slate-900/50">
        <td class="p-3 font-mono text-slate-400">${r.row_id}</td>
        <td class="p-3 font-semibold text-white">${r.Age} / ${r.Sex}</td>
        <td class="p-3 font-mono text-slate-300">${r.ChestPainType} · ${r.ST_Slope}</td>
        <td class="p-3 font-mono text-slate-300">${r.RestingBP} / ${r.Cholesterol}</td>
        <td class="p-3 font-mono font-bold text-indigo-300">${r.svm_probability}%</td>
        <td class="p-3 font-mono font-bold text-teal-300">${r.lr_probability}%</td>
        <td class="p-3"><span class="px-2 py-0.5 text-[10px] font-bold uppercase rounded-full border ${tierCls}">${r.risk_tier}</span></td>
        <td class="p-3 text-[11px] text-amber-300">${escapeHtml(r.imputed_fields)}</td>
        <td class="p-3 text-right">
          <button onclick="loadRowIntoStudio('${rowEncoded}')" class="px-2.5 py-1 rounded-lg bg-indigo-950 border border-indigo-500/40 text-indigo-300 hover:text-white text-[10px] font-bold">Load</button>
        </td>
      </tr>
    `;
  }).join('');
  showToast(`Screened ${data.summary.total_patients} patient records`);
}

function downloadBatchResultsCsv() {
  if (!batchCsvExport) return;
  triggerCsvDownload('cardioinsight_batch_screening.csv', batchCsvExport);
}

function triggerCsvDownload(filename, content) {
  const blob = new Blob([content], { type: 'text/csv;charset=utf-8;' });
  const link = document.createElement('a');
  link.href = URL.createObjectURL(blob);
  link.download = filename;
  link.click();
}

/* ---------------- Validation Benchmarks Tab ---------------- */
async function loadBenchmarks() {
  try {
    const res = await fetch(`${BACKEND_URL}/api/benchmarks`);
    benchmarksData = await res.json();
    const tbody = document.getElementById('val-benchmark-tbody');
    if (benchmarksData?.benchmarks) {
      tbody.innerHTML = benchmarksData.benchmarks.map((b, idx) => `
        <tr class="${idx === 0 ? 'bg-indigo-500/5' : ''}">
          <td class="p-3 font-bold text-white">${escapeHtml(b.model)} ${idx === 0 ? '<span class="ml-1.5 text-[10px] px-1.5 py-0.5 rounded bg-indigo-500/20 text-indigo-300">CV Winner</span>' : ''}</td>
          <td class="p-3 font-mono font-semibold text-indigo-300">${(b.cv_accuracy * 100).toFixed(2)}%</td>
          <td class="p-3 font-mono text-slate-400">&plusmn;${(b.cv_accuracy_sd * 100).toFixed(2)}%</td>
          <td class="p-3 font-mono">${(b.cv_f1 * 100).toFixed(2)}%</td>
          <td class="p-3 font-mono font-semibold text-teal-300">${(b.test_accuracy * 100).toFixed(2)}%</td>
          <td class="p-3 font-mono">${(b.test_f1 * 100).toFixed(2)}%</td>
          <td class="p-3 font-mono">${(b.test_precision * 100).toFixed(2)}%</td>
          <td class="p-3 font-mono">${(b.test_recall * 100).toFixed(2)}%</td>
          <td class="p-3 font-mono">${b.test_roc_auc.toFixed(4)}</td>
        </tr>
      `).join('');
    }
  } catch (err) {
    console.error(err);
  }
}

function renderValidationCharts() {
  if (!benchmarksData?.benchmarks) return;
  const rows = benchmarksData.benchmarks;

  if (charts.valModels) charts.valModels.destroy();
  charts.valModels = new Chart(document.getElementById('chart-val-models'), {
    type: 'bar',
    data: {
      labels: rows.map(r => r.model),
      datasets: [
        { label: '5-Fold CV Accuracy (%)', data: rows.map(r => +(r.cv_accuracy * 100).toFixed(2)), backgroundColor: 'rgba(99, 102, 241, 0.8)', borderRadius: 6 },
        { label: 'Held-Out Test Accuracy (%)', data: rows.map(r => +(r.test_accuracy * 100).toFixed(2)), backgroundColor: 'rgba(20, 184, 166, 0.8)', borderRadius: 6 },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: { ticks: { color: '#94a3b8' }, grid: { display: false } },
        y: { min: 75, max: 95, ticks: { color: '#94a3b8' }, grid: { color: 'rgba(255,255,255,0.06)' } },
      },
      plugins: { legend: { labels: { color: '#e2e8f0' } } },
    },
  });

  const svm = rows.find(r => r.model === 'SVM');
  const lr = rows.find(r => r.model === 'Logistic Regression');
  if (charts.valRoc) charts.valRoc.destroy();
  charts.valRoc = new Chart(document.getElementById('chart-val-roc'), {
    type: 'line',
    data: {
      datasets: [
        {
          label: `SVM (AUC ${svm.test_roc_auc.toFixed(4)})`,
          data: svm.roc_curve.map(p => ({ x: p.fpr, y: p.tpr })),
          borderColor: '#6366f1',
          backgroundColor: 'rgba(99,102,241,0.12)',
          fill: false,
          tension: 0.25,
          pointRadius: 2,
        },
        {
          label: `Logistic Regression (AUC ${lr.test_roc_auc.toFixed(4)})`,
          data: lr.roc_curve.map(p => ({ x: p.fpr, y: p.tpr })),
          borderColor: '#14b8a6',
          fill: false,
          tension: 0.25,
          pointRadius: 2,
        },
        {
          label: 'Chance Baseline',
          data: [{ x: 0, y: 0 }, { x: 1, y: 1 }],
          borderColor: '#475569',
          borderDash: [5, 5],
          pointRadius: 0,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: { type: 'linear', min: 0, max: 1, title: { display: true, text: 'False Positive Rate', color: '#94a3b8' }, ticks: { color: '#94a3b8' }, grid: { color: 'rgba(255,255,255,0.06)' } },
        y: { min: 0, max: 1, title: { display: true, text: 'True Positive Rate', color: '#94a3b8' }, ticks: { color: '#94a3b8' }, grid: { color: 'rgba(255,255,255,0.06)' } },
      },
      plugins: { legend: { labels: { color: '#e2e8f0' } } },
    },
  });
}

/* ---------------- Cohort Explorer Tab ---------------- */
async function loadStats() {
  try {
    const res = await fetch(`${BACKEND_URL}/api/stats`);
    datasetStats = await res.json();
    document.getElementById('stat-total').textContent = datasetStats.summary.total_patients;
    document.getElementById('stat-rate').textContent = `${datasetStats.summary.heart_disease_rate}%`;
    document.getElementById('stat-age').textContent = `${datasetStats.summary.avg_age}y`;
    document.getElementById('stat-chol').textContent = `${datasetStats.summary.avg_cholesterol_clean}`;
  } catch (err) {
    console.error(err);
  }
}

async function loadSamples() {
  try {
    const res = await fetch(`${BACKEND_URL}/api/sample?limit=918`);
    datasetSamples = await res.json();
    filteredSamples = [...datasetSamples];
    renderTable();
  } catch (err) {
    console.error(err);
  }
}

function filterTable() {
  const q = document.getElementById('db-search').value.toLowerCase().trim();
  filteredSamples = !q ? [...datasetSamples] : datasetSamples.filter(r =>
    `${r.RecordID} ${r.Name} ${r.Age} ${r.Sex} ${r.ChestPainType} ${r.ST_Slope} ${r.RestingECG}`.toLowerCase().includes(q)
  );
  currentPage = 1;
  renderTable();
}

function renderTable() {
  const tbody = document.getElementById('table-body');
  const start = (currentPage - 1) * rowsPerPage;
  const rows = filteredSamples.slice(start, start + rowsPerPage);

  if (!rows.length) {
    tbody.innerHTML = '<tr><td colspan="11" class="p-6 text-center text-slate-500">No matching patient records.</td></tr>';
    document.getElementById('table-info').textContent = '0 records';
    return;
  }

  tbody.innerHTML = rows.map(r => {
    const enc = encodeURIComponent(JSON.stringify(r));
    const badge = r.HeartDisease === 1
      ? '<span class="px-2 py-0.5 rounded bg-rose-500/15 text-rose-300 font-bold">Disease</span>'
      : '<span class="px-2 py-0.5 rounded bg-teal-500/15 text-teal-300 font-bold">Normal</span>';
    return `
      <tr class="hover:bg-slate-900/50">
        <td class="p-3 font-mono text-slate-400">${r.RecordID}</td>
        <td class="p-3 font-semibold text-indigo-300">${escapeHtml(r.Name)}</td>
        <td class="p-3 text-white">${r.Age} / ${r.Sex}</td>
        <td class="p-3 font-mono">${r.ChestPainType}</td>
        <td class="p-3 font-mono">${r.RestingBP}</td>
        <td class="p-3 font-mono ${r.Cholesterol === 0 ? 'text-amber-400' : ''}">${r.Cholesterol === 0 ? '0 (missing)' : r.Cholesterol}</td>
        <td class="p-3 font-mono">${r.MaxHR}</td>
        <td class="p-3 font-mono">${r.Oldpeak}</td>
        <td class="p-3">${r.ST_Slope}</td>
        <td class="p-3">${badge}</td>
        <td class="p-3 text-right">
          <button onclick="loadRowIntoStudio('${enc}')" class="px-2.5 py-1 rounded-lg bg-indigo-950 border border-indigo-500/40 text-indigo-300 hover:text-white text-[10px] font-bold">Load</button>
        </td>
      </tr>
    `;
  }).join('');

  document.getElementById('table-info').textContent = `Showing ${start + 1}-${start + rows.length} of ${filteredSamples.length} records`;
  document.getElementById('btn-prev').disabled = currentPage === 1;
  document.getElementById('btn-next').disabled = start + rows.length >= filteredSamples.length;
}

function prevPage() { if (currentPage > 1) { currentPage--; renderTable(); } }
function nextPage() { if (currentPage * rowsPerPage < filteredSamples.length) { currentPage++; renderTable(); } }

function loadRowIntoStudio(encoded) {
  const row = JSON.parse(decodeURIComponent(encoded));
  applyPatientObject(row);
  switchTab('predictor');
  switchMode('clinical');
  showToast(`Loaded patient (${row.Age}y ${row.Sex}) into Clinical Studio`);
}

function renderExplorerCharts() {
  if (!datasetStats) return;
  const barOpts = {
    responsive: true,
    maintainAspectRatio: false,
    scales: {
      x: { ticks: { color: '#94a3b8' }, grid: { display: false } },
      y: { ticks: { color: '#94a3b8' }, grid: { color: 'rgba(255,255,255,0.06)' } },
    },
    plugins: { legend: { labels: { color: '#e2e8f0' } } },
  };

  if (charts.age) charts.age.destroy();
  charts.age = new Chart(document.getElementById('chart-age'), {
    type: 'bar',
    data: {
      labels: datasetStats.age_dist.labels,
      datasets: [
        { label: 'Heart Disease', data: datasetStats.age_dist.heart_disease, backgroundColor: 'rgba(244,63,94,0.8)', borderRadius: 5 },
        { label: 'Normal', data: datasetStats.age_dist.normal, backgroundColor: 'rgba(20,184,166,0.75)', borderRadius: 5 },
      ],
    },
    options: barOpts,
  });

  if (charts.corr) charts.corr.destroy();
  charts.corr = new Chart(document.getElementById('chart-correlation'), {
    type: 'bar',
    data: {
      labels: datasetStats.correlations.features,
      datasets: [{
        label: 'Pearson r',
        data: datasetStats.correlations.values,
        backgroundColor: datasetStats.correlations.values.map(v => v > 0 ? 'rgba(244,63,94,0.8)' : 'rgba(20,184,166,0.8)'),
        borderRadius: 4,
      }],
    },
    options: { ...barOpts, indexAxis: 'y', plugins: { legend: { display: false } } },
  });

  if (charts.cp) charts.cp.destroy();
  charts.cp = new Chart(document.getElementById('chart-cp'), {
    type: 'bar',
    data: {
      labels: datasetStats.cp_dist.labels,
      datasets: [
        { label: 'Heart Disease', data: datasetStats.cp_dist.heart_disease, backgroundColor: 'rgba(244,63,94,0.8)', borderRadius: 5 },
        { label: 'Normal', data: datasetStats.cp_dist.normal, backgroundColor: 'rgba(20,184,166,0.75)', borderRadius: 5 },
      ],
    },
    options: barOpts,
  });

  if (charts.slope) charts.slope.destroy();
  charts.slope = new Chart(document.getElementById('chart-slope'), {
    type: 'bar',
    data: {
      labels: datasetStats.slope_dist.labels,
      datasets: [
        { label: 'Heart Disease', data: datasetStats.slope_dist.heart_disease, backgroundColor: 'rgba(244,63,94,0.8)', borderRadius: 5 },
        { label: 'Normal', data: datasetStats.slope_dist.normal, backgroundColor: 'rgba(20,184,166,0.75)', borderRadius: 5 },
      ],
    },
    options: barOpts,
  });
}

/* ---------------- 1-on-1 CardioAgent AI Drawer ---------------- */
function toggleAgentDrawer() {
  const drawer = document.getElementById('agent-drawer');
  drawer.classList.toggle('closed');
}

function openAgentWithPrompt(prompt) {
  document.getElementById('agent-drawer').classList.remove('closed');
  document.getElementById('agent-input').value = prompt;
  submitAgentChat(new Event('submit'));
}

function sendQuickPrompt(text) {
  document.getElementById('agent-input').value = text;
  submitAgentChat(new Event('submit'));
}

function openAgentSettings() {
  const modal = document.getElementById('agent-settings-modal');
  modal.classList.remove('hidden');
  modal.classList.add('flex');
}

function closeAgentSettings() {
  const modal = document.getElementById('agent-settings-modal');
  modal.classList.add('hidden');
  modal.classList.remove('flex');
}

function loadSavedAgentSettings() {
  const p = sessionStorage.getItem('cardio_agent_provider') || 'gemini';
  const k = sessionStorage.getItem('cardio_agent_apikey') || '';
  document.getElementById('agent-provider-select').value = p;
  document.getElementById('agent-apikey-input').value = k;
}

function saveAgentSettings() {
  const p = document.getElementById('agent-provider-select').value;
  const k = document.getElementById('agent-apikey-input').value.trim();
  sessionStorage.setItem('cardio_agent_provider', p);
  if (k) sessionStorage.setItem('cardio_agent_apikey', k);
  else sessionStorage.removeItem('cardio_agent_apikey');
  closeAgentSettings();
  checkHealth();
  showToast('CardioAgent settings saved for this session.');
}

function clearAgentKey() {
  sessionStorage.removeItem('cardio_agent_apikey');
  document.getElementById('agent-apikey-input').value = '';
  checkHealth();
  showToast('Session API key cleared.');
}

function clearAgentChat() {
  agentHistory = [];
  previousInteractionId = null;
  document.getElementById('agent-messages').innerHTML = `
    <div class="p-3.5 rounded-2xl bg-slate-900/80 border border-slate-800 text-slate-200 leading-relaxed">
      <p class="font-bold text-indigo-300 mb-1">Fresh CardioAgent Session</p>
      <p>Ask me about your live patient vitals, SVM vs Logistic Regression scores, or how What-If targets impact risk.</p>
    </div>
  `;
}

function appendAgentMessage(role, htmlOrText, metaLabel = '') {
  const box = document.getElementById('agent-messages');
  const div = document.createElement('div');
  if (role === 'user') {
    div.className = 'ml-8 p-3 rounded-2xl bg-indigo-600/25 border border-indigo-500/40 text-white';
    div.textContent = htmlOrText;
  } else if (role === 'error') {
    div.className = 'mr-4 p-3 rounded-2xl bg-rose-950/60 border border-rose-500/40 text-rose-200 space-y-2';
    div.innerHTML = htmlOrText;
  } else {
    div.className = 'mr-4 p-3.5 rounded-2xl bg-slate-900/90 border border-slate-800 text-slate-200 agent-msg-prose leading-relaxed';
    div.innerHTML = renderSimpleMarkdown(htmlOrText) + (metaLabel ? `<div class="mt-2 pt-1.5 border-t border-slate-800 text-[10px] font-mono text-slate-500">${escapeHtml(metaLabel)}</div>` : '');
  }
  box.appendChild(div);
  box.scrollTop = box.scrollHeight;
  return div;
}

async function submitAgentChat(e) {
  e.preventDefault();
  const input = document.getElementById('agent-input');
  const msg = input.value.trim();
  if (!msg) return;

  input.value = '';
  appendAgentMessage('user', msg);
  const thinkingEl = appendAgentMessage('assistant', 'Analyzing live vitals and formulating response...');

  const provider = sessionStorage.getItem('cardio_agent_provider') || 'gemini';
  const apiKey = sessionStorage.getItem('cardio_agent_apikey') || '';

  try {
    const res = await fetch(`${BACKEND_URL}/api/agent/chat`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        ...(apiKey ? { 'X-LLM-API-Key': apiKey } : {}),
      },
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
    thinkingEl.remove();

    if (!res.ok) {
      const setupBtn = data.setup_required
        ? `<button onclick="openAgentSettings()" class="px-2.5 py-1 rounded-lg bg-indigo-600 text-white text-[11px] font-bold">Configure API Key</button>`
        : '';
      appendAgentMessage('error', `<div>${escapeHtml(data.error || 'Agent request failed.')}</div>${setupBtn}`);
      return;
    }

    if (data.interaction_id) previousInteractionId = data.interaction_id;
    agentHistory.push({ role: 'user', content: msg });
    agentHistory.push({ role: 'assistant', content: data.reply });
    appendAgentMessage('assistant', data.reply, `${data.provider} · ${data.model}`);
  } catch (err) {
    thinkingEl.remove();
    appendAgentMessage('error', `Network error: ${escapeHtml(err.message)}`);
  }
}

/* ---------------- Print Report ---------------- */
function printClinicalReport() {
  if (!lastPrediction) {
    showToast('Run an assessment first to print a report.');
    return;
  }
  const p = getFormData();
  document.getElementById('print-date').textContent = `Generated: ${new Date().toLocaleString()}`;
  document.getElementById('print-engine').textContent = `Engine: ${lastPrediction.active_model_label}`;
  document.getElementById('print-prob').textContent = `${lastPrediction.probability}%`;
  document.getElementById('print-badge').textContent = `${lastPrediction.risk_level.toUpperCase()} RISK`;
  document.getElementById('print-description').textContent = lastPrediction.risk_description;
  document.getElementById('print-consensus').textContent =
    `SVM: ${lastPrediction.comparison.svm.probability}% | Logistic Regression: ${lastPrediction.comparison.logistic.probability}% (${lastPrediction.comparison.agree ? 'Consensus' : 'Divergence'})`;

  const vitalsRows = [
    ['Age', `${p.Age} yrs`, 'Resting BP', `${p.RestingBP} mmHg`],
    ['Sex', p.Sex, 'Cholesterol', `${p.Cholesterol} mg/dL`],
    ['Chest Pain', p.ChestPainType, 'MaxHR', `${p.MaxHR} bpm`],
    ['Resting ECG', p.RestingECG, 'Exercise Angina', p.ExerciseAngina],
    ['Fasting BS', p.FastingBS ? '>120 mg/dL' : '<=120 mg/dL', 'ST Slope / Oldpeak', `${p.ST_Slope} / ${p.Oldpeak}`],
  ];
  document.getElementById('print-vitals-table').innerHTML = vitalsRows.map(r =>
    `<tr><td style="padding:6px 0;font-weight:700;color:#475569">${r[0]}</td><td>${r[1]}</td><td style="padding:6px 0;font-weight:700;color:#475569">${r[2]}</td><td>${r[3]}</td></tr>`
  ).join('');

  document.getElementById('print-drivers').innerHTML = lastPrediction.feature_impacts.slice(0, 6).map(d =>
    `<div style="display:flex;justify-content:space-between;padding:6px 0;border-bottom:1px dashed #cbd5e1;font-size:12px;"><span>${escapeHtml(d.friendly_name)} (${escapeHtml(String(d.raw_value))})</span><strong>${d.contribution > 0 ? '+' : ''}${d.contribution}</strong></div>`
  ).join('');

  const w = window.open('', '_blank', 'width=860,height=740');
  w.document.write(`<html><head><title>CardioInsight Report</title></head><body>${document.getElementById('print-template').innerHTML}</body></html>`);
  w.document.close();
  w.focus();
  setTimeout(() => { w.print(); w.close(); }, 250);
}

/* ---------------- Utilities ---------------- */
function escapeHtml(s) {
  return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

function renderSimpleMarkdown(md) {
  let safe = escapeHtml(md);
  safe = safe.replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>');
  safe = safe.replace(/`([^`]+)`/g, '<code>$1</code>');
  const lines = safe.split('\n');
  let out = '';
  let inList = false;
  for (const line of lines) {
    const trimmed = line.trim();
    if (trimmed.startsWith('- ') || trimmed.startsWith('* ')) {
      if (!inList) { out += '<ul>'; inList = true; }
      out += `<li>${trimmed.slice(2)}</li>`;
    } else {
      if (inList) { out += '</ul>'; inList = false; }
      if (trimmed) out += `<p>${trimmed}</p>`;
    }
  }
  if (inList) out += '</ul>';
  return out;
}

function showToast(msg) {
  let toast = document.getElementById('toast-box');
  if (!toast) {
    toast = document.createElement('div');
    toast.id = 'toast-box';
    toast.className = 'fixed bottom-5 left-5 z-50 px-4 py-2.5 rounded-xl bg-slate-900/95 border border-indigo-500/40 text-xs font-semibold text-white shadow-2xl transition-opacity duration-200';
    document.body.appendChild(toast);
  }
  toast.textContent = msg;
  toast.style.opacity = '1';
  clearTimeout(toast._t);
  toast._t = setTimeout(() => { toast.style.opacity = '0'; }, 3000);
}
