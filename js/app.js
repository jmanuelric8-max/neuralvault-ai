const BOX_COLORS = [
  '#38bdf8', '#10b981', '#facc15', '#f472b6', '#a78bfa', '#fb923c', '#22d3ee'
];

const statModelStatus = document.getElementById('stat-model-status');
const statInference = document.getElementById('stat-inference');
const netPill = document.getElementById('net-pill');

const progressWrap = document.getElementById('progress-wrap');
const progressLabel = document.getElementById('progress-label');
const progressPct = document.getElementById('progress-pct');
const progressFill = document.getElementById('progress-fill');

const tabBtns = document.querySelectorAll('.tab-btn');
const tabPanels = {
  vision: document.getElementById('tab-vision'),
  nlp: document.getElementById('tab-nlp'),
  cache: document.getElementById('tab-cache')
};

// Visión
const dropZone = document.getElementById('drop-zone');
const fileInput = document.getElementById('file-input');
const sampleBtns = document.querySelectorAll('.sample-btn');
const thresholdRange = document.getElementById('threshold-range');
const thresholdVal = document.getElementById('threshold-val');
const visionCanvas = document.getElementById('vision-canvas');
const ctx = visionCanvas.getContext('2d');
const canvasEmpty = document.getElementById('canvas-empty');
const detectionsList = document.getElementById('detections-list');
const detectionsCount = document.getElementById('detections-count');

// NLP
const nlpText = document.getElementById('nlp-text');
const nlpLabels = document.getElementById('nlp-labels');
const nlpMultiLabel = document.getElementById('nlp-multilabel');
const btnAnalyzeNlp = document.getElementById('btn-analyze-nlp');
const nlpSampleBtns = document.querySelectorAll('.nlp-sample-btn');
const sentimentResult = document.getElementById('sentiment-result');
const zeroshotList = document.getElementById('zeroshot-list');

// Caché Offline
const cacheOnline = document.getElementById('cache-online');
const cacheUsage = document.getElementById('cache-usage');
const cacheFilesCount = document.getElementById('cache-files-count');
const cacheFilesList = document.getElementById('cache-files-list');
const btnRefreshCache = document.getElementById('btn-refresh-cache');
const btnClearCache = document.getElementById('btn-clear-cache');

const worker = new Worker('./js/ai.worker.js', { type: 'module' });

const appState = {
  currentImage: null,
  detections: [],
  threshold: 0.5,
  visionReqId: 0,
  nlpReqId: 0
};

const fileProgress = new Map();

worker.addEventListener('message', (event) => {
  const msg = event.data;

  if (msg.type === 'progress') {
    const info = msg.info;
    if (info.status === 'progress' && info.file) {
      fileProgress.set(info.file, info.progress || 0);
      const avg =
        [...fileProgress.values()].reduce((a, b) => a + b, 0) / fileProgress.size;
      const pct = Math.min(100, Math.round(avg));

      progressWrap.classList.remove('hidden');
      progressLabel.textContent = `Descargando ${info.file.split('/').pop()} al caché local...`;
      progressPct.textContent = `${pct}%`;
      progressFill.style.width = `${pct}%`;
    } else if (info.status === 'ready') {
      progressWrap.classList.add('hidden');
      statModelStatus.textContent = 'Listo (Cacheado)';
      refreshCacheInspector();
    }
    return;
  }

  if (msg.type === 'status') {
    statModelStatus.textContent = msg.text;
    return;
  }

  if (msg.type === 'vision-result') {
    if (msg.id !== appState.visionReqId) return;
    statModelStatus.textContent = 'Listo (Local)';
    statInference.textContent = `${msg.elapsedMs} ms`;
    appState.detections = msg.detections || [];
    renderDetections();
    refreshCacheInspector();
    return;
  }

  if (msg.type === 'nlp-result') {
    btnAnalyzeNlp.disabled = false;
    if (msg.id !== appState.nlpReqId) return;
    statModelStatus.textContent = 'Listo (Local)';
    statInference.textContent = `${msg.elapsedMs} ms`;
    renderNlpResults(msg.sentiment, msg.zeroShot);
    refreshCacheInspector();
    return;
  }

  if (msg.type === 'error') {
    btnAnalyzeNlp.disabled = false;
    statModelStatus.textContent = 'Error';
    detectionsList.replaceChildren(createTextNodeItem(`⚠ ${msg.message}`));
    sentimentResult.replaceChildren(createTextNodeItem(`⚠ ${msg.message}`));
  }
});

function createTextNodeItem(text) {
  const span = document.createElement('span');
  span.className = 'empty-item';
  span.textContent = text;
  return span;
}

function getColorForLabel(label) {
  let hash = 0;
  for (let i = 0; i < label.length; i++) {
    hash = (hash * 31 + label.charCodeAt(i)) | 0;
  }
  return BOX_COLORS[Math.abs(hash) % BOX_COLORS.length];
}

// Renderizado de Visión
function renderDetections() {
  if (!appState.currentImage) return;

  const { img, width, height } = appState.currentImage;
  visionCanvas.width = width;
  visionCanvas.height = height;
  ctx.clearRect(0, 0, width, height);
  ctx.drawImage(img, 0, 0, width, height);

  const visible = appState.detections.filter((d) => d.score >= appState.threshold);
  detectionsCount.textContent = String(visible.length);

  if (!visible.length) {
    const li = document.createElement('li');
    li.className = 'empty-item';
    li.textContent = 'Ningún objeto supera el umbral seleccionado.';
    detectionsList.replaceChildren(li);
    return;
  }

  const listNodes = [];

  for (const det of visible) {
    const color = getColorForLabel(det.label);
    const b = det.box;
    const isNorm = b.xmax <= 1.05 && b.ymax <= 1.05;

    const x = isNorm ? b.xmin * width : b.xmin;
    const y = isNorm ? b.ymin * height : b.ymin;
    const w = (isNorm ? b.xmax * width : b.xmax) - x;
    const h = (isNorm ? b.ymax * height : b.ymax) - y;

    ctx.strokeStyle = color;
    ctx.lineWidth = Math.max(2.5, width / 260);
    ctx.strokeRect(x, y, w, h);

    ctx.fillStyle = `${color}22`;
    ctx.fillRect(x, y, w, h);

    const tagText = `${det.label} ${Math.round(det.score * 100)}%`;
    ctx.font = `600 ${Math.max(13, Math.round(width / 48))}px "JetBrains Mono", monospace`;
    const textW = ctx.measureText(tagText).width;
    const tagH = Math.max(22, Math.round(width / 32));
    const tagY = y > tagH + 4 ? y - tagH : y;

    ctx.fillStyle = color;
    ctx.fillRect(x, tagY, textW + 12, tagH);

    ctx.fillStyle = '#05080f';
    ctx.fillText(tagText, x + 6, tagY + tagH * 0.72);

    const li = document.createElement('li');
    li.className = 'det-item';

    const left = document.createElement('span');
    left.className = 'det-label';
    const swatch = document.createElement('i');
    swatch.className = 'det-swatch';
    swatch.style.background = color;
    left.append(swatch, document.createTextNode(det.label));

    const right = document.createElement('span');
    right.className = 'det-score';
    right.textContent = `${Math.round(det.score * 100)}%`;

    li.append(left, right);
    listNodes.push(li);
  }

  detectionsList.replaceChildren(...listNodes);
}

function analyzeImageElement(img) {
  const maxDim = 800;
  const scale = Math.min(1, maxDim / Math.max(img.naturalWidth, img.naturalHeight));
  const width = Math.round(img.naturalWidth * scale);
  const height = Math.round(img.naturalHeight * scale);

  canvasEmpty.classList.add('hidden');
  visionCanvas.classList.remove('hidden');
  visionCanvas.width = width;
  visionCanvas.height = height;
  ctx.drawImage(img, 0, 0, width, height);

  const imageData = ctx.getImageData(0, 0, width, height);
  appState.currentImage = { img, width, height };
  appState.detections = [];
  appState.visionReqId++;

  detectionsCount.textContent = '…';
  detectionsList.replaceChildren(createTextNodeItem('Analizando imagen en Web Worker...'));

  worker.postMessage({
    id: appState.visionReqId,
    type: 'detect-objects',
    payload: { rgba: imageData.data, width, height }
  });
}

function loadFromFile(file) {
  if (!file || !file.type.startsWith('image/')) return;
  const url = URL.createObjectURL(file);
  const img = new Image();
  img.onload = () => {
    URL.revokeObjectURL(url);
    analyzeImageElement(img);
  };
  img.src = url;
}

function loadFromUrl(url) {
  const img = new Image();
  img.crossOrigin = 'anonymous';
  img.onload = () => analyzeImageElement(img);
  img.onerror = () => {
    detectionsList.replaceChildren(createTextNodeItem('No se pudo cargar la imagen de muestra.'));
  };
  img.src = url;
}

// Renderizado de NLP
function renderNlpResults(sentiment, zeroShot) {
  const isPos = sentiment?.label === 'POSITIVE';
  const sentPill = document.createElement('span');
  sentPill.className = `sentiment-pill ${isPos ? 'pos' : 'neg'}`;
  sentPill.textContent = sentiment?.label || 'N/A';

  const sentScore = document.createElement('strong');
  sentScore.textContent = `${Math.round((sentiment?.score || 0) * 100)}% confianza`;
  sentimentResult.replaceChildren(sentPill, sentScore);

  const rows = (zeroShot || []).map((item) => {
    const pct = Math.round(item.score * 100);
    const wrap = document.createElement('div');
    wrap.className = 'zs-item';

    const top = document.createElement('div');
    top.className = 'zs-top';
    const labelEl = document.createElement('span');
    labelEl.textContent = item.label;
    const scoreEl = document.createElement('strong');
    scoreEl.textContent = `${pct}%`;
    top.append(labelEl, scoreEl);

    const track = document.createElement('div');
    track.className = 'zs-bar-track';
    const fill = document.createElement('div');
    fill.className = 'zs-bar-fill';
    fill.style.width = `${pct}%`;
    track.append(fill);

    wrap.append(top, track);
    return wrap;
  });

  zeroshotList.replaceChildren(...rows);
}

// Inspector real de Caché Offline
async function refreshCacheInspector() {
  const isOnline = navigator.onLine;
  cacheOnline.textContent = isOnline ? 'Online (Red activa)' : 'OFFLINE (Sin internet)';
  netPill.textContent = isOnline ? '0 KB enviados' : 'OFFLINE · 0 KB enviados';

  if (navigator.storage?.estimate) {
    const est = await navigator.storage.estimate();
    const mb = ((est.usage || 0) / (1024 * 1024)).toFixed(1);
    cacheUsage.textContent = `${mb} MB en disco`;
  } else {
    cacheUsage.textContent = 'No disponible';
  }

  if (!('caches' in window)) {
    cacheFilesCount.textContent = '0';
    return;
  }

  const cacheNames = await caches.keys();
  const files = [];
  for (const name of cacheNames) {
    const cache = await caches.open(name);
    const reqs = await cache.keys();
    for (const r of reqs) {
      files.push(`[${name}] ${r.url.split('/').slice(-2).join('/')}`);
    }
  }

  cacheFilesCount.textContent = String(files.length);
  if (!files.length) {
    cacheFilesList.replaceChildren(
      createTextNodeItem('Aún no hay modelos cacheados. Ejecuta un análisis de Visión o NLP primero.')
    );
    return;
  }

  const nodes = files.map((label) => {
    const li = document.createElement('li');
    li.className = 'cache-file-item';
    li.textContent = label;
    return li;
  });
  cacheFilesList.replaceChildren(...nodes);
}

// Eventos Tabs
tabBtns.forEach((btn) => {
  btn.addEventListener('click', () => {
    tabBtns.forEach((b) => {
      b.classList.remove('active');
      b.setAttribute('aria-selected', 'false');
    });
    btn.classList.add('active');
    btn.setAttribute('aria-selected', 'true');

    const target = btn.dataset.tab;
    Object.entries(tabPanels).forEach(([key, panel]) => {
      panel.classList.toggle('hidden', key !== target);
    });
    if (target === 'cache') refreshCacheInspector();
  });
});

// Eventos Visión
fileInput.addEventListener('change', (e) => {
  loadFromFile(e.target.files?.[0]);
  fileInput.value = '';
});

dropZone.addEventListener('dragover', (e) => {
  e.preventDefault();
  dropZone.classList.add('drag-over');
});

dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag-over'));

dropZone.addEventListener('drop', (e) => {
  e.preventDefault();
  dropZone.classList.remove('drag-over');
  loadFromFile(e.dataTransfer?.files?.[0]);
});

sampleBtns.forEach((btn) => {
  btn.addEventListener('click', () => loadFromUrl(btn.dataset.url));
});

thresholdRange.addEventListener('input', (e) => {
  const pct = Number(e.target.value);
  thresholdVal.textContent = `${pct}%`;
  appState.threshold = pct / 100;
  renderDetections();
});

// Eventos NLP
btnAnalyzeNlp.addEventListener('click', () => {
  const text = nlpText.value.trim();
  const labels = nlpLabels.value
    .split(',')
    .map((s) => s.trim())
    .filter(Boolean);

  if (!text || !labels.length) return;

  btnAnalyzeNlp.disabled = true;
  appState.nlpReqId++;
  sentimentResult.replaceChildren(createTextNodeItem('Procesando texto en Web Worker...'));
  zeroshotList.replaceChildren(createTextNodeItem('Calculando probabilidades...'));

  worker.postMessage({
    id: appState.nlpReqId,
    type: 'analyze-text',
    payload: { text, labels, multiLabel: nlpMultiLabel.checked }
  });
});

nlpSampleBtns.forEach((btn) => {
  btn.addEventListener('click', () => {
    nlpText.value = btn.dataset.text;
    nlpLabels.value = btn.dataset.labels;
  });
});

// Eventos Caché y Red
btnRefreshCache.addEventListener('click', refreshCacheInspector);
btnClearCache.addEventListener('click', async () => {
  if (!('caches' in window)) return;
  const names = await caches.keys();
  await Promise.all(names.map((n) => caches.delete(n)));
  fileProgress.clear();
  refreshCacheInspector();
});

window.addEventListener('online', refreshCacheInspector);
window.addEventListener('offline', refreshCacheInspector);
refreshCacheInspector();