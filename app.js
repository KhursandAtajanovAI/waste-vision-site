// WasteVision: распознавание отходов в браузере (onnxruntime-web, без сервера).
'use strict';
const $ = (id) => document.getElementById(id);
const DET = { url: 'models/waste-yolo.onnx', size: 416,
  classes: ['pet_bottle','hard_plastic','film','paper','cardboard','tetra_pak','glass','aluminum_can','tin_can','organic','textile','hazardous','other'] };
const UNSURE = 0.30;   // ниже этого порога материал считаем неуверенным
const CLS = { url: 'models/waste-cls.onnx', size: 224, classes: ['cardboard','glass','metal','paper','plastic','trash'] };
const CONFIDENT = 0.50;   // классификатор: ниже 50% — «не уверен»
let rules, mats, det, cls, busy = false, liveTimer = null, stream = null;

async function init() {
  try {
    [rules, mats] = await Promise.all([fetch('waste-rules.json').then(r => r.json()), fetch('materials.json').then(r => r.json())]);
    ort.env.wasm.wasmPaths = new URL('ort/', location.href).href;
    ort.env.wasm.numThreads = 1;   // GitHub Pages без cross-origin isolation
    const opt = { executionProviders: ['wasm'] };
    cls = await ort.InferenceSession.create(CLS.url, opt).catch(() => null);
    if (cls) $('status').textContent = 'Готово. Выберите режим.';
    // детектор (живая камера и подсказка про несколько предметов) грузим после, его сбой не мешает фото
    ort.InferenceSession.create(DET.url, opt).then((d) => { det = d; if (!cls) $('status').textContent = 'Готово. Выберите режим.'; })
      .catch((e) => { if (!cls) $('status').textContent = 'Не удалось загрузить модель: ' + e.message; });
  } catch (e) { $('status').textContent = 'Не удалось загрузить модель: ' + e.message; }
  if ('serviceWorker' in navigator) navigator.serviceWorker.register('sw.js').catch(() => {});
}

// ---- предобработка: letterbox 416 как в Ultralytics ----
const prep = document.createElement('canvas'); prep.width = prep.height = DET.size;
const pg = prep.getContext('2d', { willReadFrequently: true });
function toTensor(src, w, h) {
  const S = DET.size, r = Math.min(S / w, S / h), nw = Math.round(w * r), nh = Math.round(h * r);
  const px = Math.round((S - nw) / 2 - 0.1), py = Math.round((S - nh) / 2 - 0.1);
  pg.fillStyle = 'rgb(114,114,114)'; pg.fillRect(0, 0, S, S); pg.drawImage(src, px, py, nw, nh);
  const d = pg.getImageData(0, 0, S, S).data, n = S * S, f = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) { f[i] = d[i*4]/255; f[n+i] = d[i*4+1]/255; f[2*n+i] = d[i*4+2]/255; }
  return { tensor: new ort.Tensor('float32', f, [1, 3, S, S]), r, px, py };
}

// ---- классификатор «фото целиком»: меньшая сторона -> 224, центральный кроп (как при проверке) ----
const cprep = document.createElement('canvas'); cprep.width = cprep.height = CLS.size;
const cg = cprep.getContext('2d', { willReadFrequently: true });
async function classify(src, w, h) {
  const S = CLS.size, k = S / Math.min(w, h), nw = w * k, nh = h * k;
  cg.drawImage(src, (S - nw) / 2, (S - nh) / 2, nw, nh);
  const d = cg.getImageData(0, 0, S, S).data, n = S * S, f = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) { f[i] = d[i*4]/255; f[n+i] = d[i*4+1]/255; f[2*n+i] = d[i*4+2]/255; }
  const out = (await cls.run({ [cls.inputNames[0]]: new ort.Tensor('float32', f, [1, 3, S, S]) }))[cls.outputNames[0]].data;
  const matScore = {};   // материал = сумма вероятностей его классов (картон + бумага -> бумага)
  CLS.classes.forEach((c, i) => { const m = mats.class_to_material[c]; matScore[m] = (matScore[m] || 0) + out[i]; });
  return matScore;
}

// ---- детектор: оценка материала = максимум оценок его классов по всем якорям ----
async function detect(src, w, h) {
  const { tensor, r, px, py } = toTensor(src, w, h);
  const out = (await det.run({ [det.inputNames[0]]: tensor }))[det.outputNames[0]];
  const nc = DET.classes.length, [, a, b] = out.dims, data = out.data;
  const N = a === 4 + nc ? b : a;
  const at = a === 4 + nc ? (k, j) => data[k * N + j] : (k, j) => data[j * (4 + nc) + k];
  const matScore = {}, boxes = [];
  for (let j = 0; j < N; j++) {
    let best = 0, bc = 0;
    for (let k = 0; k < nc; k++) {
      const s = at(4 + k, j), m = mats.class_to_material[DET.classes[k]];
      if (s > (matScore[m] || 0)) matScore[m] = s;
      if (s > best) { best = s; bc = k; }
    }
    if (best >= 0.15) { const cx = at(0,j), cy = at(1,j), bw = at(2,j), bh = at(3,j);
      boxes.push({ s: best, c: DET.classes[bc], b: [(cx-bw/2-px)/r, (cy-bh/2-py)/r, (cx+bw/2-px)/r, (cy+bh/2-py)/r] }); }
  }
  boxes.sort((x, y) => y.s - x.s);
  const keep = [];
  for (const d of boxes) if (!keep.some(k => k.c === d.c && iou(k.b, d.b) > 0.45)) keep.push(d);
  return { matScore, boxes: keep.slice(0, 5) };
}
function iou(a, b) {
  const x1 = Math.max(a[0], b[0]), y1 = Math.max(a[1], b[1]), x2 = Math.min(a[2], b[2]), y2 = Math.min(a[3], b[3]);
  const i = Math.max(0, x2 - x1) * Math.max(0, y2 - y1), ar = (r) => (r[2]-r[0]) * (r[3]-r[1]);
  return i / (ar(a) + ar(b) - i + 1e-9);
}

// ---- показ результата ----
function show(matScore, ms, thr, note) {
  const top = Object.entries(matScore).sort((x, y) => y[1] - x[1]).slice(0, 3);
  const [m, s] = top[0] || ['other', 0];
  const info = mats.materials[m], bin = rules.bins[info.bin], unsure = s < thr;
  const card = $('main'); card.className = 'card' + (unsure ? ' unsure' : ''); card.style.borderLeftColor = unsure ? '' : bin.color;
  card.innerHTML = unsure
    ? `<div class="mat">Не уверен 🤔</div><div class="hint">Попробуйте снять ближе, при хорошем свете, один предмет. Лучшая догадка: ${info.label_ru} (${Math.round(s*100)}%).</div>`
    : `<div class="mat">${info.label_ru} · ${Math.round(s*100)}%</div><div class="bin">Контейнер: <b>${bin.label_ru}</b></div>` +
      (info.hint_ru ? `<div class="hint">⚠️ ${info.hint_ru}</div>` : '');
  $('top3').innerHTML = top.map(([k, v]) => `<li><span>${mats.materials[k].label_ru}</span><b>${Math.round(v*100)}%</b></li>`).join('');
  $('meta').textContent = `Время распознавания: ${ms} мс` + (note ? ' · ' + note : '');
  $('result').hidden = false;
}

async function analyze(src, w, h, photo) {
  if (busy) return null; busy = true;
  try {
    const t0 = performance.now();
    if (photo && cls) {              // фото: главный — классификатор
      const ms = await classify(src, w, h);
      show(ms, Math.round(performance.now() - t0), CONFIDENT, '');
      let r = null;
      if (det) try {                  // детектор — только подсказка про несколько предметов; сбой не страшен
        r = await detect(src, w, h);
        const many = new Set(r.boxes.filter(b => b.s >= 0.5).map(b => mats.class_to_material[b.c]));
        if (many.size > 1) $('meta').textContent += ' · на фото несколько предметов (' + [...many].map(m => mats.materials[m].label_ru).join(', ') + '), лучше снять по одному';
      } catch (e) { r = null; }
      return r || { boxes: [] };
    }
    if (!det) { $('status').textContent = 'Модель ещё загружается, подождите несколько секунд'; return null; }
    const r = await detect(src, w, h);   // живая камера: быстрый детектор
    show(r.matScore, Math.round(performance.now() - t0), UNSURE, '');
    return r;
  } catch (e) { $('status').textContent = 'Ошибка: ' + e.message; return null; }
  finally { busy = false; }
}

// ---- фото ----
async function loadBitmap(f) {
  try { return await createImageBitmap(f, { imageOrientation: 'from-image' }); } catch (e) {}
  try { return await createImageBitmap(f); } catch (e) {}
  const img = new Image(); img.src = URL.createObjectURL(f); await img.decode(); return img;   // запасной путь для старых браузеров
}
$('file').addEventListener('change', async (ev) => {
  const f = ev.target.files[0]; if (!f) return;
  try {
    stopLive(); $('status').textContent = 'Распознаю…';
    const bmp = await loadBitmap(f), w = bmp.naturalWidth || bmp.width, h = bmp.naturalHeight || bmp.height;
    // показываем уменьшенную копию (длинная сторона ≤ 1024) — экономит память телефона
    const k = Math.min(1, 1024 / Math.max(w, h)), c = $('canvas');
    c.style.display = ''; c.width = Math.round(w * k); c.height = Math.round(h * k); c.getContext('2d').drawImage(bmp, 0, 0, c.width, c.height);
    $('stage').hidden = false;
    const r = await analyze(c, c.width, c.height, true);
    if (r && r.boxes.length) { const g = c.getContext('2d'); g.lineWidth = Math.max(3, c.width / 200); g.strokeStyle = '#0f766e'; g.fillStyle = '#0f766e';
      g.font = `${Math.max(14, c.width / 30)}px sans-serif`;
      for (const d of r.boxes.slice(0, 3)) { const b = d.b; g.strokeRect(b[0], b[1], b[2]-b[0], b[3]-b[1]); g.fillText(mats.materials[mats.class_to_material[d.c]].label_ru, b[0] + 4, b[1] + 18); } }
    if ($('status').textContent === 'Распознаю…') $('status').textContent = '';
  } catch (e) { $('status').textContent = 'Не удалось обработать фото: ' + e.message; }
  ev.target.value = '';
});

// ---- живая камера ----
async function startLive() {
  try { stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment' }, audio: false }); }
  catch (e) { $('status').textContent = 'Нет доступа к камере. Разрешите её в настройках браузера.'; return; }
  const v = $('video'); v.srcObject = stream; v.hidden = false; await v.play();
  $('canvas').style.display = 'none'; $('stage').hidden = false;
  $('liveBtn').textContent = '⏹ Остановить камеру'; $('liveBtn').classList.add('on'); $('status').textContent = 'Наведите камеру на предмет';
  const tick = async () => {
    if (!stream) return;
    if (v.videoWidth) await analyze(v, v.videoWidth, v.videoHeight);
    liveTimer = setTimeout(tick, 400);
  };
  tick();
}
function stopLive() {
  clearTimeout(liveTimer); if (stream) stream.getTracks().forEach(t => t.stop()); stream = null;
  $('video').hidden = true; $('liveBtn').textContent = '🎥 Живая камера'; $('liveBtn').classList.remove('on');
}
$('liveBtn').addEventListener('click', () => stream ? stopLive() : startLive());
init();
