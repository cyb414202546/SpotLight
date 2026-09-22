const PRESET_FALLBACK = [
  { key: "soft", label: "柔和", maxBoost: 2, blurb: "只抬最亮的高光，中间调几乎不动" },
  { key: "normal", label: "普通", maxBoost: 4, blurb: "默认平衡，约两档高光" },
  { key: "bright", label: "明亮", maxBoost: 8, blurb: "更早开始抬，峰值更高" },
];

const MODE_FALLBACK = [
  { key: "highlight", label: "高光提亮", blurb: "只抬高光，中间调几乎不动" },
  { key: "global", label: "全局提亮", blurb: "整图同一增益，不看像素明暗" },
  { key: "subject", label: "主体提亮", blurb: "可框多个主体，分割模型抠出轮廓" },
];

const SEGMENTER_FALLBACK = [
  { key: "mobile", label: "MobileSAM", blurb: "约 43MB · CPU 最快" },
  { key: "sam2-tiny", label: "SAM 2.1 Tiny", blurb: "约 111MB · 轮廓更贴" },
  { key: "sam2-small", label: "SAM 2.1 Small", blurb: "约 136MB · 更稳一些" },
  { key: "sam2-base", label: "SAM 2.1 Base+", blurb: "当前方案 · 约 259MB · CPU 会慢" },
  { key: "sam2-large", label: "SAM 2.1 Large", blurb: "约 768MB · CPU 很慢，仅试用" },
];

const state = {
  files: [],
  presets: new Set(["bright"]),
  mode: "subject",
  samModel: "sam2-base",
  results: [],
  busy: false,
  lightbox: -1,
};

const $ = (id) => document.getElementById(id);
const fileInput = $("file");
const drop = $("drop");
const queue = $("queue");
const presetsEl = $("presets");
const modesEl = $("modes");
const gallery = $("gallery");
const empty = $("empty");
const statusEl = $("status");
const zipBtn = $("zip");
const clearBtn = $("clear");
const goBtn = $("go");
const goDock = $("go-dock");
const bar = $("bar");
const barFill = $("bar-fill");
const countEl = $("count");
const lightbox = $("lightbox");
const lightboxImg = $("lightbox-img");
const lightboxTitle = $("lightbox-title");
const lightboxMeta = $("lightbox-meta");
const lightboxBadge = $("lightbox-badge");
const lightboxToggle = $("lightbox-toggle");
const lightboxPrev = $("lightbox-prev");
const lightboxNext = $("lightbox-next");

function formatSize(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

function selectedPresets() {
  return PRESET_FALLBACK.map((item) => item.key).filter((key) => state.presets.has(key));
}

function setStatus(text) {
  statusEl.textContent = text || "";
}

function setProgress(done, total) {
  if (!total) {
    bar.hidden = true;
    barFill.style.width = "0%";
    return;
  }
  bar.hidden = false;
  barFill.style.width = `${Math.round((done / total) * 100)}%`;
}

function errorMessage(data, fallback) {
  const detail = data && data.detail;
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail) && detail[0]) {
    return detail[0].msg || fallback;
  }
  return fallback;
}

function isNetworkFailure(error) {
  const raw = String((error && error.message) || "");
  return !raw || /failed to fetch|networkerror|load failed|network request failed/i.test(raw);
}

function networkFailureHint() {
  if (state.samModel === "sam2-large") {
    return "SAM 2.1 Large 可能把内存打满导致服务中断。请改用 Tiny 或 Small，并重启 python -m highlight.serve";
  }
  if (String(state.samModel || "").startsWith("sam2-")) {
    return "分割请求失败，服务可能已中断。可改用更小的 SAM 2.1，并重启服务后再试";
  }
  return "请求失败，服务可能已中断，请重启后再试";
}

function subjectFailureMessage(error) {
  if (isNetworkFailure(error)) return networkFailureHint();
  return error.message;
}

async function readJson(response) {
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(errorMessage(data, "请求失败"));
  return data;
}

function renderPresets(list) {
  presetsEl.innerHTML = "";
  for (const preset of list) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "chip";
    button.dataset.key = preset.key;
    button.setAttribute("aria-pressed", state.presets.has(preset.key) ? "true" : "false");
    if (preset.blurb) button.title = preset.blurb;
    button.innerHTML = `<strong>${preset.label} · ${preset.maxBoost}×</strong>`;
    button.addEventListener("click", () => {
      if (state.presets.has(preset.key) && state.presets.size === 1) return;
      if (state.presets.has(preset.key)) state.presets.delete(preset.key);
      else state.presets.add(preset.key);
      button.setAttribute("aria-pressed", state.presets.has(preset.key) ? "true" : "false");
      syncCta();
    });
    presetsEl.appendChild(button);
  }
}

function renderModes(list) {
  modesEl.innerHTML = "";
  for (const item of list) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "chip";
    button.dataset.key = item.key;
    button.setAttribute("aria-pressed", state.mode === item.key ? "true" : "false");
    if (item.blurb) button.title = item.blurb;
    button.innerHTML = `<strong>${item.label}</strong>`;
    button.addEventListener("click", () => {
      state.mode = item.key;
      for (const node of modesEl.querySelectorAll(".chip")) {
        node.setAttribute("aria-pressed", node.dataset.key === state.mode ? "true" : "false");
      }
      syncSegmenterBlock();
      syncCta();
    });
    modesEl.appendChild(button);
  }
  syncSegmenterBlock();
}

function syncSegmenterBlock() {
  const block = $("segmenter-block");
  if (block) block.hidden = state.mode !== "subject";
}

function setSamModel(key) {
  state.samModel = key;
  const chips = $("segmenters");
  if (chips) {
    for (const node of chips.querySelectorAll(".chip")) {
      node.setAttribute("aria-pressed", node.dataset.key === key ? "true" : "false");
    }
  }
  const picker = $("subject-models");
  if (picker) {
    for (const node of picker.querySelectorAll(".tool")) {
      node.setAttribute("aria-pressed", node.dataset.key === key ? "true" : "false");
    }
  }
}

function renderSegmenters(list) {
  const chips = $("segmenters");
  const picker = $("subject-models");
  if (!chips && !picker) return;
  const items = list && list.length ? list : SEGMENTER_FALLBACK;
  if (chips) chips.innerHTML = "";
  if (picker) picker.innerHTML = "";
  for (const item of items) {
    if (chips) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "chip";
      button.dataset.key = item.key;
      button.setAttribute("aria-pressed", state.samModel === item.key ? "true" : "false");
      if (item.blurb) button.title = item.blurb;
      button.innerHTML = `<strong>${item.label}</strong>`;
      button.addEventListener("click", () => {
        setSamModel(item.key);
        if (!$("subject").hidden && selectionPayload()) {
          closeMask(subjectUi.mask);
          subjectUi.mask = null;
          syncSubjectOk();
          refreshSubjectMask();
        }
      });
      chips.appendChild(button);
    }
    if (picker) {
      const tool = document.createElement("button");
      tool.type = "button";
      tool.className = "tool";
      tool.dataset.key = item.key;
      tool.textContent = item.label.replace(/^SAM 2\.1\s+/, "");
      tool.setAttribute("aria-pressed", state.samModel === item.key ? "true" : "false");
      tool.addEventListener("click", () => {
        setSamModel(item.key);
        if (!$("subject").hidden && selectionPayload()) {
          closeMask(subjectUi.mask);
          subjectUi.mask = null;
          syncSubjectOk();
          refreshSubjectMask();
        }
      });
      picker.appendChild(tool);
    }
  }
  syncSegmenterBlock();
}

function appendSamModel(form) {
  if (state.samModel) form.append("sam_model", state.samModel);
}

function newJobId() {
  if (crypto.randomUUID) return crypto.randomUUID();
  return `job-${Date.now()}-${Math.random().toString(16).slice(2, 10)}`;
}

function renderQueue() {
  queue.hidden = state.files.length === 0;
  clearBtn.hidden = state.files.length === 0;
  queue.innerHTML = "";
  state.files.forEach((item, index) => {
    const li = document.createElement("li");
    const name = item.file.name || `照片 ${index + 1}`;
    li.innerHTML = `
      <img alt="" src="${item.url}">
      <p>${name}<small>${formatSize(item.file.size)}</small></p>
      <button type="button" aria-label="移除">✕</button>
    `;
    li.querySelector("button").addEventListener("click", () => {
      URL.revokeObjectURL(item.url);
      state.files.splice(index, 1);
      renderQueue();
    });
    queue.appendChild(li);
  });
  syncCta();
}

function syncCta() {
  const n = state.files.length;
  const p = selectedPresets().length;
  const ready = n > 0 && p > 0 && !state.busy;
  goBtn.disabled = !ready;
  goDock.disabled = !ready;
  countEl.textContent = state.results.length
    ? `${originalCount()} 张原图 · ${hdrCount()} 张 Ultra HDR`
    : "转换后会同时看到原图和 HDR";
}

function addFiles(fileList) {
  for (const file of fileList) {
    if (file.type && !file.type.startsWith("image/")) continue;
    state.files.push({ file, url: URL.createObjectURL(file) });
  }
  if (state.files.length > 24) {
    for (const extra of state.files.splice(24)) URL.revokeObjectURL(extra.url);
    setStatus("一次最多 24 张，已截取前 24 张");
  }
  renderQueue();
}

function isOriginal(item) {
  return Boolean(item) && item.kind === "original";
}

function hdrItems() {
  return state.results.filter((item) => !isOriginal(item));
}

function originalCount() {
  return state.results.filter(isOriginal).length;
}

function hdrCount() {
  return hdrItems().length;
}

function resultGroups() {
  const groups = [];
  const seen = new Map();
  state.results.forEach((item, index) => {
    const key = item.source || "image";
    if (!seen.has(key)) {
      const group = { source: key, entries: [] };
      seen.set(key, group);
      groups.push(group);
    }
    seen.get(key).entries.push({ item, index });
  });
  return groups;
}

function formatDuration(ms) {
  if (ms == null || Number.isNaN(Number(ms))) return null;
  const value = Number(ms);
  if (value < 10) return `${value.toFixed(1)} ms`;
  if (value < 1000) return `${Math.round(value)} ms`;
  return `${(value / 1000).toFixed(2)} s`;
}

function timingLine(timing) {
  if (!timing) return "";
  const parts = [];
  if (timing.modelLabel || timing.model) parts.push(timing.modelLabel || timing.model);
  const total = formatDuration(timing.totalMs);
  const subject = formatDuration(timing.subjectMs);
  const gainmap = formatDuration(timing.gainmapMs);
  if (total) parts.push(`整体 ${total}`);
  if (subject) parts.push(`主体 ${subject}`);
  if (gainmap) parts.push(`GainMap ${gainmap}`);
  return parts.join(" · ");
}

function mergeTiming(into, extra) {
  if (!extra) return into;
  const out = into
    ? { ...into }
    : { totalMs: 0, gainmapMs: 0, subjectMs: null };
  out.totalMs = (out.totalMs || 0) + (extra.totalMs || 0);
  out.gainmapMs = (out.gainmapMs || 0) + (extra.gainmapMs || 0);
  if (extra.subjectMs != null) {
    out.subjectMs = (out.subjectMs || 0) + extra.subjectMs;
  }
  if (extra.modelLabel) out.modelLabel = extra.modelLabel;
  if (extra.model) out.model = extra.model;
  return out;
}

function timingFromResponse(data) {
  if (data?.timing) return data.timing;
  let timing = null;
  for (const item of data?.items || []) {
    if (isOriginal(item)) timing = mergeTiming(timing, item.timing);
  }
  return timing;
}

function finishStatus(failed, timing) {
  const clock = timingLine(timing);
  const suffix = clock ? ` · ${clock}` : "";
  if (!state.results.length) setStatus("没有转换成功的图片");
  else if (failed) setStatus(`完成 ${hdrCount()} 张 HDR，失败 ${failed} 张${suffix}`);
  else setStatus(`完成 ${originalCount()} 张原图，${hdrCount()} 张 Ultra HDR${suffix}`);
}

function renderResults() {
  const has = state.results.length > 0;
  empty.hidden = has;
  zipBtn.hidden = hdrCount() === 0;
  gallery.innerHTML = "";
  resultGroups().forEach((group) => {
    const set = document.createElement("section");
    set.className = "set";
    const heading = document.createElement("h3");
    heading.textContent = group.source;
    set.appendChild(heading);
    const original = group.entries.find(({ item }) => isOriginal(item));
    const clock = timingLine(original?.item?.timing || group.entries[0]?.item?.timing);
    if (clock) {
      const timing = document.createElement("p");
      timing.className = "set-timing";
      timing.textContent = clock;
      set.appendChild(timing);
    }
    const grid = document.createElement("div");
    grid.className = "set-grid";
    group.entries.forEach(({ item, index }) => {
      grid.appendChild(renderCard(item, index));
    });
    set.appendChild(grid);
    gallery.appendChild(set);
  });
  syncCta();
}

function renderCard(item, index) {
  const original = isOriginal(item);
  const card = document.createElement("article");
  card.className = original ? "card is-original" : "card";
  card.style.animationDelay = `${Math.min(index, 10) * 45}ms`;
  const ratio =
    item.width && item.height ? ` style="aspect-ratio: ${item.width} / ${item.height}"` : "";
  card.innerHTML = `
    <div class="frame">
      <div class="badges">
        <span class="badge${original ? " is-original" : ""}">${original ? "原图" : "HDR"}</span>
        ${original ? "" : '<button type="button" class="badge gainmap-btn" data-gainmap>GainMap</button>'}
      </div>
      <img alt="${item.label}" src="${item.url}"${original ? ' class="is-sdr"' : ""}${ratio}>
    </div>
    <footer>
      <div class="meta">
        <b>${item.label}</b>
        <span>${formatSize(item.bytes)}${item.timing && !original && item.timing.gainmapMs != null ? ` · GainMap ${formatDuration(item.timing.gainmapMs)}` : ""}</span>
      </div>
      <div class="tools">
        ${original ? "" : '<button type="button" data-toggle>看 SDR</button>'}
        <button type="button" data-download>下载</button>
      </div>
    </footer>
  `;
  const img = card.querySelector("img");
  const badge = card.querySelector(".badge");
  img.addEventListener("load", () => {
    if (!img.style.aspectRatio && img.naturalWidth && img.naturalHeight) {
      img.style.aspectRatio = `${img.naturalWidth} / ${img.naturalHeight}`;
    }
  });
  img.addEventListener("click", () => openLightbox(index));
  const gainBtn = card.querySelector("[data-gainmap]");
  if (gainBtn) {
    gainBtn.addEventListener("click", (event) => {
      event.stopPropagation();
      openGainMap(item);
    });
  }
  const toggle = card.querySelector("[data-toggle]");
  if (toggle) {
    toggle.addEventListener("click", (event) => {
      const sdr = img.classList.toggle("is-sdr");
      event.currentTarget.textContent = sdr ? "看 HDR" : "看 SDR";
      badge.textContent = sdr ? "SDR" : "HDR";
      if (state.lightbox === index) paintLightbox(index);
    });
  }
  card.querySelector("[data-download]").addEventListener("click", () => downloadOne(item));
  return card;
}

function cardSdr(index) {
  return gallery.querySelectorAll(".card img")[index]?.classList.contains("is-sdr") || false;
}

function paintLightbox(index) {
  const item = state.results[index];
  if (!item) return;
  const original = isOriginal(item);
  const sdr = original || cardSdr(index);
  lightboxImg.src = item.url;
  lightboxImg.alt = item.label;
  lightboxImg.classList.toggle("is-sdr", sdr);
  lightboxTitle.textContent = item.label;
  lightboxMeta.textContent = `${item.source} · ${formatSize(item.bytes)} · ${index + 1}/${state.results.length}`;
  lightboxBadge.textContent = original ? "原图" : sdr ? "SDR" : "HDR";
  lightboxBadge.classList.toggle("is-original", original);
  lightboxToggle.hidden = original;
  lightboxToggle.textContent = sdr ? "看 HDR" : "看 SDR";
  lightboxPrev.hidden = state.results.length < 2;
  lightboxNext.hidden = state.results.length < 2;
  const gainBtn = $("lightbox-gainmap");
  gainBtn.hidden = original || !item.gainmap;
}

function openLightbox(index) {
  if (!state.results[index]) return;
  state.lightbox = index;
  paintLightbox(index);
  lightbox.hidden = false;
  document.body.classList.add("is-lightbox");
  $("lightbox-close").focus();
}

async function openGainMap(item) {
  if (!item || !window.GainMapView) return;
  try {
    await window.GainMapView.open(item);
  } catch (error) {
    setStatus(error.message || "无法预览 Gain Map");
  }
}

function closeLightbox() {
  state.lightbox = -1;
  lightbox.hidden = true;
  document.body.classList.remove("is-lightbox");
}

function stepLightbox(delta) {
  if (state.lightbox < 0 || state.results.length < 2) return;
  const next = (state.lightbox + delta + state.results.length) % state.results.length;
  state.lightbox = next;
  paintLightbox(next);
}

async function downloadOne(item) {
  try {
    const response = await fetch(item.download);
    if (!response.ok) throw new Error("下载失败");
    const blob = await response.blob();
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = item.filename || "highlight.jpg";
    document.body.appendChild(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 2500);
  } catch {
    window.open(item.download, "_blank", "noopener");
  }
}

async function convertForm(form) {
  const response = await fetch("/api/convert", { method: "POST", body: form });
  return readJson(response);
}

const MAX_SUBJECTS = 8;

const subjectUi = {
  resolver: null,
  file: null,
  url: null,
  tool: "rect",
  rect: null,
  seed: null,
  mask: null,
  parts: [],
  dragging: false,
  start: null,
  previewId: 0,
  progressTimer: null,
  progressJob: null,
  progressStarted: 0,
  progressPhase: "",
  phaseStarted: 0,
};

function stopSegmentMonitor() {
  if (subjectUi.progressTimer) {
    clearInterval(subjectUi.progressTimer);
    subjectUi.progressTimer = null;
  }
  subjectUi.progressJob = null;
}

function hideSegmentProgress() {
  stopSegmentMonitor();
  const panel = $("subject-progress");
  if (panel) panel.hidden = true;
  $("subject-sheet")?.classList.remove("is-segmenting");
}

function paintSegmentProgress(snap) {
  const panel = $("subject-progress");
  if (!panel) return;
  panel.hidden = false;
  $("subject-sheet")?.classList.add("is-segmenting");
  const elapsed = Math.max(0, (Date.now() - (subjectUi.progressStarted || Date.now())) / 1000);
  const phase = (snap && snap.phase) || "queued";
  if (phase !== subjectUi.progressPhase) {
    subjectUi.progressPhase = phase;
    subjectUi.phaseStarted = Date.now();
  }
  const server = Number((snap && snap.percent) || 4);
  const ceilings = {
    queued: 8,
    download: 28,
    extract: 34,
    load: 44,
    encode: 80,
    decode: 93,
    refine: 97,
    done: 100,
    error: 100,
  };
  const ceiling = ceilings[phase] ?? 90;
  const phaseElapsed = Math.max(0, (Date.now() - (subjectUi.phaseStarted || Date.now())) / 1000);
  let pct = server;
  if (phase !== "done" && phase !== "error" && phase !== "download") {
    pct = Math.min(ceiling, Math.max(server, server + phaseElapsed * 2.2));
  }
  if (phase !== "done" && phase !== "error") pct = Math.min(pct, 97);
  const label = (snap && snap.label) || "正在抠图，请稍候";
  const detail = (snap && snap.detail) || "CPU 推理时画面不会动，这是正常的";
  $("subject-progress-label").textContent = label;
  $("subject-progress-detail").textContent = detail;
  $("subject-progress-clock").textContent = `已用 ${elapsed.toFixed(1)} 秒`;
  const fill = $("subject-progress-fill");
  const barEl = $("subject-progress-bar");
  if (fill) fill.style.width = `${Math.round(pct)}%`;
  if (barEl) barEl.classList.toggle("is-wait", pct < 8 && phase === "queued");
  $("subject-hint").textContent = `${label} · 已用 ${elapsed.toFixed(1)} 秒`;
}

function startSegmentMonitor(jobId, { overlay = true, onTick } = {}) {
  stopSegmentMonitor();
  subjectUi.progressJob = jobId;
  subjectUi.progressStarted = Date.now();
  subjectUi.progressPhase = "queued";
  subjectUi.phaseStarted = Date.now();
  if (overlay) {
    paintSegmentProgress({
      phase: "queued",
      label: "正在准备抠图",
      percent: 4,
      detail: "CPU 推理时画面不会动，这是正常的",
    });
  }
  const tick = async () => {
    if (subjectUi.progressJob !== jobId) return;
    let snap = null;
    try {
      const response = await fetch(`/api/segment-progress?job=${encodeURIComponent(jobId)}`, {
        cache: "no-store",
      });
      if (response.ok) snap = await response.json();
    } catch {
      snap = null;
    }
    if (subjectUi.progressJob !== jobId) return;
    if (overlay) paintSegmentProgress(snap && snap.phase && snap.phase !== "idle" ? snap : {
      phase: subjectUi.progressPhase || "queued",
      label: $("subject-progress-label")?.textContent,
      percent: 6,
      detail: "CPU 推理时画面不会动，这是正常的",
    });
    if (onTick) onTick(snap, (Date.now() - subjectUi.progressStarted) / 1000);
  };
  tick();
  subjectUi.progressTimer = setInterval(tick, 280);
  return stopSegmentMonitor;
}

function normRect(a, b) {
  const x = Math.min(a.x, b.x);
  const y = Math.min(a.y, b.y);
  return { x, y, w: Math.abs(b.x - a.x), h: Math.abs(b.y - a.y) };
}

function closeMask(mask) {
  if (mask && typeof mask.close === "function") {
    try {
      mask.close();
    } catch {
      /* already closed */
    }
  }
}

function closeParts() {
  for (const part of subjectUi.parts) closeMask(part.mask);
  subjectUi.parts = [];
}

function formatRect(rect) {
  return `${rect.x},${rect.y},${rect.w},${rect.h}`;
}

function formatSeed(seed) {
  return `${seed.x},${seed.y}`;
}

function selectionPayload() {
  if (subjectUi.rect && subjectUi.rect.w >= 0.03 && subjectUi.rect.h >= 0.03) {
    return { rect: formatRect(subjectUi.rect) };
  }
  if (subjectUi.seed) {
    return { seed: formatSeed(subjectUi.seed) };
  }
  return null;
}

function currentReady() {
  return Boolean(selectionPayload() && subjectUi.mask);
}

function subjectCount() {
  return subjectUi.parts.length + (currentReady() ? 1 : 0);
}

function canAddSubject() {
  return currentReady() && subjectCount() < MAX_SUBJECTS;
}

function canConfirm() {
  return subjectCount() > 0;
}

function confirmPayload() {
  const items = subjectUi.parts.map((part) => ({
    rect: part.rect,
    seed: part.rect ? null : part.seed,
  }));
  if (currentReady()) {
    if (subjectUi.rect && subjectUi.rect.w >= 0.03 && subjectUi.rect.h >= 0.03) {
      items.push({ rect: subjectUi.rect, seed: null });
    } else if (subjectUi.seed) {
      items.push({ rect: null, seed: subjectUi.seed });
    }
  }
  if (!items.length) return null;
  const rects = items.filter((item) => item.rect).map((item) => formatRect(item.rect));
  const seeds = items.filter((item) => item.seed).map((item) => formatSeed(item.seed));
  const out = {};
  if (rects.length) out.rect = rects.join(";");
  if (seeds.length) out.seed = seeds.join(";");
  return out;
}

function idleSubjectHint() {
  if (subjectUi.tool === "wand") {
    return subjectUi.parts.length
      ? "点下一个主体内部。已框选的金色区域会保留。"
      : "点主体内部，分割模型会沿物体边缘选取。点 + 可以再加一个。";
  }
  return subjectUi.parts.length
    ? "再拖一个框。已框选的金色区域会保留。"
    : "拖一个大致包住主体的框。点 + 可以再加一个。";
}

function syncSubjectOk() {
  $("subject-ok").disabled = !canConfirm();
  const add = $("subject-add");
  if (add) add.disabled = !canAddSubject();
  const meta = $("subject-meta");
  if (meta && subjectUi.file) {
    const name = subjectUi.file.name || "照片";
    const n = subjectCount();
    meta.textContent = n ? `${name} · 已选 ${n} 个主体` : name;
  }
}

function setSubjectTool(tool) {
  subjectUi.tool = tool;
  $("tool-rect").setAttribute("aria-pressed", tool === "rect" ? "true" : "false");
  $("tool-wand").setAttribute("aria-pressed", tool === "wand" ? "true" : "false");
  $("subject-hint").textContent = idleSubjectHint();
  syncSubjectOk();
  drawSubjectOverlay();
}

function addSubject() {
  if (!canAddSubject()) {
    $("subject-hint").textContent = currentReady()
      ? `一次最多 ${MAX_SUBJECTS} 个主体`
      : "先框出当前主体，抠图完成后再点 +";
    return;
  }
  subjectUi.parts.push({
    rect: subjectUi.rect ? { ...subjectUi.rect } : null,
    seed: subjectUi.seed ? { ...subjectUi.seed } : null,
    mask: subjectUi.mask,
  });
  subjectUi.mask = null;
  subjectUi.rect = null;
  subjectUi.seed = null;
  $("subject-hint").textContent = idleSubjectHint();
  syncSubjectOk();
  drawSubjectOverlay();
}

function fitSubjectCanvas() {
  const img = $("subject-img");
  const canvas = $("subject-overlay");
  const width = img.clientWidth;
  const height = img.clientHeight;
  if (!width || !height) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.max(1, Math.round(width * dpr));
  canvas.height = Math.max(1, Math.round(height * dpr));
}

function canvasNorm(event) {
  const box = $("subject-overlay").getBoundingClientRect();
  const x = box.width ? (event.clientX - box.left) / box.width : 0;
  const y = box.height ? (event.clientY - box.top) / box.height : 0;
  return {
    x: Math.min(Math.max(x, 0), 1),
    y: Math.min(Math.max(y, 0), 1),
  };
}

function tintedMaskCanvas(mask, width, height) {
  const tmp = document.createElement("canvas");
  tmp.width = width;
  tmp.height = height;
  const tctx = tmp.getContext("2d");
  tctx.drawImage(mask, 0, 0, width, height);
  const imgData = tctx.getImageData(0, 0, width, height);
  const data = imgData.data;
  for (let i = 0; i < data.length; i += 4) {
    const alpha = data[i];
    data[i] = 231;
    data[i + 1] = 178;
    data[i + 2] = 69;
    data[i + 3] = Math.round(alpha * 0.42);
  }
  tctx.putImageData(imgData, 0, 0);
  return tmp;
}

function drawSubjectPrompt(ctx, width, height, rect, seed, { fill } = {}) {
  const stroke = Math.max(2, width / Math.max($("subject-overlay").clientWidth || width, 1));
  ctx.strokeStyle = "#ffd27a";
  ctx.lineWidth = stroke * 2;
  if (rect) {
    if (fill) {
      ctx.fillStyle = "rgba(231, 178, 69, 0.12)";
      ctx.fillRect(rect.x * width, rect.y * height, rect.w * width, rect.h * height);
    }
    ctx.strokeRect(rect.x * width, rect.y * height, rect.w * width, rect.h * height);
  }
  if (seed) {
    const x = seed.x * width;
    const y = seed.y * height;
    const radius = Math.max(7, stroke * 5);
    ctx.beginPath();
    ctx.arc(x, y, radius, 0, Math.PI * 2);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(x - radius * 1.7, y);
    ctx.lineTo(x + radius * 1.7, y);
    ctx.moveTo(x, y - radius * 1.7);
    ctx.lineTo(x, y + radius * 1.7);
    ctx.stroke();
  }
}

function drawSubjectOverlay() {
  const canvas = $("subject-overlay");
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const width = canvas.width;
  const height = canvas.height;
  ctx.clearRect(0, 0, width, height);
  const masks = [
    ...subjectUi.parts.map((part) => part.mask).filter(Boolean),
    subjectUi.mask,
  ].filter(Boolean);
  for (const mask of masks) {
    ctx.drawImage(tintedMaskCanvas(mask, width, height), 0, 0);
  }
  for (const part of subjectUi.parts) {
    drawSubjectPrompt(ctx, width, height, part.rect, part.seed, { fill: false });
  }
  drawSubjectPrompt(ctx, width, height, subjectUi.rect, subjectUi.seed, { fill: !subjectUi.mask });
}

async function refreshSubjectMask() {
  const payload = selectionPayload();
  if (!payload || !subjectUi.file) {
    closeMask(subjectUi.mask);
    subjectUi.mask = null;
    syncSubjectOk();
    drawSubjectOverlay();
    return;
  }
  const id = (subjectUi.previewId += 1);
  const job = newJobId();
  const form = new FormData();
  form.append("file", subjectUi.file);
  if (payload.rect) form.append("rect", payload.rect);
  if (payload.seed) form.append("seed", payload.seed);
  appendSamModel(form);
  form.append("job", job);
  startSegmentMonitor(job);
  try {
    const response = await fetch("/api/preview-mask", { method: "POST", body: form });
    if (!response.ok) {
      let message = "预览失败";
      try {
        const err = await response.json();
        if (err.detail) message = String(err.detail);
      } catch {
        /* keep default */
      }
      throw new Error(message);
    }
    const blob = await response.blob();
    if (id !== subjectUi.previewId) return;
    closeMask(subjectUi.mask);
    subjectUi.mask = await createImageBitmap(blob);
    if (id !== subjectUi.previewId) {
      closeMask(subjectUi.mask);
      subjectUi.mask = null;
      return;
    }
    drawSubjectOverlay();
    const model = decodeURIComponent(
      response.headers.get("X-Highlight-Model-Label") || response.headers.get("X-Highlight-Model") || ""
    );
    const clock = formatDuration(Number(response.headers.get("X-Highlight-Subject-Ms")));
    const detail = [model, clock].filter(Boolean).join(" · ");
    const more = canAddSubject() ? "点 + 可以再加一个主体。" : "不满意就再拖一次。";
    $("subject-hint").textContent = detail
      ? `${detail}。金色区域会被提亮。${more}`
      : `金色区域会被提亮。${more}`;
    syncSubjectOk();
  } catch (error) {
    if (id !== subjectUi.previewId) return;
    closeMask(subjectUi.mask);
    subjectUi.mask = null;
    $("subject-hint").textContent = subjectFailureMessage(error);
    syncSubjectOk();
    drawSubjectOverlay();
  } finally {
    if (id === subjectUi.previewId) hideSegmentProgress();
  }
}

function teardownSubjectPicker() {
  subjectUi.previewId += 1;
  hideSegmentProgress();
  if (subjectUi.url) URL.revokeObjectURL(subjectUi.url);
  subjectUi.url = null;
  subjectUi.file = null;
  closeMask(subjectUi.mask);
  subjectUi.mask = null;
  closeParts();
  subjectUi.rect = null;
  subjectUi.seed = null;
  subjectUi.dragging = false;
  subjectUi.start = null;
  $("subject").hidden = true;
  document.body.classList.remove("is-subject");
  $("subject-img").removeAttribute("src");
}

function finishSubject(result) {
  const resolve = subjectUi.resolver;
  subjectUi.resolver = null;
  teardownSubjectPicker();
  if (resolve) resolve(result);
}

function cancelSubject() {
  finishSubject(null);
}

function resetSubjectSelection() {
  subjectUi.previewId += 1;
  closeMask(subjectUi.mask);
  subjectUi.mask = null;
  closeParts();
  subjectUi.rect = null;
  subjectUi.seed = null;
  subjectUi.dragging = false;
  $("subject-hint").textContent = idleSubjectHint();
  hideSegmentProgress();
  syncSubjectOk();
  drawSubjectOverlay();
}

function openSubjectPicker(file, index, total) {
  return new Promise((resolve) => {
    if (subjectUi.resolver) finishSubject(null);
    subjectUi.resolver = resolve;
    subjectUi.file = file;
    subjectUi.url = URL.createObjectURL(file);
    closeMask(subjectUi.mask);
    subjectUi.mask = null;
    closeParts();
    subjectUi.rect = null;
    subjectUi.seed = null;
    subjectUi.dragging = false;
    $("subject-title").textContent = total > 1 ? `框选主体（${index + 1}/${total}）` : "框选主体";
    $("subject-meta").textContent = file.name || `照片 ${index + 1}`;
    setSubjectTool("rect");
    if (!$("subject-models")?.querySelector(".tool")) {
      renderSegmenters(SEGMENTER_FALLBACK);
    }
    $("subject-img").src = subjectUi.url;
    $("subject").hidden = false;
    document.body.classList.add("is-subject");
    syncSubjectOk();
    const img = $("subject-img");
    const ready = () => {
      fitSubjectCanvas();
      drawSubjectOverlay();
    };
    if (img.complete && img.naturalWidth) ready();
    else img.addEventListener("load", ready, { once: true });
  });
}

function discardDraftMask() {
  subjectUi.previewId += 1;
  hideSegmentProgress();
  closeMask(subjectUi.mask);
  subjectUi.mask = null;
}

function onSubjectPointerDown(event) {
  if (event.button != null && event.button !== 0) return;
  event.preventDefault();
  try {
    $("subject-overlay").setPointerCapture(event.pointerId);
  } catch {
    /* synthetic events and already-released pointers */
  }
  const point = canvasNorm(event);
  discardDraftMask();
  if (subjectUi.tool === "wand") {
    subjectUi.seed = point;
    subjectUi.rect = null;
    syncSubjectOk();
    drawSubjectOverlay();
    refreshSubjectMask();
    return;
  }
  subjectUi.dragging = true;
  subjectUi.start = point;
  subjectUi.seed = null;
  subjectUi.rect = { x: point.x, y: point.y, w: 0, h: 0 };
  drawSubjectOverlay();
}

function onSubjectPointerMove(event) {
  if (!subjectUi.dragging || !subjectUi.start) return;
  event.preventDefault();
  subjectUi.rect = normRect(subjectUi.start, canvasNorm(event));
  drawSubjectOverlay();
}

function onSubjectPointerUp(event) {
  if (subjectUi.tool === "wand" || !subjectUi.dragging) return;
  event.preventDefault();
  subjectUi.dragging = false;
  subjectUi.rect = normRect(subjectUi.start, canvasNorm(event));
  subjectUi.start = null;
  if (!subjectUi.rect || subjectUi.rect.w < 0.03 || subjectUi.rect.h < 0.03) {
    subjectUi.rect = null;
    $("subject-hint").textContent = "框太小，请再拖一次";
    syncSubjectOk();
    drawSubjectOverlay();
    return;
  }
  syncSubjectOk();
  refreshSubjectMask();
}

async function runSubjectQueue(files) {
  if (state.busy) return;
  const presets = selectedPresets();
  if (!presets.length) {
    setStatus("请至少选择一种亮度映射");
    return;
  }
  state.busy = true;
  state.results = [];
  renderResults();
  syncCta();
  let failed = 0;
  let timing = null;
  try {
    for (let index = 0; index < files.length; index += 1) {
      setStatus(`框选第 ${index + 1} / ${files.length} 张的主体`);
      const selection = await openSubjectPicker(files[index], index, files.length);
      if (!selection) {
        setStatus(index ? `已停止。完成 ${hdrCount()} 张 HDR` : "已取消主体选择");
        return;
      }
      setProgress(index, files.length);
      setStatus(`正在转换 ${index + 1} / ${files.length}`);
      const form = new FormData();
      form.append("files", files[index]);
      for (const preset of presets) form.append("presets", preset);
      form.append("mode", "subject");
      if (selection.rect) form.append("rect", selection.rect);
      if (selection.seed) form.append("seed", selection.seed);
      appendSamModel(form);
      const job = newJobId();
      form.append("job", job);
      const stop = startSegmentMonitor(job, {
        overlay: false,
        onTick(snap, elapsed) {
          const label = (snap && snap.label) || "正在转换";
          setStatus(`正在转换 ${index + 1} / ${files.length} · ${label} · 已用 ${elapsed.toFixed(1)} 秒`);
        },
      });
      try {
        const data = await convertForm(form);
        state.results.push(...(data.items || []));
        timing = mergeTiming(timing, timingFromResponse(data));
        renderResults();
      } catch (error) {
        failed += 1;
        setStatus(subjectFailureMessage(error) || "有一张转换失败");
      } finally {
        stop();
      }
    }
    setProgress(files.length, files.length);
    finishStatus(failed, timing);
  } finally {
    state.busy = false;
    syncCta();
    setTimeout(() => setProgress(0, 0), 700);
  }
}

async function runUpload() {
  if (state.busy) return;
  if (!state.files.length) {
    setStatus("请先上传图片");
    return;
  }
  if (state.mode === "subject") {
    await runSubjectQueue(state.files.map((item) => item.file));
    return;
  }
  const presets = selectedPresets();
  if (!presets.length) {
    setStatus("请至少选择一种亮度映射");
    return;
  }
  state.busy = true;
  state.results = [];
  renderResults();
  syncCta();
  const total = state.files.length;
  let failed = 0;
  let timing = null;
  try {
    for (let index = 0; index < state.files.length; index += 1) {
      setProgress(index, total);
      setStatus(`正在转换 ${index + 1} / ${total}`);
      const form = new FormData();
      form.append("files", state.files[index].file);
      for (const preset of presets) form.append("presets", preset);
      form.append("mode", state.mode);
      try {
        const data = await convertForm(form);
        state.results.push(...(data.items || []));
        timing = mergeTiming(timing, timingFromResponse(data));
        renderResults();
      } catch (error) {
        failed += 1;
        setStatus(error.message || "有一张转换失败");
      }
    }
    setProgress(total, total);
    finishStatus(failed, timing);
  } finally {
    state.busy = false;
    syncCta();
    setTimeout(() => setProgress(0, 0), 700);
  }
}

async function downloadZip() {
  if (!state.results.length) return;
  try {
    const response = await fetch("/api/zip", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ids: hdrItems().map((item) => item.id) }),
    });
    if (!response.ok) throw new Error("打包失败");
    const blob = await response.blob();
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "highlight-hdr.zip";
    document.body.appendChild(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 2500);
  } catch {
    setStatus("打包失败，请逐张下载");
  }
}

drop.addEventListener("dragover", (event) => {
  event.preventDefault();
  drop.classList.add("is-over");
});
drop.addEventListener("dragleave", () => drop.classList.remove("is-over"));
drop.addEventListener("drop", (event) => {
  event.preventDefault();
  drop.classList.remove("is-over");
  addFiles(event.dataTransfer.files);
});
fileInput.addEventListener("change", () => {
  addFiles(fileInput.files);
  fileInput.value = "";
});
clearBtn.addEventListener("click", () => {
  for (const item of state.files) URL.revokeObjectURL(item.url);
  state.files = [];
  renderQueue();
});
goBtn.addEventListener("click", runUpload);
goDock.addEventListener("click", runUpload);
zipBtn.addEventListener("click", downloadZip);
$("subject-close").addEventListener("click", cancelSubject);
$("subject-scrim").addEventListener("click", cancelSubject);
$("subject-reset").addEventListener("click", resetSubjectSelection);
$("subject-add").addEventListener("click", addSubject);
$("subject-ok").addEventListener("click", () => {
  const payload = confirmPayload();
  if (payload) finishSubject(payload);
});
$("tool-rect").addEventListener("click", () => setSubjectTool("rect"));
$("tool-wand").addEventListener("click", () => setSubjectTool("wand"));
const overlay = $("subject-overlay");
overlay.addEventListener("pointerdown", onSubjectPointerDown);
overlay.addEventListener("pointermove", onSubjectPointerMove);
overlay.addEventListener("pointerup", onSubjectPointerUp);
overlay.addEventListener("pointercancel", onSubjectPointerUp);
window.addEventListener("resize", () => {
  if ($("subject").hidden) return;
  fitSubjectCanvas();
  drawSubjectOverlay();
});
$("lightbox-close").addEventListener("click", closeLightbox);
$("lightbox-scrim").addEventListener("click", closeLightbox);
lightboxToggle.addEventListener("click", () => {
  const index = state.lightbox;
  const toggle = gallery.querySelectorAll(".card")[index]?.querySelector("[data-toggle]");
  if (toggle) toggle.click();
});
$("lightbox-download").addEventListener("click", () => {
  if (state.lightbox >= 0) downloadOne(state.results[state.lightbox]);
});
lightboxPrev.addEventListener("click", () => stepLightbox(-1));
lightboxNext.addEventListener("click", () => stepLightbox(1));
$("lightbox-gainmap").addEventListener("click", (event) => {
  event.stopPropagation();
  if (state.lightbox >= 0) openGainMap(state.results[state.lightbox]);
});
document.addEventListener("keydown", (event) => {
  if (!$("subject").hidden) {
    if (event.key === "Escape") {
      event.preventDefault();
      cancelSubject();
    }
    return;
  }
  if (event.key === "Escape" && document.body.classList.contains("is-gmap")) {
    window.GainMapView?.close();
    return;
  }
  if (state.lightbox < 0) return;
  if (event.key === "Escape") closeLightbox();
  if (event.key === "ArrowLeft") stepLightbox(-1);
  if (event.key === "ArrowRight") stepLightbox(1);
});

function queryHdrScreen() {
  if (typeof window.matchMedia !== "function") return false;
  try {
    return (
      window.matchMedia("(dynamic-range: high)").matches ||
      window.matchMedia("(video-dynamic-range: high)").matches
    );
  } catch {
    return false;
  }
}

function listenMedia(query, onChange) {
  if (typeof window.matchMedia !== "function") return;
  let media;
  try {
    media = window.matchMedia(query);
  } catch {
    return;
  }
  if (media.addEventListener) media.addEventListener("change", onChange);
  else if (media.addListener) media.addListener(onChange);
}

function renderHdrScreen() {
  const el = $("hdr-screen");
  if (!el) return;
  const supported = queryHdrScreen();
  el.classList.toggle("is-hdr", supported);
  el.classList.toggle("is-sdr", !supported);
  el.innerHTML = supported
    ? "<i aria-hidden=\"true\"></i><span><strong>当前屏幕支持 HDR</strong></span>"
    : "<i aria-hidden=\"true\"></i><span><strong>当前屏幕不支持 HDR</strong><em>如果屏幕支持HDR，请开启系统HDR功能</em></span>";
}

function watchHdrScreen() {
  renderHdrScreen();
  listenMedia("(dynamic-range: high)", renderHdrScreen);
  listenMedia("(video-dynamic-range: high)", renderHdrScreen);
}

watchHdrScreen();
renderPresets(PRESET_FALLBACK);
renderModes(MODE_FALLBACK);
renderSegmenters(SEGMENTER_FALLBACK);
syncCta();

(async () => {
  try {
    const data = await readJson(await fetch("/api/presets"));
    if (data.preset) state.presets = new Set([data.preset]);
    if (data.mode) state.mode = data.mode;
    if (data.segmenter) state.samModel = data.segmenter;
    renderPresets(data.presets || PRESET_FALLBACK);
    renderModes(data.modes || MODE_FALLBACK);
    renderSegmenters(data.segmenters || SEGMENTER_FALLBACK);
  } catch {
    /* fallback chips already on the page */
  }
  syncCta();
})();

function bindGlassPointer() {
  if (!window.matchMedia("(hover: hover) and (pointer: fine)").matches) return;
  const selector =
    ".deck, .stage, .drop, .chip, .go, .ghost, .card, .tool, .lightbox-sheet, .gmap-sheet, .subject-sheet, .brand h1, .lede";
  let pointerX = 0;
  let pointerY = 0;
  let frame = 0;
  const strength = 1.2;
  const apply = () => {
    frame = 0;
    document.querySelectorAll(selector).forEach((el) => {
      const box = el.getBoundingClientRect();
      el.style.setProperty("--mx", `${pointerX - box.left}px`);
      el.style.setProperty("--my", `${pointerY - box.top}px`);
      const dx = pointerX - (box.left + box.width / 2);
      const dy = pointerY - (box.top + box.height / 2);
      const len = Math.hypot(dx, dy) || 1;
      el.style.setProperty("--hx", `${((-dx / len) * strength).toFixed(3)}px`);
      el.style.setProperty("--hy", `${((-dy / len) * strength).toFixed(3)}px`);
    });
  };
  document.addEventListener(
    "pointermove",
    (event) => {
      pointerX = event.clientX;
      pointerY = event.clientY;
      if (!frame) frame = requestAnimationFrame(apply);
    },
    { passive: true }
  );
}

bindGlassPointer();
