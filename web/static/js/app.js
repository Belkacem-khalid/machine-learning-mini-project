// ThyroScan — UI logic: builds the dashboard from /api/meta, calls /api/predict, drives the 3D scene.
import { XrayScene } from "./scene.js";

const $ = (s) => document.querySelector(s);
const CLASS_LABEL = { negative: "Not hypothyroid", hypothyroid: "Hypothyroid" };
const CLASS_SUMMARY = {
  negative: "No sign of an underactive thyroid.",
  hypothyroid: "Pattern of an underactive thyroid.",
};
const CLASS_VAR = { negative: "--c-negative", hypothyroid: "--c-hypothyroid", idle: "--c-idle" };
// Where each lab value comes from: the camera flies there while you edit it.
const ORIGIN = {
  TSH: { organs: ["pituitary", "hypothalamus"], title: "Pituitary gland",
         text: "TSH is made here, under orders from the hypothalamus. It tells the thyroid how hard to work." },
  TT4: { organs: ["thyroid"], title: "Thyroid gland", text: "All T4 (thyroxine) is made here. It is the gland's main hormone." },
  T3:  { organs: ["thyroid"], title: "Thyroid gland", text: "About 20% of T3 is made here; the rest is converted from T4 in the liver, kidney and other tissues." },
  T4U: { organs: ["vessels"], title: "Blood", text: "T4 uptake measures the proteins (made by the liver) that carry T4 in the blood." },
  FTI: { organs: ["vessels", "thyroid"], title: "Thyroid + blood", text: "Free thyroxine index: T4 adjusted for its carriers, an estimate of the free, active T4." },
};
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;

const state = { meta: null, model: null, sex: "F", hormones: {}, flags: {}, last: null, busy: false };
const scene = new XrayScene($("#scene"));

// ---------------------------------------------------------------- helpers
const logPos = (v, min, max) => (Math.log(v) - Math.log(min)) / (Math.log(max) - Math.log(min));
const fromLogPos = (p, min, max) => Math.exp(Math.log(min) + p * (Math.log(max) - Math.log(min)));
const fmt = (v) => v == null ? "—" : String(parseFloat(v >= 100 ? v.toFixed(0) : v >= 10 ? v.toFixed(1) : v >= 1 ? v.toFixed(2) : v.toFixed(3)));
const color = (cls) => `var(${CLASS_VAR[cls] || CLASS_VAR.idle})`;
const el = (tag, attrs = {}, html = "") => Object.assign(document.createElement(tag), attrs, html ? { innerHTML: html } : {});
const pct = (h, v) => Math.min(100, Math.max(0, logPos(Math.max(v, h.min), h.min, h.max) * 100));

/** low / near / normal / high, with "near" = inside the range but within 10 % of a limit */
function statusOf(h, v) {
  if (v == null) return "missing";
  if (v < h.low) return "low";
  if (v > h.high) return "high";
  if (v < h.low * 1.1 || v > h.high * 0.9) return "near";
  return "normal";
}
function severity(h, v) {
  const st = statusOf(h, v);
  if (st === "missing") return "Not tested";
  if (st === "normal") return "Normal";
  if (st === "near") return "Near limit";
  const r = st === "high" ? Math.log10(v / h.high) : Math.log10(h.low / v);
  const word = r < 0.12 ? "Slightly" : r < 0.45 ? "Moderately" : "Highly";
  return `${word} ${st === "high" ? "elevated" : "low"}`;
}
function deltaChip(h, v) {
  const st = statusOf(h, v);
  if (st === "missing") return "Not tested";
  if (st === "high") return `+${fmt(v - h.high)} above`;
  if (st === "low") return `−${fmt(h.low - v)} below`;
  return st === "near" ? "Near limit" : "In range";
}
function confidenceWord(p) {
  if (p >= 0.9) return "High";
  if (p >= 0.7) return "Moderate";
  return "Low";
}

// ---------------------------------------------------------------- top bar
function buildModelBadge() {
  const m = state.meta.models[0];
  state.model = m.id;
  $("#modelSwitch").title = m.detail;
  $("#modelSwitch").innerHTML = `Model <b>${m.name}</b> · semi-supervised · F1 hypothyroid ${m.f1_hypo.toFixed(3)}`;
}

// ---------------------------------------------------------------- patient
function buildPatient() {
  $("#age").oninput = () => { markStale(); updatePatientLine(); };
  for (const b of $("#sex").children) {
    b.onclick = () => {
      state.sex = b.dataset.v || null;
      [...$("#sex").children].forEach((x) => x.setAttribute("aria-pressed", x === b));
      markStale(); updatePatientLine();
    };
  }
  $("#referral").innerHTML = state.meta.referral_sources
    .map((r) => `<option value="${r}">${r === "other" ? "Other" : r}</option>`).join("");
  $("#referral").onchange = markStale;
}
function updatePatientLine() {
  const sex = state.sex === "M" ? "Male" : state.sex === "F" ? "Female" : "Sex unknown";
  const res = state.last ? `${CLASS_LABEL[state.last.prediction]}` : "not analyzed";
  $("#patientLine").textContent = `${$("#age").value || "–"} y · ${sex} · ${res}`;
}

function buildFlags() {
  const box = $("#flags");
  for (const f of state.meta.flags) {
    state.flags[f.key] = false;
    const b = el("button", { textContent: f.label });
    b.dataset.key = f.key;
    b.setAttribute("aria-pressed", "false");
    b.onclick = () => {
      state.flags[f.key] = !state.flags[f.key];
      b.setAttribute("aria-pressed", state.flags[f.key]);
      markStale();
    };
    box.appendChild(b);
  }
}

function buildCases() {
  const box = $("#cases");
  for (const ex of state.meta.examples) {
    const p = ex.patient;
    const who = `${p.sex === "M" ? "M" : p.sex === "F" ? "F" : "?"}${p.age}`;
    const b = el("button", {}, `<span class="avatar" style="--truth:${color(ex.truth)}">${who}</span>
      <span><b>${ex.story}</b><small>TSH ${fmt(p.TSH)} · TT4 ${fmt(p.TT4)} · FTI ${fmt(p.FTI)}</small></span><span class="chev">›</span>`);
    b.title = `Doctor's label: ${CLASS_LABEL[ex.truth]}`;
    b.onclick = () => {
      loadPatient(p);
      [...box.children].forEach((x) => x.setAttribute("aria-current", x === b));
      analyze();
    };
    box.appendChild(b);
  }
}

// ---------------------------------------------------------------- lab cards
function buildHormones() {
  const box = $("#hormones");
  for (const h of state.meta.hormones) {
    state.hormones[h.key] = { value: h.default, measured: true };
    const lo = pct(h, h.low), hi = pct(h, h.high);
    const card = el("div", { className: "lab" }, `
      <div class="lab-top">
        <div class="lab-name" title="${h.full}">${h.label}<span>${h.full}</span></div>
        <button class="switch" role="switch" aria-checked="true" aria-label="${h.label} was measured" title="Measured"></button>
      </div>
      <div class="lab-value"><input type="number" step="any" min="0" aria-label="${h.label} value" /><em>${h.unit}</em></div>
      <span class="lab-chip"></span>
      <div class="chart">
        <div class="band" style="left:${lo}%;width:${hi - lo}%"></div>
        <div class="axis"></div>
        <div class="nbs"></div>
        <div class="marker"></div>
        <input type="range" min="0" max="1000" step="1" aria-label="${h.label} slider" />
      </div>
      <div class="lab-note"><span class="sev"></span><span>Ref ${h.low}–${h.high}</span></div>`);
    card.dataset.key = h.key;
    const slider = card.querySelector("input[type=range]");
    const num = card.querySelector("input[type=number]");
    const sw = card.querySelector(".switch");
    const marker = card.querySelector(".marker");

    const paint = () => {
      const s = state.hormones[h.key];
      const v = s.measured ? s.value : null;
      card.dataset.status = statusOf(h, v);
      card.querySelector(".lab-chip").textContent = deltaChip(h, v);
      card.querySelector(".sev").textContent = severity(h, v);
      marker.style.left = `${pct(h, s.value)}%`;
      pushLevels();
    };
    const sync = (v, from) => {
      v = Math.min(h.max, Math.max(h.min, v));
      state.hormones[h.key].value = v;
      if (from !== "slider") slider.value = Math.round(logPos(v, h.min, h.max) * 1000);
      if (from !== "num") num.value = fmt(v);
      paint();
    };
    const setMeasured = (on) => {
      state.hormones[h.key].measured = on;
      sw.setAttribute("aria-checked", on);
      card.classList.toggle("off", !on);
      num.placeholder = on ? "" : "—";
      num.value = on ? fmt(state.hormones[h.key].value) : "";
      paint();
    };
    slider.oninput = () => { sync(fromLogPos(slider.value / 1000, h.min, h.max), "slider"); markStale(); };
    num.oninput = () => {
      const v = parseFloat(num.value);
      if (isNaN(v)) return;
      if (!state.hormones[h.key].measured) setMeasured(true);
      sync(v, "num"); markStale();
    };
    num.onblur = () => { if (state.hormones[h.key].measured) num.value = fmt(state.hormones[h.key].value); };
    sw.onclick = () => { setMeasured(!state.hormones[h.key].measured); markStale(); };
    const show = () => showOrigin(h.key);
    card.addEventListener("focusin", show);
    card.addEventListener("input", show);
    card.addEventListener("pointerdown", show);
    card._load = (v) => { if (v != null) sync(v); setMeasured(v != null); };
    card._neighbors = (list) => {
      card.querySelector(".nbs").innerHTML = list.map((n, i) => {
        const y = 22 + ((i * 37) % 56);  // spread vertically so dots don't overlap
        if (n[h.key] == null) return "";   // this neighbor never had the test
        return `<i class="nb" style="left:${pct(h, Math.max(n[h.key], h.min))}%;top:${y}%;background:${color(n.label)}"></i>`;
      }).join("");
    };
    sync(h.default);
    box.appendChild(card);
  }
  box.appendChild(el("div", { className: "lab status-tile", id: "statusTile" }));
  renderStatusTile(null);
}

/** 6th grid slot: the verdict at a glance, in the same card language as the labs. */
function renderStatusTile(r) {
  const t = $("#statusTile");
  t.dataset.status = !r ? "missing" : r.prediction === "hypothyroid" ? "high" : "normal";
  t.innerHTML = `
    <div class="lab-top"><div class="lab-name">Thyroid status<span>model verdict</span></div></div>
    <div class="lab-value"><span class="num-big">${r ? (r.confidence * 100).toFixed(0) : "—"}</span><em>${r ? "% confidence" : ""}</em></div>
    <span class="lab-chip">${r ? CLASS_LABEL[r.prediction] : "Not analyzed"}</span>
    <div class="mini-strip">${(r ? r.neighbors : Array(10).fill(null)).map((n) =>
      `<i style="background:${n ? color(n.label) : "var(--card-3)"}"></i>`).join("")}</div>
    <div class="lab-note"><span>${r ? `${r.neighbors_agree}/10 similar patients agree` : "Press Analyze"}</span></div>`;
}

/** Hormone release in the zoomed 3D view follows the lab values being edited. */
function pushLevels() {
  const lv = {};
  for (const k of ["TSH", "TT4", "T3"]) lv[k] = state.hormones[k]?.measured ? state.hormones[k].value : null;
  const f = scene.setLevels(lv);
  for (const row of document.querySelectorAll("#flowKey [data-h]")) {
    const k = row.dataset.h, h = state.meta?.hormones.find((x) => x.key === k), b = row.querySelector("b");
    if (!h) continue;
    const v = lv[k];
    b.dataset.s = statusOf(h, v);
    b.textContent = v == null ? "not tested" : `${f[k] >= 10 ? f[k].toFixed(0) : f[k] >= 1 ? f[k].toFixed(1) : f[k].toFixed(2)}× normal`;
    b.title = v == null ? "" : `${h.label} ${fmt(v)} — ${severity(h, v).toLowerCase()}`;
  }
}

function loadPatient(p) {
  $("#age").value = p.age;
  state.sex = p.sex;
  [...$("#sex").children].forEach((x) => x.setAttribute("aria-pressed", (x.dataset.v || null) === p.sex));
  $("#referral").value = p.referral_source;
  for (const card of $("#hormones").children) card._load?.(p[card.dataset.key]);
  for (const b of $("#flags").children) {
    state.flags[b.dataset.key] = !!p.flags[b.dataset.key];
    b.setAttribute("aria-pressed", state.flags[b.dataset.key]);
  }
  updatePatientLine();
}

function collectPatient() {
  const age = Math.min(100, Math.max(1, parseInt($("#age").value, 10) || 45));
  const p = { age, sex: state.sex, referral_source: $("#referral").value, flags: { ...state.flags } };
  for (const [k, h] of Object.entries(state.hormones)) p[k] = h.measured ? h.value : null;
  return p;
}

function markStale() {
  if (!state.last || state.busy) return;
  $("#staleBtn")?.classList.add("show");
}

// ---------------------------------------------------------------- result
function renderResult(r) {
  document.documentElement.style.setProperty("--result", color(r.prediction));
  const model = state.meta.models.find((m) => m.id === r.model) || state.meta.models[0];
  const hypo = r.probabilities.hypothyroid * 100, neg = r.probabilities.negative * 100;
  const nb = r.neighbors;
  const risk = r.prediction === "hypothyroid" ? `<span class="chip bad">High risk</span>` : `<span class="chip ok">Low risk</span>`;

  $("#result").innerHTML = `
    <div class="card-head"><h2>Result</h2><button class="stale" id="staleBtn">Inputs changed · Re-analyze</button></div>
    <div class="res-top"><div class="res-diag"><i></i>${CLASS_LABEL[r.prediction]}</div>${risk}</div>
    <p class="res-summary">${CLASS_SUMMARY[r.prediction]}</p>
    <div class="res-grid">
      <div class="tile"><small>Model confidence</small><div class="big">${(r.confidence * 100).toFixed(0)}<em>%</em></div>
        <span class="chip ${r.confidence >= 0.9 ? "info" : "warn"}">${confidenceWord(r.confidence)}</span></div>
      <div class="tile"><small>Similar patients agree</small><div class="big">${r.neighbors_agree}<em>/ ${nb.length}</em></div>
        <span class="chip">nearest in training set</span></div>
    </div>
    <div class="split"><i style="width:${hypo}%;background:var(--c-hypothyroid)"></i><i style="width:${neg}%;background:var(--c-negative)"></i></div>
    <div class="split-legend"><span>Hypothyroid ${hypo.toFixed(1)}%</span><span>Not hypothyroid ${neg.toFixed(1)}%</span></div>
    <div class="why">
      <h3>Why this result</h3>
      <p>Self-training: a random forest learned from the labeled patients, then labeled the confident unlabeled ones itself and retrained. The 10 closest training patients:</p>
      <div class="nb-strip">${nb.map((n) => `<span style="--c:${color(n.label)}" title="${n.sex ?? "?"} ${n.age ?? ""} · TSH ${fmt(n.TSH)} · ${CLASS_LABEL[n.label]}"></span>`).join("")}</div>
      <table class="nb-table"><tr><th>Patient</th><th>TSH</th><th>TT4</th><th>FTI</th><th>Label</th></tr>
        ${nb.slice(0, 4).map((n) => `<tr><td><i style="background:${color(n.label)}"></i>${n.sex ?? "?"} ${n.age ?? ""}</td>
          <td>${fmt(n.TSH)}</td><td>${fmt(n.TT4)}</td><td>${fmt(n.FTI)}</td><td>${CLASS_LABEL[n.label]}</td></tr>`).join("")}
      </table>
    </div>
    <div class="model-note">
      <p>${model.detail}.</p>
      <p>Test set: hypothyroid F1 ${model.f1_hypo.toFixed(3)} (recall ${model.recall_hypo.toFixed(2)}, precision ${model.precision_hypo.toFixed(2)}) · balanced accuracy ${model.balanced_accuracy.toFixed(3)}. Not a diagnosis.</p>
    </div>`;
  $("#staleBtn").onclick = analyze;
  for (const card of $("#hormones").children) card._neighbors?.(nb);
  renderStatusTile(r);

  // floating card next to the gland
  const rows = state.meta.hormones
    .filter((h) => r.levels[h.key].value != null && r.levels[h.key].status !== "normal")
    .slice(0, 3)
    .map((h) => `<dt>${h.label}</dt><dd>${severity(h, r.levels[h.key].value)}</dd>`).join("");
  setAnno("Thyroid", `<span class="chip ${r.prediction === "hypothyroid" ? "bad" : "ok"}">${CLASS_LABEL[r.prediction]}</span>`,
    `<dl>${rows || "<dt>Lab values</dt><dd>All in range</dd>"}<dt>Confidence</dt><dd>${(r.confidence * 100).toFixed(0)}%</dd></dl>`);
  updatePatientLine();
}

// ---------------------------------------------------------------- floating annotation / organ focus
let annoDefault = null, originTimer = null, originKey = null;
function writeAnno({ title, chip, body }) {
  $("#annoTitle").textContent = title;
  $("#annoChip").outerHTML = chip.replace("<span ", '<span id="annoChip" ');
  $("#annoBody").innerHTML = body;
}
function setAnno(title, chip, body) {
  annoDefault = { title, chip, body };
  if (!originKey) writeAnno(annoDefault);
}
function showOrigin(key) {
  const o = ORIGIN[key];
  if (!o || state.busy) return;
  clearTimeout(originTimer);
  originTimer = setTimeout(hideOrigin, 4500);
  if (originKey === key) return;
  originKey = key;
  scene.focusOrgan(o.organs);
  setViewPill(key === "TSH" ? "pituitary" : null);
  writeAnno({ title: o.title, chip: `<span class="chip info">${key} source</span>`, body: `<p>${o.text}</p>` });
}
function hideOrigin() {
  clearTimeout(originTimer);
  if (!originKey) return;
  originKey = null;
  scene.unfocus();
  setViewPill(state.last ? "thyroid" : "front");
  if (annoDefault) writeAnno(annoDefault);
}

// ---------------------------------------------------------------- camera controls
function setViewPill(v) {
  for (const b of $("#views").children) b.setAttribute("aria-pressed", b.dataset.view === v);
}
function buildViewControls() {
  for (const b of $("#views").children) {
    b.onclick = () => { hideOrigin(); scene.setView(b.dataset.view); setViewPill(b.dataset.view); };
  }
  $("#zoomIn").onclick = () => scene.zoomBy(0.8);
  $("#zoomOut").onclick = () => scene.zoomBy(1.25);
  $("#zoomReset").onclick = () => { hideOrigin(); scene.setView("front"); setViewPill("front"); };
}

// ---------------------------------------------------------------- analyze
async function analyze() {
  if (state.busy) return;
  state.busy = true;
  $("#scanBtn").disabled = true;
  $("#scanBtn").firstChild.textContent = "Analyzing… ";
  $("#viewer").classList.add("scanning");
  hideOrigin();
  setAnno("Thyroid", `<span class="chip info">Scanning</span>`, `<p>Building the patient graph…</p>`);

  const req = fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model: state.model, patient: collectPatient() }),
  }).then(async (res) => {
    if (!res.ok) throw new Error((await res.json()).detail || res.statusText);
    return res.json();
  });

  try {
    const [r] = await Promise.all([req, scene.runScan(reducedMotion ? 250 : 1400)]);
    state.last = r;
    scene.setState(r.prediction, r.confidence);
    setViewPill("thyroid");
    renderResult(r);
  } catch (e) {
    scene.setState("idle");
    setAnno("Thyroid", `<span class="chip bad">Error</span>`, `<p>Couldn't analyze this patient.</p>`);
    $("#result").innerHTML = `<div class="card-head"><h2>Result</h2></div><p class="muted">Couldn't analyze: ${e.message}</p>`;
  } finally {
    state.busy = false;
    $("#scanBtn").disabled = false;
    $("#scanBtn").firstChild.textContent = "Analyze ";
    $("#viewer").classList.remove("scanning");
  }
}

// annotation follows the focused organ; progress bar follows the scan
scene.onFrame = () => {
  const p = scene.thyroidScreen();
  const w = $("#viewer").clientWidth, hgt = $("#viewer").clientHeight;
  const a = $("#annotation");
  const aw = a.offsetWidth || 236, ah = a.offsetHeight || 120;
  let ax = p.x + 90, ay = p.y - ah - 30;
  if (ax + aw > w - 16) ax = p.x - aw - 90;          // flip to the left if no room on the right
  ax = Math.max(16, Math.min(ax, w - aw - 16));
  ay = Math.max(110, Math.min(ay, hgt - ah - 90));
  const ex = ax > p.x ? ax : ax + aw, ey = ay + ah / 2;
  $("#annoPath").setAttribute("points", `${p.x},${p.y} ${(p.x + ex) / 2},${ey} ${ex},${ey}`);
  $("#annoDot").setAttribute("cx", p.x);
  $("#annoDot").setAttribute("cy", p.y);
  a.style.transform = `translate(${ax}px, ${ay}px)`;
  $("#flowKey").classList.toggle("show", scene.detail > 0.5);
  if (scene.scan) $("#progress").style.width = `${(scene.scanProgress || 0) * 100}%`;
};

// ---------------------------------------------------------------- boot
async function boot() {
  $("#scanBtn").onclick = analyze;
  document.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !["SELECT", "BUTTON"].includes(document.activeElement.tagName)) {
      document.activeElement.blur?.();
      analyze();
    }
  });
  buildViewControls();
  try {
    state.meta = await (await fetch("/api/meta")).json();
  } catch {
    $("#result").innerHTML = `<div class="card-head"><h2>Result</h2></div><p class="muted">Can't reach the model server. Start it with <code>python -m uvicorn web.server:app</code> and reload.</p>`;
    return;
  }
  buildModelBadge();
  buildCases();
  buildPatient();
  buildHormones();
  buildFlags();
  updatePatientLine();
}
boot();
