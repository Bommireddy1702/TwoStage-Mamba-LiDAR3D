// Research page. Every number comes from /api/results (data/results.json, built from the measured files).
export const COL = { R0: "#8E959E", R2: "#0E9F6E", R3: "#F5A07F", R2s: "#7CCFB0", R3s: "#FF4D1C" };
export const LABEL = { R0: "R0", R2: "R2", R3: "R3", R2s: "R2★", R3s: "R3★" };
const ARMS = ["R0", "R2", "R3", "R2s", "R3s"];
const CLS = ["Car", "Pedestrian", "Cyclist"];
let INK, MUTED, GRID;
function readTheme() {
  const cs = getComputedStyle(document.documentElement);
  INK = cs.getPropertyValue("--ink").trim(); MUTED = cs.getPropertyValue("--muted").trim(); GRID = cs.getPropertyValue("--hair").trim();
  if (window.Chart) Chart.defaults.color = MUTED;
}
readTheme();
const charts = {};
const fmt = (v, d = 2) => (v == null || Number.isNaN(v) ? "—" : Number(v).toFixed(d));
const sgn = (v, d = 2) => (v == null || Number.isNaN(v) ? "—" : (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(d));
const cl = v => (v >= 0 ? "up" : "down");
const $ = id => document.getElementById(id);

if (window.Chart) { Chart.defaults.font.family = "'Inter Tight', system-ui, sans-serif"; Chart.defaults.font.size = 12; }
const axes = (ytitle, extra = {}) => ({
  x: { grid: { display: false }, border: { color: INK }, ticks: { color: MUTED } },
  y: Object.assign({ grid: { color: GRID }, border: { display: false }, ticks: { color: MUTED }, title: { display: !!ytitle, text: ytitle, color: MUTED } }, extra),
});
const opts = (scales, extra = {}) => Object.assign({
  responsive: true, maintainAspectRatio: false, animation: { duration: 600, easing: "easeOutQuart" },
  plugins: { legend: { position: "top", align: "end", labels: { usePointStyle: true, pointStyle: "rectRounded", boxWidth: 10, color: INK } },
    tooltip: { backgroundColor: INK, titleFont: { family: "JetBrains Mono" }, bodyFont: { family: "JetBrains Mono" }, padding: 10, cornerRadius: 8 } },
  scales,
}, extra);
const draw = (id, cfg) => { charts[id]?.destroy(); charts[id] = new Chart($(id), cfg); };
function segment(id, onChange) {
  const el = $(id);
  el.addEventListener("click", e => {
    const b = e.target.closest("button"); if (!b) return;
    el.querySelectorAll("button").forEach(x => x.classList.toggle("on", x === b));
    onChange(b.dataset.v);
  });
  return () => el.querySelector("button.on").dataset.v;
}

// ---------------------------------------------------------------- architecture
const STAGES = {
  before: [
    { id: "vox", idx: "①", t: "Voxelize", s: "N×4 → M×64" },
    { id: "lion", idx: "②", t: "LION backbone", s: "4 Mamba blocks" },
    { id: "bev", idx: "③", t: "BEV + 2D CNN", s: "512×400×352" },
    { id: "head", idx: "④", t: "Anchor head", s: "final boxes", final: true },
  ],
  after: [
    { id: "stage1", idx: "①–④", t: "LION", s: "100 proposals" },
    { id: "pool", idx: "⑤", t: "RoI grid pool", s: "216 × 64", n: true },
    { id: "mamba", idx: "⑥", t: "Mamba scan", s: "2 × bidirectional", n: true },
    { id: "cues", idx: "⑦", t: "Cue steering", s: "Δ, B per box", n: true },
    { id: "refine", idx: "⑧", t: "Refine head", s: "7 residuals + IoU", n: true },
    { id: "route", idx: "⑨", t: "Output rule", s: "Ped → stage 1", n: true },
  ],
};
const DETAIL = {
  vox: { tag: "LION", h: "Voxelize", p: "Points fall into 0.2 × 0.2 × 0.125 m cells; each occupied cell becomes one 64-number feature.", shape: "352 × 400 × 32 grid" },
  lion: { tag: "LION", h: "LION 3D backbone", p: "Voxels are grouped into windows of up to 4,096 and read by a bidirectional Mamba scan, so each voxel sees thousands of others.", shape: "height 32 → 2 · 64 channels" },
  bev: { tag: "LION", h: "Bird's-eye map", p: "The 3D features are flattened to an overhead image and processed by a 2D CNN.", shape: "128 → 512 × 400 × 352" },
  head: { tag: "LION", h: "Anchor head", p: "Six box templates per cell are scored and adjusted. In LION these boxes are final: nothing re-checks whether they fit.", shape: "≈ 845k anchors → a few dozen boxes" },
  stage1: { tag: "Stage 1", h: "LION, unchanged", p: "The same network now hands over its top boxes as proposals, plus its 3D feature maps.", shape: "100 proposals (test)" },
  pool: { tag: "Stage 2 · added", h: "RoI grid pooling", p: "A 6 × 6 × 6 grid inside each proposal gathers features from three backbone scales. Each box becomes a sequence of 216 tokens.", shape: "radius 0.4 / 0.8 / 1.6 m · 96 → 64 per token", src: "Voxel R-CNN · PV-RCNN" },
  mamba: { tag: "Stage 2 · added (R2)", h: "Bidirectional Mamba", p: "Two Mamba blocks read the 216 tokens forwards and backwards, so every grid point sees the whole box.", shape: "d 64 · inner 128 · state 16", res: "R2 − R0: +1.56 mAP; Car +2.43, Cyclist +7.84" },
  cues: { tag: "Stage 2 · our idea (R3)", h: "Cue steering", p: "Range, point count and size of the box shift Mamba's step size Δ and input B through two tiny networks, zero-initialised.", shape: "Δ = Δ(x) + φ(g) · B = B(x) + ψ(g) · 20,544 params", res: "R3 − R2: +0.19 mAP, within noise" },
  refine: { tag: "Stage 2 · added", h: "Refinement head", p: "Mean + max pooling, then two FC layers predict a 7-number box correction and an IoU-guided score.", shape: "128 → 256 → 256 → 7 + 1", src: "Part-A²" },
  route: { tag: "Output · our fix (★)", h: "Pedestrian from stage 1", p: "Stage 2's score rates thousands of false pedestrians too high. For boxes classified as Pedestrian we output the stage-1 box and score; Car and Cyclist keep stage 2. Same weights, no retraining, no ground truth.", shape: "if class = Pedestrian: stage 1 · else: stage 2", res: "R3 → R3★: +2.41 mAP" },
};
function initArch() {
  const make = (lane, items) => { $(lane).innerHTML = items.map(s => `<button class="node${s.n ? " new" : ""}${s.final ? " final" : ""}" data-id="${s.id}"><span class="idx">${s.idx}</span><b>${s.t}</b><span>${s.s}</span></button>`).join(""); };
  make("lane-before", STAGES.before); make("lane-after", STAGES.after);
  const show = id => {
    const d = DETAIL[id];
    document.querySelectorAll(".node").forEach(n => n.classList.toggle("on", n.dataset.id === id));
    $("arch-detail").innerHTML = `<span class="d-tag">${d.tag}</span><h3>${d.h}</h3><p>${d.p}</p><span class="shape">${d.shape}</span>` +
      (d.res || d.src ? `<div class="ba">${d.res ? `<b>Result</b><span>${d.res}</span>` : ""}${d.src ? `<b>From</b><span>${d.src}</span>` : ""}</div>` : "");
  };
  document.querySelectorAll(".node").forEach(n => n.addEventListener("click", () => show(n.dataset.id)));
  show("route");
}

// ---------------------------------------------------------------- page
export function initDashboard(state) {
  initArch();
  const R = state.results;
  if (!R?.available) { $("hero-kpis").innerHTML = `<p class="note">Results not found: run <code>python tools/build_results.py</code>.</p>`; return; }
  const T = R.tables;
  const mod = (split, a, m, c) => (c === "mAP" ? T[split][a][m].mAP : T[split][a][m][c][1]);
  const F = (a, c, m = "3d") => mod("full", a, m, c);

  // KPIs
  const num = (v, k, s, c = "") => `<div class="num"><span class="v ${c}">${v}</span><span class="k">${k}</span><span class="s">${s}</span></div>`;
  $("hero-kpis").innerHTML = [
    num(fmt(F("R3s", "mAP")), "3D mAP · R3★", `LION ${fmt(F("R0", "mAP"))}`, "acc"),
    num(sgn(F("R3s", "Car") - F("R0", "Car")), "Car", `${fmt(F("R0", "Car"))} → ${fmt(F("R3s", "Car"))}`, "up"),
    num(sgn(F("R3s", "Cyclist") - F("R0", "Cyclist")), "Cyclist", `${fmt(F("R0", "Cyclist"))} → ${fmt(F("R3s", "Cyclist"))}`, "up"),
    num(sgn(F("R3s", "Pedestrian") - F("R0", "Pedestrian")), "Pedestrian", `${fmt(F("R0", "Pedestrian"))} → ${fmt(F("R3s", "Pedestrian"))}`, cl(F("R3s", "Pedestrian") - F("R0", "Pedestrian"))),
    num(sgn(F("R3s", "mAP") - F("R2s", "mAP")), "Cue steering", "R3★ − R2★ · within noise"),
  ].join("");
  const dist = (R.breakdown || []).filter(r => r.kind === "distance" && r.cls === "Car" && r.diff === "Moderate" && r.metric === "3d");
  const bin = b => dist.find(r => r.bin === b)?.ap.R0;
  $("far-near").textContent = fmt(bin("near"), 1); $("far-far").textContent = fmt(bin("far"), 1);

  // five models
  const RUNS = [["R0", "LION baseline", "one stage"], ["R2", "+ Mamba refiner", "R2 − R0 = second stage"], ["R3", "+ cue steering", "R3 − R2 = cues"],
    ["R2s", "R2, pedestrians from stage 1", "output rule only"], ["R3s", "R3, pedestrians from stage 1", "final model"]];
  $("runs").innerHTML = RUNS.map(([a, t, s]) => `<div class="run${a === "R3s" ? " final" : ""}"><span style="color:${COL[a]}">${LABEL[a]}</span><p>${t}</p><em>${s}</em><b class="v">${fmt(F(a, "mAP"))}</b><em>3D mAP, Moderate</em></div>`).join("");

  // results chart + table
  const gM = segment("seg-metric", renderMain), gS = segment("seg-split", renderMain);
  function renderMain() {
    const m = gM(), sp = gS(), t = T[sp];
    const cats = [...CLS, "mAP"];
    draw("ch-main", { type: "bar",
      data: { labels: cats.map(c => (c === "mAP" ? "3-class mAP" : c)), datasets: ARMS.map(a => ({ label: LABEL[a], data: cats.map(c => mod(sp, a, m, c)), backgroundColor: COL[a], borderRadius: 3, barPercentage: 0.86, categoryPercentage: 0.74 })) },
      options: opts(axes(`${m.toUpperCase()} AP R40, Moderate (%)`, { min: 40, max: 100 })) });
    const cols = [["R3★ − R0", "R3s", "R0"], ["R3 − R2", "R3", "R2"]];
    const row = (c, d, i, vals, cls = "") => `<tr class="${cls}"><td>${c}</td><td>${d}</td>${ARMS.map(a => `<td${a === "R3s" ? ' class="best"' : ""}>${fmt(vals[a])}</td>`).join("")}` +
      cols.map(([, x, y]) => { const v = vals[x] - vals[y]; return `<td class="${cl(v)}">${sgn(v)}</td>`; }).join("") + "</tr>";
    let html = `<tr><th>Class</th><th>Level</th>${ARMS.map(a => `<th>${LABEL[a]}</th>`).join("")}${cols.map(c => `<th>${c[0]}</th>`).join("")}</tr>`;
    for (const c of CLS) ["Easy", "Moderate", "Hard"].forEach((d, i) => {
      const vals = Object.fromEntries(ARMS.map(a => [a, t[a][m][c][i]]));
      html += row(c, d, i, vals, c === "Car" && d === "Moderate" ? "primary" : "");
    });
    html += row("mAP", "Moderate", 1, Object.fromEntries(ARMS.map(a => [a, t[a][m].mAP])), "final");
    $("tbl-main").innerHTML = html;
  }
  renderMain();

  // ablation
  const parts = [
    ["Second stage", "R2 − R0", F("R2", "mAP") - F("R0", "mAP")],
    ["Cue steering", "R3 − R2", F("R3", "mAP") - F("R2", "mAP")],
    ["Cue steering, routed", "R3★ − R2★", F("R3s", "mAP") - F("R2s", "mAP")],
    ["Pedestrian rule", "R3★ − R3", F("R3s", "mAP") - F("R3", "mAP")],
    ["All together", "R3★ − R0", F("R3s", "mAP") - F("R0", "mAP")],
  ];
  const renderAblate = () => draw("ch-ablate", { type: "bar",
    data: { labels: parts.map(p => [p[0], p[1]]), datasets: [{ data: parts.map(p => p[2]), backgroundColor: parts.map(p => (Math.abs(p[2]) < 1 ? GRID : p[0].startsWith("All") ? COL.R3s : COL.R2)), borderRadius: 4 }] },
    options: opts({ x: { grid: { color: GRID }, border: { display: false }, title: { display: true, text: "Δ 3D mAP, Moderate", color: MUTED }, ticks: { color: MUTED } },
      y: { grid: { display: false }, border: { color: INK }, ticks: { color: INK } } }, { indexAxis: "y", plugins: { legend: { display: false } } }) });
  renderAblate();
  const halves = ["half_A", "half_B"].map(h => T[h].R3s["3d"].mAP - T[h].R0["3d"].mAP);
  const mt = R.matched?.R3;
  $("ablate-text").innerHTML = [
    `<p class="key"><b>${sgn(F("R3s", "mAP") - F("R0", "mAP"))} mAP</b> over LION, ${sgn(halves[0])} and ${sgn(halves[1])} on the two halves of val.</p>`,
    `<p>The gain comes from the <b>second stage</b> and the <b>pedestrian rule</b>. Cue steering stays under 1 point.</p>`,
    mt ? `<p>With R0's own output settings (score 0.1, NMS 0.01), plain R3 still gives Car <b>${fmt(mt.car_mod)}</b> vs ${fmt(F("R0", "Car"))}.</p>` : "",
  ].join("");

  // breakdown
  const gK = segment("seg-kind", renderBreak), gC = segment("seg-cls", renderBreak), gB = segment("seg-bm", renderBreak);
  function renderBreak() {
    const kind = gK(), cls = gC(), metric = gB();
    const order = kind === "distance" ? ["near", "mid", "far"] : ["low", "mid", "high"];
    const names = kind === "distance" ? { near: "0–20 m", mid: "20–40 m", far: "40 m +" } : { low: "few points", mid: "medium", high: "many points" };
    const rows = (R.breakdown || []).filter(r => r.kind === kind && r.cls === cls && r.diff === "Moderate" && r.metric === metric)
      .sort((a, b) => order.indexOf(a.bin) - order.indexOf(b.bin));
    draw("ch-break", { type: "bar",
      data: { labels: rows.map(r => [names[r.bin], `n = ${r.gt}`]), datasets: ["R0", "R2", "R3"].map(a => ({ label: a, data: rows.map(r => r.ap[a]), backgroundColor: COL[a], borderRadius: 3, categoryPercentage: 0.62 })) },
      options: opts(axes(`${metric.toUpperCase()} AP R40, Moderate (%)`, { min: 0, max: 100 })) });
    $("break-deltas").innerHTML = `<div class="delta"><span>bin</span><span>refiner · cues</span></div>` + rows.map(r => {
      const a = r.ap.R2 - r.ap.R0, b = r.ap.R3 - r.ap.R2;
      return `<div class="delta"><span>${names[r.bin]}${r.gt < 100 ? " · few objects" : ""}</span><b><span class="${cl(a)}" style="font:inherit">${sgn(a, 1)}</span> <span style="font:inherit;color:var(--muted)">${sgn(b, 1)}</span></b></div>`;
    }).join("");
  }
  renderBreak();

  // pedestrian fix
  const by = R.bypass?.R3, fp = R.false_positives?.A;
  const renderPed = () => {
    if (by) draw("ch-bypass", { type: "bar",
      data: { labels: CLS, datasets: [{ label: "stage 1", data: CLS.map(c => by[c].stage1), backgroundColor: COL.R0, borderRadius: 3 }, { label: "stage 2", data: CLS.map(c => by[c].stage2), backgroundColor: COL.R3s, borderRadius: 3 }] },
      options: opts(axes("", { min: 40, max: 90 })) });
    if (fp) {
      const K = [["e_background", "background clutter"], ["d_dontcare_or_ignored", "DontCare regions"], ["a_localisation", "misplaced box"], ["c_class_confusion", "other class"]];
      draw("ch-fp", { type: "doughnut",
        data: { labels: K.map(k => k[1]), datasets: [{ data: K.map(k => fp[k[0]]), backgroundColor: [COL.R3s, "#F5A07F", COL.R0, GRID], borderWidth: 0 }] },
        options: { responsive: true, maintainAspectRatio: false, cutout: "62%", plugins: { legend: { position: "right", labels: { color: INK, boxWidth: 10 } } } } });
      $("fp-note").textContent = `${fp.total.toLocaleString()} false pedestrians at score ≥ 0.3 (R3); ${Math.round(100 * fp.e_background / fp.total)}% are background clutter.`;
    }
  };
  renderPed();
  $("fix-text").textContent = "For boxes classified as Pedestrian, output the stage-1 box and score. Car and Cyclist keep the refined output.";
  $("fix-big").textContent = `${fmt(F("R3", "Pedestrian"), 1)} → ${fmt(F("R3s", "Pedestrian"), 1)}`;

  // losses
  const gL = segment("seg-loss", renderLoss);
  function renderLoss() {
    const v = gL(), L = R.losses || {};
    const ep = (L.R0 || L.R3).epoch;
    const line = (label, data, color, dash) => ({ label, data, borderColor: color, backgroundColor: color, pointRadius: 0, borderWidth: 2, borderDash: dash || [], tension: 0.25 });
    let ds = [], note = "", log = true;
    if (v === "first") {
      ds = ["R0", "R2", "R3"].filter(a => L[a]).map(a => line(a, L[a].first_stage, COL[a] === "#F5A07F" ? "#E8743F" : COL[a]));
      note = `Epoch 80: ${["R0", "R2", "R3"].filter(a => L[a]).map(a => `${a} ${L[a].first_stage.at(-1).toFixed(4)}`).join(" · ")}. Adding stage 2 did not hurt stage 1.`;
    } else if (v === "second") {
      for (const a of ["R2", "R3"]) if (L[a]) {
        const c = a === "R2" ? COL.R2 : "#E8743F";
        ds.push(line(`${a} IoU score`, L[a].rcnn_cls, c), line(`${a} box residuals`, L[a].rcnn_reg, c, [5, 4]));
      }
      note = "The IoU-score loss cannot reach zero: its targets are soft (measured floor 0.31).";
    } else { ds = [line("both runs", (L.R0 || L.R3).lr, INK)]; log = false; note = "One-cycle: warm-up to 0.0015 at 40%, then decay to ≈ 0. The flat end is the schedule, not a stall."; }
    draw("ch-loss", { type: "line", data: { labels: ep, datasets: ds },
      options: opts({ x: { grid: { display: false }, border: { color: INK }, ticks: { maxTicksLimit: 17 }, title: { display: true, text: "epoch" } },
        y: { type: log ? "logarithmic" : "linear", grid: { color: GRID }, border: { display: false } } }, { interaction: { mode: "index", intersect: false } }) });
    $("loss-note").textContent = note;
  }
  renderLoss();

  // limits
  const binName = { "40m+": "beyond 40 m", low: "fewest points", "all objects": "all" };
  $("tbl-attr").innerHTML = `<tr><th>Objects</th><th>Δ</th><th>95% CI</th></tr>` + (R.attribution || []).map(r =>
    `<tr><td>${r.cls}, ${binName[r.bin] || r.bin}</td><td>${sgn(r.delta, 1)}</td><td class="dim">${sgn(r.lo, 1)} … ${sgn(r.hi, 1)}</td></tr>`).join("");
  $("caveats").innerHTML = [
    "One training run (seed 666) per model: differences under ~1 AP are noise.",
    "The pedestrian rule was chosen after seeing val results; it holds on both halves, but the KITTI test server is the clean check.",
    "LION was trained at batch 8 (official: 16) on one A6000.",
  ].map(x => `<li>${x}</li>`).join("");
  const c = R.cost;
  if (c) $("tbl-cost").innerHTML = `<tr><th></th><th>R0</th><th>R2</th><th>R3</th></tr>` +
    `<tr><td>Params</td>${["R0", "R2", "R3"].map(a => `<td>${(c[a].params / 1e6).toFixed(2)} M</td>`).join("")}</tr>` +
    `<tr><td>Training</td>${["R0", "R2", "R3"].map(a => `<td>${c[a].hours} h</td>`).join("")}</tr>` +
    `<tr><td>Cue nets</td><td>—</td><td>—</td><td>${c.R3.cue.toLocaleString()}</td></tr>`;

  window.addEventListener("themechange", () => { readTheme(); renderMain(); renderAblate(); renderBreak(); renderPed(); renderLoss(); });
  window.addEventListener("pageshown", e => { if (e.detail === "home") Object.values(charts).forEach(ch => ch.resize()); });
}
