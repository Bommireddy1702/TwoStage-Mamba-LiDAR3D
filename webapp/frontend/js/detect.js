// Lab (upload/test cases → /api/detect → 3D, camera, bird's-eye) and the live hero scan.
import { COL, LABEL } from "./dashboard.js";
const nm = m => LABEL[m] || m;
import { createViewer } from "./viewer3d.js";

const GT_ON_PHOTO = "#FFFFFF";
const gtInk = () => (document.documentElement.dataset.theme === "dark" ? "#F2F1EC" : "#0D0D0E");
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const decode = b64 => { const s = atob(b64), u = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i); return new Float32Array(u.buffer); };
let viewer = null, imageURL = null, imageObj = null, cur = null, lastData = null, runId = 0;

const STATIC = !!window.LMP_STATIC;   // static build: predictions for the bundled test frames ship as JSON
const caseCache = {};
async function sampleFiles(sample) {
  const out = {};
  if (STATIC) {
    out.lidar = new File([new Uint8Array(0)], `${sample.frame}.bin`);
    if (sample.files.image) out.image = new File([await (await fetch(`samples/${sample.case}/${sample.files.image}`)).blob()], sample.files.image.split("/").pop());
    return out;
  }
  for (const [k, path] of Object.entries(sample.files)) {
    const blob = await (await fetch(`samples/${sample.case}/${path}`)).blob();
    out[k] = new File([blob], path.split("/").pop());
  }
  return out;
}

async function detect(files, models, threshold) {
  if (STATIC) {
    const frame = files.lidar.name.replace(/\.bin$/, "");
    if (!/^\d{6}$/.test(frame)) throw new Error("Online, only the five test frames are available.");
    const d = caseCache[frame] || (caseCache[frame] = await (await fetch(`data/cases/${frame}.json`)).json());
    const t = Number(threshold);
    return { ...d, detections: Object.fromEntries(models.filter(m => d.detections[m]).map(m => [m, d.detections[m].filter(b => b.score >= t)])) };
  }
  const fd = new FormData();
  for (const k of ["lidar", "image", "calib", "label"]) if (files[k]) fd.append(k, files[k]);
  fd.append("models", models.join(","));
  fd.append("score_threshold", String(threshold));
  const r = await fetch("/api/detect", { method: "POST", body: fd });
  const data = await r.json();
  if (!r.ok) throw new Error(data.error || data.detail || r.statusText);
  return data;
}

// ---------------------------------------------------------------- hero
export async function initHero(state) {
  const cap = $("hero-cap"), host = $("hero-3d");
  const sample = state.samples[0];
  if (!sample) { cap.textContent = "Add a test case to samples/ to show a live scan here."; return; }
  try {
    const models = ["R3s", "R3"].filter(m => state.status.models.includes(m)).slice(0, 1);
    if (!models.length) models.push(...state.status.models.slice(0, 1));
    const d = await detect(await sampleFiles(sample), models, 0.3);
    const v = createViewer(host, { background: null, autoRotate: true, cameraPos: [-14, -18, 16], target: [18, 0, -1] });
    const paintHero = () => {
      v.clearAll(); v.applyTheme();
      v.setPoints(decode(d.points_b64), { size: 0.11 });
      if (d.ground_truth.length) v.setBoxes("GT", d.ground_truth, d.edges, gtInk(), { dashed: true });
      for (const [m, boxes] of Object.entries(d.detections)) v.setBoxes(m, boxes, d.edges, COL[m], { fill: true });
    };
    paintHero();
    window.addEventListener("themechange", paintHero);
    const m = Object.keys(d.detections)[0];
    cap.innerHTML = `KITTI val frame ${esc(d.frame_id)} · ${d.n_points_fov.toLocaleString()} LiDAR points · ` +
      (m ? `<span style="color:${COL[m]}">■</span> ${nm(m)} boxes · ` : "") +
      `dashed = ground truth · drag to explore`;
  } catch (e) { cap.textContent = `Live scan unavailable: ${e.message}`; }
}

// ---------------------------------------------------------------- lab
export function initLab(state) {
  const s = state.status;
  const note = $("engine-note");
  note.textContent = s.engine === "precomputed"
    ? "Epoch-80 checkpoints · KITTI val frames."
    : s.engine === "gpu" ? "Live inference with the trained checkpoints."
    : s.engine === "fixture" ? "TEST FIXTURE: synthetic frame and hand-placed boxes, not model output."
    : s.description;
  if (!s.real_model_output) note.classList.add("warn");

  const ON = ["R0", "R3s"];   // baseline vs final model by default; the others are one click away
  $("model-checks").innerHTML = ["R0", "R2", "R3", "R2s", "R3s"].map(m => {
    const ok = s.models.includes(m), on = ok && ON.includes(m);
    return `<label class="${ok ? "" : "off"}" style="opacity:${on || !ok ? "" : .45}" title="${ok ? esc(s.model_info?.[m]?.label || m) : "not available"}"><input type="checkbox" name="m" value="${m}" ${on ? "checked" : ""} ${ok ? "" : "disabled"} hidden><span class="sw" style="background:${COL[m]}"></span>${nm(m)}</label>`;
  }).join("");
  $("model-checks").querySelectorAll("label:not(.off)").forEach(l => l.addEventListener("click", e => {
    e.preventDefault(); const i = l.querySelector("input"); i.checked = !i.checked; l.style.opacity = i.checked ? 1 : .45;
  }));
  const thr = document.querySelector("input[name=score_threshold]");
  thr.oninput = () => { $("thr-out").textContent = Number(thr.value).toFixed(2); };

  document.querySelectorAll(".file input").forEach(inp => inp.addEventListener("change", () => {
    const f = inp.closest(".file"); f.classList.toggle("has", !!inp.files.length);
    if (inp.files[0]) f.querySelector(".f-v").textContent = inp.files[0].name;
  }));

  if (STATIC) { document.querySelectorAll(".file, #own-h").forEach(el => { el.hidden = true; }); $("btn-run").textContent = "Update"; }
  if (state.samples.length) {
    $("samples").hidden = false;
    $("sample-btns").innerHTML = state.samples.map((c, i) =>
      { const d = c.meta.description || "", k = d.indexOf(":"), theme = k > 0 && k < 20 ? d.slice(0, k) : "Mixed scene", rest = k > 0 && k < 20 ? d.slice(k + 1).trim() : d;
      return `<button type="button" class="case" data-i="${i}"><b>${i + 1} · ${esc(theme)}</b><span>frame ${esc(c.frame)} · ${esc(rest)}</span></button>`; }).join("");
    let pickId = 0;
    $("sample-btns").querySelectorAll(".case").forEach(b => b.onclick = async () => {
      const pick = ++pickId;   // only the most recently clicked case continues
      const files = await sampleFiles(state.samples[+b.dataset.i]);
      if (pick !== pickId) return;
      for (const [k, f] of Object.entries(files)) {
        const inp = document.querySelector(`input[name=${k}]`); const dt = new DataTransfer(); dt.items.add(f); inp.files = dt.files; inp.dispatchEvent(new Event("change"));
      }
      $("detect-form").requestSubmit();
    });
  }
  if (s.engine === "fixture") {
    const b = $("btn-sample"); b.hidden = false;
    b.onclick = async () => {
      const map = { lidar: "synthetic_000000.bin", image: "synthetic_000000.png", calib: "synthetic_000000_calib.txt", label: "synthetic_000000_label.txt" };
      for (const [k, name] of Object.entries(map)) {
        const blob = await (await fetch(`/fixtures/${name}`)).blob();
        const inp = document.querySelector(`input[name=${k}]`); const dt = new DataTransfer(); dt.items.add(new File([blob], name)); inp.files = dt.files; inp.dispatchEvent(new Event("change"));
      }
    };
  }

  $("detect-form").addEventListener("submit", async e => {
    e.preventDefault();
    const pick = n => document.querySelector(`input[name=${n}]`).files[0];
    if (!pick("lidar")) return;
    const files = {}; ["lidar", "image", "calib", "label"].forEach(k => { if (pick(k)) files[k] = pick(k); });
    const models = [...document.querySelectorAll("input[name=m]")].filter(i => i.checked && !i.disabled).map(i => i.value);
    const btn = $("btn-run"); btn.disabled = true; btn.textContent = "Running…";
    const run = ++runId;   // a slower earlier request must not overwrite a newer one
    try {
      const d = await detect(files, models, thr.value);
      if (run !== runId) return;
      if (imageURL) URL.revokeObjectURL(imageURL);
      imageURL = files.image ? URL.createObjectURL(files.image) : null;
      imageObj = null;
      render(d);
    } catch (err) {
      $("lab-empty").hidden = true; $("detect-out").hidden = false;
      $("out-msgs").innerHTML = `<p class="msg err">${esc(err.message)}</p>`;
    } finally { btn.disabled = false; btn.textContent = STATIC ? "Update" : "Detect"; }
  });

  window.addEventListener("themechange", () => { if (lastData) render(lastData); });
  ["cam-depth", "cam-fill", "cam-labels"].forEach(id => $(id).addEventListener("change", () => cur && drawCam(cur.d, cur.sets, cur.hidden)));
  initCamHover();
  $("cam-full").onclick = () => { const w = document.querySelector(".cam-wrap"); (w.requestFullscreen || w.webkitRequestFullscreen)?.call(w); };
  const seg = $("seg-view");
  seg.addEventListener("click", e => {
    const b = e.target.closest("button"); if (!b) return;
    seg.querySelectorAll("button").forEach(x => x.classList.toggle("on", x === b));
    ["v3d", "vcam", "vbev"].forEach(v => $(v).hidden = v !== b.dataset.v);
  });
}

function render(d) {
  lastData = d;
  $("lab-empty").hidden = true; $("detect-out").hidden = false;
  const msgs = [];
  if (d.engine.engine === "fixture") msgs.push(`<p class="msg">TEST FIXTURE: synthetic frame and hand-placed boxes. Not predictions of any trained model.</p>`);
  d.warnings.forEach(w => msgs.push(`<p class="msg">${esc(w)}</p>`));
  Object.entries(d.errors).forEach(([m, w]) => msgs.push(`<p class="msg err"><b>${esc(m)}</b> · ${esc(w)}</p>`));
  $("out-msgs").innerHTML = msgs.join("");

  const sets = Object.entries(d.detections).map(([m, boxes]) => ({ key: m, boxes, colour: COL[m] }));
  if (d.ground_truth.length) sets.push({ key: "GT", boxes: d.ground_truth, colour: gtInk(), dashed: true });
  $("legend").innerHTML = sets.map(s => `<label><input type="checkbox" checked data-set="${s.key}" hidden><i class="${s.dashed ? "dash" : ""}" style="background:${s.colour}"></i>${s.key === "GT" ? "ground truth" : nm(s.key)} · ${s.boxes.length}</label>`).join("");

  if (!viewer) viewer = createViewer($("three-host"));
  viewer.applyTheme();
  viewer.clearAll();
  viewer.setPoints(decode(d.points_b64));
  sets.forEach(s => viewer.setBoxes(s.key, s.boxes, d.edges, s.colour, { dashed: s.dashed, fill: !s.dashed }));
  const hidden = new Set();
  $("legend").querySelectorAll("label").forEach(l => l.addEventListener("click", e => {
    e.preventDefault();
    const k = l.querySelector("input").dataset.set;
    hidden.has(k) ? hidden.delete(k) : hidden.add(k);
    l.style.opacity = hidden.has(k) ? .4 : 1;
    viewer.setVisible(k, !hidden.has(k)); drawCam(d, sets, hidden); drawBev(d, sets, hidden);
  }));
  drawCam(d, sets, hidden); drawBev(d, sets, hidden); summary(d); table(d);
}

const FACES = [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]];
const depthColour = z => `hsl(${Math.min(Math.max((z - 3) / 55, 0), 1) * 245}, 95%, 55%)`;
let hover = null;

function drawCam(d, sets, hidden) {
  cur = { d, sets, hidden };
  const cv = $("cam-canvas"), ctx = cv.getContext("2d"), note = $("cam-note");
  if (!d.calib) { cv.width = 1000; cv.height = 140; ctx.fillStyle = "#17181B"; ctx.fillRect(0, 0, 1000, 140); note.textContent = "Add the calibration file to project boxes into the camera image."; return; }
  const [w, h] = d.image_size || [1242, 375];
  if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
  const withImage = () => {
    ctx.fillStyle = "#0b0b0c"; ctx.fillRect(0, 0, w, h);
    if (imageObj) {
      ctx.drawImage(imageObj, 0, 0, w, h);
      if ($("cam-depth").checked) { ctx.fillStyle = "#00000055"; ctx.fillRect(0, 0, w, h); }   // dim photo under the overlay
    }
    if ($("cam-depth").checked && d.points_uv_b64) {
      const p = decode(d.points_uv_b64), buckets = new Map();
      for (let i = 0; i < p.length; i += 3) {
        const k = Math.round(Math.min(Math.max((p[i + 2] - 3) / 55, 0), 1) * 30);
        (buckets.get(k) || buckets.set(k, []).get(k)).push(p[i], p[i + 1]);
      }
      for (const [k, xy] of buckets) {
        ctx.fillStyle = `hsl(${(k / 30) * 245}, 95%, 55%)`;
        for (let i = 0; i < xy.length; i += 2) ctx.fillRect(xy[i] - 1, xy[i + 1] - 1, 2.2, 2.2);
      }
    }
    for (const s of sets) {
      if (hidden.has(s.key)) continue;
      const col = s.key === "GT" ? GT_ON_PHOTO : s.colour;
      for (const b of s.boxes) {
        if (!b.corners2d) continue;
        const hot = hover && hover.b === b;
        if ($("cam-fill").checked && !s.dashed) {
          FACES.forEach((f, fi) => {
            ctx.beginPath(); f.forEach((k, i) => (i ? ctx.lineTo : ctx.moveTo).call(ctx, ...b.corners2d[k])); ctx.closePath();
            ctx.fillStyle = col + (fi === 2 ? (hot ? "88" : "2a") : (hot ? "38" : "0c")); ctx.fill();
          });
        }
        ctx.strokeStyle = col; ctx.lineWidth = hot ? 3.5 : s.dashed ? 1.6 : 2.2; ctx.setLineDash(s.dashed ? [6, 4] : []);
        ctx.shadowColor = "#000b"; ctx.shadowBlur = 3;
        ctx.beginPath();
        for (const [a, c] of d.edges) { ctx.moveTo(...b.corners2d[a]); ctx.lineTo(...b.corners2d[c]); }
        ctx.stroke(); ctx.shadowBlur = 0; ctx.setLineDash([]);
        if ($("cam-labels").checked && s.key !== "GT") {
          const xs = b.corners2d.map(q => q[0]), ys = b.corners2d.map(q => q[1]);
          const txt = `${s.key} ${b.cls} ${b.score.toFixed(2)}`;
          ctx.font = "600 12px 'JetBrains Mono', monospace";
          const tw = ctx.measureText(txt).width + 10, x = Math.max(0, Math.min(...xs)), y = Math.max(16, Math.min(...ys) - 4);
          ctx.fillStyle = col; ctx.beginPath(); ctx.roundRect(x, y - 15, tw, 17, 4); ctx.fill();
          ctx.fillStyle = "#fff"; ctx.fillText(txt, x + 5, y - 2);
        }
      }
    }
  };
  if (imageURL && !imageObj) { const img = new Image(); img.onload = () => { imageObj = img; withImage(); }; img.src = imageURL; }
  else withImage();
  note.textContent = (imageURL ? "" : "No camera image given: boxes drawn on a blank canvas. ") +
    "Hover a box for details · coloured dots are LiDAR points projected into the image (red near → blue far) · white dashed = ground truth.";
}

function initCamHover() {
  const cv = $("cam-canvas"), tip = $("cam-tip");
  cv.addEventListener("mousemove", e => {
    if (!cur) return;
    const r = cv.getBoundingClientRect(), sx = cv.width / r.width, x = (e.clientX - r.left) * sx, y = (e.clientY - r.top) * (cv.height / r.height);
    let best = null;
    for (const s of cur.sets) {
      if (cur.hidden.has(s.key)) continue;
      for (const b of s.boxes) {
        if (!b.corners2d) continue;
        const xs = b.corners2d.map(q => q[0]), ys = b.corners2d.map(q => q[1]);
        const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
        if (x >= x0 && x <= x1 && y >= y0 && y <= y1) {
          const area = (x1 - x0) * (y1 - y0);
          if (!best || area < best.area) best = { b, s, area };
        }
      }
    }
    if ((best && best.b) !== (hover && hover.b)) { hover = best; drawCam(cur.d, cur.sets, cur.hidden); }
    if (!best) { tip.hidden = true; return; }
    const b = best.b, isGT = best.s.key === "GT", bar = b.cls === "Car" ? 0.7 : 0.5;
    tip.innerHTML = `<b style="color:${isGT ? "inherit" : best.s.colour}">${isGT ? "Ground truth" : nm(best.s.key)} · ${b.cls}</b><br>` +
      (isGT ? "" : `score ${b.score.toFixed(3)}<br>`) + `range ${b.range.toFixed(1)} m<br>size ${b.box.slice(3, 6).map(v => v.toFixed(2)).join(" × ")} m` +
      (b.iou_gt != null ? `<br>IoU vs GT <span class="${b.iou_gt >= bar ? "up" : "down"}">${b.iou_gt.toFixed(3)}</span> (bar ${bar})` : "");
    tip.hidden = false;
    const left = e.clientX - r.left + 16, top = e.clientY - r.top + 16;
    tip.style.left = `${Math.min(left, r.width - 210)}px`; tip.style.top = `${Math.min(top, r.height - 110)}px`;
  });
  cv.addEventListener("mouseleave", () => { tip.hidden = true; if (hover) { hover = null; cur && drawCam(cur.d, cur.sets, cur.hidden); } });
}

function drawBev(d, sets, hidden) {
  const cv = $("bev-canvas"), ctx = cv.getContext("2d"), W = cv.width, H = cv.height;
  const xMax = 72, yHalf = 40, sx = H / xMax, sy = W / (2 * yHalf);
  const P = (x, y) => [W / 2 - y * sy, H - x * sx];
  const dk = document.documentElement.dataset.theme === "dark";
  ctx.fillStyle = dk ? "#17181B" : "#FFFFFF"; ctx.fillRect(0, 0, W, H);
  ctx.strokeStyle = dk ? "#2A2B30" : "#E5E3DC"; ctx.fillStyle = "#9A9AA0"; ctx.font = "13px JetBrains Mono"; ctx.lineWidth = 1; ctx.setLineDash([]);
  for (let r = 10; r <= 70; r += 10) { ctx.beginPath(); ctx.arc(W / 2, H, r * sx, Math.PI, 2 * Math.PI); ctx.stroke(); ctx.fillText(`${r} m`, W / 2 + 6, H - r * sx - 6); }
  const pts = decode(d.points_b64);
  ctx.fillStyle = dk ? "#C9C8C288" : "#6E6E7399";
  for (let i = 0; i < pts.length; i += 4) { const [u, v] = P(pts[i], pts[i + 1]); ctx.fillRect(u, v, 1.4, 1.4); }
  for (const s of sets) {
    if (hidden.has(s.key)) continue;
    ctx.strokeStyle = s.colour; ctx.lineWidth = 2.2; ctx.setLineDash(s.dashed ? [5, 4] : []);
    ctx.fillStyle = s.dashed ? "transparent" : s.colour + "22";
    for (const b of s.boxes) {
      ctx.beginPath();
      [0, 1, 2, 3].forEach((k, i) => { const [u, v] = P(b.corners[k][0], b.corners[k][1]); i ? ctx.lineTo(u, v) : ctx.moveTo(u, v); });
      ctx.closePath(); if (!s.dashed) ctx.fill(); ctx.stroke();
      const [cu, cv2] = P(b.box[0], b.box[1]);
      const [fu, fv] = P((b.corners[0][0] + b.corners[1][0]) / 2, (b.corners[0][1] + b.corners[1][1]) / 2);
      ctx.beginPath(); ctx.moveTo(cu, cv2); ctx.lineTo(fu, fv); ctx.stroke();
    }
  }
  ctx.setLineDash([]);
}

function summary(d) {
  const cards = Object.entries(d.detections).map(([m, boxes]) => {
    const withIoU = boxes.filter(b => b.iou_gt != null);
    const hits = withIoU.filter(b => b.iou_gt >= (b.cls === "Car" ? 0.7 : 0.5)).length;
    return `<div class="sm-card" style="border-color:${COL[m]}"><b>${boxes.length}</b><span>${nm(m)} boxes${withIoU.length ? ` · ${hits} pass the KITTI IoU bar` : ""}</span></div>`;
  });
  if (d.ground_truth.length) cards.push(`<div class="sm-card"><b>${d.ground_truth.length}</b><span>ground-truth objects</span></div>`);
  cards.push(`<div class="sm-card"><b>${(d.n_points_fov / 1000).toFixed(1)}k</b><span>points in camera view (of ${(d.n_points / 1000).toFixed(0)}k)</span></div>`);
  $("det-summary").innerHTML = cards.join("");
}

function table(d) {
  const rows = [];
  for (const [m, boxes] of Object.entries(d.detections))
    for (const b of [...boxes].sort((a, c) => a.range - c.range)) {
      const bar = b.cls === "Car" ? 0.7 : 0.5;
      rows.push(`<tr><td><b style="color:${COL[m]}">${nm(m)}</b></td><td>${b.cls}</td><td>${b.score.toFixed(3)}</td><td>${b.range.toFixed(1)} m</td>` +
        `<td style="font-family:var(--mono);font-size:12px">${b.box.slice(3, 6).map(v => v.toFixed(2)).join(" × ")}</td>` +
        `<td>${b.iou_gt == null ? "—" : `<span class="${b.iou_gt >= bar ? "up" : "down"}">${b.iou_gt.toFixed(3)}</span>`}</td></tr>`);
    }
  $("tbl-dets").innerHTML = rows.length
    ? `<tr><th>Model</th><th>Class</th><th>Score</th><th>Range</th><th>Size l × w × h (m)</th><th>3D IoU vs GT</th></tr>` + rows.join("")
    : `<tr><td>No detections above the score threshold.</td></tr>`;
}
