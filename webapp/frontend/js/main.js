import { initDashboard, LABEL } from "./dashboard.js";
import { initLab, initHero } from "./detect.js";

const state = { status: null, results: null, samples: [] };
const getJSON = async url => { const r = await fetch(url); if (!r.ok) throw new Error(`${url}: ${r.status}`); return r.json(); };

const STATIC = !!window.LMP_STATIC;
const api = name => (STATIC ? `data/${name}.json` : `/api/${name}`);

function route() {
  const page = location.hash.slice(1) || "home", anchor = page === "results" ? "results" : "";
  const current = page === "lab" ? "lab" : "home";
  document.getElementById("page-home").hidden = current !== "home";
  document.getElementById("page-lab").hidden = current !== "lab";
  document.querySelectorAll("nav a").forEach(a => {
    const isResults = a.dataset.anchor === "s-results";
    a.classList.toggle("on", a.dataset.page === current && (current === "lab" || isResults === (anchor === "results")));
  });
  window.dispatchEvent(new CustomEvent("pageshown", { detail: current }));
  if (anchor === "results") requestAnimationFrame(() => document.getElementById("s-results").scrollIntoView({ behavior: "smooth" }));
  else window.scrollTo({ top: 0 });
}

function initTheme() {
  const btn = document.getElementById("theme-btn");
  const paint = () => { btn.textContent = document.documentElement.dataset.theme === "dark" ? "☀" : "☾"; };
  paint();
  btn.addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem("lmp-theme", next); } catch (e) { /* storage unavailable: theme lasts this visit */ }
    paint();
    window.dispatchEvent(new CustomEvent("themechange", { detail: next }));
  });
}

async function main() {
  initTheme();
  window.addEventListener("hashchange", route);
  const chip = document.getElementById("engine-pill");
  try {
    state.status = await getJSON(api("status"));
    const s = state.status;
    chip.textContent = s.engine === "none" ? "no model backend" : `${s.models.length} models · KITTI val`;
    chip.className = "chip " + (s.real_model_output ? "ok" : "warn");
  } catch { chip.textContent = "backend offline"; chip.className = "chip warn"; state.status = { engine: "none", models: [], description: "Backend offline." }; }
  try { state.results = await getJSON(api("results")); } catch (e) { state.results = { available: false }; }
  try { state.samples = await getJSON(api("samples")); } catch { state.samples = []; }
  initDashboard(state);
  initLab(state);
  initHero(state);
  route();
}
main();
