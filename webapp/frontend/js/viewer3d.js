// Three.js point-cloud viewer (LiDAR frame: x forward, y left, z up). Light theme.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

export function createViewer(host, { background = 0xf7f6f2, autoRotate = false, cameraPos = [-8, 0, 10], target = [20, 0, -1] } = {}) {
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: background === null });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  if (background !== null) renderer.setClearColor(background); else renderer.setClearColor(0x000000, 0);
  host.appendChild(renderer.domElement);
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(50, 1, 0.1, 500);
  camera.up.set(0, 0, 1);
  camera.position.set(...cameraPos);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.set(...target);
  controls.enableDamping = true;
  controls.autoRotate = autoRotate;
  controls.autoRotateSpeed = 0.6;
  const dark = () => document.documentElement.dataset.theme === "dark";
  const rings = new THREE.Group();
  for (let r = 10; r <= 70; r += 10) {
    const g = new THREE.BufferGeometry().setFromPoints(Array.from({ length: 129 }, (_, i) => {
      const a = (i / 128) * Math.PI * 2; return new THREE.Vector3(r * Math.cos(a), r * Math.sin(a), -1.75); }));
    rings.add(new THREE.Line(g, new THREE.LineBasicMaterial({ color: 0xdedbd2 })));
  }
  scene.add(rings);
  const ego = new THREE.Mesh(new THREE.ConeGeometry(0.55, 1.5, 3), new THREE.MeshBasicMaterial({ color: 0xff4d1c }));
  ego.rotation.z = -Math.PI / 2; scene.add(ego);

  const groups = {};
  if (dark()) { if (background !== null) renderer.setClearColor(0x17181b); rings.children.forEach(l => l.material.color.set(0x2a2b30)); }
  const resize = () => {
    const w = host.clientWidth || 800, h = host.clientHeight || 500;
    renderer.setSize(w, h); camera.aspect = w / h; camera.updateProjectionMatrix();
  };
  new ResizeObserver(resize).observe(host);
  resize();
  let paused = false;
  const io = new IntersectionObserver(([e]) => { paused = !e.isIntersecting; });
  io.observe(host);
  (function loop() { requestAnimationFrame(loop); if (paused) return; controls.update(); renderer.render(scene, camera); })();
  ["pointerdown", "wheel"].forEach(ev => renderer.domElement.addEventListener(ev, () => { controls.autoRotate = false; }, { passive: true }));

  const clear = key => {
    if (!groups[key]) return;
    scene.remove(groups[key]);
    groups[key].traverse(o => { o.geometry?.dispose(); o.material?.dispose(); });
    delete groups[key];
  };

  return {
    setPoints(f32, { size = 0.13 } = {}) {
      clear("points");
      const n = f32.length / 4, pos = new Float32Array(n * 3), col = new Float32Array(n * 3);
      const lo = new THREE.Color(dark() ? 0x4a4d55 : 0x9aa0a8), hi = new THREE.Color(dark() ? 0xf2f1ec : 0x1a1a1d), c = new THREE.Color();
      for (let i = 0; i < n; i++) {
        const x = f32[4 * i], y = f32[4 * i + 1], z = f32[4 * i + 2];
        pos[3 * i] = x; pos[3 * i + 1] = y; pos[3 * i + 2] = z;
        const t = Math.min(Math.max((z + 1.9) / 3.0, 0), 1);      // ground light, objects dark
        c.copy(lo).lerp(hi, t);
        col[3 * i] = c.r; col[3 * i + 1] = c.g; col[3 * i + 2] = c.b;
      }
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
      g.setAttribute("color", new THREE.BufferAttribute(col, 3));
      const grp = new THREE.Group();
      grp.add(new THREE.Points(g, new THREE.PointsMaterial({ size, vertexColors: true, sizeAttenuation: true })));
      groups.points = grp; scene.add(grp);
    },
    setBoxes(key, boxes, edges, colour, { dashed = false, fill = false } = {}) {
      clear(key);
      const grp = new THREE.Group();
      for (const b of boxes) {
        const v = [];
        for (const [a, c] of edges) v.push(...b.corners[a], ...b.corners[c]);
        const f = [0, 1, 4, 5].map(i => b.corners[i]).reduce((s, p) => s.map((q, k) => q + p[k] / 4), [0, 0, 0]);
        v.push(b.box[0], b.box[1], b.box[2], ...f);
        const g = new THREE.BufferGeometry();
        g.setAttribute("position", new THREE.Float32BufferAttribute(v, 3));
        const mat = dashed ? new THREE.LineDashedMaterial({ color: colour, dashSize: 0.22, gapSize: 0.14 })
                           : new THREE.LineBasicMaterial({ color: colour });
        const lines = new THREE.LineSegments(g, mat);
        if (dashed) lines.computeLineDistances();
        grp.add(lines);
        if (fill) {
          const [dx, dy, dz] = b.box.slice(3, 6);
          const m = new THREE.Mesh(new THREE.BoxGeometry(dx, dy, dz), new THREE.MeshBasicMaterial({ color: colour, transparent: true, opacity: 0.12, depthWrite: false }));
          m.position.set(b.box[0], b.box[1], b.box[2]); m.rotation.z = b.box[6];
          grp.add(m);
        }
      }
      groups[key] = grp; scene.add(grp);
    },
    setVisible(key, on) { if (groups[key]) groups[key].visible = on; },
    applyTheme() {
      if (background !== null) renderer.setClearColor(dark() ? 0x17181b : background);
      rings.children.forEach(l => l.material.color.set(dark() ? 0x2a2b30 : 0xdedbd2));
    },
    clearAll() { Object.keys(groups).forEach(clear); },
  };
}
