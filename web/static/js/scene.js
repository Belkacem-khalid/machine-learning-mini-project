// ThyroScan — X-ray view of a real human neck.
// Anatomy: BodyParts3D / Anatomography 4.3 meshes (© DBCLS, CC BY-SA 2.1 Japan), packed into
// /static/models/neck.glb by scripts/build_neck_glb.py. Rendered with a Fresnel "X-ray" shader:
// additive blending, so overlapping bone reads brighter, like on a radiograph.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { EffectComposer } from "three/addons/postprocessing/EffectComposer.js";
import { RenderPass } from "three/addons/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/addons/postprocessing/UnrealBloomPass.js";
import { OutputPass } from "three/addons/postprocessing/OutputPass.js";
import { Bloodstream, releaseFactors } from "./blood.js";

export const STATE_COLORS = {
  idle: new THREE.Color("#ff3fd2"),
  negative: new THREE.Color("#30d158"),
  hypothyroid: new THREE.Color("#ff1505"),
  hyperthyroid: new THREE.Color("#ff453a"),
};

const shared = {
  uTime: { value: 0 },
  uScanY: { value: 10 },
  uScanOn: { value: 0 },
  uScanColor: { value: new THREE.Color("#bfe0ff") },
};

const VERT = /* glsl */ `
  varying vec3 vN; varying vec3 vV; varying vec3 vW;
  void main() {
    vec4 w = modelMatrix * vec4(position, 1.0);
    vW = w.xyz;
    vN = normalize(mat3(modelMatrix) * normal);
    vV = normalize(cameraPosition - w.xyz);
    gl_Position = projectionMatrix * viewMatrix * w;
  }`;

const FRAG = /* glsl */ `
  uniform vec3 uColor; uniform vec3 uScanColor;
  uniform float uPower, uIntensity, uOpacity, uBase, uTime, uScanY, uScanOn, uPulse, uPulseSpeed, uScanGain;
  varying vec3 vN; varying vec3 vV; varying vec3 vW;
  void main() {
    float f = pow(1.0 - abs(dot(normalize(vN), normalize(vV))), uPower);
    float band = uScanOn * exp(-pow((vW.y - uScanY) * 9.0, 2.0)) * uScanGain;
    float pulse = 1.0 + uPulse * (0.5 + 0.5 * sin(uTime * uPulseSpeed));
    vec3 col = uColor * (f * uIntensity + uBase) * pulse + uScanColor * band;
    float a = clamp((f + uBase) * uOpacity * pulse + band * 0.6, 0.0, 1.0);
    gl_FragColor = vec4(col, a);
  }`;

function xray(color, { power = 2.2, intensity = 1, opacity = 0.6, base = 0, pulse = 0, pulseSpeed = 2, scan = 1, side = THREE.DoubleSide } = {}) {
  return new THREE.ShaderMaterial({
    vertexShader: VERT,
    fragmentShader: FRAG,
    uniforms: {
      ...shared,
      uColor: { value: new THREE.Color(color) },
      uPower: { value: power }, uIntensity: { value: intensity },
      uOpacity: { value: opacity }, uBase: { value: base },
      uPulse: { value: pulse }, uPulseSpeed: { value: pulseSpeed }, uScanGain: { value: scan },
    },
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, side,
  });
}

// Tissue look. Skin: thin blue silhouette. Bone: dense, bright. Soft tissue: faint.
const TISSUE = {
  skin:      () => xray("#2f7dff", { power: 3.0, intensity: 0.9, opacity: 0.6, scan: 0.4, side: THREE.FrontSide }),
  muscle:    () => xray("#3d78c9", { power: 2.0, intensity: 0.45, opacity: 0.35, scan: 0.3 }),
  bone:      () => xray("#d9e8ff", { power: 1.7, intensity: 0.55, opacity: 0.36, base: 0.0, scan: 0.7, side: THREE.FrontSide }),
  disc:      () => xray("#7fa8dc", { power: 1.4, intensity: 0.5, opacity: 0.4, scan: 0.5 }),
  cartilage: () => xray("#9cc6ff", { power: 1.3, intensity: 0.75, opacity: 0.5, base: 0.03, scan: 0.8 }),
  airway:    () => xray("#6fb2ff", { power: 1.6, intensity: 0.7, opacity: 0.45, scan: 0.6 }),
  // structures that light up when the matching lab value is edited
  pituitary:    () => xray("#64d2ff", { power: 1.4, intensity: 0.5, opacity: 0.55, base: 0.04, scan: 0.6 }),
  hypothalamus: () => xray("#64d2ff", { power: 1.8, intensity: 0.28, opacity: 0.3, scan: 0.4 }),
  vessels:      () => xray("#64d2ff", { power: 1.6, intensity: 0.3, opacity: 0.35, scan: 0.4 }),
};
const FOCUS_DIR = new THREE.Vector3(0.38, 0.12, 1).normalize();

/** Minimal reader for the GLB written by build_neck_glb.py (POSITION + indices per mesh). */
async function loadNeckGLB(url) {
  const buf = await (await fetch(url)).arrayBuffer();
  const dv = new DataView(buf);
  const jsonLen = dv.getUint32(12, true);
  const gltf = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 20, jsonLen)));
  const binStart = 20 + jsonLen + 8;
  const read = (acc) => {
    const a = gltf.accessors[acc], v = gltf.bufferViews[a.bufferView];
    const n = a.count * (a.type === "VEC3" ? 3 : 1);
    const T = { 5126: Float32Array, 5125: Uint32Array, 5123: Uint16Array }[a.componentType];
    return new T(buf.slice(binStart + v.byteOffset, binStart + v.byteOffset + n * T.BYTES_PER_ELEMENT));
  };
  const out = {};
  for (const m of gltf.meshes) {
    const p = m.primitives[0];
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(read(p.attributes.POSITION), 3));
    g.setIndex(new THREE.BufferAttribute(read(p.indices), 1));
    g.computeVertexNormals();
    g.computeBoundingBox();
    out[m.name] = g;
  }
  return out;
}

function glowTexture() {
  const c = document.createElement("canvas");
  c.width = c.height = 256;
  const g = c.getContext("2d");
  const grd = g.createRadialGradient(128, 128, 0, 128, 128, 128);
  grd.addColorStop(0, "rgba(255,255,255,1)");
  grd.addColorStop(0.3, "rgba(255,255,255,0.35)");
  grd.addColorStop(1, "rgba(255,255,255,0)");
  g.fillStyle = grd;
  g.fillRect(0, 0, 256, 256);
  return new THREE.CanvasTexture(c);
}

const VIEW_HOME = { pos: new THREE.Vector3(0, 0.8, 8.8), target: new THREE.Vector3(0, 0.72, 0) };
const VIEW_GLAND = { pos: new THREE.Vector3(1.1, 0.35, 3.6), target: new THREE.Vector3(0, 0.05, 0.1) };

export class XrayScene {
  constructor(canvas) {
    this.canvas = canvas;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: "high-performance" });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color("#0e0f11");
    this.camera = new THREE.PerspectiveCamera(30, 1, 0.05, 100);
    this.camera.position.copy(VIEW_HOME.pos);

    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.target.copy(VIEW_HOME.target);
    this.controls.enableDamping = true;
    this.controls.enablePan = false;
    this.controls.minDistance = 0.9;
    this.controls.maxDistance = 12;
    this.controls.minPolarAngle = Math.PI * 0.25;
    this.controls.maxPolarAngle = Math.PI * 0.7;
    this.lastInteraction = -1e9;
    this.controls.addEventListener("start", () => { this.dragging = true; this.camGoal = null; });
    this.controls.addEventListener("end", () => { this.dragging = false; this.lastInteraction = performance.now(); });

    this.body = new THREE.Group();
    this.scene.add(this.body);
    this.buildThyroidMaterials();
    this.buildScanPlane();
    this.ready = this.loadAnatomy();

    this.composer = new EffectComposer(this.renderer);
    this.composer.addPass(new RenderPass(this.scene, this.camera));
    this.bloom = new UnrealBloomPass(new THREE.Vector2(1, 1), 0.55, 0.45, 0.35);
    this.composer.addPass(this.bloom);
    this.composer.addPass(new OutputPass());

    this.clock = new THREE.Clock();
    this.color = STATE_COLORS.idle.clone();
    this.targetColor = STATE_COLORS.idle.clone();
    this.thyroidCenter = new THREE.Vector3(0, 0, 0.05);
    this.meshes = {};
    this.focus = null;
    this.resultShown = false;
    this.camGoal = null;
    this.scan = null;

    this.resize();
    new ResizeObserver(() => this.resize()).observe(canvas);
    this.renderer.setAnimationLoop(() => this.tick());
  }

  // ---------------------------------------------------------------- anatomy
  buildThyroidMaterials() {
    this.thyroidMat = xray("#ff3fd2", { power: 1.6, intensity: 1.7, opacity: 1, base: 0.16, pulse: 0.15, pulseSpeed: 1.6, scan: 0.4, side: THREE.FrontSide });
    // normal (not additive) blending so the result color covers the blue neck behind it instead of mixing to pink
    this.thyroidMat.blending = THREE.NormalBlending;
    this.glow = new THREE.Sprite(new THREE.SpriteMaterial({
      map: glowTexture(), color: "#ff3fd2", transparent: true, opacity: 0.35,
      blending: THREE.AdditiveBlending, depthWrite: false,
    }));
    this.glow.scale.set(0.75, 0.75, 1);
  }

  async loadAnatomy() {
    const geos = await loadNeckGLB("/static/models/neck.glb");
    for (const [name, geo] of Object.entries(geos)) {
      const mat = name === "thyroid" ? this.thyroidMat : (TISSUE[name] || TISSUE.muscle)();
      const mesh = new THREE.Mesh(geo, mat);
      mesh.renderOrder = name === "thyroid" ? 2 : 1;
      mat.userData.rest = { intensity: mat.uniforms.uIntensity.value, base: mat.uniforms.uBase.value };
      mat.userData.h = 0;
      this.meshes[name] = mesh;
      this.body.add(mesh);
      if (name === "thyroid") {
        geo.boundingBox.getCenter(this.thyroidCenter);
        this.glow.position.copy(this.thyroidCenter);
        this.body.add(this.glow);
      }
    }
    // TSH pathway: pituitary -> thyroid, shown while TSH is being edited
    const a = this.centerOf(["pituitary"]), b = this.thyroidCenter.clone();
    const curve = new THREE.QuadraticBezierCurve3(a, new THREE.Vector3(0.05, (a.y + b.y) / 2, Math.max(a.z, b.z) + 0.35), b);
    const lg = new THREE.BufferGeometry().setFromPoints(curve.getPoints(60));
    this.link = new THREE.Line(lg, new THREE.LineDashedMaterial({ color: "#64d2ff", dashSize: 0.05, gapSize: 0.035,
      transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false }));
    this.link.computeLineDistances();
    this.body.add(this.link);
    // zoom-in detail: blood cells in the carotids, hormones released by the glands
    this.blood = new Bloodstream(this.body, { thyroidGeo: this.meshes.thyroid.geometry, tshPath: curve });
    this.blood.setLevels(this.levels || {});
    this.resize();
  }

  centerOf(names) {
    const box = new THREE.Box3();
    for (const n of names) if (this.meshes[n]) box.union(this.meshes[n].geometry.boundingBox);
    return box.isEmpty() ? this.thyroidCenter.clone() : box.getCenter(new THREE.Vector3());
  }

  buildScanPlane() {
    const mat = new THREE.ShaderMaterial({
      transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide,
      uniforms: { uColor: shared.uScanColor, uOn: shared.uScanOn },
      vertexShader: `varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix*modelViewMatrix*vec4(position,1.0);} `,
      fragmentShader: `
        varying vec2 vUv; uniform vec3 uColor; uniform float uOn;
        void main(){
          float d = length((vUv - 0.5) * vec2(1.0, 1.4));
          float edge = smoothstep(0.5, 0.1, d);
          gl_FragColor = vec4(uColor, uOn * edge * 0.06);
        }`,
    });
    this.scanPlane = new THREE.Mesh(new THREE.PlaneGeometry(4.6, 3.0), mat);
    this.scanPlane.rotation.x = -Math.PI / 2;
    this.scanPlane.visible = false;
    this.scene.add(this.scanPlane);
  }

  // ---------------------------------------------------------------- API used by app.js
  async runScan(duration = 1600) {
    await this.ready;
    return new Promise((resolve) => {
      this.scan = { start: performance.now(), duration, resolve, from: 2.6, to: -1.6 };
      this.scanPlane.visible = true;
      shared.uScanOn.value = 1;
      this.setState("idle", 0.5, true);
    });
  }

  setState(cls, confidence = 1, scanning = false) {
    this.targetColor = (STATE_COLORS[cls] || STATE_COLORS.idle).clone();
    const u = this.thyroidMat.uniforms;
    u.uPulseSpeed.value = scanning ? 8 : { idle: 1.6, negative: 1.3, hypothyroid: 0.9, hyperthyroid: 3.0 }[cls] ?? 1.6;
    u.uPulse.value = scanning ? 0.35 : 0.1 + 0.15 * confidence;
    // after a result the gland gets a solid body of the result color; idle stays see-through
    const rest = this.thyroidMat.userData.rest;
    if (rest) rest.base = !scanning && cls !== "idle" ? 0.55 : 0.16;
    if (!scanning) this.focusThyroid(cls !== "idle");
  }

  focusThyroid(on) {
    this.resultShown = on;
    this.camGoal = on ? VIEW_GLAND : VIEW_HOME;
    this.lastInteraction = -1e9;
  }

  /** Fly to and light up the structures that produce / carry a lab value. */
  async focusOrgan(names) {
    await this.ready;
    this.focus = names;
    const box = new THREE.Box3();
    for (const n of names) box.union(this.meshes[n].geometry.boundingBox);
    const center = box.getCenter(new THREE.Vector3());
    const size = box.getSize(new THREE.Vector3()).length();
    const dist = THREE.MathUtils.clamp(size * 3.2, 2.4, 3.6);
    this.focusCenter = center;
    this.camGoal = { pos: center.clone().addScaledVector(FOCUS_DIR, dist), target: center };
    this.lastInteraction = -1e9;
  }

  /** Camera presets for the view pills: front, thyroid, pituitary. */
  async setView(name) {
    await this.ready;
    this.focus = null;
    if (name === "pituitary") return this.focusOrgan(["pituitary", "hypothalamus"]);
    this.camGoal = name === "thyroid" ? VIEW_GLAND : VIEW_HOME;
    this.lastInteraction = performance.now();
  }

  /** Move the camera closer (f < 1) or further (f > 1) along its current line of sight. */
  zoomBy(f) {
    const target = (this.camGoal?.target || this.controls.target).clone();
    const from = (this.camGoal?.pos || this.camera.position).clone();
    const dir = from.sub(target);
    const d = THREE.MathUtils.clamp(dir.length() * f, this.controls.minDistance, this.controls.maxDistance);
    this.camGoal = { pos: target.clone().add(dir.setLength(d)), target };
    this.lastInteraction = performance.now();
  }

  /** Patient's lab values drive the hormone release rates. Returns release factor vs mid-normal. */
  setLevels(levels) {
    this.levels = levels;
    return this.blood ? this.blood.setLevels(levels) : releaseFactors(levels);
  }

  /** 0..1, how much the zoom-in detail (cells, hormones) is showing */
  get detail() { return this.blood ? this.blood.opacity : 0; }

  unfocus() {
    if (!this.focus) return;
    this.focus = null;
    this.focusThyroid(this.resultShown);
  }

  /** Screen position of the focused structure (or the thyroid), for the HTML label. */
  thyroidScreen() {
    const p = this.focus ? this.focusCenter : this.thyroidCenter;
    const v = p.clone().applyMatrix4(this.body.matrixWorld).project(this.camera);
    const r = this.canvas.getBoundingClientRect();
    return { x: (v.x * 0.5 + 0.5) * r.width, y: (-v.y * 0.5 + 0.5) * r.height, visible: v.z < 1 };
  }

  // ---------------------------------------------------------------- loop
  resize() {
    const w = this.canvas.clientWidth, h = this.canvas.clientHeight;
    if (!w || !h) return;
    this.renderer.setSize(w, h, false);
    this.composer.setSize(w, h);
    this.bloom.setSize(w, h);
    this.camera.aspect = w / h;
    this.camera.fov = w / h < 0.9 ? 40 : 30;
    this.camera.updateProjectionMatrix();
    this.blood?.setViewport(this.renderer.getDrawingBufferSize(new THREE.Vector2()).y, this.camera.fov);
  }

  tick() {
    const dt = Math.min(this.clock.getDelta(), 0.05);
    const t = this.clock.elapsedTime;
    shared.uTime.value = t;

    if (this.scan) {
      const k = Math.min(1, (performance.now() - this.scan.start) / this.scan.duration);
      const e = k < 0.5 ? 2 * k * k : 1 - Math.pow(-2 * k + 2, 2) / 2;
      const y = THREE.MathUtils.lerp(this.scan.from, this.scan.to, e);
      shared.uScanY.value = y;
      this.scanPlane.position.y = y;
      this.scanProgress = k;
      if (k >= 1) {
        shared.uScanOn.value = 0;
        this.scanPlane.visible = false;
        const done = this.scan.resolve;
        this.scan = null;
        done();
      }
    }

    this.color.lerp(this.targetColor, 1 - Math.pow(0.02, dt));
    this.thyroidMat.uniforms.uColor.value.copy(this.color);
    this.glow.material.color.copy(this.color);
    this.glow.material.opacity = 0.14 + 0.04 * Math.sin(t * this.thyroidMat.uniforms.uPulseSpeed.value);

    // gentle idle sway unless the user is (or just was) rotating the view
    const idle = !this.dragging && performance.now() - this.lastInteraction > 6000;
    if (this.focus) this.body.rotation.y += (0 - this.body.rotation.y) * 0.12;
    else if (idle) this.body.rotation.y += (Math.sin(t * 0.2) * 0.35 - this.body.rotation.y) * 0.02;

    // light up focused structures, fade the rest back
    const kh = 1 - Math.pow(0.004, dt);
    for (const [name, mesh] of Object.entries(this.meshes)) {
      const m = mesh.material, r = m.userData.rest;
      if (!r) continue;
      m.userData.h += ((this.focus?.includes(name) ? 1 : 0) - m.userData.h) * kh;
      m.uniforms.uIntensity.value = r.intensity * (1 + 2.2 * m.userData.h);
      m.uniforms.uBase.value = r.base + 0.3 * m.userData.h;
    }
    if (this.link) {
      const on = this.focus?.includes("pituitary") ? 0.85 : 0;
      this.link.material.opacity += (on - this.link.material.opacity) * kh;
      this.link.material.dashOffset = -t * 0.12;
    }

    if (this.camGoal && !this.dragging) {
      const k = 1 - Math.pow(0.08, dt);
      this.camera.position.lerp(this.camGoal.pos, k);
      this.controls.target.lerp(this.camGoal.target, k);
      if (this.camera.position.distanceTo(this.camGoal.pos) < 0.005) this.camGoal = null;
    }
    this.controls.update();
    if (this.blood) {
      const d = this.camera.position.distanceTo(this.controls.target);
      this.blood.update(dt, t, 1 - THREE.MathUtils.smoothstep(d, 4.6, 6.2));  // only when zoomed in
    }
    this.composer.render();
    if (this.onFrame) this.onFrame();
  }
}
