// ThyroScan — what you see when you zoom in: blood flowing through the neck arteries
// (red and white blood cells) and the hormones the model looks at, released by their glands.
//   TSH  : pituitary -> thyroid   (rate follows the patient's TSH)
//   T4   : thyroid  -> blood      (rate follows TT4)
//   T3   : thyroid  -> blood      (rate follows T3)
// Cells and hormone particles are drawn bigger than life so they can be seen at neck scale.
import * as THREE from "three";

export const HORMONE_COLORS = { TSH: "#64d2ff", TT4: "#f5c542", T3: "#b78cff" };
// mid-normal value -> "1×" release; v / mid gives the release factor
const MID = { TSH: 1.5, TT4: 105, T3: 2.0 };
const BASE_RATE = { TSH: 7, TT4: 10, T3: 6 };   // particles per second at 1×
/** release factor vs mid-normal (null when not tested) */
export const releaseFactors = (levels) =>
  Object.fromEntries(Object.keys(MID).map((k) => [k, levels[k] == null ? null : levels[k] / MID[k]]));

// Carotid arteries (centre lines traced from the BodyParts3D vessel meshes), flowing upward,
// plus the superior thyroid arteries branching into the top of each lobe.
const RIGHT = [[0.24, -0.75, 0.12], [0.26, -0.4, 0.15], [0.28, -0.1, 0.13], [0.31, 0.15, 0.09], [0.35, 0.42, 0.055],
  [0.3, 0.7, 0.05], [0.23, 0.9, 0.03], [0.16, 1.03, -0.03], [0.13, 1.18, 0.03], [0.13, 1.33, 0.1]];
const BRANCH = [[0.3, 0.24, 0.09], [0.24, 0.24, 0.12], [0.17, 0.2, 0.13], [0.12, 0.15, 0.12]];
const mirror = (pts) => pts.map(([x, y, z]) => [-x, y, z]);
const curve = (pts) => new THREE.CatmullRomCurve3(pts.map((p) => new THREE.Vector3(...p)), false, "centripetal");

function rbcGeometry() {
  // Evans–Fung biconcave disc: thin in the middle, thick rim
  const h = (r) => 0.5 * Math.sqrt(Math.max(0, 1 - r * r)) * (0.21 + 2.0 * r * r - 1.12 * r ** 4);
  const pts = [];
  const N = 14;
  for (let i = 0; i <= N; i++) { const r = i / N; pts.push(new THREE.Vector2(Math.max(r, 1e-3), h(r))); }
  for (let i = N - 1; i >= 0; i--) { const r = i / N; pts.push(new THREE.Vector2(Math.max(r, 1e-3), -h(r))); }
  const g = new THREE.LatheGeometry(pts, 22);
  g.computeVertexNormals();
  return g;
}

function wbcGeometry() {
  // lumpy sphere: leukocytes have a ruffled, uneven membrane
  const g = new THREE.IcosahedronGeometry(1, 3);
  const p = g.attributes.position, v = new THREE.Vector3();
  for (let i = 0; i < p.count; i++) {
    v.fromBufferAttribute(p, i).normalize();
    const n = 1 + 0.09 * Math.sin(v.x * 9 + 1.3) * Math.sin(v.y * 8 + 0.4) * Math.sin(v.z * 10 + 2.1) + 0.04 * Math.sin(v.x * 23 + v.y * 19);
    p.setXYZ(i, v.x * n, v.y * n, v.z * n);
  }
  g.computeVertexNormals();
  return g;
}

const WALL_VERT = `
  varying vec3 vN; varying vec3 vV;
  void main(){ vec4 w = modelMatrix*vec4(position,1.); vN = normalize(mat3(modelMatrix)*normal);
    vV = normalize(cameraPosition-w.xyz); gl_Position = projectionMatrix*viewMatrix*w; }`;
const WALL_FRAG = `
  varying vec3 vN; varying vec3 vV; uniform vec3 uColor; uniform float uOpacity;
  void main(){ float f = pow(1.0-abs(dot(normalize(vN),normalize(vV))), 2.2);
    gl_FragColor = vec4(uColor, (0.015 + 0.22*f) * uOpacity); }`;

const DOT_VERT = `
  attribute float aAlpha; attribute float aSize; uniform float uScale; varying float vA;
  void main(){ vec4 mv = modelViewMatrix*vec4(position,1.); gl_PointSize = aSize*uScale/-mv.z;
    vA = aAlpha; gl_Position = projectionMatrix*mv; }`;
const DOT_FRAG = `
  uniform vec3 uColor; uniform float uOpacity; varying float vA;
  void main(){ float d = length(gl_PointCoord-0.5); if (d > 0.5) discard;
    float a = smoothstep(0.5, 0.0, d); float core = smoothstep(0.22, 0.0, d);
    gl_FragColor = vec4(uColor*(0.7+0.9*core), a*a*vA*uOpacity); }`;

/** One hormone: a pool of glowing particles that are released at a rate and travel a path. */
class HormoneStream {
  constructor(color, size, spawn, n = 260) {
    this.n = n; this.spawn = spawn; this.rate = 0; this.acc = 0;
    this.life = new Float32Array(n).fill(-1);
    this.dur = new Float32Array(n);
    this.data = Array.from({ length: n }, () => ({}));
    const g = new THREE.BufferGeometry();
    this.pos = new THREE.BufferAttribute(new Float32Array(n * 3), 3).setUsage(THREE.DynamicDrawUsage);
    this.alpha = new THREE.BufferAttribute(new Float32Array(n), 1).setUsage(THREE.DynamicDrawUsage);
    const sizes = new Float32Array(n).map(() => size * (0.75 + Math.random() * 0.5));
    g.setAttribute("position", this.pos);
    g.setAttribute("aAlpha", this.alpha);
    g.setAttribute("aSize", new THREE.BufferAttribute(sizes, 1));
    this.mat = new THREE.ShaderMaterial({
      vertexShader: DOT_VERT, fragmentShader: DOT_FRAG, transparent: true, depthWrite: false,
      blending: THREE.AdditiveBlending,
      uniforms: { uColor: { value: new THREE.Color(color) }, uOpacity: { value: 0 }, uScale: { value: 500 } },
    });
    this.points = new THREE.Points(g, this.mat);
    this.points.frustumCulled = false;
    this.points.renderOrder = 4;
  }

  update(dt) {
    this.acc += this.rate * dt;
    for (let i = 0; i < this.n && this.acc >= 1; i++) {
      if (this.life[i] >= 0) continue;
      this.acc -= 1;
      this.life[i] = 0;
      this.dur[i] = this.spawn(this.data[i]);
    }
    this.acc = Math.min(this.acc, 3);
    const p = this.pos.array, a = this.alpha.array, v = new THREE.Vector3();
    for (let i = 0; i < this.n; i++) {
      if (this.life[i] < 0) { a[i] = 0; continue; }
      this.life[i] += dt;
      const k = this.life[i] / this.dur[i];
      if (k >= 1) { this.life[i] = -1; a[i] = 0; continue; }
      this.data[i].at(k, v);
      p[i * 3] = v.x; p[i * 3 + 1] = v.y; p[i * 3 + 2] = v.z;
      a[i] = Math.sin(Math.PI * Math.min(1, k * 1.15));
    }
    this.pos.needsUpdate = true;
    this.alpha.needsUpdate = true;
  }
}

export class Bloodstream {
  /**
   * @param parent       group the anatomy lives in (so everything sways together)
   * @param thyroidGeo   thyroid BufferGeometry (release points for T4/T3)
   * @param tshPath      curve from the pituitary to the thyroid
   */
  constructor(parent, { thyroidGeo, tshPath }) {
    this.group = new THREE.Group();
    parent.add(this.group);
    this.opacity = 0;

    // ---- vessels
    this.vessels = [
      { curve: curve(RIGHT), r: 0.042, cells: 150, speed: 0.11 },
      { curve: curve(mirror(RIGHT)), r: 0.042, cells: 150, speed: 0.11 },
      { curve: curve(BRANCH), r: 0.022, cells: 18, speed: 0.32 },
      { curve: curve(mirror(BRANCH)), r: 0.022, cells: 18, speed: 0.32 },
    ];
    this.wallMat = new THREE.ShaderMaterial({
      vertexShader: WALL_VERT, fragmentShader: WALL_FRAG, transparent: true, depthWrite: false,
      blending: THREE.AdditiveBlending, side: THREE.DoubleSide,
      uniforms: { uColor: { value: new THREE.Color("#ff6470") }, uOpacity: { value: 0 } },
    });
    for (const v of this.vessels) {
      v.frames = v.curve.computeFrenetFrames(200, false);
      const tube = new THREE.Mesh(new THREE.TubeGeometry(v.curve, 160, v.r, 14, false), this.wallMat);
      tube.renderOrder = 3;
      this.group.add(tube);
    }

    // ---- cells
    this.light = new THREE.Group();
    const hemi = new THREE.HemisphereLight("#ffe9e9", "#3a1020", 1.6);
    const key = new THREE.DirectionalLight("#ffffff", 2.2);
    key.position.set(2, 3, 4);
    this.light.add(hemi, key);
    parent.parent ? parent.parent.add(this.light) : parent.add(this.light);

    this.rbcMat = new THREE.MeshStandardMaterial({ color: "#c4121f", roughness: 0.45, metalness: 0, transparent: true, opacity: 0,
      emissive: "#3a0006" });
    this.wbcMat = new THREE.MeshStandardMaterial({ color: "#b9b0d6", roughness: 0.8, metalness: 0, transparent: true, opacity: 0,
      emissive: "#000000" });
    this.cells = [];
    const total = this.vessels.reduce((s, v) => s + v.cells, 0);
    const wbcPerBig = 5;
    this.rbc = new THREE.InstancedMesh(rbcGeometry(), this.rbcMat, total);
    this.wbc = new THREE.InstancedMesh(wbcGeometry(), this.wbcMat, wbcPerBig * 2);
    for (const m of [this.rbc, this.wbc]) {
      m.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
      m.frustumCulled = false;
      m.renderOrder = 3;
      this.group.add(m);
    }
    const rand = (a, b) => a + Math.random() * (b - a);
    this.vessels.forEach((v, vi) => {
      for (let i = 0; i < v.cells; i++) {
        this.cells.push({ mesh: "rbc", v, u: Math.random(), speed: v.speed * rand(0.8, 1.2),
          // red cells crowd the centre of the stream
          rad: v.r * 0.62 * Math.sqrt(Math.random()), ang: rand(0, Math.PI * 2), angV: rand(-0.6, 0.6),
          axis: new THREE.Vector3(rand(-1, 1), rand(-1, 1), rand(-1, 1)).normalize(), spin: rand(0.6, 2.2), phase: rand(0, 6),
          scale: v.r > 0.03 ? rand(0.0145, 0.0165) : 0.0115 });
      }
      if (vi < 2) for (let i = 0; i < wbcPerBig; i++) {
        // white cells roll slowly along the wall ("margination")
        this.cells.push({ mesh: "wbc", v, u: (i + Math.random() * 0.5) / wbcPerBig, speed: v.speed * rand(0.3, 0.45),
          rad: v.r * 0.62, ang: rand(0, Math.PI * 2), angV: rand(-0.2, 0.2),
          axis: new THREE.Vector3(rand(-1, 1), rand(-1, 1), rand(-1, 1)).normalize(), spin: rand(0.3, 0.8), phase: rand(0, 6),
          scale: rand(0.018, 0.021) });
      }
    });

    // ---- hormones
    const vesselPts = [0, 1].flatMap((i) => this.vessels[i].curve.getSpacedPoints(120)).filter((p) => p.y > -0.45 && p.y < 0.45);
    const tp = thyroidGeo.attributes.position;
    const tmp = new THREE.Vector3();
    const releaseFromThyroid = (d) => {
      // leave the gland surface, bow outward, end in the nearest carotid
      d.a = new THREE.Vector3().fromBufferAttribute(tp, (Math.random() * tp.count) | 0);
      let best = vesselPts[0], bd = Infinity;
      for (const p of vesselPts) { const dd = p.distanceToSquared(d.a); if (dd < bd) { bd = dd; best = p; } }
      d.c = best.clone().add(new THREE.Vector3(rand(-0.02, 0.02), rand(0, 0.12), rand(-0.02, 0.02)));
      d.b = d.a.clone().lerp(d.c, 0.5).add(new THREE.Vector3(0, rand(0.02, 0.08), rand(0.04, 0.12)));
      d.at = (k, out) => {
        const e = 1 - (1 - k) * (1 - k);
        return out.copy(d.a).multiplyScalar((1 - e) ** 2)
          .add(tmp.copy(d.b).multiplyScalar(2 * (1 - e) * e))
          .add(d.c.clone().multiplyScalar(e * e));
      };
      return rand(1.8, 2.8);
    };
    const tsh = (d) => {
      const off = new THREE.Vector3(rand(-1, 1), rand(-1, 1), rand(-1, 1)).multiplyScalar(0.035);
      d.at = (k, out) => out.copy(tshPath.getPointAt(k)).addScaledVector(off, Math.sin(Math.PI * k) + 0.25);
      return rand(2.4, 3.2);
    };
    this.hormones = {
      TSH: new HormoneStream(HORMONE_COLORS.TSH, 0.03, tsh),
      TT4: new HormoneStream(HORMONE_COLORS.TT4, 0.026, releaseFromThyroid),
      T3: new HormoneStream(HORMONE_COLORS.T3, 0.022, releaseFromThyroid),
    };
    for (const h of Object.values(this.hormones)) this.group.add(h.points);
    this.setLevels({});

    this._m = new THREE.Matrix4(); this._q = new THREE.Quaternion(); this._p = new THREE.Vector3(); this._s = new THREE.Vector3();
  }

  /** levels: { TSH: number|null, TT4: number|null, T3: number|null }. Returns the release factor per hormone. */
  setLevels(levels) {
    const out = releaseFactors(levels);
    for (const [k, s] of Object.entries(this.hormones)) s.rate = BASE_RATE[k] * THREE.MathUtils.clamp(out[k] ?? 1, 0.04, 6);
    return out;
  }

  /** pixels per world unit at distance 1, for point sizes */
  setViewport(heightPx, fovDeg) {
    const s = heightPx / (2 * Math.tan(THREE.MathUtils.degToRad(fovDeg) / 2));
    for (const h of Object.values(this.hormones)) h.mat.uniforms.uScale.value = s;
  }

  update(dt, t, visible) {
    this.opacity += (visible - this.opacity) * (1 - Math.pow(0.02, dt));
    const o = this.opacity;
    this.group.visible = this.light.visible = o > 0.01;
    if (!this.group.visible) return;
    this.wallMat.uniforms.uOpacity.value = o;
    this.rbcMat.opacity = this.wbcMat.opacity = o;
    for (const h of Object.values(this.hormones)) { h.mat.uniforms.uOpacity.value = o; h.update(dt); }

    let ri = 0, wi = 0;
    const { _m: m, _q: q, _p: p, _s: s } = this;
    for (const c of this.cells) {
      c.u = (c.u + c.speed * dt / c.v.curve.getLength() * 2.2) % 1;
      c.ang += c.angV * dt;
      const fi = Math.min(200, Math.round(c.u * 200));
      const N = c.v.frames.normals[fi], B = c.v.frames.binormals[fi];
      c.v.curve.getPointAt(c.u, p);
      p.addScaledVector(N, Math.cos(c.ang) * c.rad).addScaledVector(B, Math.sin(c.ang) * c.rad);
      q.setFromAxisAngle(c.axis, c.phase + t * c.spin);
      // shrink in/out at the open ends of each vessel so cells don't pop
      const edge = Math.min(1, c.u / 0.04, (1 - c.u) / 0.04);
      s.setScalar(c.scale * edge);
      m.compose(p, q, s);
      if (c.mesh === "rbc") this.rbc.setMatrixAt(ri++, m); else this.wbc.setMatrixAt(wi++, m);
    }
    this.rbc.count = ri; this.wbc.count = wi;
    this.rbc.instanceMatrix.needsUpdate = this.wbc.instanceMatrix.needsUpdate = true;
  }
}
