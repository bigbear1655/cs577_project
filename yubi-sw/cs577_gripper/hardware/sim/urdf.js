// Minimal URDF loader for three.js: links, joints (fixed / revolute / continuous / prismatic), <mimic>, STL meshes,
// materials with rgba. Mesh paths may be relative to the URDF or package://<name>/... (mapped by `packages`).
import * as THREE from 'three';
import { STLLoader } from 'three/addons/loaders/STLLoader.js';

const vec = (s, d) => (s ? s.trim().split(/\s+/).map(Number) : d.slice());
const kids = (el, tag) => Array.from(el.children).filter((c) => c.tagName === tag);
const kid = (el, tag) => kids(el, tag)[0] || null;

function applyOrigin(obj, el) {
  const xyz = vec(el && el.getAttribute('xyz'), [0, 0, 0]);
  const rpy = vec(el && el.getAttribute('rpy'), [0, 0, 0]);
  obj.position.set(xyz[0], xyz[1], xyz[2]);
  obj.rotation.set(rpy[0], rpy[1], rpy[2], 'ZYX');   // URDF rpy = Rz(y) * Ry(p) * Rx(r)
}

export async function loadURDF(url, { packages = {}, onProgress = () => {}, visualLinks } = {}) {
  const base = new URL(url, location.href);
  const res = await fetch(base);
  if (!res.ok) throw new Error(`URDF ${res.status}: ${base}`);
  const xml = new DOMParser().parseFromString(await res.text(), 'application/xml');
  if (xml.querySelector('parsererror')) throw new Error('URDF XML parse error');
  const robotEl = xml.documentElement;

  const resolve = (fn) => {
    if (fn.startsWith('package://')) {
      const rest = fn.slice('package://'.length);
      const i = rest.indexOf('/');
      const pkg = rest.slice(0, i);
      if (!(pkg in packages)) throw new Error(`unknown package ${pkg}`);
      return new URL(rest.slice(i + 1), new URL(packages[pkg], location.href)).href;
    }
    return new URL(fn, base).href;
  };

  const materials = {};
  for (const m of kids(robotEl, 'material')) {
    const c = kid(m, 'color');
    if (c) materials[m.getAttribute('name')] = vec(c.getAttribute('rgba'), [0.7, 0.7, 0.7, 1]);
  }

  const links = {};
  const jobs = [];
  for (const el of kids(robotEl, 'link')) {
    const name = el.getAttribute('name');
    const group = new THREE.Group();
    group.name = name;
    links[name] = { name, group, visuals: [] };
    if (visualLinks && !visualLinks.includes(name)) continue;
    for (const v of kids(el, 'visual')) {
      const geom = kid(v, 'geometry');
      const meshEl = geom && kid(geom, 'mesh');
      if (!meshEl) continue;
      const holder = new THREE.Group();
      applyOrigin(holder, kid(v, 'origin'));
      const sc = vec(meshEl.getAttribute('scale'), [1, 1, 1]);
      holder.scale.set(sc[0], sc[1], sc[2]);
      let rgba = [0.7, 0.7, 0.7, 1];
      const matEl = kid(v, 'material');
      if (matEl) {
        const c = kid(matEl, 'color');
        rgba = c ? vec(c.getAttribute('rgba'), rgba) : materials[matEl.getAttribute('name')] || rgba;
      }
      group.add(holder);
      const vis = { name: v.getAttribute('name') || '', link: name, holder, rgba, mesh: null };
      links[name].visuals.push(vis);
      jobs.push({ url: resolve(meshEl.getAttribute('filename')), vis });
    }
  }

  const joints = {};
  const childOf = new Set();
  for (const el of kids(robotEl, 'joint')) {
    const name = el.getAttribute('name');
    const type = el.getAttribute('type');
    const parent = kid(el, 'parent').getAttribute('link');
    const child = kid(el, 'child').getAttribute('link');
    const axisEl = kid(el, 'axis');
    const axis = new THREE.Vector3(...vec(axisEl && axisEl.getAttribute('xyz'), [1, 0, 0])).normalize();
    const limEl = kid(el, 'limit');
    const mimEl = kid(el, 'mimic');
    const origin = new THREE.Group();
    origin.name = `joint:${name}`;
    applyOrigin(origin, kid(el, 'origin'));
    const motion = new THREE.Group();
    origin.add(motion);
    links[parent].group.add(origin);
    motion.add(links[child].group);
    childOf.add(child);
    joints[name] = {
      name, type, parent, child, axis, origin, motion, value: 0,
      lower: limEl && limEl.hasAttribute('lower') ? +limEl.getAttribute('lower') : null,
      upper: limEl && limEl.hasAttribute('upper') ? +limEl.getAttribute('upper') : null,
      mimic: mimEl ? { joint: mimEl.getAttribute('joint'), multiplier: +(mimEl.getAttribute('multiplier') ?? 1), offset: +(mimEl.getAttribute('offset') ?? 0) } : null,
    };
  }
  const rootName = Object.keys(links).find((n) => !childOf.has(n));
  const root = links[rootName].group;

  // meshes
  const loader = new STLLoader();
  let done = 0;
  await Promise.all(jobs.map(async ({ url: u, vis }) => {
    const r = await fetch(u);
    if (!r.ok) throw new Error(`mesh ${r.status}: ${u}`);
    const geo = loader.parse(await r.arrayBuffer());
    geo.computeBoundingSphere();
    const [cr, cg, cb, ca] = vis.rgba;
    const metal = /__metal$/.test(vis.name);
    const mat = new THREE.MeshStandardMaterial({
      color: new THREE.Color(cr, cg, cb), roughness: metal ? 0.35 : 0.62, metalness: metal ? 0.55 : 0.04,
      transparent: ca < 1, opacity: ca, depthWrite: ca >= 1, side: THREE.DoubleSide,
    });
    const mesh = new THREE.Mesh(geo, mat);
    mesh.name = vis.name;
    vis.mesh = mesh;
    vis.holder.add(mesh);
    onProgress(++done, jobs.length);
  }));

  function effective(name, seen = 0) {
    const j = joints[name];
    if (!j.mimic || seen > 8) return j.value;
    return effective(j.mimic.joint, seen + 1) * j.mimic.multiplier + j.mimic.offset;
  }
  function update() {
    for (const j of Object.values(joints)) {
      const q = effective(j.name);
      if (j.type === 'prismatic') {
        j.motion.position.copy(j.axis).multiplyScalar(q);
      } else if (j.type === 'revolute' || j.type === 'continuous') {
        j.motion.quaternion.setFromAxisAngle(j.axis, q);
      }
    }
  }
  function setJoints(values) {
    for (const [k, v] of Object.entries(values)) if (joints[k]) joints[k].value = v;
    update();
  }
  const visuals = Object.values(links).flatMap((l) => l.visuals);
  return { root, links, joints, visuals, setJoints, effective };
}
