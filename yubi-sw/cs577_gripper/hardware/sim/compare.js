// Fingertip comparison: robot vs handheld URDF at the zero pose, with fingertip front planes, the R-L offset,
// and how each URDF tcp link is defined (root frame, tcp_joint offset, fingertip end points and their midpoint).
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { CSS2DRenderer, CSS2DObject } from 'three/addons/renderers/CSS2DRenderer.js';
import { STLLoader } from 'three/addons/loaders/STLLoader.js';
import { loadURDF } from './urdf.js';

const MODELS = {
  hand: { url: '../handheld_gripper_description/urdf/handheld_gripper.urdf',
          packages: { handheld_gripper_description: '../handheld_gripper_description/' } },
  robot: { url: '../robot_gripper_description/urdf/robot_gripper.urdf',
           packages: { robot_gripper_description: '../robot_gripper_description/' } },
};
const COLORS = { L: 0x4f8cf7, R: 0xf08a3c, Lm: 0x9cc0ff, Rm: 0xffc08f, body: 0x8a909c, tcp: 0xe04fd0, end: 0xffffff, link: 0xffd34d, ctrl: 0x3fbf7f, grip: 0xff6b9a };
// official PICO 4U model in the grip frame, written by tools/pico_grip_alignment.py --write-mesh (not committed)
const PICO_MODEL_URL = 'generated/pico4u_right_grip.stl';
const ROOT_NAME = { hand: 'handheld_root', robot: 'robot_gripper_root' };
const SIDE_OFFSET = 0.08;   // m, along y in the side-by-side mode
const JOINTS = ['grasp', 'vertical', 'L_tip', 'R_tip'];
const $ = (id) => document.getElementById(id);

// ---------------------------------------------------------------- scene (ROS axes: z up)
const view = $('view');
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
view.prepend(renderer.domElement);
const labels = new CSS2DRenderer();
labels.domElement.style.cssText = 'position:absolute;inset:0;pointer-events:none';
view.appendChild(labels.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x15171c);
const camera = new THREE.PerspectiveCamera(30, 1, 0.002, 20);
camera.up.set(0, 0, 1);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
scene.add(new THREE.HemisphereLight(0xffffff, 0x2a2f3a, 1.2));
const key = new THREE.DirectionalLight(0xffffff, 1.4);
key.position.set(1, 1.5, 2);
scene.add(key);
const grid = new THREE.GridHelper(0.4, 40, 0x3a4050, 0x262a33);
grid.rotation.x = Math.PI / 2;
scene.add(grid);

function resize() {
  const w = view.clientWidth, h = view.clientHeight;
  renderer.setSize(w, h, false);
  labels.setSize(w, h);
  camera.aspect = w / Math.max(h, 1);
  camera.updateProjectionMatrix();
}
new ResizeObserver(resize).observe(view);

let centre = new THREE.Vector3(), radius = 0.1, currentView = 'top';
const VIEWS = { top: [-0.0001, 0, 1], side: [0, -1, 0.0001], front: [1, 0.0001, 0.0001], iso: [0.9, 0.8, 0.7] };
function setView(name) {
  currentView = name;
  const d = new THREE.Vector3(...VIEWS[name]).normalize();
  camera.position.copy(centre).addScaledVector(d, radius * 3.2);
  controls.target.copy(centre);
  controls.update();
}
document.querySelectorAll('#views button').forEach((b) => b.addEventListener('click', () => setView(b.dataset.view)));

function label(text, color) {
  const el = document.createElement('div');
  el.className = 'lbl';
  el.style.color = color;
  el.textContent = text;
  return new CSS2DObject(el);
}

// ---------------------------------------------------------------- per-model decorations
const fmt = (v) => `(${[v.x, v.y, v.z].map((c) => (c * 1000).toFixed(1)).join(', ')})`;

function onTop(obj, order = 12) {
  obj.renderOrder = order;
  obj.material.depthTest = false;
  obj.material.transparent = true;
  return obj;
}

function dot(color, r) {
  return onTop(new THREE.Mesh(new THREE.SphereGeometry(r, 16, 10), new THREE.MeshBasicMaterial({ color })));
}

// How the TCP is defined: root frame, root -> tcp_joint offset, fingertip end points and their midpoint.
// Everything lives in the root group, so coordinates are root-frame coordinates.
function decorateDefinition(model, name) {
  const g = new THREE.Group();
  model.root.add(g);
  const axes = new THREE.AxesHelper(0.03);
  axes.material.depthTest = false; axes.renderOrder = 12;
  g.add(axes, dot(COLORS.link, 0.002));
  const rootTag = label(ROOT_NAME[name], '#ffd34d');
  rootTag.position.set(0, 0, -0.008);
  g.add(rootTag);

  const t = model.tcpLocal;
  const link = new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), t.clone()]),
    new THREE.LineDashedMaterial({ color: COLORS.link, dashSize: 0.004, gapSize: 0.0025 }));
  link.computeLineDistances();
  g.add(onTop(link));
  // the same offset split into its x / y / z legs, so the tcp_joint numbers can be read off
  const legs = [new THREE.Vector3(), new THREE.Vector3(t.x, 0, 0), new THREE.Vector3(t.x, t.y, 0), t.clone()];
  g.add(onTop(new THREE.Line(new THREE.BufferGeometry().setFromPoints(legs),
    new THREE.LineBasicMaterial({ color: COLORS.link, opacity: 0.45 }))));
  const linkTag = label(`tcp_joint xyz = ${fmt(t)} mm`, '#ffd34d');
  linkTag.position.copy(t).multiplyScalar(0.5);
  g.add(linkTag);

  const endL = dot(COLORS.end, 0.0018), endR = dot(COLORS.end, 0.0018), mid = dot(COLORS.end, 0.0014);
  const span = onTop(new THREE.Line(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: COLORS.end })));
  const midTag = label('', '#ffffff');
  g.add(endL, endR, mid, span, midTag);
  const tags = [rootTag, linkTag, midTag];
  const ctrl = model.links.vr_controller;
  if (ctrl) {   // PICO controller frame (vr_controller_mount), where the tracked pose is assumed to be
    const cAxes = new THREE.AxesHelper(0.03);
    cAxes.material.depthTest = false; cAxes.renderOrder = 12;
    const cTag = label('vr_controller (컨트롤러 STL 좌표계)', '#3fbf7f');
    cTag.position.set(0, 0, 0.006);
    const cg = new THREE.Group();
    cg.add(cAxes, dot(COLORS.ctrl, 0.0025), cTag);
    ctrl.group.add(cg);
    const c = ctrl.group.getWorldPosition(new THREE.Vector3());   // root sits at the origin here
    const cLine = new THREE.Line(new THREE.BufferGeometry().setFromPoints([c, model.tcpLocal.clone()]),
      new THREE.LineDashedMaterial({ color: COLORS.ctrl, dashSize: 0.004, gapSize: 0.0025 }));
    cLine.computeLineDistances();
    g.add(onTop(cLine));
    model.ctrlLocal = c;
    model.ctrlGroup = cg;
    tags.push(cTag);
  }
  const grip = model.links.pico_grip;
  if (grip) {   // the frame PICO actually reports (OpenXR grip pose), from the SDK controller model
    const gAxes = new THREE.AxesHelper(0.04);
    gAxes.material.depthTest = false; gAxes.renderOrder = 13;
    const gTag = label('pico_grip (PICO가 주는 자세 원점)', '#ff6b9a');
    gTag.position.set(0, 0, -0.01);
    const gg = new THREE.Group();
    gg.add(gAxes, dot(COLORS.grip, 0.003), gTag);
    grip.group.add(gg);
    new STLLoader().load(PICO_MODEL_URL, (geometry) => {
      const mesh = new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({ color: COLORS.grip, wireframe: true, transparent: true, opacity: 0.35 }));
      gg.add(mesh);
    }, undefined, () => console.info(`${PICO_MODEL_URL} not found; run tools/pico_grip_alignment.py --write-mesh`));
    model.gripLocal = grip.group.getWorldPosition(new THREE.Vector3());
    model.gripGroup = gg;
    tags.push(gTag);
  }
  const cam = model.links.gopro_optical_frame;
  if (cam) {   // ROS optical frame: blue z = lens axis (15 deg down), red x = image right, green y = image down
    const camAxes = new THREE.AxesHelper(0.04);
    camAxes.material.depthTest = false; camAxes.renderOrder = 12;
    const camTag = label('gopro_optical_frame (z = 광축)', '#9ad0ff');
    camTag.position.set(0, -0.008, 0);
    const camGroup = new THREE.Group();
    camGroup.add(camAxes, camTag);
    cam.group.add(camGroup);
    model.camGroup = camGroup;
    tags.push(camTag);
  }
  model.def = { group: g, endL, endR, mid, span, midTag, tags };
}

// Fingertip end point = centre (y, z) of the front face (vertices within 1 mm of the foremost x), root frame.
// The bounding-box centre is not used because the handheld tip mesh extends far below the front face.
const _v = new THREE.Vector3();
function tipEnd(model, kind) {
  const mesh = model.visuals.find((x) => x.kind === kind).mesh;
  const pos = mesh.geometry.attributes.position;
  const at = (i) => _v.fromBufferAttribute(pos, i).applyMatrix4(mesh.matrixWorld).sub(model.root.position);
  let maxX = -Infinity;
  for (let i = 0; i < pos.count; i++) maxX = Math.max(maxX, at(i).x);
  let y0 = Infinity, y1 = -Infinity, z0 = Infinity, z1 = -Infinity;
  for (let i = 0; i < pos.count; i++) {
    const p = at(i);
    if (p.x < maxX - 0.001) continue;
    y0 = Math.min(y0, p.y); y1 = Math.max(y1, p.y); z0 = Math.min(z0, p.z); z1 = Math.max(z1, p.z);
  }
  return new THREE.Vector3(maxX, (y0 + y1) / 2, (z0 + z1) / 2);
}

function updateDefinition(model) {
  const L = tipEnd(model, 'L'), R = tipEnd(model, 'R'), M = L.clone().add(R).multiplyScalar(0.5);
  const d = model.def;
  d.endL.position.copy(L); d.endR.position.copy(R); d.mid.position.copy(M);
  d.span.geometry.setFromPoints([L, R]);
  const off = M.distanceTo(model.tcpLocal) * 1000;
  d.midTag.element.textContent = off < 0.5 ? '끝점 중간 = TCP' : `끝점 중간 (TCP와 ${off.toFixed(1)} mm)`;
  d.midTag.position.copy(M).add(new THREE.Vector3(0.004, 0, -0.008));
  model.ends = { L, R, M };
}

function classify(name) {
  if (/^L_tip__printed$/.test(name)) return 'L';
  if (/^R_tip__printed$/.test(name)) return 'R';
  if (/^L_tip__metal$/.test(name)) return 'Lm';
  if (/^R_tip__metal$/.test(name)) return 'Rm';
  if (/controller/.test(name)) return 'ctrl';
  return 'body';
}

function decorate(model) {
  for (const v of model.visuals) {
    if (!v.mesh) continue;
    v.kind = classify(v.name);
    if (v.kind === 'ctrl') {
      v.mesh.material = new THREE.MeshStandardMaterial({ color: COLORS.ctrl, roughness: 0.6, transparent: true, opacity: 0.55, depthWrite: false, side: THREE.DoubleSide });
    } else if (v.kind !== 'body') {
      v.mesh.material = new THREE.MeshStandardMaterial({ color: COLORS[v.kind], roughness: 0.5, metalness: v.kind.endsWith('m') ? 0.4 : 0.05 });
    } else if (!/gopro/.test(v.name)) {
      v.mesh.material = new THREE.MeshStandardMaterial({ color: COLORS.body, roughness: 0.7, transparent: true, opacity: 0.12, depthWrite: false, side: THREE.DoubleSide });
    }
  }
  const tcp = model.links.tcp.group;
  tcp.add(new THREE.AxesHelper(0.02));
  const dot = new THREE.Mesh(new THREE.SphereGeometry(0.0025, 20, 12), new THREE.MeshBasicMaterial({ color: COLORS.tcp, depthTest: false }));
  dot.renderOrder = 10;
  tcp.add(dot);
  const tag = label('TCP', '#e04fd0');
  tag.position.set(0.004, 0, 0.008);
  tcp.add(tag);
  model.tcpTag = tag;

  model.planes = {};
  for (const side of ['L', 'R']) {
    const plane = new THREE.Mesh(new THREE.PlaneGeometry(1, 1),
      new THREE.MeshBasicMaterial({ color: COLORS[side], transparent: true, opacity: 0.28, side: THREE.DoubleSide, depthWrite: false }));
    plane.rotation.y = Math.PI / 2;   // plane normal along x
    const tagEl = label('', side === 'L' ? '#9cc0ff' : '#ffc08f');
    scene.add(plane, tagEl);
    model.planes[side] = { plane, tag: tagEl };
  }
  model.dim = new THREE.Line(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: 0xffffff, depthTest: false }));
  model.dim.renderOrder = 11;
  model.dimTag = label('', '#ffffff');
  scene.add(model.dim, model.dimTag);
}

const box = new THREE.Box3();
function rootBox(model, kind) {
  const v = model.visuals.find((x) => x.kind === kind);
  box.setFromObject(v.mesh);
  return box.clone().translate(model.root.position.clone().negate());   // roots are never rotated here
}

function measure(model) {
  scene.updateMatrixWorld(true);
  const out = {};
  for (const kind of ['L', 'R', 'Lm', 'Rm']) out[kind] = rootBox(model, kind);
  for (const side of ['L', 'R']) {
    const b = out[side], p = model.planes[side];
    const size = b.getSize(new THREE.Vector3());
    p.plane.scale.set(size.z + 0.012, size.y + 0.012, 1);   // after rotation.y: local x->-z, local y->y
    p.plane.position.set(b.max.x, (b.min.y + b.max.y) / 2, (b.min.z + b.max.z) / 2).add(model.root.position);
    p.tag.element.textContent = `${side} 앞면 x = ${(b.max.x * 1000).toFixed(1)} mm`;
    p.tag.position.set(b.max.x + 0.004, side === 'L' ? b.max.y + 0.006 : b.min.y - 0.006, (b.min.z + b.max.z) / 2)
      .add(model.root.position);
  }
  const zTop = Math.max(out.L.max.z, out.R.max.z) + 0.008;
  const yMid = (out.L.max.y + out.L.min.y + out.R.max.y + out.R.min.y) / 4;
  const a = new THREE.Vector3(out.L.max.x, yMid, zTop).add(model.root.position);
  const b = new THREE.Vector3(out.R.max.x, yMid, zTop).add(model.root.position);
  model.dim.geometry.setFromPoints([a, b]);
  const d = (out.R.max.x - out.L.max.x) * 1000;
  model.dimTag.element.textContent = `Δ ${d >= 0 ? '+' : ''}${d.toFixed(1)} mm`;
  model.dimTag.position.copy(a).add(b).multiplyScalar(0.5).add(new THREE.Vector3(0, 0, 0.006));
  updateDefinition(model);
  return { ...out, delta: d };
}

// ---------------------------------------------------------------- UI
const ui = { mode: 'robot', body: true, metal: true, def: true };
let models = {};

function apply() {
  const show = { robot: ui.mode !== 'hand', hand: ui.mode !== 'robot' };
  const offset = { robot: ui.mode === 'side' ? -SIDE_OFFSET : 0, hand: ui.mode === 'side' ? SIDE_OFFSET : 0 };
  for (const [name, m] of Object.entries(models)) {
    m.root.visible = show[name];
    for (const p of Object.values(m.planes)) p.plane.visible = show[name];
    m.dim.visible = m.dimTag.visible = show[name];
    for (const p of Object.values(m.planes)) p.tag.visible = show[name];
    m.tcpTag.visible = show[name];
    m.def.group.visible = ui.def;
    if (m.ctrlGroup) m.ctrlGroup.visible = ui.def;
    if (m.camGroup) m.camGroup.visible = ui.def;
    if (m.gripGroup) m.gripGroup.visible = ui.def;
    for (const tag of m.def.tags) tag.visible = show[name] && ui.def;
    for (const v of m.visuals) {
      if (!v.mesh) continue;
      if (v.kind === 'body') v.mesh.visible = ui.body;
      if (v.kind === 'Lm' || v.kind === 'Rm') v.mesh.visible = ui.metal;
    }
    // TCP at the world origin (overlay and single modes); side-by-side shifts each model along y
    m.root.position.copy(m.tcpLocal).negate().add(new THREE.Vector3(0, offset[name], 0));
  }
  update();
  frame();
}

function update() {
  const r = measure(models.robot);
  measure(models.hand);
  for (const [name, s] of [['hand', 'H'], ['robot', 'R']]) {
    const m = models[name];
    $(`eL${s}`).textContent = fmt(m.ends.L);
    $(`eR${s}`).textContent = fmt(m.ends.R);
    $(`m${s}`).textContent = fmt(m.ends.M);
    $(`d${s}`).textContent = `${(m.ends.M.distanceTo(m.tcpLocal) * 1000).toFixed(1)} mm`;
  }
  $('delta').textContent = `${r.delta >= 0 ? '+' : ''}${r.delta.toFixed(1)} mm`;
  $('delta').className = `big ${Math.abs(r.delta) < 0.5 ? 'ok' : 'bad'}`;
  $('lx').textContent = `${(r.L.max.x * 1000).toFixed(1)} mm`;
  $('rx').textContent = `${(r.R.max.x * 1000).toFixed(1)} mm`;
  $('lmx').textContent = `${(r.Lm.max.x * 1000).toFixed(1)} mm`;
  $('rmx').textContent = `${(r.Rm.max.x * 1000).toFixed(1)} mm`;
}

function frame() {
  const target = new THREE.Box3();
  for (const m of Object.values(models)) {
    if (!m.root.visible) continue;
    for (const kind of ['L', 'R']) target.union(rootBox(m, kind).translate(m.root.position));
    if (ui.def) target.expandByPoint(m.root.position);   // root origin of the tcp_joint arrow
    if (ui.def && m.ctrlLocal) target.expandByPoint(m.ctrlLocal.clone().add(m.root.position));
  }
  centre = target.getCenter(new THREE.Vector3());
  radius = Math.max(target.getSize(new THREE.Vector3()).length() * 0.9, 0.05);
  setView(currentView);
}

function buildSliders(robot) {
  const host = $('sliders');
  for (const name of JOINTS) {
    const j = robot.joints[name];
    const row = document.createElement('div');
    row.className = 'sl';
    row.innerHTML = `<span>${name}</span><input type="range" step="0.1"><span>0.0</span>`;
    const r = row.querySelector('input'), out = row.querySelector('span:last-child');
    r.min = (j.lower * 1000).toFixed(1);
    r.max = (j.upper * 1000).toFixed(1);
    r.value = 0;
    r.addEventListener('input', () => {
      robot.setJoints({ [name]: +r.value / 1000 });
      out.textContent = (+r.value).toFixed(1);
      update();
    });
    host.appendChild(row);
    j.slider = { r, out };
  }
  const set = (vals) => {
    for (const name of JOINTS) {
      const v = vals[name] ?? 0, s = robot.joints[name].slider;
      s.r.value = v; s.out.textContent = v.toFixed(1);
    }
    robot.setJoints(Object.fromEntries(JOINTS.map((n) => [n, (vals[n] ?? 0) / 1000])));
    update();
  };
  $('zero').addEventListener('click', () => set({}));
}

function modeButtons() {
  const btn = { robot: $('mRobot'), hand: $('mHand'), side: $('mSide'), both: $('mBoth') };
  for (const [mode, b] of Object.entries(btn)) {
    b.addEventListener('click', () => {
      ui.mode = mode;
      Object.values(btn).forEach((x) => x.classList.toggle('on', x === b));
      apply();
    });
  }
  $('body').addEventListener('change', (e) => { ui.body = e.target.checked; apply(); });
  $('metal').addEventListener('change', (e) => { ui.metal = e.target.checked; apply(); });
  $('def').addEventListener('change', (e) => { ui.def = e.target.checked; apply(); });
}

async function main() {
  try {
    const [hand, robot] = await Promise.all([
      loadURDF(MODELS.hand.url, { packages: MODELS.hand.packages }),
      loadURDF(MODELS.robot.url, { packages: MODELS.robot.packages }),
    ]);
    models = { hand, robot };
    for (const [name, m] of Object.entries(models)) {
      if (!m.links.tcp) throw new Error(`${name} URDF has no tcp link`);
      scene.add(m.root);
      m.setJoints({});
      decorate(m);
      scene.updateMatrixWorld(true);
      m.tcpLocal = m.links.tcp.group.getWorldPosition(new THREE.Vector3());
      decorateDefinition(m, name);
      $(name === 'hand' ? 'pH' : 'pR').textContent = ROOT_NAME[name];
      if (m.ctrlLocal) $(name === 'hand' ? 'cH' : 'cR').textContent = fmt(m.ctrlLocal);
      if (m.gripLocal) $(name === 'hand' ? 'gH' : 'gR').textContent = fmt(m.gripLocal);
    }
    $('tcpH').textContent = fmt(hand.tcpLocal);
    $('tcpR').textContent = fmt(robot.tcpLocal);
    buildSliders(robot);
    modeButtons();
    const params = new URLSearchParams(location.search);   // e.g. ?mode=both&view=iso
    if (VIEWS[params.get('view')]) currentView = params.get('view');
    const startMode = { robot: 'mRobot', hand: 'mHand', side: 'mSide', both: 'mBoth' }[params.get('mode')];
    $('loading').remove();
    $('status').textContent = '준비됨';
    resize();
    apply();
    if (startMode) $(startMode).click();
    document.body.dataset.ready = '1';
  } catch (err) {
    $('loading').textContent = `불러오기 실패: ${err.message}`;
    $('status').textContent = '오류';
    console.error(err);
  }
}

renderer.setAnimationLoop(() => {
  controls.update();
  renderer.render(scene, camera);
  labels.render(scene, camera);
});
main();
