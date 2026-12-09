import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { CSS2DObject, CSS2DRenderer } from 'three/addons/renderers/CSS2DRenderer.js';
import { loadURDF } from './urdf.js';

const packagePath = '../handheld_gripper_description/';
const frames = [
  { link: 'tcp', title: 'TCP', color: '#ffc77a', size: 0.04, show: true,
    description: '관절 0에서 양쪽 손끝 앞면 중심의 중간점' },
  { link: 'gopro_optical_frame', title: 'HERO9 광학 프레임', color: '#98dcff', size: 0.045, show: true,
    description: '컨트롤러 쪽 렌즈 중심의 CAD 추정값 · +Z가 광축' },
  { link: 'pico_grip', title: 'PICO OpenXR Grip', color: '#f4a9d8', size: 0.045, show: true,
    description: '수집하는 VR 컨트롤러 자세의 원점과 방향' },
  { link: 'gopro_link', title: 'GoPro 마운트', color: '#c7bbfe', size: 0.030, show: false,
    description: '카메라 마운트 힌지의 URDF 프레임' },
  { link: 'vr_controller', title: '컨트롤러 STL', color: '#a9e6c4', size: 0.030, show: false,
    description: 'PICO 컨트롤러 CAD 메시의 프레임' },
  { link: 'handheld_root', title: '핸드헬드 Root', color: '#e1e5ee', size: 0.035, show: false,
    description: '그리퍼 몸체 좌표계 · +X 앞, +Y 왼쪽, +Z 위' },
];
const axes = [
  ['+X', '#ff6c6c', new THREE.Vector3(1, 0, 0)],
  ['+Y', '#7ae584', new THREE.Vector3(0, 1, 0)],
  ['+Z', '#6daafa', new THREE.Vector3(0, 0, 1)],
];
const views = {
  iso: [0.82, 1.15, 0.86], top: [0.0001, 0, 1],
  side: [0, 1, 0.0001], front: [1, 0, 0],
};

function domLabel(text, color, className) {
  const el = document.createElement('span');
  el.className = className;
  el.style.color = color;
  el.textContent = text;
  return new CSS2DObject(el);
}

function frameMarker(frame) {
  const group = new THREE.Group();
  const dot = new THREE.Mesh(new THREE.SphereGeometry(0.0027, 16, 12),
    new THREE.MeshBasicMaterial({ color: frame.color, depthTest: false }));
  dot.renderOrder = 20;
  group.add(dot);
  const title = domLabel(frame.link, frame.color, 'frame-label');
  title.center.set(-0.07, 1.1);
  group.add(title);
  for (const [name, color, direction] of axes) {
    const arrow = new THREE.ArrowHelper(direction, new THREE.Vector3(), frame.size, color, 0.006, 0.0045);
    for (const part of [arrow.line, arrow.cone]) {
      part.material.depthTest = false;
      part.renderOrder = 19;
    }
    const label = domLabel(name, color, 'axis-label');
    label.position.copy(direction).multiplyScalar(frame.size + 0.004);
    label.renderOrder = 1;
    group.add(arrow, label);
  }
  setFrameVisible(group, frame.show);
  return group;
}

function setFrameVisible(marker, visible) {
  marker.visible = visible;
  for (const child of marker.children) {
    // CSS2DRenderer reads visibility directly on the label.
    if (child.isCSS2DObject) child.visible = visible;
  }
}

function addFrameCard(frame, marker, origin, focus) {
  const card = document.createElement('div');
  card.className = 'card';
  const top = document.createElement('div');
  top.className = 'card-top';
  const label = document.createElement('label');
  label.style.color = frame.color;
  const input = document.createElement('input');
  input.type = 'checkbox';
  input.checked = frame.show;
  input.addEventListener('change', () => setFrameVisible(marker, input.checked));
  label.append(input, frame.title);
  const button = document.createElement('button');
  button.type = 'button';
  button.textContent = '확대';
  button.setAttribute('aria-label', frame.title + ' 확대');
  button.addEventListener('click', () => {
    input.checked = true;
    setFrameVisible(marker, true);
    focus(origin);
  });
  top.append(label, button);
  const description = document.createElement('small');
  description.textContent = frame.description;
  const xyz = document.createElement('code');
  xyz.textContent = origin.toArray().map((coordinate) => (coordinate * 1000).toFixed(2)).join(', ');
  card.append(top, description, xyz);
  document.querySelector('#frames').append(card);
}

async function main() {
  const view = document.querySelector('#view');
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  view.prepend(renderer.domElement);
  const labels = new CSS2DRenderer();
  labels.domElement.style.cssText = 'position:absolute;inset:0;pointer-events:none';
  view.append(labels.domElement);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x171b23);
  const camera = new THREE.PerspectiveCamera(34, 1, 0.001, 10);
  camera.up.set(0, 0, 1);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.minDistance = 0.035;
  scene.add(new THREE.HemisphereLight(0xe5edff, 0x68605c, 1.65));
  const light = new THREE.DirectionalLight(0xffffff, 2.1);
  light.position.set(0.4, 0.6, 1.0);
  scene.add(light);

  const model = await loadURDF(packagePath + 'urdf/handheld_gripper.urdf',
    { packages: { handheld_gripper_description: packagePath } });
  model.setJoints({});
  scene.add(model.root);
  model.root.updateMatrixWorld(true);
  const bounds = new THREE.Box3().setFromObject(model.root);
  for (const frame of frames.filter(({ show }) => show)) {
    bounds.expandByPoint(model.links[frame.link].group.getWorldPosition(new THREE.Vector3()));
  }
  const sphere = bounds.getBoundingSphere(new THREE.Sphere());
  const buttons = Array.from(document.querySelectorAll('[data-view]'));
  let currentView = 'iso';

  function moveCamera(target, distance, name) {
    const direction = new THREE.Vector3(...views[name]).normalize();
    camera.position.copy(target).addScaledVector(direction, distance);
    controls.target.copy(target);
    controls.update();
  }
  function showAll(name) {
    currentView = name;
    const fov = THREE.MathUtils.degToRad(camera.fov / 2);
    const angle = Math.min(fov, Math.atan(Math.tan(fov) * camera.aspect));
    moveCamera(sphere.center, sphere.radius / Math.sin(angle) * 1.11, name);
    buttons.forEach((button) => button.setAttribute('aria-pressed', String(button.dataset.view === name)));
  }
  const resize = () => {
    const { clientWidth: w, clientHeight: h } = view;
    renderer.setSize(w, h, false);
    labels.setSize(w, h);
    camera.aspect = w / Math.max(1, h);
    camera.updateProjectionMatrix();
  };

  for (const frame of frames) {
    const link = model.links[frame.link].group;
    const origin = link.getWorldPosition(new THREE.Vector3());
    const marker = frameMarker(frame);
    link.add(marker);
    addFrameCard(frame, marker, origin, (target) => {
      buttons.forEach((button) => button.setAttribute('aria-pressed', 'false'));
      moveCamera(target, 0.21, currentView);
    });
  }
  buttons.forEach((button) => button.addEventListener('click', () => showAll(button.dataset.view)));
  new ResizeObserver(resize).observe(view);
  resize();
  showAll('iso');
  renderer.setAnimationLoop(() => {
    controls.update();
    renderer.render(scene, camera);
    labels.render(scene, camera);
  });
  document.querySelector('#status').hidden = true;
  document.body.dataset.ready = '1';
}

main().catch((error) => {
  document.querySelector('#status').textContent = `모델을 불러오지 못했습니다. ${error.message}`;
  console.error(error);
});
