import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { CSS2DObject, CSS2DRenderer } from 'three/addons/renderers/CSS2DRenderer.js';
import { STLLoader } from 'three/addons/loaders/STLLoader.js';
import { loadURDF } from './urdf.js';
import { attachSmallScrewReplay, loadSmallScrewReplay } from './mount-replay.js';

const GRIPPER_PACKAGE = '../robot_gripper_description/';
const FRANKA_GRIPPER_PACKAGE = '/franka-gripper/';
const ARM_POSE = [-45, 0, 0, -135, 0, 135, 0].map(THREE.MathUtils.degToRad);
const FLANGE_COLOR = 0x58e1d5;
const TCP_COLOR = 0xf795ea;
const BASE_X_COLOR = 0xff8181;
const view = document.querySelector('#view');
const status = document.querySelector('#status');
const buttons = document.querySelectorAll('[data-view]');

function numbers(element, name, fallback) {
  return element.hasAttribute(name) ? element.getAttribute(name).trim().split(/\s+/).map(Number) : fallback;
}

async function loadArm() {
  const response = await fetch('/panda/chain0.xml');
  if (!response.ok) throw new Error('Panda 모델을 찾을 수 없어요. 서버에 --panda-model로 UMI 모델을 지정해 주세요.');
  const xml = new DOMParser().parseFromString(await response.text(), 'application/xml');
  const loader = new STLLoader();
  const arm = new THREE.Group();
  const links = [];
  let link = arm;
  for (let index = 0; index <= 7; index++) {
    const body = xml.querySelector(`body[name="panda0_link${index}"]`);
    if (!body) throw new Error(`Panda link${index}가 모델에 없어요.`);
    const origin = new THREE.Group();
    origin.position.set(...numbers(body, 'pos', [0, 0, 0]));
    // The UMI model adds Euler offsets to joints 6 and 7. Use the Panda URDF joint frames here.
    if (index === 6 || index === 7) {
      origin.rotation.x = Math.PI / 2;
    } else if (body.hasAttribute('quat')) {
      const [w, x, y, z] = numbers(body, 'quat');
      origin.quaternion.set(x, y, z, w).normalize();
    } else {
      origin.rotation.set(...numbers(body, 'euler', [0, 0, 0]), 'XYZ');
    }
    link.add(origin);
    link = new THREE.Group();
    link.rotation.z = index === 0 ? 0 : ARM_POSE[index - 1];
    origin.add(link);
    links.push(link);
  }

  const geometries = await Promise.all(links.map((_, i) => loader.loadAsync(`/panda/link${i}.stl`)));
  for (const [index, geometry] of geometries.entries()) {
    const material = new THREE.MeshStandardMaterial({
      color: index === 7 ? 0xb9c4d5 : 0xe2e8ee,
      metalness: index === 7 ? 0.43 : 0.1,
      roughness: 0.55,
    });
    const mesh = new THREE.Mesh(geometry, material);
    // The Panda URDF turns the link7 visual 45°, independently of the q7 value.
    if (index === 7) mesh.rotation.z = Math.PI / 4;
    links[index].add(mesh);
  }

  const flange = new THREE.Group();
  const factoryHand = xml.querySelector('body[name="panda0_link7"] > geom[mesh="hand_viz"]');
  if (!factoryHand) throw new Error('Panda 모델의 기본 핸드 장착 위치를 찾을 수 없어요.');
  flange.position.set(...numbers(factoryHand, 'pos', [0, 0, 0]));
  link.add(flange);
  return { arm, flange, links };
}

function line(points, color) {
  const geometry = new THREE.BufferGeometry().setFromPoints(points.map((point) => new THREE.Vector3(...point)));
  const result = new THREE.Line(geometry, new THREE.LineBasicMaterial({ color, depthTest: false, transparent: true }));
  result.renderOrder = 12;
  return result;
}

function label(content, color, position) {
  const element = document.createElement('span');
  element.className = 'marker';
  element.style.color = `#${color.toString(16).padStart(6, '0')}`;
  element.textContent = content;
  const marker = new CSS2DObject(element);
  marker.position.set(...position);
  return marker;
}

function xMarker(origin, length, name, labelZ) {
  const group = new THREE.Group();
  group.position.copy(origin);
  group.add(new THREE.ArrowHelper(new THREE.Vector3(1, 0, 0), new THREE.Vector3(), length, BASE_X_COLOR, 0.015, 0.009));
  group.add(label(name, BASE_X_COLOR, [length, 0, labelZ]));
  return group;
}

function setMarkerVisibility(group, visible) {
  group.visible = visible;
  group.traverse((object) => { if (object.isCSS2DObject) object.visible = visible; });
}

function markFlange(flange) {
  const marks = new THREE.Group();
  const points = Array.from({ length: 65 }, (_, i) => {
    const angle = i * Math.PI / 32;
    return [0.0315 * Math.cos(angle), 0.0315 * Math.sin(angle), 0];
  });
  marks.add(line(points, FLANGE_COLOR));
  marks.add(line([[0, 0.0315, 0], [0, 0.074, -0.030]], FLANGE_COLOR));
  marks.add(label('Franka 플랜지 면', FLANGE_COLOR, [0, 0.084, -0.035]));
  marks.add(xMarker(new THREE.Vector3(0, 0, 0.180), 0.120, '플랜지 +X', 0.020));
  flange.add(marks);
  return marks;
}

function markTcp(tcp) {
  const marks = new THREE.Group();
  const tcpPoint = new THREE.Mesh(new THREE.SphereGeometry(0.0024, 16, 12),
    new THREE.MeshBasicMaterial({ color: TCP_COLOR, depthTest: false, transparent: true }));
  tcpPoint.renderOrder = 12;
  marks.add(tcpPoint, label('손끝 TCP', TCP_COLOR, [0.016, 0, 0]));
  tcp.add(marks);
  return marks;
}

async function main() {
  const params = new URLSearchParams(location.search);
  const showReplay = params.get('replay') === '30';
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  view.prepend(renderer.domElement);
  const labels = new CSS2DRenderer();
  labels.domElement.style.cssText = 'position:absolute;inset:0;pointer-events:none';
  view.append(labels.domElement);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x121a27);
  scene.add(new THREE.HemisphereLight(0xf3f9ff, 0x505b70, 2));
  const key = new THREE.DirectionalLight(0xffffff, 2.4);
  key.position.set(1, 0.8, 1.7);
  scene.add(key);
  const fill = new THREE.DirectionalLight(0xa5c8ff, 0.9);
  fill.position.set(-1, -1, 0.8);
  scene.add(fill);

  const camera = new THREE.PerspectiveCamera(36, 1, 0.003, 25);
  let controls;

  const [{ arm, flange, links }, gripper, cameraReference, replayData] = await Promise.all([
    loadArm(),
    loadURDF(`${FRANKA_GRIPPER_PACKAGE}urdf/robot_gripper_franka.urdf`, {
      packages: { robot_gripper_franka_description: FRANKA_GRIPPER_PACKAGE },
    }),
    loadURDF(`${GRIPPER_PACKAGE}urdf/robot_gripper.urdf`, {
      packages: { robot_gripper_description: GRIPPER_PACKAGE },
      visualLinks: ['gopro_link'],
    }),
    showReplay ? loadSmallScrewReplay() : null,
  ]);
  // Both tool URDFs use the same CAD base_link. Reuse the previous GoPro pose in that frame.
  gripper.links.base_link.group.add(cameraReference.joints.gopro_mount.origin);
  flange.add(gripper.root);
  scene.add(arm);
  const replay = replayData && attachSmallScrewReplay(replayData, scene, links, gripper);
  if (replay) {
    document.title = 'Small Screw · 30번 데모 리플레이';
    document.querySelector('h1').textContent = document.title;
    for (const element of document.querySelectorAll('.mount-details')) element.hidden = true;
    document.querySelector('[data-view="workspace"]').hidden = false;
    const grid = new THREE.GridHelper(1.7, 34, 0x48627c, 0x314055);
    grid.rotation.x = Math.PI / 2;
    scene.add(grid);
  }
  scene.updateMatrixWorld(true);
  const armBounds = new THREE.Box3().setFromObject(arm);
  const flangeMarks = markFlange(flange);
  const tcpMarks = markTcp(gripper.links.tcp.group);
  const baseX = xMarker(new THREE.Vector3(0.03, 0, 0.026), 0.19, '베이스 +X', -0.018);
  scene.add(baseX);
  const mountYaw = document.querySelector('#mount-yaw');
  function rotateGripper() {
    gripper.root.rotation.z = THREE.MathUtils.degToRad(Number(mountYaw.value));
  }
  mountYaw.value = !replay && params.get('yaw') === '-45' ? '-45' : '0';
  rotateGripper();
  mountYaw.hidden = Boolean(replay);
  mountYaw.disabled = Boolean(replay);
  mountYaw.addEventListener('change', rotateGripper);

  function setView(name) {
    const wholeArm = name === 'arm';
    setMarkerVisibility(flangeMarks, !wholeArm && !replay);
    setMarkerVisibility(tcpMarks, !wholeArm);
    setMarkerVisibility(baseX, wholeArm);
    const scale = Math.max(1, 1 / camera.aspect);
    const target = new THREE.Vector3();
    if (name === 'workspace' && replay) {
      replay.bounds.getCenter(target);
      target.z += 0.055;
      camera.up.set(0, 0, 1);
      camera.position.copy(target).addScaledVector(new THREE.Vector3(1, 1.2, 0.38).normalize(), 0.61 * scale);
    } else if (wholeArm) {
      armBounds.getCenter(target);
      camera.up.set(0, 0, 1);
      camera.position.copy(target).addScaledVector(new THREE.Vector3(0.85, 1.35, 0.8).normalize(), 1.48 * scale);
    } else {
      camera.up.set(0, 0, 1);
      flange.localToWorld(target.set(0, 0, 0.058));
      const offset = name === 'front' ? [1, 0, -0.06] : name === 'side' ? [0, 1, 0] : [0.6, 1, -0.20];
      const direction = new THREE.Vector3(...offset).normalize().applyQuaternion(flange.getWorldQuaternion(new THREE.Quaternion()));
      camera.position.copy(target).addScaledVector(direction, (name === 'front' ? 0.64 : 0.56) * scale);
    }
    // OrbitControls uses camera.up at construction, so rebase when switching presets.
    controls?.dispose();
    controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.minDistance = 0.06;
    controls.maxDistance = 5;
    controls.target.copy(target);
    controls.update();
    for (const button of buttons) button.setAttribute('aria-pressed', String(button.dataset.view === name));
  }

  function resize() {
    const width = view.clientWidth;
    const height = view.clientHeight;
    if (!width || !height) return;
    renderer.setSize(width, height, false);
    labels.setSize(width, height);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
  }
  for (const button of buttons) {
    if (button.hidden) continue;
    button.disabled = false;
    button.addEventListener('click', () => setView(button.dataset.view));
  }
  new ResizeObserver(resize).observe(view);
  resize();
  const startView = [...buttons].find((button) => !button.hidden && button.dataset.view === params.get('view'));
  setView(startView?.dataset.view ?? (replay ? 'arm' : 'mount'));
  renderer.setAnimationLoop((now) => {
    replay?.advance(now);
    controls.update();
    renderer.render(scene, camera);
    labels.render(scene, camera);
  });
  status.remove();
  document.body.dataset.ready = '1';
}

main().catch((error) => {
  status.textContent = `불러오기 실패 · ${error.message}`;
  console.error(error);
});
