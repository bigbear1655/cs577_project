import * as THREE from 'three';

export async function loadSmallScrewReplay() {
  const response = await fetch('./generated/small_screw_arm_30.json');
  if (!response.ok) throw new Error('30번 데모의 관절 궤적을 불러오지 못했어요.');
  const data = await response.json();
  const frames = data.arm_joints_rad.length;
  if (frames < 2 || !Number.isFinite(data.hz) || data.hz <= 0
      || [data.rack_m, data.tcp_xyz_m, data.motor_deg].some((array) => array.length !== frames)) {
    throw new Error('데모의 팔·손가락·TCP 프레임 수가 일치하지 않아요.');
  }
  return data;
}

export function attachSmallScrewReplay(data, scene, armLinks, gripper) {
  const points = data.tcp_xyz_m.map((row) => new THREE.Vector3(...row));
  const bounds = new THREE.Box3().setFromPoints(points);
  const trace = new THREE.Group();
  const path = new THREE.Line(new THREE.BufferGeometry().setFromPoints(points),
    new THREE.LineBasicMaterial({ color: 0x58e1d5, depthTest: false, transparent: true, opacity: 0.72 }));
  path.renderOrder = 2;
  trace.add(path);
  for (const point of [points[0], points.at(-1)]) {
    const dot = new THREE.Mesh(new THREE.SphereGeometry(0.0021, 12, 8),
      new THREE.MeshBasicMaterial({ color: 0x58e1d5, depthTest: false }));
    dot.position.copy(point);
    dot.renderOrder = 2;
    trace.add(dot);
  }
  scene.add(trace);

  const controls = document.querySelector('#replay-controls');
  const play = document.querySelector('#replay-play');
  const seek = document.querySelector('#replay-seek');
  const clock = document.querySelector('#replay-clock');
  const speed = document.querySelector('#replay-speed');
  const motors = document.querySelector('#replay-motors');
  const lastFrame = data.arm_joints_rad.length - 1;
  const duration = lastFrame / data.hz;
  let playing = false;
  let time = 0;
  let lastTime;
  let lastDisplayed = -1;

  function renderPose() {
    const index = Math.min(time * data.hz, lastFrame);
    const left = Math.floor(index + 1e-8);
    const right = Math.min(left + 1, lastFrame);
    const amount = Math.max(0, index - left);
    function blend(rows, i) {
      return THREE.MathUtils.lerp(rows[left][i], rows[right][i], amount);
    }
    for (let i = 0; i < 7; i++) armLinks[i + 1].rotation.z = blend(data.arm_joints_rad, i);
    gripper.setJoints(Object.fromEntries(data.rack_names.map((name, i) => [name, blend(data.rack_m, i)])));
    if (lastDisplayed !== left) {
      lastDisplayed = left;
      seek.value = String(left);
      clock.textContent = `${time.toFixed(1)} / ${duration.toFixed(1)}초`;
      seek.setAttribute('aria-valuetext', `${time.toFixed(1)}초`);
      const [opening, twist] = data.motor_deg[left];
      motors.textContent = `ID 1 여닫기 ${opening.toFixed(1)}° · ID 2 비틀기 ${twist.toFixed(1)}° · ID 3·4 최대 수축`;
      controls.dataset.frame = String(left);
    }
  }

  function setPlaying(value) {
    playing = value;
    lastTime = undefined;
    play.textContent = value ? '일시정지' : '재생';
  }

  seek.max = String(lastFrame);
  play.addEventListener('click', () => {
    if (!playing && time >= duration) {
      time = 0;
      renderPose();
    }
    setPlaying(!playing);
  });
  seek.addEventListener('input', () => {
    setPlaying(false);
    time = Number(seek.value) / data.hz;
    renderPose();
  });
  document.querySelector('#replay-show-path').addEventListener('change', (event) => {
    trace.visible = event.target.checked;
  });
  controls.hidden = false;
  renderPose();
  return {
    bounds,
    advance(now) {
      if (!playing) return;
      if (!Number.isFinite(now)) now = performance.now();
      const elapsed = lastTime === undefined ? 0 : Math.min((now - lastTime) / 1000, 0.25);
      lastTime = now;
      time = Math.min(duration, time + elapsed * Number(speed.value));
      renderPose();
      if (time >= duration) setPlaying(false);
    },
  };
}
