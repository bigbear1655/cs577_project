// Handheld gripper simulator: URDF view + Teensy encoder stream over Web Serial (Chrome / Edge, http://localhost).
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { loadURDF } from './urdf.js';

const PKG = '../handheld_gripper_description/';
const URDF_URL = PKG + 'urdf/handheld_gripper.urdf';
const MAP_URL = PKG + 'urdf/encoder_map.json';
const TEENSY_VID = 0x16c0;

// encoder order = Teensy firmware order (E,seq,t_us,enc1,enc2,enc3,enc4)
const ENC = [
  { id: 1, joint: 'grasp', label: '평행 grasp', sub: '20/21 · 닫힘 +', color: '#4f8cf7' },
  { id: 2, joint: 'vertical', label: '수직', sub: '2/3 · 엄지 올림 +', color: '#2bb39a' },
  // 11-11: fingertip set turned over by the user -> the +Z pinion (enc 3) now carries the thumb (left in use)
  { id: 3, joint: 'L_tip', label: '왼쪽 (엄지) 앞뒤', sub: '0/1 · 내밀기 +', color: '#b07cf0' },
  { id: 4, joint: 'R_tip', label: '오른쪽 (검지) 앞뒤', sub: '22/23 · 내밀기 +', color: '#f08a3c' },
];
const PASSIVE = [
  { joint: 'L_yaw', label: '엄지 요' }, { joint: 'L_pitch', label: '엄지 피치' },
  { joint: 'R_yaw', label: '검지 요' }, { joint: 'R_pitch', label: '검지 피치' },
];
let MOTORS = [   // replaced by encoder_map.json robot_motors when it loads
  { id: 1, joint: 'grasp', sign: 1 }, { id: 2, joint: 'vertical', sign: 1 },
  { id: 3, joint: 'L_tip', sign: -1 }, { id: 4, joint: 'R_tip', sign: 1 },
];

// ---------------------------------------------------------------- settings (per browser)
const KEY = 'hhsim.v1';
const DEF = { per90: 3600, rmm: 8, invert: [false, false, false, false], zeroMm: [0, 0, 0, 0], rate: 500, teensyOnly: true,
  show: { handle: true, gopro: true, controller: true, motor: true } };
let S = structuredClone(DEF);
try { S = { ...S, ...JSON.parse(localStorage.getItem(KEY) || '{}') }; } catch { /* private mode */ }
const save = () => { try { localStorage.setItem(KEY, JSON.stringify(S)); } catch { /* ignore */ } };

const st = {
  source: 'manual', counts: [0, 0, 0, 0], offset: [0, 0, 0, 0], manualMm: [0, 0, 0, 0], passiveDeg: { L_yaw: 0, L_pitch: 0, R_yaw: 0, R_pitch: 0 },
  lastSeq: null, dropped: 0, lines: 0, lastT: 0, rec: null, demoTimer: null,
};
const mmPerCount = () => (Math.PI / 2) / S.per90 * S.rmm;
const sgn = (i) => (S.invert[i] ? -1 : 1);
const encDeg = (i) => sgn(i) * (st.counts[i] - st.offset[i]) * 90 / S.per90;
const jointMm = (i) => (st.source === 'manual' ? st.manualMm[i] : sgn(i) * (st.counts[i] - st.offset[i]) * mmPerCount() + S.zeroMm[i]);
const mmOf = (joint) => jointMm(ENC.findIndex((e) => e.joint === joint));
const motorDeg = (m) => m.sign * mmOf(m.joint) / S.rmm * 180 / Math.PI;

const $ = (id) => document.getElementById(id);
const logEl = $('log');
function log(msg) {
  const t = new Date().toLocaleTimeString('ko-KR', { hour12: false });
  logEl.textContent += `${t} ${msg}\n`;
  if (logEl.textContent.length > 6000) logEl.textContent = logEl.textContent.slice(-4000);
  logEl.scrollTop = logEl.scrollHeight;
}

// ---------------------------------------------------------------- three.js scene
const view = $('view');
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.domElement.className = 'three';
view.prepend(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x15171c);
const camera = new THREE.PerspectiveCamera(35, 1, 0.002, 20);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
scene.add(new THREE.HemisphereLight(0xffffff, 0x2a2f3a, 1.1));
const key = new THREE.DirectionalLight(0xffffff, 1.6);
key.position.set(1, 2, 1.5);
scene.add(key);
const fill = new THREE.DirectionalLight(0xffffff, 0.6);
fill.position.set(-1.5, 0.5, -1);
scene.add(fill);

function resize() {
  const w = view.clientWidth, h = view.clientHeight;
  renderer.setSize(w, h, false);
  camera.aspect = w / Math.max(h, 1);
  camera.updateProjectionMatrix();
  sizeChart();
}
new ResizeObserver(resize).observe(view);

let robot = null, centre = new THREE.Vector3(0, 0.01, 0.07), radius = 0.2;
const VIEWS = {   // direction from the centre, in-use pose: +X forward, +Y up (= CAD -Y), +Z operator's right (= CAD -Z)
  iso: [0.9, 0.55, 1.0], op: [-1, 0.45, 0.25], front: [1, 0.08, 0.0001], side: [0.0001, 0.08, 1], top: [0.0001, 1, 0.0001], under: [0.35, -1, 0.3],
};
function setView(name) {
  const d = new THREE.Vector3(...VIEWS[name]).normalize();
  camera.position.copy(centre).addScaledVector(d, radius * 3.0);
  controls.target.copy(centre);
  controls.update();
}
document.querySelectorAll('#views button').forEach((b) => b.addEventListener('click', () => setView(b.dataset.view)));

// ---------------------------------------------------------------- UI build
const encList = $('encList');
const encUI = ENC.map((e, i) => {
  const row = document.createElement('div');
  row.className = 'enc';
  row.innerHTML = `<span class="dot" style="background:${e.color}"></span>
    <span class="name">${e.id}. ${e.label}<small>${e.sub}</small></span><span class="val">0.00 mm</span>
    <span class="meta"><span class="cnt">0 cnt</span><span class="deg">0.0°</span><span class="lim"></span></span>
    <span class="ctl"><input type="range" step="0.05"><label class="chk"><input type="checkbox" class="inv"> 반전</label>
      <label class="chk">영점값<input type="number" class="zero" step="0.1"></label></span>`;
  encList.appendChild(row);
  const ui = { val: row.querySelector('.val'), cnt: row.querySelector('.cnt'), deg: row.querySelector('.deg'), lim: row.querySelector('.lim'),
    range: row.querySelector('input[type=range]'), inv: row.querySelector('.inv'), zero: row.querySelector('.zero') };
  ui.inv.checked = S.invert[i];
  ui.zero.value = S.zeroMm[i];
  ui.inv.addEventListener('change', () => {          // keep the current pose when flipping the sign
    const before = jointMm(i);
    S.invert[i] = ui.inv.checked;
    if (st.source !== 'manual') st.offset[i] = st.counts[i] - sgn(i) * (before - S.zeroMm[i]) / mmPerCount();
    save();
  });
  ui.zero.addEventListener('change', () => { S.zeroMm[i] = +ui.zero.value || 0; save(); });
  ui.range.addEventListener('input', () => { st.manualMm[i] = +ui.range.value; });
  return ui;
});
const pasList = $('pasList');
const pasUI = {};
for (const p of PASSIVE) {
  const lab = document.createElement('span');
  lab.textContent = p.label;
  const r = document.createElement('input');
  r.type = 'range';
  r.step = '1';
  const v = document.createElement('span');
  v.textContent = '0°';
  pasList.append(lab, r, v);
  r.addEventListener('input', () => { st.passiveDeg[p.joint] = +r.value; v.textContent = `${r.value}°`; });
  pasUI[p.joint] = { r, v };
}
$('btnPasZero').addEventListener('click', () => {
  for (const p of PASSIVE) { st.passiveDeg[p.joint] = 0; pasUI[p.joint].r.value = 0; pasUI[p.joint].v.textContent = '0°'; }
});
const motorTbl = $('motorTbl');
function buildMotorTable() {
  motorTbl.innerHTML = MOTORS.map((m) => `<tr><td>ID${m.id} · ${m.joint}</td><td id="mot${m.id}">0.0°</td></tr>`).join('');
}
buildMotorTable();

$('per90').value = S.per90;
$('rmm').value = S.rmm;
const showMmPerCount = () => { $('mmPerCount').textContent = `1 카운트 = ${(mmPerCount() * 1000).toFixed(3)} µm, 90° = ${(mmPerCount() * S.per90).toFixed(3)} mm`; };
showMmPerCount();
$('per90').addEventListener('change', () => { S.per90 = Math.max(1, +$('per90').value || 3600); save(); showMmPerCount(); });
$('rmm').addEventListener('change', () => { S.rmm = Math.max(0.1, +$('rmm').value || 8); save(); showMmPerCount(); buildMotorTable(); });
$('teensyOnly').checked = S.teensyOnly;
$('teensyOnly').addEventListener('change', () => { S.teensyOnly = $('teensyOnly').checked; save(); });
$('rate').value = String(S.rate);
$('rate').addEventListener('change', () => { S.rate = +$('rate').value; save(); if (st.source === 'serial') send(`R${S.rate}`); });
document.querySelectorAll('[data-show]').forEach((c) => {
  c.checked = S.show[c.dataset.show] !== false;
  c.addEventListener('change', () => { S.show[c.dataset.show] = c.checked; save(); applyShow(); });
});
function applyShow() {
  if (!robot) return;
  for (const v of robot.visuals) {
    const g = v.name.split('__')[1];
    if (g in S.show) v.holder.visible = S.show[g];
  }
}

function setSource(src) {         // manual | serial | wait (Teensy dropped, reconnecting) | demo
  const prev = st.source;
  st.source = src;
  const pill = $('srcPill');
  pill.textContent = { manual: '수동', serial: 'Teensy 연결됨', wait: 'Teensy 재연결 대기…', demo: '데모' }[src];
  pill.className = 'pill' + ({ serial: ' on', wait: ' wait', demo: ' demo' }[src] || '');
  const live = src === 'serial' || src === 'wait';
  $('btnConnect').disabled = live;
  $('btnDisconnect').disabled = !live;
  $('btnHwZero').disabled = src !== 'serial';
  $('btnSync').disabled = src !== 'serial';
  $('btnDemo').textContent = src === 'demo' ? '데모 끄기' : '데모';
  $('btnDemo').disabled = live;
  encUI.forEach((u, i) => {
    u.range.disabled = src !== 'manual';
    if (src === 'manual') { st.manualMm[i] = 0; u.range.value = 0; }
  });
  if (src === 'manual') { st.counts = [0, 0, 0, 0]; st.offset = [0, 0, 0, 0]; }
  st.lastSeq = null;
  if (src !== 'wait' && !(prev === 'wait' && src === 'serial')) st.dropped = 0;   // keep the count across a reconnect
}

// ---------------------------------------------------------------- stream parsing (serial and demo share this)
function handleLine(line) {
  if (!line) return;
  if (line.startsWith('E,')) {
    const f = line.split(',');
    if (f.length < 7) return;
    const seq = +f[1], t = +f[2];
    const c = [+f[3], +f[4], +f[5], +f[6]];
    if (!Number.isFinite(seq) || c.some((x) => !Number.isFinite(x))) return;
    if (reb.prevSeq !== null) {                 // first sample after an automatic reconnect
      if (seq <= reb.prevSeq) onReboot(seq, t); // seq went back: the Teensy rebooted and its counters restarted at 0
      reb.prevSeq = null;
    }
    if (st.lastSeq !== null && seq > st.lastSeq + 1) st.dropped += seq - st.lastSeq - 1;
    st.lastSeq = seq;
    st.counts = c;
    st.lastT = t;
    st.lines++;
    if (st.rec) {
      const j = ENC.map((_, i) => jointMm(i).toFixed(4));
      const m = MOTORS.map((mm) => motorDeg(mm).toFixed(3));
      st.rec.push(`${(performance.timeOrigin + performance.now()).toFixed(3)},E,${seq},${t},${c.join(',')},${j.join(',')},${m.join(',')}`);
    }
  } else if (line.startsWith('S,')) {
    log(`sync ${line}`);
    if (st.rec) st.rec.push(`${(performance.timeOrigin + performance.now()).toFixed(3)},S,${line.split(',').slice(1, 3).join(',')}${',,'.repeat(6)}`);
  } else if (line.startsWith('#')) {
    log(line);
    if (line.includes('zeroed')) st.offset = [0, 0, 0, 0];
  }
}

// ---------------------------------------------------------------- Web Serial
// When the Teensy drops off USB (reboot, loose cable), the page keeps the last pose and the recording, waits, and
// reopens the same port by itself when it comes back. If the Teensy rebooted (seq and counters restart at 0), the
// joint values are joined to the last pose so the hand does not jump. Only 연결 끊기 stops this.
let port = null, reader = null, writer = null, readDone = null;
let closing = false, reopening = false, wantSerial = false, portInfo = null;
const reb = { prevSeq: null, prevCounts: null, n: 0, lastMs: 0, hinted: false };

async function connect() {
  if (!('serial' in navigator)) {
    log('이 브라우저는 Web Serial을 지원하지 않습니다. Chrome 또는 Edge에서 http://localhost 주소로 여세요.');
    return;
  }
  let p;
  try {
    p = await navigator.serial.requestPort({ filters: S.teensyOnly ? [{ usbVendorId: TEENSY_VID }] : [] });
    await p.open({ baudRate: 115200, bufferSize: 65536 });
  } catch (e) {
    log(`연결 안 됨: ${e.message}`);
    return;
  }
  if (st.demoTimer) stopDemo();
  wantSerial = true;
  portInfo = p.getInfo();
  Object.assign(reb, { prevSeq: null, prevCounts: null, n: 0, lastMs: 0, hinted: false });
  setSource('serial');
  st.offset = [0, 0, 0, 0];
  await startPort(p);
  log('연결됨');
}
async function startPort(p) {
  port = p;
  writer = port.writable.getWriter();
  readDone = readLoop(p);
  await send(`R${S.rate}`);
  await send('?');
}
async function readLoop(p) {
  const dec = new TextDecoder();
  let buf = '';
  reader = p.readable.getReader();
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf('\n')) >= 0) {
        handleLine(buf.slice(0, i).trim());
        buf = buf.slice(i + 1);
      }
      if (buf.length > 8192) buf = '';
    }
  } catch (e) {
    if (!closing) log(`읽기 중단: ${e.message}`);
  } finally {
    reader.releaseLock();
    reader = null;
  }
  if (!closing && wantSerial && port === p) setTimeout(lostPort, 0);   // the port died under us
}
async function send(cmd) {
  if (!writer) return;
  try { await writer.write(new TextEncoder().encode(cmd + '\n')); } catch (e) { log(`보내기 실패: ${e.message}`); }
}
async function closePort() {
  closing = true;
  try { if (reader) await reader.cancel(); } catch { /* already gone */ }
  if (readDone) await readDone;
  try { if (writer) writer.releaseLock(); } catch { /* ignore */ }
  try { if (port) await port.close(); } catch { /* ignore */ }
  port = writer = readDone = null;
  closing = false;
}
async function disconnect() {           // 연결 끊기: close and stop reconnecting
  wantSerial = false;
  await closePort();
  if (st.rec) stopRec();
  setSource('manual');
  log('연결 끊음');
}
async function lostPort() {             // the Teensy vanished: keep pose + recording, wait for it to come back
  if (!port || closing) return;
  reb.prevSeq = st.lastSeq;
  reb.prevCounts = st.counts.slice();
  await closePort();
  setSource('wait');
  log('Teensy 연결이 끊겼습니다. 다시 나타나면 자동으로 연결합니다.');
}
async function tryReopen(p) {
  if (!wantSerial || port || reopening) return;
  const info = p.getInfo();
  if (portInfo && (info.usbVendorId !== portInfo.usbVendorId || info.usbProductId !== portInfo.usbProductId)) return;
  reopening = true;
  try {
    await p.open({ baudRate: 115200, bufferSize: 65536 });
  } catch {
    reopening = false;                   // not ready yet: the 1 s poll tries again
    return;
  }
  reopening = false;
  if (!wantSerial) { try { await p.close(); } catch { /* ignore */ } return; }   // 연결 끊기 pressed meanwhile
  setSource('serial');
  await startPort(p);
  log('자동으로 다시 연결했습니다.');
}
function onReboot(seq, t) {
  // The counters restarted at 0: shift the offsets so each joint carries on from the last pose before the drop.
  // Motion during the ~1 s gap is lost.
  st.offset = st.offset.map((o, i) => o - reb.prevCounts[i]);
  const now = performance.now();
  const gap = reb.lastMs ? (now - reb.lastMs) / 1000 : 0;
  reb.lastMs = now;
  reb.n++;
  log(`Teensy가 재부팅됨 (${reb.n}회). 카운터가 0부터 다시 시작해서 마지막 자세에 이어 붙였습니다. 끊긴 동안 움직였다면 영점을 다시 잡으세요.`);
  if (!reb.hinted && reb.n >= 2 && gap > 4.5 && gap < 8) {
    reb.hinted = true;
    log('⚠ 약 6초마다 재부팅됩니다. Teensy 4.x는 On/Off 핀이 5초 넘게 LOW이면 전원을 끕니다. On/Off 핀이 GND에 닿았거나 래칭 스위치에 연결되지 않았는지 확인하세요 (README_시뮬레이션.md).');
  }
  if (st.rec) st.rec.push(`${(performance.timeOrigin + now).toFixed(3)},B,${seq},${t}${',,'.repeat(6)}`);
}
if ('serial' in navigator) {
  navigator.serial.addEventListener('disconnect', (e) => { if (port && e.target === port) lostPort(); });
  navigator.serial.addEventListener('connect', (e) => tryReopen(e.target));
  setInterval(async () => {             // backup for a missed 'connect' event
    if (!wantSerial || port || reopening) return;
    for (const p of await navigator.serial.getPorts()) await tryReopen(p);
  }, 1000);
}
$('btnConnect').addEventListener('click', connect);
$('btnDisconnect').addEventListener('click', disconnect);
$('btnHwZero').addEventListener('click', () => send('Z'));
$('btnSync').addEventListener('click', () => send('S'));
$('btnZero').addEventListener('click', () => {
  if (st.source === 'manual') { encUI.forEach((u, i) => { st.manualMm[i] = 0; u.range.value = 0; }); return; }
  st.offset = st.counts.slice();
  log('현재 자세를 영점값으로 설정');
});

// ---------------------------------------------------------------- demo stream (same text format as the firmware)
function startDemo() {
  setSource('demo');
  st.offset = [0, 0, 0, 0];
  const t0 = performance.now();
  let seq = 0;
  st.demoTimer = setInterval(() => {
    const now = performance.now();
    while (seq < (now - t0) * 0.5) {                     // 500 Hz
      seq++;
      const t = seq / 500;
      const mm = [-15 + 15 * Math.sin(2 * Math.PI * 0.22 * t), 10 * Math.sin(2 * Math.PI * 0.13 * t),
        10 + 10 * Math.sin(2 * Math.PI * 0.17 * t + 1.0), 10 + 10 * Math.sin(2 * Math.PI * 0.19 * t + 2.4)];
      const c = mm.map((v, i) => Math.round(sgn(i) * (v - S.zeroMm[i]) / mmPerCount()));
      handleLine(`E,${seq},${Math.round(t * 1e6) >>> 0},${c.join(',')}`);
    }
  }, 10);
}
function stopDemo() {
  clearInterval(st.demoTimer);
  st.demoTimer = null;
  setSource('manual');
}
$('btnDemo').addEventListener('click', () => (st.demoTimer ? stopDemo() : startDemo()));

// ---------------------------------------------------------------- recording
function startRec() {
  st.rec = ['host_ms,type,seq,teensy_us,' + ENC.map((e) => `enc${e.id}_counts`).join(',') + ',' +
    ENC.map((e) => `${e.joint}_mm`).join(',') + ',' + MOTORS.map((m) => `robot_id${m.id}_deg`).join(',')];
  st.recStart = performance.now();
  $('btnRec').textContent = '기록 중지 · CSV 저장';
  $('btnRec').className = 'rec';
}
function stopRec() {
  const rows = st.rec;
  st.rec = null;
  $('btnRec').textContent = '기록 시작';
  $('btnRec').className = '';
  $('recStat').textContent = '';
  if (!rows || rows.length < 2) return;
  const d = new Date();
  const p = (n) => String(n).padStart(2, '0');
  const name = `encoders_${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}_${p(d.getHours())}${p(d.getMinutes())}${p(d.getSeconds())}.csv`;
  const blob = new Blob([rows.join('\n') + '\n'], { type: 'text/csv' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
  log(`CSV 저장: ${name} (${rows.length - 1}줄)`);
}
$('btnRec').addEventListener('click', () => (st.rec ? stopRec() : startRec()));

// ---------------------------------------------------------------- strip chart (last 10 s)
const chart = $('chart');
const ctx = chart.getContext('2d');
const HIST = [];
const WIN = 10;
function sizeChart() {
  const r = chart.getBoundingClientRect();
  chart.width = Math.max(1, Math.round(r.width * devicePixelRatio));
  chart.height = Math.max(1, Math.round(r.height * devicePixelRatio));
}
function drawChart(now) {
  const W = chart.width, H = chart.height, dpr = devicePixelRatio;
  ctx.clearRect(0, 0, W, H);
  while (HIST.length && now - HIST[0].t > WIN) HIST.shift();
  if (HIST.length < 2) return;
  let lo = Infinity, hi = -Infinity;
  for (const h of HIST) for (const v of h.v) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
  if (hi - lo < 2) { const m = (hi + lo) / 2; lo = m - 1; hi = m + 1; }
  const pad = 22 * dpr, top = 8 * dpr, bot = 8 * dpr, left = 44 * dpr, right = 8 * dpr;
  const X = (t) => left + (W - left - right) * (1 - (now - t) / WIN);
  const Y = (v) => top + (H - top - bot) * (1 - (v - lo) / (hi - lo));
  ctx.font = `${11 * dpr}px Segoe UI, Malgun Gothic, sans-serif`;
  ctx.fillStyle = '#9aa1ad';
  ctx.strokeStyle = '#333845';
  ctx.lineWidth = 1;
  for (const v of [lo, (lo + hi) / 2, hi]) {
    ctx.beginPath(); ctx.moveTo(left, Y(v)); ctx.lineTo(W - right, Y(v)); ctx.stroke();
    ctx.fillText(`${v.toFixed(1)}`, 4 * dpr, Y(v) + 4 * dpr);
  }
  if (lo < 0 && hi > 0) { ctx.strokeStyle = '#4a5160'; ctx.beginPath(); ctx.moveTo(left, Y(0)); ctx.lineTo(W - right, Y(0)); ctx.stroke(); }
  ENC.forEach((e, i) => {
    ctx.strokeStyle = e.color;
    ctx.lineWidth = 1.6 * dpr;
    ctx.beginPath();
    HIST.forEach((h, k) => (k ? ctx.lineTo(X(h.t), Y(h.v[i])) : ctx.moveTo(X(h.t), Y(h.v[i]))));
    ctx.stroke();
  });
  ctx.fillStyle = '#9aa1ad';
  ctx.fillText('mm · 최근 10초', left + 6 * dpr, pad - 6 * dpr);
}

// ---------------------------------------------------------------- main loop
let lastUI = 0, lastRate = performance.now(), linesAtRate = 0;
function frame(nowMs) {
  requestAnimationFrame(frame);
  const now = nowMs / 1000;
  const mm = ENC.map((_, i) => jointMm(i));
  if (robot) {
    const q = {};
    ENC.forEach((e, i) => { q[e.joint] = mm[i] / 1000; });
    for (const p of PASSIVE) q[p.joint] = st.passiveDeg[p.joint] * Math.PI / 180;
    robot.setJoints(q);
  }
  HIST.push({ t: now, v: mm });
  if (nowMs - lastUI > 66) {
    lastUI = nowMs;
    ENC.forEach((e, i) => {
      const u = encUI[i];
      const j = robot && robot.joints[e.joint];
      const out = j && (mm[i] / 1000 < j.lower - 1e-9 || mm[i] / 1000 > j.upper + 1e-9);
      u.val.textContent = `${mm[i] >= 0 ? '+' : ''}${mm[i].toFixed(2)} mm`;
      u.val.classList.toggle('out', !!out);
      if (st.source === 'manual') {           // what the encoder would read in this pose
        const c = Math.round(sgn(i) * (mm[i] - S.zeroMm[i]) / mmPerCount());
        u.cnt.textContent = `≈ ${c} cnt`;
        u.deg.textContent = `${(sgn(i) * c * 90 / S.per90).toFixed(1)}°`;
      } else {
        u.cnt.textContent = `${st.counts[i] - st.offset[i]} cnt`;
        u.deg.textContent = `${encDeg(i).toFixed(1)}°`;
      }
      if (st.source !== 'manual') u.range.value = mm[i];
    });
    for (const m of MOTORS) { const el = $(`mot${m.id}`); if (el) el.textContent = `${motorDeg(m).toFixed(1)}°`; }
    if (st.rec) $('recStat').textContent = `${st.rec.length - 1}줄 · ${((performance.now() - st.recStart) / 1000).toFixed(0)} s`;
  }
  if (nowMs - lastRate > 1000) {
    const hz = (st.lines - linesAtRate) / ((nowMs - lastRate) / 1000);
    linesAtRate = st.lines;
    lastRate = nowMs;
    $('rateStat').textContent = st.source === 'manual' ? '–'
      : `${hz.toFixed(0)} Hz · 누락 ${st.dropped}${reb.n ? ` · 재부팅 ${reb.n}` : ''}`;
  }
  controls.update();
  renderer.render(scene, camera);
  drawChart(now);
}

// ---------------------------------------------------------------- load
(async () => {
  try {
    const map = await (await fetch(MAP_URL)).json();
    if (map.robot_motors) { MOTORS = map.robot_motors; buildMotorTable(); }
  } catch (e) { log(`encoder_map.json 없음: ${e.message}`); }
  try {
    robot = await loadURDF(URDF_URL, {
      packages: { handheld_gripper_description: PKG },
      onProgress: (n, total) => { $('loading').textContent = `메시 불러오는 중… ${n}/${total}`; },
    });
  } catch (e) {
    $('loading').textContent = `불러오기 실패: ${e.message}`;
    log(`URDF 불러오기 실패: ${e.message}`);
    return;
  }
  robot.root.rotation.x = -Math.PI / 2;   // URDF REP-103 root (z up, in-use pose: CAD +Y down) -> three.js y up
  scene.add(robot.root);
  robot.root.updateMatrixWorld(true);
  const box = new THREE.Box3().setFromObject(robot.root);
  box.getCenter(centre);
  radius = box.getSize(new THREE.Vector3()).length() / 2;
  const grid = new THREE.GridHelper(0.6, 30, 0x3a404c, 0x262a33);
  grid.position.set(centre.x, box.min.y - 0.002, centre.z);
  scene.add(grid);
  ENC.forEach((e, i) => {
    const j = robot.joints[e.joint];
    const u = encUI[i];
    u.range.min = (j.lower * 1000).toFixed(1);
    u.range.max = (j.upper * 1000).toFixed(1);
    u.range.value = 0;
    u.lim.textContent = `범위 ${(j.lower * 1000).toFixed(0)} ~ ${(j.upper * 1000).toFixed(0)}`;
  });
  for (const p of PASSIVE) {
    const j = robot.joints[p.joint];
    pasUI[p.joint].r.min = Math.round(j.lower * 180 / Math.PI);
    pasUI[p.joint].r.max = Math.round(j.upper * 180 / Math.PI);
    pasUI[p.joint].r.value = 0;
  }
  applyShow();
  $('loading').remove();
  resize();
  setView('iso');
  log(`모델 준비됨: 링크 ${Object.keys(robot.links).length}개, 관절 ${Object.keys(robot.joints).length}개`);
  if (!('serial' in navigator)) log('Web Serial 없음: Chrome/Edge에서 http://localhost 로 여세요 (데모·수동 조작은 됩니다).');
})();
setSource('manual');
requestAnimationFrame(frame);
