"""Rebuild handheld_gripper URDF from facets.pkl (Inventor 핸드헬드_최종_어셈블리_손잡이반전_VR클램프.iam, 2026-12-01).
Link frames and all joints are kept identical to the 11/11 handheld_gripper.urdf; meshes, masses and the VR mount are re-extracted.
usage: python gen_hh.py OUT_PKG"""
import pickle, json, os, re, struct, sys, shutil, numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1]
OLD = r"D:/gdrive/0. 코스웍/2026 1학기/로봇학습과 상호작용/평행 그리퍼_핸드헬드_최종/4_시뮬레이션/handheld_gripper_description"
CTRL_STL = r"D:/gdrive/0. 코스웍/2026 1학기/로봇학습과 상호작용/평행 그리퍼_핸드헬드_최종/Pico4uController.stl"
PRINTED, STEEL, MOTOR_G, GOPRO_G = 0.747, 7.85, 65.0, 153.0

P = pickle.load(open(os.path.join(HERE, 'facets.pkl'), 'rb'))['parts']
occ = {o['path']: o for o in json.load(open(os.path.join(HERE, 'occ.json'), encoding='utf-8'))}
match = pickle.load(open(os.path.join(HERE, 'match.pkl'), 'rb'))     # path -> (old mesh name, match fraction)
old_txt = open(os.path.join(OLD, 'urdf', 'handheld_gripper.urdf'), encoding='utf-8').read()


def stl(p):
    b = open(p, 'rb').read(); n = struct.unpack('<I', b[80:84])[0]
    a = np.frombuffer(b[84:84 + n * 50], dtype=[('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')])
    return a['v'].reshape(-1, 3).astype(float)


# ---------- old link world origins (all joint rpy are 0 below base_link except the VR mount) ----------
J = {m.group(2): (m.group(1), np.array(list(map(float, m.group(3).split()))))
     for m in re.finditer(r'<parent link="([^"]+)"/><child link="([^"]+)"/>\s*<origin xyz="([^"]+)"', old_txt)}


def worg(l):
    if l == 'base_link':
        return np.zeros(3)
    par, xyz = J[l]
    return worg(par) + xyz * 1000


LINKS = [m for m in re.findall(r'<link name="([^"]+)">', old_txt)]          # with body (not the empty root)
origin = {l: worg(l) for l in LINKS if l != 'vr_controller'}

# ---------- part -> (link, category) ----------
OVERRIDE = {'HH_PICO4U_clamp_A:2': ('base_link', 'handle'), 'HH_PICO4U_clamp_B:2': ('base_link', 'handle'),
            'CAM_GoPro_mount_MIR:1': ('base_link', 'handle'), 'REF_GoPro_HERO10_dummy:2': ('base_link', 'gopro')}
owner = {}
for p, (V, F, vis) in P.items():
    if len(V) == 0:
        continue                                   # REF_PICO4U_controller_STL (mesh reference, replaced by the user STL)
    if p in OVERRIDE:
        owner[p] = OVERRIDE[p]; continue
    name, frac = match[p]
    if frac < 0.9:
        assert p.endswith(('base_handheld:1', 'HH_finger_fabric_plate_index_U')), (p, name, frac)   # re-designed parts
    owner[p] = tuple(name.split('__'))
cat_of = {p: c for p, (l, c) in owner.items()}

# ---------- right gimbal: undo the 0.92 deg yaw it has in the saved assembly (ICP onto the 11/11 zero pose) ----------
def kabsch(A, B):
    ca, cb = A.mean(0), B.mean(0); U, s, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]); R = Vt.T @ D @ U.T
    return R, cb - R @ ca


oldR = np.vstack([stl(os.path.join(OLD, 'meshes', f'R_yoke__{c}.stl')) * 1000 + origin['R_yoke'] for c in ('printed', 'metal')])
A = np.vstack([P[p][0] for p in owner if owner[p][0] == 'R_yoke'])
tree = cKDTree(oldR); Rc, Tc = np.eye(3), np.zeros(3)
for _ in range(80):
    X = A @ Rc.T + Tc; _, i = tree.query(X); R2, T2 = kabsch(X, oldR[i]); Rc = R2 @ Rc; Tc = R2 @ Tc + T2
fix_deg = float(np.degrees(np.arccos(np.clip((np.trace(Rc) - 1) / 2, -1, 1))))
VV = {p: (P[p][0] @ Rc.T + Tc if owner[p][0] in ('R_yoke', 'R_plate') else P[p][0]) for p in owner}


# ---------- mass properties ----------
def mesh_props(V, F):
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    dv = np.einsum('ij,ij->i', a, np.cross(b, c)) / 6.0
    vol = dv.sum(); com = ((a + b + c) / 4.0 * dv[:, None]).sum(0) / vol
    S = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            S[i, j] = (dv * (a[:, i] * a[:, j] + b[:, i] * b[:, j] + c[:, i] * c[:, j]
                             + (a[:, i] + b[:, i] + c[:, i]) * (a[:, j] + b[:, j] + c[:, j])) / 20.0).sum()
    return (-vol, com, -S) if vol < 0 else (vol, com, S)


props = {p: mesh_props(VV[p], P[p][1]) for p in owner}
mvol = sum(props[p][0] for p in owner if cat_of[p] == 'motor')
mass_g = {}
for p in owner:
    c, vol = cat_of[p], props[p][0]
    mass_g[p] = (MOTOR_G * vol / mvol if c == 'motor' else GOPRO_G if c == 'gopro'
                 else vol / 1000 * (STEEL if c == 'metal' else PRINTED))


def write_stl(path, V, F):
    tri = V[F]; n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    with open(path, 'wb') as f:
        f.write(b'handheld_gripper'.ljust(80, b' ')); f.write(struct.pack('<I', len(F)))
        rec = np.zeros(len(F), dtype=[('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')]); rec['n'] = n; rec['v'] = tri
        f.write(rec.tobytes())


for sub in ('meshes', 'urdf'):
    os.makedirs(os.path.join(OUT, sub), exist_ok=True)
for fn in os.listdir(os.path.join(OUT, 'meshes')):
    os.remove(os.path.join(OUT, 'meshes', fn))
CATS = ('printed', 'handle', 'metal', 'motor', 'gopro')
NOCOL = ('gopro',)
info = {}
for ln in origin:
    o = origin[ln]; vis = []
    for c in CATS:
        ps = [p for p in owner if owner[p] == (ln, c)]
        if not ps:
            continue
        Vs, Fs, n0 = [], [], 0
        for p in ps:
            Fs.append(P[p][1] + n0); Vs.append(VV[p]); n0 += len(VV[p])
        fn = f'{ln}__{c}.stl'; write_stl(os.path.join(OUT, 'meshes', fn), (np.vstack(Vs) - o) / 1000, np.vstack(Fs)); vis.append((c, fn))
    ps = [p for p in owner if owner[p][0] == ln]
    M = sum(mass_g[p] for p in ps); com = sum(mass_g[p] * props[p][1] for p in ps) / M
    S = sum(props[p][2] * (mass_g[p] / props[p][0]) for p in ps); Sc = S - M * np.outer(com, com)
    info[ln] = dict(mass=M / 1000, com=(com - o) / 1000, I=(np.trace(Sc) * np.eye(3) - Sc) * 1e-9, vis=vis,
                    parts=sorted({p.split('/')[-1].split('/')[0] if not p.startswith('핸드헬드_본체') else p.split('/')[1] for p in ps}))
# VR controller mesh: the 11/11 decimated copy of the user STL (same frame; the raw STL has >200k faces, too many for MuJoCo)
shutil.copy(os.path.join(OLD, 'meshes', 'vr_controller__controller.stl'), os.path.join(OUT, 'meshes', 'vr_controller__controller.stl'))

# VR mount pose from the Inventor occurrence of the STL reference (verified: STL through this transform = Inventor box)
Mc = np.array(occ['REF_PICO4U_controller_STL:2']['M']); Rm = np.round(Mc[:3, :3], 9); tm = Mc[:3, 3] / 100.0   # cm -> m
pitch = np.arcsin(-Rm[2, 0]); roll = np.arctan2(Rm[2, 1], Rm[2, 2]); yaw = np.arctan2(Rm[1, 0], Rm[0, 0])
if abs(np.cos(pitch)) < 1e-6:                     # gimbal lock: yaw = 0
    yaw = 0.0; roll = np.arctan2(-Rm[1, 2], Rm[1, 1]) if pitch > 0 else np.arctan2(-Rm[1, 2], Rm[1, 1])
rpy = np.array([roll, pitch, yaw])


def rpy2R(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr], [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr], [-sp, cp*sr, cp*cr]])


assert np.allclose(rpy2R(*rpy), Rm, atol=1e-6), (rpy, Rm)
f6 = lambda v: ' '.join(f'{x:.6f}'.rstrip('0').rstrip('.') if abs(x) > 5e-7 else '0' for x in v)


# ---------- URDF text: old joints verbatim, new link bodies / VR mount / header ----------
def build(prefix):
    t = old_txt
    t = t.replace('package://handheld_gripper_description/meshes/', prefix)
    t = re.sub(r'<!-- Handheld parallel gripper \(data-collection device\), generated from Inventor: ([^\n]*)',
               r'<!-- Handheld parallel gripper (data-collection device), re-generated 2026-12-01 from Inventor: \1\n'
               f'     (assembly as saved 2026-12-01 21:15: new PICO clamp position, body/handle/GoPro updates; link frames and joints unchanged from 11/11;\n'
               f'      right gimbal yoke+plate rotated back {fix_deg:.2f} deg about its yaw axis to the symmetric zero, as in the 11/11 URDF)', t, count=1)
    if '<material name="handle">' not in t:
        raise SystemExit('material list changed')
    for ln, d in info.items():
        I = d['I']
        body = [f'  <link name="{ln}">', f'    <!-- {", ".join(d["parts"])} -->',
                f'    <inertial><origin xyz="{f6(d["com"])}" rpy="0 0 0"/><mass value="{d["mass"]:.5f}"/>',
                f'      <inertia ixx="{I[0,0]:.4e}" ixy="{I[0,1]:.4e}" ixz="{I[0,2]:.4e}" iyy="{I[1,1]:.4e}" iyz="{I[1,2]:.4e}" izz="{I[2,2]:.4e}"/></inertial>']
        for c, fn in d['vis']:
            mat = f'{ln}_printed' if c == 'printed' else c
            g = f'<geometry><mesh filename="{prefix}{fn}"/></geometry>'
            body.append(f'    <visual name="{fn[:-4]}"><origin xyz="0 0 0" rpy="0 0 0"/>{g}<material name="{mat}"/></visual>')
            if c not in NOCOL:
                body.append(f'    <collision><origin xyz="0 0 0" rpy="0 0 0"/>{g}</collision>')
        body.append('  </link>')
        t, n = re.subn(rf'  <link name="{ln}">.*?</link>', lambda m: '\n'.join(body), t, count=1, flags=re.S)
        assert n == 1, ln
    t, n = re.subn(r'(<joint name="vr_controller_mount" type="fixed">\s*<parent link="base_link"/><child link="vr_controller"/>\s*)<origin [^>]*/>',
                   lambda m: m.group(1) + f'<origin xyz="{f6(tm)}" rpy="{f6(rpy)}"/>', t, flags=re.S)
    assert n == 1
    return t


open(os.path.join(OUT, 'urdf', 'handheld_gripper.urdf'), 'w', encoding='utf-8').write(build('package://handheld_gripper_description/meshes/'))
open(os.path.join(OUT, 'urdf', 'handheld_gripper_relative.urdf'), 'w', encoding='utf-8').write(build('../meshes/'))
for f in ('package.xml', 'CMakeLists.txt'):
    shutil.copy(os.path.join(OLD, f), os.path.join(OUT, f))
em = json.load(open(os.path.join(OLD, 'urdf', 'encoder_map.json'), encoding='utf-8'))
em['generated'] = '2026-12-01'
em['vr_controller'].update(xyz_m=[round(float(x), 6) for x in tm], rpy=[round(float(x), 7) for x in rpy],
                           R_base_controller=Rm.round(6).tolist())
masses = {k: round(v['mass'] * 1000, 1) for k, v in info.items()}
masses['vr_controller'] = 150.0
em['masses_g'] = masses
json.dump(em, open(os.path.join(OUT, 'urdf', 'encoder_map.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('R gimbal fix', round(fix_deg, 3), 'deg; vr mount xyz', tm.round(5), 'rpy', rpy.round(6))
print(masses, 'total', round(sum(masses.values()), 1))
