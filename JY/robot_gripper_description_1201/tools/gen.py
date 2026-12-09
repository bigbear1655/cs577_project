"""Build robot_gripper URDF package from facets.pkl (Inventor asm, current pose = zero)."""
import pickle, json, os, struct, sys, numpy as np

OUT = sys.argv[1]
d = pickle.load(open(os.path.join(os.path.dirname(__file__), 'facets.pkl'), 'rb'))
P = d['parts']                       # path -> (V mm asm, F, visible)
PRINTED, STEEL = 0.747, 7.85          # g/cm3
MOTOR_G = {'XC': 65.0, 'XL': 18.0}
GOPRO_G = 153.0                       # GoPro HERO10 (same value as the handheld URDF)

# ---------------- part -> link ----------------
LINKS = {
    'base_link': ['base:1', 'XC-430_idle:1', 'XC-430_idle:2', 'block_long:1', 'block_long:2', 'block_long:3', 'block_long:4',
                  'block:5', 'block:6', 'block:7', 'block:8',
                  'CAM_GoPro_mount_MIR:1', 'REF_GoPro_HERO10_dummy:1'],
    'grasp_pinion': ['기어_평행잡기_MIR:1', 'HORN:XC-430_idle:2'],
    'vertical_pinion': ['기어_수직이동_1:1', '기어_수직이동_2:1', 'HORN:XC-430_idle:1'],
    'L_grasp_rack': ['gripfinger_long:2', 'rail_100:2', 'rail:4'],
    'R_grasp_rack': ['gripfinger_long:1', 'rail_100:1', 'rail:3'],
    'L_vertical_rack': ['rollfinger_MIR_small:1', 'rail:1', 'rail:5'],
    'R_vertical_rack': ['rollfinger_MIR_small_2:1', 'rail:2', 'rail:6'],
    'L_hand': ['gripper_hand_small_MIR:1', 'block:1', 'block:4', 'rail_35:2', 'XL,XC-330:3'],
    'R_hand': ['gripper_hand_small:1', 'block:2', 'block:3', 'rail_35:1', 'XL,XC-330:1'],
    'L_tip_pinion': ['gear:2', 'HORN:XL,XC-330:3'],
    'R_tip_pinion': ['gear_MIR:1', 'HORN:XL,XC-330:1'],
    'L_tip': ['finger_tip_small:1', 'block:10'],
    'R_tip': ['finger_tip_small_MIR:1', 'block:9'],
}
EXCLUDE = ('XC-430_idle:4',)          # hidden duplicate of XC-430_idle:1


def is_horn(path):
    return 'HORN_ASM' in path or path.endswith(('HORN_DUMMY_3', 'BTS2_M2_6X8_9'))


def top(path):
    return path.split('/')[0]


owner, cat = {}, {}
for p in P:
    t = top(p)
    if t in EXCLUDE:
        continue
    motor = t.startswith(('XC', 'XL'))
    key = ('HORN:' + t) if (motor and is_horn(p)) else t
    ln = [l for l, ps in LINKS.items() if key in ps]
    assert len(ln) == 1, (p, ln)
    owner[p] = ln[0]
    nm = t.split(':')[0]
    cat[p] = 'motor' if motor else ('gopro' if nm.startswith('REF_GoPro') else ('metal' if nm.startswith(('rail', 'block')) else 'printed'))
unused = [k for ps in LINKS.values() for k in ps if not any((('HORN:' + top(p)) if is_horn(p) and top(p).startswith(('XC', 'XL')) else top(p)) == k for p in owner)]
assert not unused, unused


# ---------------- mass properties from closed meshes ----------------
def mesh_props(V, F):
    """volume (mm3), centroid, second-moment matrix about origin (integral of x x^T dV)."""
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    dv = np.einsum('ij,ij->i', a, np.cross(b, c)) / 6.0
    vol = dv.sum()
    com = ((a + b + c) / 4.0 * dv[:, None]).sum(0) / vol
    # canonical tetra covariance (0,a,b,c)
    S = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            S[i, j] = (dv * (a[:, i] * a[:, j] + b[:, i] * b[:, j] + c[:, i] * c[:, j]
                             + (a[:, i] + b[:, i] + c[:, i]) * (a[:, j] + b[:, j] + c[:, j])) / 20.0).sum()
    return vol, com, S


motor_vol = {}
props = {}
for p in owner:
    V, F, _ = P[p]
    vol, com, S = mesh_props(V, F)
    if vol < 0:
        vol, S = -vol, -S
    props[p] = (vol, com, S)
    if cat[p] == 'motor':
        motor_vol[top(p)] = motor_vol.get(top(p), 0) + vol
mass_g = {}
for p, (vol, com, S) in props.items():
    if cat[p] == 'gopro':
        mass_g[p] = GOPRO_G
    elif cat[p] == 'motor':
        mass_g[p] = MOTOR_G[top(p)[:2]] * vol / motor_vol[top(p)]
    else:
        mass_g[p] = vol / 1000.0 * (STEEL if cat[p] == 'metal' else PRINTED)

# ---------------- link frames (identity rotation, origin at a point in asm mm) ----------------
def bbox(paths):
    V = np.vstack([P[p][0] for p in paths])
    return V.min(0), V.max(0)


def parts_of(link, main=None):
    return [p for p in owner if owner[p] == link and (main is None or top(p) == main)]


def horn_axis(motor):
    body = np.vstack([P[p][0] for p in owner if top(p) == motor and not is_horn(p)])
    horn = np.vstack([P[p][0] for p in owner if top(p) == motor and is_horn(p)])
    dvec = horn.mean(0) - body.mean(0)
    k = np.argmax(np.abs(dvec)); ax = np.zeros(3); ax[k] = np.sign(dvec[k])
    lo, hi = horn.min(0), horn.max(0)
    ctr = (lo + hi) / 2
    return ax, ctr, horn


PINIONS = {'grasp_pinion': 'XC-430_idle:2', 'vertical_pinion': 'XC-430_idle:1',
           'L_tip_pinion': 'XL,XC-330:3', 'R_tip_pinion': 'XL,XC-330:1'}
GEAR = {'grasp_pinion': ['기어_평행잡기_MIR:1'], 'vertical_pinion': ['기어_수직이동_1:1'],
        'L_tip_pinion': ['gear:2'], 'R_tip_pinion': ['gear_MIR:1']}
origin, axis_of = {'base_link': np.zeros(3)}, {}
for ln, mot in PINIONS.items():
    ax, hctr, _ = horn_axis(mot)
    k = int(np.argmax(np.abs(ax)))
    # axis line: perpendicular coords from the gear's teeth bbox centre (spur gear is symmetric about its axis)
    g = np.vstack([P[p][0] for p in owner if top(p) in GEAR[ln]])
    gc = (g.min(0) + g.max(0)) / 2
    o = gc.copy(); o[k] = hctr[k]
    origin[ln] = o; axis_of[ln] = ax
MAIN = {'L_grasp_rack': 'gripfinger_long:2', 'R_grasp_rack': 'gripfinger_long:1', 'L_vertical_rack': 'rollfinger_MIR_small:1',
        'R_vertical_rack': 'rollfinger_MIR_small_2:1', 'L_hand': 'gripper_hand_small_MIR:1', 'R_hand': 'gripper_hand_small:1',
        'L_tip': 'finger_tip_small:1', 'R_tip': 'finger_tip_small_MIR:1'}
for ln, m in MAIN.items():
    lo, hi = bbox(parts_of(ln, m))
    origin[ln] = np.round((lo + hi) / 2, 2)

# ---------------- kinematic tree ----------------
JOINTS = [  # name, type, parent, child, axis, mimic(joint, mult) or None, limit key, comment
    ('grasp', 'prismatic', 'base_link', 'L_grasp_rack', [0, 0, 1], None, 'grasp',
     'MOTOR ID1 (XC430, grasp). + = close (fingers move toward each other), metres. Left (-Z) rack moves +Z.'),
    ('grasp_R', 'prismatic', 'base_link', 'R_grasp_rack', [0, 0, -1], ('grasp', 1), 'grasp', 'right (+Z) rack, mirror of grasp'),
    ('vertical', 'prismatic', 'base_link', 'L_vertical_rack', [0, 1, 0], None, 'vertical',
     'MOTOR ID2 (XC430, vertical). + = left finger (-Z) up (+Y), right finger down (finger-pair roll), metres.'),
    ('vertical_R', 'prismatic', 'base_link', 'R_vertical_rack', [0, -1, 0], ('vertical', 1), 'vertical', 'right vertical rack'),
    ('L_hand_y', 'prismatic', 'L_grasp_rack', 'L_hand', [0, 1, 0], ('vertical', 1), 'vertical',
     'hand rides the grasp rack in Z and follows the vertical rack in Y'),
    ('R_hand_y', 'prismatic', 'R_grasp_rack', 'R_hand', [0, -1, 0], ('vertical', 1), 'vertical', ''),
    ('L_tip', 'prismatic', 'L_hand', 'L_tip', [1, 0, 0], None, 'tip', 'MOTOR ID3 (XL330, left tip). + = tip forward (+X), metres.'),
    ('R_tip', 'prismatic', 'R_hand', 'R_tip', [1, 0, 0], None, 'tip', 'MOTOR ID4 (XL330, right tip). + = tip forward (+X), metres.'),
]
LIM = {'grasp': (-0.040, 0.002), 'vertical': (-0.014, 0.016), 'tip': (-0.015, 0.030)}
PIN_J = [('motor1_grasp', 'base_link', 'grasp_pinion', 'grasp', 'L_grasp_rack', 'R_grasp_rack', 1),
         ('motor2_vertical', 'base_link', 'vertical_pinion', 'vertical', 'L_vertical_rack', 'R_vertical_rack', 2),
         ('motor3_left_tip', 'L_hand', 'L_tip_pinion', 'L_tip', 'L_tip', None, 3),
         ('motor4_right_tip', 'R_hand', 'R_tip_pinion', 'R_tip', 'R_tip', None, 4)]
jaxis = {j[3]: np.array(j[4], float) for j in JOINTS}


def rack_rate(pin, rack, rack_dir):
    """rad of pinion (about its horn axis, CCW+) per metre of rack travel along rack_dir; also measured contact radius."""
    o, ax = origin[pin], axis_of[pin]
    k = int(np.argmax(np.abs(ax)))
    g = np.vstack([P[p][0] for p in owner if top(p) in GEAR[pin]])
    a_lo, a_hi = g[:, k].min(), g[:, k].max()
    R = np.vstack([P[p][0] for p in owner if owner[p] == rack and cat[p] == 'printed'])
    rel = R - o
    rad = rel - np.outer(rel @ ax, ax)
    dist = np.linalg.norm(rad, axis=1)
    sel = (dist < 11.0) & (R[:, k] > a_lo - 0.5) & (R[:, k] < a_hi + 0.5)
    assert sel.sum() > 20, (pin, rack, sel.sum())
    r = rad[sel].mean(0)
    # v = w (ax x r)  ->  w = v . (ax x r) / |ax x r|^2 ; use pitch radius 8 mm for magnitude
    t = np.cross(ax, r)
    w_dir = np.sign(rack_dir @ t)
    return w_dir * 1000.0 / 8.0, np.linalg.norm(r), int(sel.sum())


checks = []
pin_mult = {}
for name, parent, child, j, rack, rack2, mid in PIN_J:
    m1, r1, n1 = rack_rate(child, rack, jaxis[rack])
    s = f'{name}: {rack} -> {m1:+.0f} rad/m (contact r {r1:.1f} mm, {n1} pts)'
    if rack2:
        m2, r2, n2 = rack_rate(child, rack2, jaxis[rack2])
        s += f'; {rack2} -> {m2:+.0f} (r {r2:.1f} mm)'
        assert m1 == m2, s
    pin_mult[name] = m1
    checks.append(s)


# ---------------- mesh + inertia output ----------------
def write_stl(path, V, F):
    tri = V[F]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    with open(path, 'wb') as f:
        f.write(b'robot_gripper'.ljust(80, b' ')); f.write(struct.pack('<I', len(F)))
        rec = np.zeros(len(F), dtype=[('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')])
        rec['n'] = n; rec['v'] = tri
        f.write(rec.tobytes())


os.makedirs(os.path.join(OUT, 'meshes'), exist_ok=True)
os.makedirs(os.path.join(OUT, 'urdf'), exist_ok=True)
for fn in os.listdir(os.path.join(OUT, 'meshes')):
    os.remove(os.path.join(OUT, 'meshes', fn))
link_info = {}
for ln in LINKS:
    o = origin[ln]
    visuals = []
    for c in ('printed', 'metal', 'motor', 'gopro'):
        ps = [p for p in owner if owner[p] == ln and cat[p] == c]
        if not ps:
            continue
        Vs, Fs, n0 = [], [], 0
        for p in ps:
            V, F, _ = P[p]
            Fs.append(F + n0); Vs.append(V); n0 += len(V)
        V = (np.vstack(Vs) - o) / 1000.0
        F = np.vstack(Fs)
        fn = f'{ln}__{c}.stl'
        write_stl(os.path.join(OUT, 'meshes', fn), V, F)
        visuals.append((c, fn))
    # inertia about link COM, link frame, SI
    ps = [p for p in owner if owner[p] == ln]
    M = sum(mass_g[p] for p in ps)
    com = sum(mass_g[p] * props[p][1] for p in ps) / M
    S = np.zeros((3, 3))
    for p in ps:
        vol, c_, Sp = props[p]
        S += Sp * (mass_g[p] / vol)               # g*mm^2 about asm origin
    S_c = S - M * np.outer(com, com)
    I = (np.trace(S_c) * np.eye(3) - S_c) * 1e-9    # g mm^2 -> kg m^2
    link_info[ln] = dict(mass=M / 1000.0, com=(com - o) / 1000.0, I=I, visuals=visuals,
                         parts=sorted({top(p) + (' (horn)' if is_horn(p) and cat[p] == 'motor' else '') for p in ps}))

# ---------------- URDF ----------------
COL = {'base_link': '0.62 0.64 0.67', 'grasp_pinion': '0.85 0.68 0.25', 'vertical_pinion': '0.85 0.68 0.25',
       'L_grasp_rack': '0.23 0.48 0.85', 'R_grasp_rack': '0.23 0.48 0.85', 'L_vertical_rack': '0.18 0.66 0.55',
       'R_vertical_rack': '0.18 0.66 0.55', 'L_hand': '0.55 0.42 0.82', 'R_hand': '0.55 0.42 0.82',
       'L_tip_pinion': '0.85 0.68 0.25', 'R_tip_pinion': '0.85 0.68 0.25', 'L_tip': '0.93 0.55 0.22', 'R_tip': '0.93 0.55 0.22'}
f6 = lambda v: ' '.join(f'{x:.6f}'.rstrip('0').rstrip('.') if abs(x) > 5e-7 else '0' for x in v)


def urdf(prefix):
    L = ['<?xml version="1.0"?>',
         '<!-- Motor-driven parallel gripper (robot side), generated 2026-12-01 (re-extracted after the 21:17 save, GoPro + mount added) from Inventor 평행 그리퍼_최종파일/평행그리퍼어셈블리_최종.iam (read-only).',
         '     ZERO POSE = the assembly pose as it was open in Inventor on 2026-12-01 (user: "current pose is initial"); no re-posing.',
         '     base_link = Inventor frame: +X forward (finger direction), +Y up, +Z robot right (seen from behind); metres.',
         '     robot_gripper_root = REP-103 (x forward, y left, z up).',
         '     Joint names / signs are the same as the 11/11 robot_gripper.urdf and handheld_gripper.urdf.',
         '     motor1..4 = Dynamixel output angles (rad, CCW+ seen from the horn) as mimic joints: ID1 XC430 grasp, ID2 XC430 vertical,',
         '     ID3 XL330 left tip, ID4 XL330 right tip; pitch radius 8 mm: motor_rad = joint_m * rad_per_m (sign from CAD geometry).',
         '     Masses: printed parts 0.747 g/cm3, rails/blocks steel, XC430 65 g, XL330 18 g, GoPro HERO10 153 g on base_link (horn share goes to the pinion link).',
         '     XC-430_idle:2 (grasp motor) is hidden in the asm but included; XC-430_idle:4 (hidden duplicate of idle:1) is left out. -->',
         '<robot name="robot_gripper">',
         '  <material name="metal"><color rgba="0.74 0.76 0.79 1"/></material>',
         '  <material name="motor"><color rgba="0.16 0.16 0.18 1"/></material>',
         '  <material name="gopro"><color rgba="0.1 0.1 0.11 1"/></material>']
    for ln in LINKS:
        L.append(f'  <material name="{ln}_printed"><color rgba="{COL[ln]} 1"/></material>')
    L += ['  <link name="robot_gripper_root"/>',
          '  <joint name="root_to_gripper" type="fixed"><parent link="robot_gripper_root"/><child link="base_link"/>'
          '<origin xyz="0 0 0" rpy="1.5707963 0 0"/></joint>']
    for ln, info in link_info.items():
        I = info['I']
        L.append(f'  <link name="{ln}">')
        L.append(f'    <!-- {", ".join(info["parts"])} -->')
        L.append(f'    <inertial><origin xyz="{f6(info["com"])}" rpy="0 0 0"/><mass value="{info["mass"]:.5f}"/>')
        L.append(f'      <inertia ixx="{I[0,0]:.4e}" ixy="{I[0,1]:.4e}" ixz="{I[0,2]:.4e}" iyy="{I[1,1]:.4e}" iyz="{I[1,2]:.4e}" izz="{I[2,2]:.4e}"/></inertial>')
        for c, fn in info['visuals']:
            mat = f'{ln}_printed' if c == 'printed' else c
            g = f'<geometry><mesh filename="{prefix}{fn}"/></geometry>'
            L.append(f'    <visual name="{fn[:-4]}"><origin xyz="0 0 0" rpy="0 0 0"/>{g}<material name="{mat}"/></visual>')
            L.append(f'    <collision><origin xyz="0 0 0" rpy="0 0 0"/>{g}</collision>')
        L.append('  </link>')
    for name, typ, par, ch, ax, mim, lk, cm in JOINTS:
        if cm:
            L.append(f'  <!-- {cm} -->')
        lo, hi = LIM[lk]
        L.append(f'  <joint name="{name}" type="{typ}">')
        L.append(f'    <parent link="{par}"/><child link="{ch}"/>')
        L.append(f'    <origin xyz="{f6((origin[ch] - origin[par]) / 1000)}" rpy="0 0 0"/><axis xyz="{f6(ax)}"/>')
        L.append(f'    <limit lower="{lo:.5f}" upper="{hi:.5f}" effort="20" velocity="2"/>')
        if mim:
            L.append(f'    <mimic joint="{mim[0]}" multiplier="{mim[1]}" offset="0"/>')
        L.append('  </joint>')
    for name, par, ch, j, rack, rack2, mid in PIN_J:
        L.append(f'  <!-- Dynamixel ID{mid} output angle (rad, CCW+ seen from the horn) = {pin_mult[name]:+.0f} x {j} [m] -->')
        L.append(f'  <joint name="{name}" type="continuous">')
        L.append(f'    <parent link="{par}"/><child link="{ch}"/>')
        L.append(f'    <origin xyz="{f6((origin[ch] - origin[par]) / 1000)}" rpy="0 0 0"/><axis xyz="{f6(axis_of[ch])}"/>')
        L.append('    <limit effort="20" velocity="200"/>')
        L.append(f'    <mimic joint="{j}" multiplier="{pin_mult[name]:.0f}" offset="0"/>')
        L.append('  </joint>')
    L.append('</robot>')
    return '\n'.join(L) + '\n'


open(os.path.join(OUT, 'urdf', 'robot_gripper.urdf'), 'w', encoding='utf-8').write(urdf('package://robot_gripper_description/meshes/'))
open(os.path.join(OUT, 'urdf', 'robot_gripper_relative.urdf'), 'w', encoding='utf-8').write(urdf('../meshes/'))
json.dump(dict(origin_mm={k: list(map(float, v)) for k, v in origin.items()}, pin_mult=pin_mult, checks=checks,
               masses_g={k: round(v['mass'] * 1000, 2) for k, v in link_info.items()}),
          open(os.path.join(os.path.dirname(__file__), 'gen_report.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('\n'.join(checks))
print({k: round(v['mass'] * 1000, 1) for k, v in link_info.items()}, 'total', round(sum(v['mass'] for v in link_info.values()) * 1000, 1))
