import xml.etree.ElementTree as ET, numpy as np, os, struct, pickle
from scipy.spatial import cKDTree
OLD = r"D:/gdrive/0. 코스웍/2026 1학기/로봇학습과 상호작용/평행 그리퍼_핸드헬드_최종/4_시뮬레이션/handheld_gripper_description"
def stl(p):
    b = open(p, 'rb').read(); n = struct.unpack('<I', b[80:84])[0]
    a = np.frombuffer(b[84:84 + n * 50], dtype=[('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')])
    return a['v'].reshape(-1, 3).astype(float)
def rpy2R(r,p,y):
    cr,sr,cp,sp,cy,sy=np.cos(r),np.sin(r),np.cos(p),np.sin(p),np.cos(y),np.sin(y)
    return np.array([[cy*cp,cy*sp*sr-sy*cr,cy*sp*cr+sy*sr],[sy*cp,sy*sp*sr+cy*cr,sy*sp*cr-cy*sr],[-sp,cp*sr,cp*cr]])
r = ET.parse(os.path.join(OLD,'urdf','handheld_gripper_relative.urdf')).getroot()
J = {j.find('child').get('link'): j for j in r.findall('joint')}
def T(l):
    if l=='base_link' or l not in J: return np.eye(4)
    j=J[l]; o=np.array(list(map(float,j.find('origin').get('xyz').split()))); rp=list(map(float,j.find('origin').get('rpy').split()))
    M=np.eye(4); M[:3,:3]=rpy2R(*rp); M[:3,3]=o*1000
    return T(j.find('parent').get('link'))@M
old={}
for l in r.findall('link'):
    for v in l.findall('visual'):
        fn=os.path.basename(v.find('geometry/mesh').get('filename'))
        M=T(l.get('name')); V=stl(os.path.join(OLD,'meshes',fn))*1000@M[:3,:3].T+M[:3,3]
        old[fn[:-4]]=V
    print(l.get('name'), np.round(T(l.get('name'))[:3,3],2))
names=list(old); allV=np.vstack([old[k] for k in names]); lab=np.concatenate([[i]*len(old[k]) for i,k in enumerate(names)])
tree=cKDTree(allV)
P=pickle.load(open('facets.pkl','rb'))['parts']
res={}
for p,(V,F,vis) in P.items():
    if len(V)==0: print('NOFACETS',p); continue
    d,i=tree.query(V); ok=d<0.6
    L=lab[i]; best=np.bincount(L[ok],minlength=len(names)) if ok.any() else np.zeros(len(names),int)
    k=best.argmax(); res[p]=(names[k], ok.mean())
    print(f'{p[-60:]:60s} {"V" if vis else "h"} -> {names[k]:28s} match {ok.mean():.2f} medd {np.median(d):.2f}')
pickle.dump(res,open('match.pkl','wb'))
