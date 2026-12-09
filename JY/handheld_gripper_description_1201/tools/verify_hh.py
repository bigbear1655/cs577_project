import numpy as np, os, re, mujoco, pickle, sys
exec(open('match.py',encoding='utf-8').read().split("names=list(old)")[0].replace("print(l.get('name')","0 and print(l.get('name')"))
O=old
NEW=sys.argv[1]; OLD=NEW
r = ET.parse(os.path.join(NEW,'urdf','handheld_gripper_relative.urdf')).getroot()
J = {j.find('child').get('link'): j for j in r.findall('joint')}
new={}
for l in r.findall('link'):
    for v in l.findall('visual'):
        fn=os.path.basename(v.find('geometry/mesh').get('filename')); M=T(l.get('name'))
        new[fn[:-4]]=stl(os.path.join(NEW,'meshes',fn))*1000@M[:3,:3].T+M[:3,3]
print('mesh               center diff new-old (mm)   size diff')
for k in sorted(set(new)|set(O)):
    if k not in new or k not in O: print(k,'only in', 'new' if k in new else 'old'); continue
    a,b=new[k],O[k]; print(f'{k:28s}',np.round((a.min(0)+a.max(0))/2-(b.min(0)+b.max(0))/2,2),np.round((a.max(0)-a.min(0))-(b.max(0)-b.min(0)),2))
c=new['vr_controller__controller']; print('controller box in base (mm)',c.min(0).round(1),c.max(0).round(1),' Inventor: [-88.4 -31.7 170.5] [-31.1 105.4 240.5]')
# controller vs clamps gap
from scipy.spatial import cKDTree
P=pickle.load(open('facets.pkl','rb'))['parts']
for k in ['HH_PICO4U_clamp_A:2','HH_PICO4U_clamp_B:2']:
    d,_=cKDTree(c).query(P[k][0]); print(k,'min dist to controller mesh (mm)',round(d.min(),2))
xml=open(os.path.join(NEW,'urdf','handheld_gripper_relative.urdf'),encoding='utf-8').read().replace('../meshes/','')
xml=xml.replace('<robot name="handheld_gripper">','<robot name="handheld_gripper"><mujoco><compiler discardvisual="false" fusestatic="false"/></mujoco>')
assets={f:open(os.path.join(NEW,'meshes',f),'rb').read() for f in os.listdir(os.path.join(NEW,'meshes'))}
m=mujoco.MjModel.from_xml_string(xml,assets); print('mujoco nbody',m.nbody,'njnt',m.njnt,'mass g',round(m.body_subtreemass[0]*1000,1))
