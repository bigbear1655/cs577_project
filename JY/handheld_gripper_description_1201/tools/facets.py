import win32com.client as wc, numpy as np, json, os, hashlib, pickle
IAM = r"D:\gdrive\0. 코스웍\2026 1학기\로봇학습과 상호작용\평행 그리퍼_핸드헬드_최종\핸드헬드_최종_어셈블리_손잡이반전_VR클램프.iam"
h0 = hashlib.sha256(open(IAM,'rb').read()).hexdigest()
app = wc.GetActiveObject('Inventor.Application')
app.SilentOperation = True
ds = [d for d in app.Documents if d.FullFileName.lower() == IAM.lower()]
opened_here = not ds
doc = ds[0] if ds else app.Documents.Open(IAM, False)
cd = doc.ComponentDefinition
res = {}; tops = {}
for o in cd.Occurrences:
    t = o.Transformation
    tops[o.Name] = dict(M=[[t.Cell(i, j) for j in range(1, 5)] for i in range(1, 5)], vis=o.Visible, sup=o.Suppressed)
def walk(occs, path):
    for o in occs:
        p = path + [o.Name]
        if o.Suppressed: continue
        if o.DefinitionDocumentType == 12291:
            walk(o.SubOccurrences, p); continue
        V, F = [], []
        for b in o.SurfaceBodies:
            r = b.CalculateFacets(0.005)
            # returns (VertexCount, FacetCount, VertexCoordinates, NormalVectors, VertexIndices)
            nv, nf, vc, nrm, idx = r
            v = np.array(vc).reshape(-1, 3) * 10.0  # cm -> mm
            f = np.array(idx).reshape(-1, 3) - 1
            F.append(f + sum(len(x) for x in V)); V.append(v)
        res['/'.join(p)] = (np.vstack(V) if V else np.zeros((0, 3)), np.vstack(F) if F else np.zeros((0, 3), int), o.Visible)
walk(cd.Occurrences, [])
pickle.dump(dict(parts=res, tops=tops), open('facets.pkl', 'wb'))
if opened_here: doc.Close(True)
print(len(res), 'parts', sum(len(v[1]) for v in res.values()), 'tris; sha same', hashlib.sha256(open(IAM,'rb').read()).hexdigest() == h0)
for k, (v, f, vis) in res.items():
    if len(v) == 0 or not vis: print('empty/invisible:', k, len(v), vis)
for k, t in tops.items():
    if k.startswith('XC') or k.startswith('XL'): print(k, np.round(np.array(t['M'])[:3, 3] * 10, 1), t['vis'])
