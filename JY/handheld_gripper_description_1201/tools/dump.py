import win32com.client as wc, pythoncom, json, hashlib, sys, os
IAM = r"D:\gdrive\0. 코스웍\2026 1학기\로봇학습과 상호작용\평행 그리퍼_핸드헬드_최종\핸드헬드_최종_어셈블리_손잡이반전_VR클램프.iam"
sha = lambda: hashlib.sha256(open(IAM,'rb').read()).hexdigest()
h0 = sha()
try:
    app = wc.GetActiveObject('Inventor.Application'); started = False
except Exception:
    app = wc.Dispatch('Inventor.Application'); app.Visible = False; started = True
app.SilentOperation = True
doc = None
for d in app.Documents:
    if d.FullFileName.lower() == IAM.lower(): doc = d
opened_here = doc is None
if doc is None:
    doc = app.Documents.Open(IAM, False)
cd = doc.ComponentDefinition
out = []
def walk(occs, path):
    for o in occs:
        p = path + [o.Name]
        if o.Suppressed: continue
        if o.DefinitionDocumentType == 12291:  # assembly
            walk(o.SubOccurrences, p); continue
        t = o.Transformation
        M = [[t.Cell(i, j) for j in range(1, 5)] for i in range(1, 5)]
        try:
            mp = o.MassProperties
            mass, vol = mp.Mass, mp.Volume
            com = mp.CenterOfMass; com = [com.X, com.Y, com.Z]
        except Exception as e:
            mass = vol = None; com = None
        rb = o.RangeBox
        try: mat = o.Definition.Document.ComponentDefinition.Material.Name
        except Exception: mat = None
        out.append(dict(path='/'.join(p), file=os.path.basename(o.Definition.Document.FullFileName), visible=o.Visible,
                        M=M, mass=mass, vol=vol, com=com, mat=mat,
                        box=[[rb.MinPoint.X, rb.MinPoint.Y, rb.MinPoint.Z], [rb.MaxPoint.X, rb.MaxPoint.Y, rb.MaxPoint.Z]]))
walk(cd.Occurrences, [])
json.dump(out, open('occ.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
if opened_here: doc.Close(True)
if started: app.Quit()
print(len(out), 'occurrences; sha same:', sha() == h0, 'started', started, 'opened_here', opened_here)
