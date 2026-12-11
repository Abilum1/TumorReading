from pathlib import Path
import json
import SimpleITK as s
import numpy as np
from scipy import ndimage as n
r=Path('E:/017graduate/TumorReading/stage1_v15_retest')
for f in sorted(r.glob('images/*/ct0.nii.gz')):
    o=f.with_name('ct_lung_input.nii.gz')
    a=s.ReadImage(str(f))
    ar=s.GetArrayViewFromImage(a)
    factor=np.maximum(1,np.rint(3/np.array(a.GetSpacing()[::-1])).astype(int))
    vol=ar[::factor[0],::factor[1],::factor[2]]
    inner=np.zeros(vol.shape,bool)
    for z,img in enumerate(vol):
        soft=img>-450
        if not soft.any():continue
        lab,k=n.label(soft)
        big=lab==np.bincount(lab.ravel())[1:].argmax()+1
        body=n.binary_fill_holes(n.binary_closing(big,iterations=2))
        inner[z]=body&(img< -450)
    cc,k=n.label(inner)
    sizes=np.bincount(cc.ravel())
    ids=np.flatnonzero(sizes[1:]>=max(100, .15*max(sizes[1:],default=0)))+1
    pts=np.argwhere(np.isin(cc,ids))*factor
    if len(pts):
        pad=np.ceil(28/np.array(a.GetSpacing()[::-1])).astype(int)
        low=np.maximum(pts.min(0)-pad,0)
        high=np.minimum(pts.max(0)+pad+factor,ar.shape)
    else:
        raise RuntimeError(f'No lung-like internal air on {f}')
    crop=a[int(low[2]):int(high[2]),int(low[1]):int(high[1]),int(low[0]):int(high[0])]
    s.WriteImage(crop,str(o),True)
    m=f.with_name('manifest.json')
    q=json.loads(m.read_text('utf8')); q['groups'][0]['ct']=o.name
    m.write_text(json.dumps(q),'utf8')
    print(f.parent.name,low.tolist(),high.tolist(),crop.GetSize(),flush=True)
