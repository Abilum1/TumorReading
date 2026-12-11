from pathlib import Path
import json, os, sys
import SimpleITK as sitk
from prepare_cohort import index_series, suv_factor, series_image
r=Path('E:/017graduate/TumorReading')
base=r/'stage1_v15_retest'
source=r/'阶段1肺结节测试/0/images/images/20260710'
for folder in sorted(source.iterdir()):
    if not folder.is_dir(): continue
    try:
        if not (folder/'PET').exists(): raise ValueError('No PET series directory')
        ct=list(index_series(folder/'CT').values())
        pet=list(index_series(folder/'PET').values())
        pair=[(c,p) for c in ct for p in pet if c[1].Modality=='CT' and p[1].Modality=='PT' and c[1].FrameOfReferenceUID==p[1].FrameOfReferenceUID]
        if not pair: raise ValueError('No CT/PET pair in the same DICOM frame')
        c,p=max(pair,key=lambda x:(len(x[1][0]),len(x[0][0])))
        factor,tracer=suv_factor(p[1])
        path=base/'images'/folder.name/'manifest.json'
        m=json.loads(path.read_text('utf8'))
        if not any(t in tracer.lower() for t in ('fdg','fluorodeoxyglucose')): raise ValueError('Unconfirmed FDG tracer: '+tracer)
        dest=base/'dicom'/folder.name
        for name,paths in [('wb',c[0]),('pet',p[0])]:
            target=dest/name
            target.mkdir(parents=True,exist_ok=True)
            for i,f in enumerate(paths):
                link=target/f'{i:04}.dcm'
                if not link.exists(): os.link(f,link)
        m['petct']={'ct':'ct0.nii.gz','pet':'unused.nii.gz','tracer':tracer,'suv_factor':factor}
        path.write_text(json.dumps(m),'utf8')
        print(folder.name,'ready',len(c[0]),len(p[0]),tracer,flush=True)
    except Exception as e:
        print(folder.name,type(e).__name__,str(e),flush=True)
