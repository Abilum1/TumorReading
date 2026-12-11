from pathlib import Path
from itertools import product
import json
import numpy as np
import SimpleITK as s
r=Path('E:/017graduate/TumorReading/stage1_v15_retest')
s.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
def series(d):
    a=s.ImageSeriesReader()
    a.SetFileNames([str(i) for i in sorted(d.glob('*.dcm'))])
    return a.Execute()
for m in sorted(r.glob('images/*/manifest.json')):
    j=json.loads(m.read_text())
    if 'petct' not in j:continue
    raw=r/'dicom'/j['case']
    dst=r/'bamf_pet_folds'/j['case']
    dst.mkdir(parents=True,exist_ok=True)
    if (dst/'pet.nii.gz').exists():continue
    ct=s.ReadImage(str(m.parent/j['groups'][0]['ct']))
    pet=series(raw/'pet')
    indices=np.array([pet.TransformPhysicalPointToContinuousIndex(ct.TransformIndexToPhysicalPoint(i))
       for i in product(*[(0,n-1) for n in ct.GetSize()])])
    pad=np.ceil(18/np.array(pet.GetSpacing())).astype(int)
    lo=np.maximum(np.floor(indices.min(0)).astype(int)-pad,0)
    hi=np.minimum(np.ceil(indices.max(0)).astype(int)+pad+1,pet.GetSize())
    if np.any(hi<=lo): raise ValueError((j['case'],'no paired PET in CT crop'))
    pet=s.RegionOfInterest(pet,[int(x) for x in hi-lo],[int(x) for x in lo])
    s.WriteImage(ct,str(dst/'ct.nii.gz'))
    s.WriteImage(pet,str(dst/'pet.nii.gz'))
    print(j['case'],pet.GetSize(),flush=True)
