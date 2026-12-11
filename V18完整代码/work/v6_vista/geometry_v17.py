import json
import numpy as np
import SimpleITK as s
from scipy import ndimage as n
from nodule_v17 import ST,OUT,PREV,arrays
from dual_v16 import mapped
from dual_v16_replay import read
from select_rule import write_csv

saved=[r for r in read(PREV/'replay_lesions.csv') if r['cohort']=='stage1' and r['variant']=='protect_tumor_thick_2mm']
rows=[]
for d in sorted((ST/'reference').iterdir()):
    case=d.name
    ref=s.ReadImage(str(ST/'images'/case/'ct0.nii.gz'))
    truth,_=arrays(case,ref)
    hu=s.GetArrayViewFromImage(ref)
    lung=mapped(ST/'bamf_ct_folds'/f'{case}_ct0'/'nsclc_0.nii.gz',ref)>0
    sp=np.array(ref.GetSpacing()[::-1])
    for label,pts in truth:
        row=next(r for r in saved if r['case']==case and r['label']==label)
        coords=np.column_stack(np.unravel_index(pts,lung.shape))
        radius=np.ceil(60/sp).astype(int)
        lo=np.maximum(coords.min(0)-radius,0);hi=np.minimum(coords.max(0)+radius+1,lung.shape)
        box=tuple(slice(a,b) for a,b in zip(lo,hi))
        if lung[box].any():
            dist=n.distance_transform_edt(~lung[box],sampling=sp)[tuple((coords-lo).T)]
            nd,mid=float(dist.min()),float(np.median(dist))
        else:nd=mid=60.
        vals=hu.ravel()[pts]
        rows.append(dict(case=case,label=label,hit=int(bool(row['candidate'])),z_spacing=sp[0],
           slices=len(np.unique(coords[:,0])),hu_median=float(np.median(vals)),min_dist=nd,med_dist=mid,
           z=float(coords[:,0].mean()),y=float(coords[:,1].mean()),x=float(coords[:,2].mean())))
write_csv(OUT/'miss_geometry.csv',rows)
