"""Train candidate confirmation for the independent MONAI detector, with case separation."""
import json
from pathlib import Path
import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi
from nodule_v17 import OUT,ST,arrays
from dual_v16 import mapped,votes
from monai_score_v17 import pixels
from rank_v17 import main as rank

def prepare():
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(3)
    dest=OUT/'monai_rank_cache'
    dest.mkdir(exist_ok=True)
    for f in sorted((OUT/'monai').glob('*.json')):
        case=f.stem
        ref=sitk.ReadImage(str(OUT/'base'/f'{case}.nii.gz'))
        grid=sitk.GetArrayViewFromImage(ref)
        hu_ref=sitk.ReadImage(str(ST/'images'/case/'ct0.nii.gz'))
        hu=sitk.GetArrayViewFromImage(hu_ref).ravel()
        truth,union=arrays(case,ref)
        gs=np.array([len(q) for _,q in truth])
        label=np.zeros(grid.size,'u1')
        for i,(_,idx) in enumerate(truth):label[idx]|=1<<i
        fold=ST/'bamf_ct_folds'/f'{case}_ct0'
        ct=votes(sorted(fold.glob('nodules_*.nii.gz')),ref,1).ravel()
        lung=mapped(fold/'nsclc_0.nii.gz',ref).ravel()>0
        data=[];coords={}
        spacing=np.array(ref.GetSpacing()[::-1])
        for r in json.loads(f.read_text()):
            low,high=np.array(r['low']),np.array(r['high'])
            center=np.array(ref.TransformPhysicalPointToContinuousIndex(tuple((low+high)/2)))[::-1]
            bounds=high-low
            for scale,shape in ((.8,'ellipsoid'),(1.,'ellipsoid'),(1.3,'ellipsoid'),(1.3,'box'),(1.6,'box')):
                z=pixels(ref,grid,low,high,scale,shape)
                if len(z)<3:continue
                hu_vals=np.clip(hu[z],-1000,400)
                hit=label[z]
                hits=np.array([int(np.count_nonzero(hit&(1<<i))) for i in range(len(truth))])
                feats=[r['score'],*bounds,scale,shape=='box',len(z)*spacing.prod(),spacing[0],
                       np.mean(lung[z]),np.mean(ct[z]>0),np.mean(ct[z]>=2),ct[z].max(),
                       *np.quantile(hu_vals,[.10,.25,.50,.75,.90]),np.std(hu_vals)]
                k=len(data)
                data.append(dict(key=k,xyz=center.tolist(),x=list(map(float,feats)),n=len(z),
                                 hit=hits.tolist(),m=float((hits/(len(z)+gs-hits)).max())))
                coords[str(k)]=z
        np.savez_compressed(dest/f'{case}.npz',**coords)
        (dest/f'{case}.json').write_text(json.dumps(data))
        print(case,len(data),flush=True)
if __name__=='__main__':prepare()
