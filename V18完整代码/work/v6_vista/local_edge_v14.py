"""A single image-driven local intensity update on V13 instances larger than 5 mL."""
import argparse
from pathlib import Path
import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi
from acceptance_v11 import read, summary
from anatomy_v7 import pathology_truth, array
from select_rule import write_csv
from verify import evaluate

def refine(labels, ct, spacing):
    output=labels.copy()
    audit=[]
    for i,small in enumerate(ndi.find_objects(labels),1):
        if small is None:
            continue
        pad=np.ceil(12/spacing).astype(int)
        box=tuple(slice(max(0,s.start-p),min(n,s.stop+p)) for s,p,n in zip(small,pad,labels.shape))
        seed=labels[box]==i
        size=seed.sum()
        if size*np.prod(spacing)<5000:
            continue
        interior=ndi.distance_transform_edt(seed,sampling=spacing)
        exterior=ndi.distance_transform_edt(~seed,sampling=spacing)
        hu=np.clip(ct[box],-1000,400).astype('float32')
        def local_mean(mask):
            weight=ndi.gaussian_filter(mask.astype('float32'),4/spacing)
            avg=ndi.gaussian_filter(hu*mask,4/spacing)/np.maximum(weight,1e-6)
            return avg,weight
        fg,wf=local_mean(interior>=2)
        bg,wb=local_mean((exterior>=2)&(exterior<=9)&(labels[box]==0))
        active=(wf>.08)&(wb>.08)&(np.abs(fg-bg)>100)
        advantage=np.abs(hu-bg)-np.abs(hu-fg)
        add=active&(exterior>0)&(exterior<=2)&(advantage>80)&(labels[box]==0)&(output[box]==0)
        cut=active&(interior>0)&(interior<=2)&(advantage< -80)
        if (add.sum()+cut.sum())/size>.20:
            continue
        output[box][add]=i
        output[box][cut]=0
        audit.append((i,int(add.sum()),int(cut.sum())))
    return output,audit

def main():
    p=argparse.ArgumentParser()
    for k in ('root','original','out'):
        p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    base=a.root/'bamf_v13_targeted/all_targeted_development'
    data=read(base/'per_case.csv')
    lesions=read(base/'lesions.csv')
    stats,details,audit=[],[],[]
    for row in data:
        case=row['case']
        ref=sitk.ReadImage(str(base/'masks'/case/'instances.nii.gz'))
        grid=sitk.GetArrayViewFromImage(ref)
        frame=next((a.root/'bamf_ct_folds').glob(case+'_ct*')).name.split('_')[-1]
        ct=array(a.root/'images'/case/(frame+'.nii.gz'),ref)
        out,changes=refine(grid,ct,np.array(ref.GetSpacing()[::-1]))
        path=base/'masks'/case/'instances.nii.gz'
        det=[r for r in lesions if r['case']==case]
        if np.any(out!=grid):
            path=a.out/'masks'/case/'instances.nii.gz'
            path.parent.mkdir(parents=True,exist_ok=True)
            img=sitk.GetImageFromArray(out)
            img.CopyInformation(ref)
            sitk.WriteImage(img,str(path),True)
            disk=sitk.ReadImage(str(path))
            assert disk.IsSameImageGeometryAs(ref) and np.array_equal(out,sitk.GetArrayViewFromImage(disk))
            truth,union=pathology_truth(a.root,a.original,case,ref)
            row,det=evaluate(a.root,case,disk,out,truth,union)
        audit.append(dict(case=case,changes=changes,mask=str(path)))
        stats.append(row)
        details.extend(det)
        print(case,row['dice'],flush=True)
    write_csv(a.out/'per_case.csv',stats)
    write_csv(a.out/'lesions.csv',details)
    write_csv(a.out/'manifest.csv',audit)
    orig={(r['case'],r['label']) for r in lesions if r['candidate']}
    write_csv(a.out/'summary.csv',[summary(a.out/'per_case.csv',a.out/'lesions.csv',orig)])
if __name__=='__main__':
    main()
