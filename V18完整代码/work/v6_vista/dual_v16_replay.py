"""Full mask replay for the selected dual-cohort rules, with physical-size contour stress tests."""
import collections
import csv
import json
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
import SimpleITK as sitk

from dual_v16 import BASE,ST,OUT,ORIG,mapped,stats
from anatomy_v7 import pathology_truth
from select_rule import write_csv
from verify import evaluate

def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def refine(grid,sp,delta):
    out=grid.copy()
    if delta==0:return out
    for i,b in enumerate(ndi.find_objects(grid),1):
        if b is None:continue
        seed=grid[b]==i
        d=np.cbrt(6*seed.sum()*sp.prod()/np.pi)
        if d>10:continue
        pad=np.ceil(abs(delta)/sp).astype(int)+1
        box=tuple(slice(max(0,s.start-w),min(n,s.stop+w)) for s,w,n in zip(b,pad,grid.shape))
        mask=grid[box]==i
        if delta>0:
            close=ndi.distance_transform_edt(~mask,sampling=sp)<=delta
            out[box][close&(out[box]==0)]=i
        else:
            keep=ndi.distance_transform_edt(mask,sampling=sp)>-delta
            if keep.sum()>=.4*mask.sum():
                out[box][mask&~keep]=0
    return out
def main():
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(3)
    rr=read(OUT/'per_case.csv')
    selected={v:{r['case']:r for r in rr if r['variant']==v} for v in ('bal','protect_tumor','protect_tumor_leave_case_out','recall')}
    results=collections.defaultdict(list)
    measures=collections.defaultdict(list)
    stages=tuple((v,0) for v in selected)+tuple(('protect_tumor',d) for d in (-1,1,2,3,12,13))+tuple(('recall',d) for d in (2,12))+tuple(('protect_tumor_leave_case_out',d) for d in (12,13))
    for f in sorted((OUT/'cache').glob('*.json')):
        x=json.loads(f.read_text())
        case=x['case']; cohort=x['cohort']
        ref=sitk.ReadImage(x['ref'])
        base=mapped(Path(x['seed']),ref).astype(np.uint16,copy=False)
        if cohort=='stage1':
            truth=[(p.name.removesuffix('.nii.gz'),np.flatnonzero(mapped(p,ref))) for p in sorted((ST/'reference'/case/'labels').glob('*.nii.gz'))]
            union=np.unique(np.concatenate([p for _,p in truth]))
        else:
            truth,union=pathology_truth(BASE,ORIG,case,ref)
        sp=np.array(ref.GetSpacing()[::-1])
        prior={}
        for v,delta in stages:
            key=selected[v][case]['added']
            mm=(delta-10 if sp[0]>=3 else 0) if delta>=12 else delta
            cache=(key,mm)
            tag=v if delta==0 else f'{v}_thick_{delta-10}mm' if delta>=12 else f'{v}_{delta:+d}mm'
            if cache not in prior:
                mask=base.copy()
                if key:
                    with np.load(f.with_suffix('.npz')) as additions:
                        for i,k in enumerate(key.split('|'),1):mask.flat[additions[k]]=max(5000,int(base.max())+1)+i
                result=refine(mask,sp,mm)
                out=OUT/'replay'/tag/'masks'/case/'instances.nii.gz'
                if delta==0 or delta in (2,12):
                    out.parent.mkdir(parents=True,exist_ok=True)
                    img=sitk.GetImageFromArray(result)
                    img.CopyInformation(ref);sitk.WriteImage(img,str(out),True)
                    img=sitk.ReadImage(str(out))
                    assert ref.IsSameImageGeometryAs(img) and np.array_equal(sitk.GetArrayViewFromImage(img),result)
                entry,items=evaluate(None,case,ref,result,truth,union)
                prior[cache]=(entry,items)
            entry,items=prior[cache]
            if delta==0:
                assert all(entry[k]==int(selected[v][case][k]) for k in ('tp','fp','fn'))
            results[tag,cohort].append(entry)
            measures[tag,cohort].extend(items)
        print(case,cohort,flush=True)
    output=[];lesions=[];per=[]
    for (v,c),rows in results.items():
        de=measures[v,c]
        dm=[abs(r['diameter_relative_error']) for r in de if r['candidate']]
        vm=[abs(r['volume_relative_error']) for r in de if r['candidate']]
        output.append(dict(variant=v,cohort=c,**stats(rows),
          fp_per_case=sum(r['fp'] for r in rows)/len(rows),
          cases_fp_under20=sum(r['fp_ratio'] is not None and r['fp_ratio']<.2 for r in rows),
          diameter_ok=sum(x<=.05 for x in dm),median_diameter=float(np.median(dm)),
          volume_ok=sum(x<=.1 for x in vm),median_volume=float(np.median(vm))))
        lesions.extend(dict(variant=v,cohort=c,**r) for r in de)
        per.extend(dict(variant=v,cohort=c,**r) for r in rows)
    write_csv(OUT/'replay_summary.csv',output)
    write_csv(OUT/'replay_cases.csv',per)
    write_csv(OUT/'replay_lesions.csv',lesions)
if __name__=='__main__':main()




