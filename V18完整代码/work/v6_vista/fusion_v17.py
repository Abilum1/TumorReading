"""Evaluate prediction-only union policies of held-out heatmaps and external detector outputs."""
import collections,itertools,json
from pathlib import Path
import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi
from nodule_v17 import ST,OUT,arrays,write
from dual_v16 import stats,match
from select_rule import write_csv
from verify import evaluate

def details(grid):
    for i,b in enumerate(ndi.find_objects(grid),1):
        if b is not None:
            pos=np.argwhere(grid[b]==i)+[s.start for s in b]
            yield i,np.ravel_multi_index(pos.T,grid.shape)
def main():
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(3)
    cases=sorted(p.name.removesuffix('.nii.gz') for p in (OUT/'base').glob('*.nii.gz'))
    assert len(cases)==12
    caps=(0,5,15,60)
    choices=list(itertools.product((0,1),caps,caps))
    runs=collections.defaultdict(list);audits=[];ceil=[]
    source=('monai','heatmap')
    for case in cases:
        ref=sitk.ReadImage(str(OUT/'base'/f'{case}.nii.gz'))
        grid=sitk.GetArrayViewFromImage(ref)
        truth,union=arrays(case,ref)
        gt=[len(c) for _,c in truth]+[len(union)]
        label=np.zeros(grid.size,'u1')
        for i,(_,idx) in enumerate(truth):label[idx]|=1<<i
        def prop(coords):
            hit=label[coords]
            return [len(coords),*[int(np.count_nonzero(hit&(1<<i))) for i in range(len(truth))],int(np.count_nonzero(hit))]
        baseline=[prop(p) for _,p in details(grid)]
        before=match(baseline,gt)
        pack=[]
        for name in source:
            path=OUT/f'{name}_eval'/'recall_leave_out'/case/'instances.nii.gz'
            img=sitk.ReadImage(str(path))
            arr=sitk.GetArrayViewFromImage(img)
            pack.append([(x,prop(x)) for i,x in details(arr) if i>=8001])
        solution=sitk.ReadImage(str(OUT/'consensus_best'/case/'instances.nii.gz'))
        ct=[(x,prop(x)) for i,x in details(sitk.GetArrayViewFromImage(solution)) if i>=9001]
        for con,a,b in choices:
            proposals=(ct if con else [])+pack[0][:a]+pack[1][:b]
            seen=set(); retained=[]
            for p,m in proposals:
                if any(int(i) in seen for i in p):continue
                seen.update(map(int,p)); retained.append(m)
            r=match(baseline+retained,gt)
            runs[con,a,b].append(r)
            audits.append(dict(case=case,consensus=con,monai_cap=a,heatmap_cap=b,tp=r['tp'],fp=r['fp'],fn=r['fn'],
                               gained='|'.join(truth[i][0] for i in sorted(set(r['found'])-set(before['found']))),
                               lost='|'.join(truth[i][0] for i in sorted(set(before['found'])-set(r['found'])))))
        for i,(n,_) in enumerate(truth):
            v=max((m[1+i]/(m[0]+gt[i]-m[1+i]) for group in [*pack,ct] for _,m in group),default=0)
            ceil.append(dict(case=case,label=n,base=int(i in before['found']),best_iou=v))
        print(case,flush=True)
    write_csv(OUT/'fusion_operating_points.csv',[dict(consensus=con,monai_cap=a,heatmap_cap=b,**stats(rr)) for (con,a,b),rr in runs.items()])
    write_csv(OUT/'fusion_cases.csv',audits)
    write_csv(OUT/'fusion_ceiling.csv',ceil)

if __name__=='__main__':main()


