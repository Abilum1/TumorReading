"""Test voxelwise 3/5, 4/5 and 5/5 consensus, then save and rescore the selected legal policy."""
import itertools,collections
import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi
from nodule_v17 import ST,OUT,arrays,write
from dual_v16 import votes,mapped,match,stats
from select_rule import write_csv
from verify import evaluate

def main():
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(3)
    conf=list(itertools.product((2,3,4,5),(0,.5,.9)))
    rows=collections.defaultdict(list);details=[];case_paths={}
    for f in sorted((OUT/'base').glob('*.nii.gz')):
        case=f.name.removesuffix('.nii.gz')
        ref=sitk.ReadImage(str(f));grid=sitk.GetArrayViewFromImage(ref)
        truth,union=arrays(case,ref)
        gt=[len(c) for _,c in truth]+[len(union)]
        roi=ST/'bamf_ct_folds'/f'{case}_ct0'
        folds=sorted(roi.glob('nodules_*.nii.gz'))
        assert len(folds)==5
        vote=votes(folds,ref,1)
        lung=mapped(roi/'nsclc_0.nii.gz',ref)>0
        label=np.zeros(grid.size,'u1')
        for i,(_,c) in enumerate(truth):label[c]|=1<<i
        def measure(idx):
            scores=label[idx]
            return [len(idx),*[int(np.count_nonzero(scores&(1<<i))) for i in range(len(truth))],
                    int(np.count_nonzero(scores))]
        begin=[]
        for i,b in enumerate(ndi.find_objects(grid),1):
            if b:
                p=np.argwhere(grid[b]==i)+[s.start for s in b]
                begin.append(measure(np.ravel_multi_index(p.T,grid.shape)))
        before=match(begin,gt)
        cache={}
        for threshold,near in conf:
            if threshold not in cache:
                a,n=ndi.label(vote>=threshold,np.ones((3,3,3),bool))
                cache[threshold]=[]
                for i,b in enumerate(ndi.find_objects(a),1):
                    pp=np.argwhere(a[b]==i)+[s.start for s in b]
                    ids=np.ravel_multi_index(pp.T,a.shape)
                    if len(ids)<3 or np.mean(grid.ravel()[ids]>0)>.15:continue
                    support=float(np.mean(lung.ravel()[ids]))
                    ids=ids[grid.ravel()[ids]==0]
                    cache[threshold].append((support,ids,measure(ids)))
            keep=[(c,m) for s,c,m in cache[threshold] if s>=near]
            r=match(begin+[m for c,m in keep],gt)
            tag=(threshold,near)
            rows[tag].append(r)
            case_paths[tag,case]=[c for c,m in keep]
            details.append(dict(case=case,votes=threshold,lung=near,tp=r['tp'],fp=r['fp'],fn=r['fn'],
                                new='|'.join(truth[i][0] for i in sorted(set(r['found'])-set(before['found']))),
                                lost='|'.join(truth[i][0] for i in sorted(set(before['found'])-set(r['found'])))))
        print(case,flush=True)
    write_csv(OUT/'consensus_sweep.csv',[dict(votes=t,lung=g,**stats(rs)) for (t,g),rs in rows.items()])
    write_csv(OUT/'consensus_cases.csv',details)
    best=max(conf,key=lambda key:(stats(rows[key])['f1'],stats(rows[key])['recall']))
    results=[];lesions=[]
    for f in sorted((OUT/'base').glob('*.nii.gz')):
        ref=sitk.ReadImage(str(f));grid=sitk.GetArrayFromImage(ref)
        case=f.name.removesuffix('.nii.gz')
        for i,idx in enumerate(case_paths[best,case],9001):grid.flat[idx]=i
        output=OUT/'consensus_best'/case/'instances.nii.gz'
        output.parent.mkdir(parents=True,exist_ok=True);write(output,grid,ref)
        disk=sitk.ReadImage(str(output))
        truth,union=arrays(case,ref)
        r,d=evaluate(None,case,disk,sitk.GetArrayViewFromImage(disk),truth,union)
        results.append(r);lesions.extend(d)
    write_csv(OUT/'consensus_best_cases.csv',results)
    write_csv(OUT/'consensus_best_lesions.csv',lesions)
    assert stats(results)==stats(rows[best])
if __name__=='__main__':main()

