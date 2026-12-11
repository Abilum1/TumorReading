"""Measure newly inferred model masks as a separate candidate source against V16."""
import collections,itertools,json
import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi
from nodule_v17 import ST,OUT,arrays,baseline
from dual_v16 import mapped,votes,stats,match
from select_rule import write_csv

def main():
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(3)
    variants=[(s,v,g) for s in ('CT','Lung2','Both') for v in (1,2,3) for g in ('all','near')]
    out=collections.defaultdict(list); audit=[];full=[]
    for folder in sorted((ST/'reference').iterdir()):
        case=folder.name
        base=OUT/'base'/f'{case}.nii.gz'
        ref=sitk.ReadImage(str(base))
        grid=sitk.GetArrayViewFromImage(ref)
        truth,union=arrays(case,ref)
        gt=[len(g) for _,g in truth]+[len(union)]
        lookup=np.zeros(grid.size,'u1')
        for i,(_,idx) in enumerate(truth):lookup[idx]|=1<<i
        def describe(idx):
            binary=lookup[idx]
            return [len(idx),*[int(np.count_nonzero(binary&(1<<i))) for i in range(len(truth))],
                    int(np.count_nonzero(binary))]
        old=[describe(np.flatnonzero(grid==i)) for i in np.unique(grid) if i]
        before=match(old,gt)
        f=ST/'bamf_ct_folds'/f'{case}_ct0'
        ct=votes(sorted(f.glob('nodules_*.nii.gz')),ref,1)
        lu=OUT/'lung2'/f'{case}.nii.gz'
        masks={'CT':ct>0}
        if lu.exists():masks['Lung2']=mapped(lu,ref)>0
        lung=mapped(f/'nsclc_0.nii.gz',ref)>0
        sp=np.array(ref.GetSpacing()[::-1]); pool=[]
        for source,mask in masks.items():
            cc,n=ndi.label(mask,np.ones((3,3,3),bool))
            for i,b in enumerate(ndi.find_objects(cc),1):
                xs=np.argwhere(cc[b]==i)+[s.start for s in b]
                idx=np.ravel_multi_index(xs.T,grid.shape)
                if len(idx)<3 or np.mean(grid.ravel()[idx]>0)>.15:continue
                hit=lung.ravel()[idx].mean()
                vote=int(ct.ravel()[idx].max()) if source=='CT' else 5
                idx=idx[grid.ravel()[idx]==0]
                pool.append((source,hit,vote,describe(idx),idx))
        for source,threshold,gate in variants:
            if source!='CT' and not lu.exists():continue
            add=[];seen=set()
            for s,l,v,m,idx in pool:
                if (source!='Both' and s!=source) or v<threshold or (gate=='near' and l<.5):
                    continue
                if any(int(x) in seen for x in idx):continue
                seen.update(map(int,idx));add.append(m)
            row=match(old+add,gt)
            out[source,threshold,gate].append(row)
            audit.append(dict(case=case,source=source,votes=threshold,lung=gate,tp=row['tp'],fp=row['fp'],fn=row['fn'],
                              new='|'.join(truth[i][0] for i in sorted(set(row['found'])-set(before['found'])))))
        for i,(label,_) in enumerate(truth):
            values=[(m[1+i]/(m[0]+gt[i]-m[1+i]),s) for s,l,v,m,idx in pool]
            full.append(dict(case=case,label=label,baseline=int(i in before['found']),
                CT=max((x for x,s in values if s=='CT'),default=0),Lung2=max((x for x,s in values if s=='Lung2'),default=0)))
        print(case,'done',lu.exists(),flush=True)
    write_csv(OUT/'model_pool_summary.csv',[dict(source=s,votes=v,lung=g,cases=len(rs),**stats(rs))
                                            for (s,v,g),rs in out.items()])
    write_csv(OUT/'model_pool_cases.csv',audit)
    write_csv(OUT/'model_pool_ceiling.csv',full)
if __name__=='__main__':main()
