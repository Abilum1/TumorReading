"""Screen V15 small candidates with zero or weak support from raw prediction sources."""
import json,itertools
import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi
from dual_v16 import ST,BASE,OUT,mapped,votes,match,stats
from select_rule import write_csv

def main():
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(3)
    cases=[json.loads(f.read_text()) for f in sorted((OUT/'cache').glob('*.json'))]
    all_cases=[]
    for c in cases:
        d=ST if c['cohort']=='stage1' else BASE
        case=c['case']
        ref=sitk.ReadImage(c['ref'])
        grid=mapped(c['seed'],ref)
        fold=next((d/'bamf_ct_folds').glob(case+'_ct*'))
        raw_ct=votes([fold/'nodules_0.nii.gz'],ref,1)>0
        p=votes(sorted((d/'bamf_pet_folds'/case).glob('lesion_*.nii.gz')),ref,9)>=2
        files=list((d/'predictions/CLN').glob(case+'_ct*.nii.gz'))
        cln=mapped(files[0],ref)>0 if files else np.zeros(grid.shape,bool)
        features=[]
        for i,b in enumerate(ndi.find_objects(grid),1):
            if b is None:continue
            region=grid[b]==i
            size=region.sum()*np.prod(ref.GetSpacing())
            features.append((int(i),np.cbrt(6*size/np.pi),
                             max(np.mean(q[b][region]) for q in (raw_ct,p,cln))))
        assert len(features)==len(c['base'])
        all_cases.append((c,features))
        print(case,flush=True)
    policies=[(0,0),*itertools.product((4,6,8,10,15,20),(.01,.1,.25,.5,.75))]
    by={}
    for i,(dmin,support) in enumerate(policies):
        for c,f in all_cases:
            keep=[j for j,(_,diam,s) in enumerate(f) if not (diam<=dmin and s<support)]
            by[i,c['case']]=match([c['base'][j] for j in keep],c['truth'])
    rows=[]
    for i,rule in enumerate(policies):
        for cohort in ('stage1','tumor'):
            names=[c['case'] for c,_ in all_cases if c['cohort']==cohort]
            old=[by[0,n] for n in names];new=[by[i,n] for n in names]
            lost=sum(len(set(a['found'])-set(b['found'])) for a,b in zip(old,new))
            rows.append(dict(rule=str(rule),cohort=cohort,lost=lost,**stats(new)))
    write_csv(OUT/'small_fp_filter.csv',rows)
if __name__=='__main__':main()
