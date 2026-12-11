"""Three-plane dual physical scale candidate reviewer with nested patient-wise threshold calibration."""
import argparse
import joblib
from pathlib import Path
import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from anatomy_v7 import array,pathology_truth
from acceptance_v11 import read,summary
from select_rule import write_csv
from verify import evaluate

def features(ct,points,spacing):
    center=points[np.argmin(np.sum(((points-np.median(points,axis=0))*spacing)**2,axis=1))]
    out=[np.log1p(len(points)*spacing.prod()),*np.log1p(np.ptp(points,axis=0)*spacing)]
    for radius in (8,20):
        for d in range(3):
            axis=[i for i in range(3) if i!=d]
            lin=np.linspace(-radius,radius,16)
            yy,xx=np.meshgrid(lin,lin,indexing='ij')
            q=np.broadcast_to(center[:,None,None],(3,16,16)).astype(float).copy()
            q[axis[0]]+=yy/spacing[axis[0]]
            q[axis[1]]+=xx/spacing[axis[1]]
            hu=np.clip(ndi.map_coordinates(ct,q,order=1,mode='nearest'),-1000,400)
            for region in (hu[4:12,4:12],hu):
                out.extend(np.percentile(region,[10,50,90]))
                out.append(float(np.abs(np.diff(region.astype(float),axis=0)).mean()))
                out.append(float(np.abs(np.diff(region.astype(float),axis=1)).mean()))
    return out

def estimator(x,y,g,train):
    # Equal total sample weight for each training patient.
    groups,count=np.unique(g[train],return_counts=True)
    weights={k:len(g[train])/len(groups)/v for k,v in zip(groups,count)}
    model=make_pipeline(StandardScaler(),LogisticRegression(C=.05,max_iter=500))
    model.fit(x[train],y[train],logisticregression__sample_weight=[weights[k] for k in g[train]])
    return model

def fit(x,y,g,train,test):
    return estimator(x,y,g,train).predict_proba(x[test])[:,1]

def main():
    p=argparse.ArgumentParser()
    for key in ('root','original','out'):
        p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    base=a.root/'bamf_v13_targeted/all_targeted_development'
    cases=read(base/'per_case.csv')
    detail=read(base/'lesions.csv')
    data=[]
    for r in cases:
        case=r['case']
        ref=sitk.ReadImage(str(base/'masks'/case/'instances.nii.gz'))
        grid=sitk.GetArrayViewFromImage(ref)
        frame=next((a.root/'bamf_ct_folds').glob(case+'_ct*')).name.split('_')[-1]
        ct=array(a.root/'images'/case/(frame+'.nii.gz'),ref)
        matched={int(d['candidate']) for d in detail if d['case']==case and d['candidate']}
        for i,box in enumerate(ndi.find_objects(grid),1):
            if box:
                points=np.argwhere(grid[box]==i)+[s.start for s in box]
                data.append((case,i,i in matched,features(ct,points,np.array(ref.GetSpacing()[::-1]))))
    x=np.array([d[3] for d in data])
    y=np.array([d[2] for d in data])
    g=np.array([d[0] for d in data])
    ids=np.array([d[1] for d in data])
    rows,lesions,audit=[],[],[]
    oof=np.zeros(len(y))
    for r in cases:
        case=r['case']
        train=g!=case
        # Pick a cutoff below every positive out-of-fold training score.
        inner=np.ones(len(g))
        for held in np.unique(g[train]):
            idx=g==held
            inner[idx]=fit(x,y,g,train & ~idx,idx)
        cutoff=min(.5,float(inner[train & y].min()))
        scores=fit(x,y,g,train,~train)
        oof[~train]=scores
        removed=ids[~train][scores<cutoff]
        det=[d for d in detail if d['case']==case]
        path=base/'masks'/case/'instances.nii.gz'
        if len(removed):
            ref=sitk.ReadImage(str(path))
            arr=sitk.GetArrayFromImage(ref)
            arr[np.isin(arr,removed)]=0
            img=sitk.GetImageFromArray(arr)
            img.CopyInformation(ref)
            path=a.out/'masks'/case/'instances.nii.gz'
            path.parent.mkdir(parents=True,exist_ok=True)
            sitk.WriteImage(img,str(path),True)
            disk=sitk.ReadImage(str(path))
            assert disk.IsSameImageGeometryAs(ref) and np.array_equal(arr,sitk.GetArrayViewFromImage(disk))
            truth,union=pathology_truth(a.root,a.original,case,ref)
            r,det=evaluate(a.root,case,disk,arr,truth,union)
        rows.append(r)
        lesions.extend(det)
        for i,s in zip(ids[~train],scores):
            audit.append(dict(case=case,id=i,score=s,cutoff=cutoff,removed=int(i in removed),mask=str(path)))
    final=estimator(x,y,g,np.ones(len(y),dtype=bool))
    joblib.dump(dict(model=final,cutoff=min(.5,float(oof[y].min())),training_cases=sorted(set(g))),a.out/'reviewer_full.joblib')
    write_csv(a.out/'per_case.csv',rows)
    write_csv(a.out/'lesions.csv',lesions)
    write_csv(a.out/'scores.csv',audit)
    write_csv(a.out/'summary.csv',[summary(a.out/'per_case.csv',a.out/'lesions.csv',{(r['case'],r['label']) for r in detail if r['candidate']})])
if __name__=='__main__':
    main()

