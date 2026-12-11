"""Patient-isolated CT/PET local contour learning over an expanded physical field of view."""
import argparse
from pathlib import Path
import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from anatomy_v7 import array,pathology_truth
from acceptance_v11 import read,summary
from select_rule import write_csv
from verify import evaluate

def fields(seed,hu,pet,sp):
    signed=ndi.distance_transform_edt(seed,sampling=sp)-ndi.distance_transform_edt(~seed,sampling=sp)
    f=[signed,np.clip(hu,-1000,500)]
    inside=pet[seed]
    scale=max(.1,np.percentile(inside,90)) if inside.size else 1
    uptake=np.clip(pet/scale,0,4)
    f.append(uptake)
    for length in (2,6):
        c=ndi.gaussian_filter(f[1],length/sp)
        f.extend([c, f[1]-c,ndi.gaussian_filter(uptake,length/sp),ndi.gaussian_filter(seed.astype('f'),length/sp)])
    return np.stack(f,axis=-1).astype('f'),signed

def prepare(a,case,base,lesions):
    ref=sitk.ReadImage(str(base/'masks'/case/'instances.nii.gz'))
    grid=sitk.GetArrayViewFromImage(ref)
    truth,union=pathology_truth(a.root,a.original,case,ref)
    named=dict(truth)
    match={int(r['candidate']):r['label'] for r in lesions if r['case']==case and r['candidate']}
    frame=next((a.root/'bamf_ct_folds').glob(case+'_ct*')).name.split('_')[-1]
    ct=array(a.root/'images'/case/(frame+'.nii.gz'),ref)
    pet=array(a.root/'bamf_pet_folds'/case/'pet.nii.gz',ref)
    sp=np.array(ref.GetSpacing()[::-1])
    rng=np.random.default_rng(73)
    train_x=[];train_y=[]
    for i,b in enumerate(ndi.find_objects(grid),1):
        if not b or np.sum(grid[b]==i)*sp.prod()<5000:
            continue
        box=tuple(slice(max(0,s.start-int(np.ceil(20/h))),min(n,s.stop+int(np.ceil(20/h)))) for s,h,n in zip(b,sp,grid.shape))
        seed=grid[box]==i
        step=np.maximum(1,np.ceil(2/sp)).astype(int)
        while np.prod(np.ceil(np.array(seed.shape)/step))>160000:
            step[np.argmin(sp*step)]+=1
        sub=tuple(slice(None,None,int(h)) for h in step)
        sm=seed[sub]
        if not sm.any():
            continue
        x,sd=fields(sm,ct[box][sub].astype('f'),pet[box][sub].astype('f'),sp*step)
        np.savez_compressed(a.out/'cache'/f'{case}_{i}.npz',x=x,sd=sd,step=step,box=np.array([(s.start,s.stop) for s in box]))
        if i not in match:
            continue
        # Reference is consulted only to construct training targets for other-patient folds.
        pts=np.column_stack(np.unravel_index(named[match[i]],grid.shape))
        lo=np.array([s.start for s in box]);hi=np.array([s.stop for s in box])
        pts=pts[np.all((pts>=lo)&(pts<hi),axis=1)]-lo
        target=np.zeros(seed.shape,bool);target[tuple(pts.T)]=1
        y=target[sub]
        for flag in (False,True):
            ix=np.flatnonzero((y==flag)&(np.abs(sd)<18))
            if ix.size:
                chosen=rng.choice(ix,min(4000,ix.size),replace=False)
                train_x.append(x.reshape(-1,x.shape[-1])[chosen])
                train_y.append(y.ravel()[chosen])
    np.savez_compressed(a.out/'cache'/f'{case}-train.npz',x=np.vstack(train_x) if train_x else np.empty((0,11)),y=np.concatenate(train_y) if train_y else np.empty(0))
    print('prepared',case,flush=True)

def main():
    p=argparse.ArgumentParser()
    for k in ('root','original','out'):
        p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    base=a.root/'bamf_v13_targeted/all_targeted_development'
    joint=a.root/'bamf_v15_instance/final_round/graph_guard'
    (a.out/'cache').mkdir(parents=True,exist_ok=True)
    cases=read(base/'per_case.csv')
    lesions=read(base/'lesions.csv')
    for r in cases:
        prepare(a,r['case'],base,lesions)
    baseline_rows={r['case']:r for r in read(joint/'per_case.csv')}
    joint_detail=read(joint/'lesions.csv')
    results={v:([],[]) for v in ('learned','guarded_learned')}
    tests=[]
    for r in cases:
        case=r['case']
        xs=[];ys=[]
        for other in cases:
            if other['case']==case:
                continue
            with np.load(a.out/'cache'/(other['case']+'-train.npz')) as pack:
                xs.append(pack['x']);ys.append(pack['y'])
        clf=HistGradientBoostingClassifier(max_iter=65,max_leaf_nodes=12,l2_regularization=2,random_state=42,early_stopping=False)
        clf.fit(np.vstack(xs),np.concatenate(ys))
        ref=sitk.ReadImage(str(base/'masks'/case/'instances.nii.gz'))
        grid=sitk.GetArrayViewFromImage(ref)
        jp=joint/'masks'/case/'instances.nii.gz'
        jgrid=sitk.GetArrayFromImage(sitk.ReadImage(str(jp))) if jp.exists() else grid
        truth=None
        for mode in results:
            out=jgrid.copy()
            for f in sorted((a.out/'cache').glob(case+'_*.npz')):
                i=int(f.stem.split('_')[-1])
                with np.load(f) as pack:
                    x,sd,step=pack['x'],pack['sd'],pack['step']
                    box=tuple(slice(l,h) for l,h in pack['box'])
                pred=clf.predict_proba(x.reshape(-1,x.shape[-1]))[:,1].reshape(sd.shape)
                seed=grid[box]==i
                # Keep existing detection ownership and avoid replacing merged small fragments.
                if not np.any(out[box]==i):
                    continue
                prob=ndi.affine_transform(pred,np.diag(1/step),output_shape=seed.shape,order=1,mode='nearest')
                signed=ndi.affine_transform(sd,np.diag(1/step),output_shape=seed.shape,order=1,mode='nearest')
                old=out[box]==i
                if mode=='learned':
                    new=(prob>.5)&(signed> -18)
                else:
                    new=(old&(prob>.15))|((prob>.85)&(signed> -12))
                new|=seed&(signed>=18)
                new&=(out[box]==0)|old
                if .55*old.sum()<=new.sum()<=1.8*old.sum():
                    out[box][old&~new]=0
                    out[box][new]=i
            path=jp if jp.exists() else base/'masks'/case/'instances.nii.gz'
            if not np.array_equal(jgrid,out):
                path=a.out/mode/'masks'/case/'instances.nii.gz'
                path.parent.mkdir(parents=True,exist_ok=True)
                img=sitk.GetImageFromArray(out);img.CopyInformation(ref)
                sitk.WriteImage(img,str(path),True)
                disk=sitk.ReadImage(str(path))
                assert ref.IsSameImageGeometryAs(disk) and np.array_equal(out,sitk.GetArrayViewFromImage(disk))
                if truth is None:
                    truth,union=pathology_truth(a.root,a.original,case,ref)
                row,det=evaluate(a.root,case,disk,out,truth,union)
            else:
                row=baseline_rows[case];det=[d for d in joint_detail if d['case']==case]
            results[mode][0].append(row);results[mode][1].extend(det)
            tests.append(dict(case=case,mode=mode,mask=str(path)))
        print('held',case,flush=True)
    baseline={(r['case'],r['label']) for r in lesions if r['candidate']}
    sums=[]
    for mode,(rx,dx) in results.items():
        d=a.out/mode
        d.mkdir(exist_ok=True)
        write_csv(d/'per_case.csv',rx);write_csv(d/'lesions.csv',dx)
        sums.append(dict(mode=mode,**summary(d/'per_case.csv',d/'lesions.csv',baseline)))
    write_csv(a.out/'manifest.csv',tests);write_csv(a.out/'summary.csv',sums)
if __name__=='__main__':
    with threadpool_limits(limits=3):
        main()
