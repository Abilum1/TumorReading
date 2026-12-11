"""Run and score a V15 stage-1 adaptation using fresh BAMF predictions and frozen V15 weights."""
import argparse, json, time, os
from pathlib import Path
import sys
import joblib
import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi
from threadpoolctl import threadpool_limits

sys.path.insert(0,str(Path(__file__).parent/'v6_vista'))
sys.path.insert(0,str(Path(__file__).parent/'bamf_fusion_v2_package'))
from fuse import Rules, fuse, label_mask
from anatomy_v7 import array
from ct_bridge_v15 import plan as bridge_plan, merge
from graphcut_v15 import plan as graph_plan, transform as graph_apply
from learn_contour_v15 import fields
from select_rule import write_csv
from verify import evaluate
from view_review_v15 import features

def write(path,a,ref):
    path.parent.mkdir(parents=True,exist_ok=True)
    image=sitk.GetImageFromArray(a)
    image.CopyInformation(ref)
    sitk.WriteImage(image,str(path),True)
    return sitk.ReadImage(str(path))

def local_refine(grid,seedgrid,ct,pet,sp,model):
    out=grid.copy()
    for i,b in enumerate(ndi.find_objects(seedgrid),1):
        if not b or np.count_nonzero(seedgrid[b]==i)*sp.prod()<5000:continue
        box=tuple(slice(max(0,s.start-int(np.ceil(20/h))),min(n,s.stop+int(np.ceil(20/h)))) for s,h,n in zip(b,sp,grid.shape))
        seed=seedgrid[box]==i
        old=out[box]==i
        if not old.any():continue
        step=np.maximum(1,np.ceil(2/sp)).astype(int)
        while np.prod(np.ceil(np.array(seed.shape)/step))>160000:
            step[np.argmin(sp*step)]+=1
        sub=tuple(slice(None,None,int(h)) for h in step)
        if not seed[sub].any(): continue
        x,sd=fields(seed[sub],ct[box][sub].astype('f'),pet[box][sub].astype('f'),sp*step)
        prob=model.predict_proba(x.reshape(-1,x.shape[-1]))[:,1].reshape(sd.shape)
        prob,sd=(ndi.affine_transform(z,np.diag(1/step),output_shape=seed.shape,order=1,mode='nearest') for z in (prob,sd))
        new=((prob>.5)&(sd> -18))|(seed&(sd>=18))
        new&=(out[box]==0)|old
        if .55*old.sum()<=new.sum()<=1.8*old.sum():
            out[box][old&~new]=0
            out[box][new]=i
    return out

def score(case,mode,image,full,truth,union):
    projected=sitk.Resample(image,full,sitk.Transform(),sitk.sitkNearestNeighbor,0,image.GetPixelID())
    row,detail=evaluate(None,case,full,sitk.GetArrayViewFromImage(projected),truth,union)
    return dict(mode=mode,**row),[dict(mode=mode,**r) for r in detail]

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data-root',type=Path)
    p.add_argument('--prefetch',action='store_true')
    p.add_argument('--interim',action='store_true')
    p.add_argument('--trial',action='store_true')
    args=p.parse_args()
    r=Path('E:/017graduate/TumorReading')
    data=args.data_root or r/'stage1_v15_retest'
    source=data/'reference'
    models=r/'lung_model_benchmark/bamf_v15_instance'
    reviewer=joblib.load(models/'view_review/reviewer_full.joblib')
    learned=joblib.load(models/'supervised/contour_full.joblib')['model']
    dest=data/('prefetch' if args.prefetch else 'interim' if args.interim else 'trial' if args.trial else 'final_mixed')
    dest.mkdir(exist_ok=True)
    rows=[];detail=[];audit=[]
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(3)
    for folder in sorted(source.iterdir()):
        case=folder.name
        if args.trial and case != 'PT24110102':continue
        ct_stage=data/'images'/case
        meta=json.loads((ct_stage/'manifest.json').read_text())
        cp=data/'predictions/BAMF-CT'/f'{case}_ct0.nii.gz'
        pp=data/'predictions/BAMF-PETCT'/f'{case}.nii.gz'
        if not cp.exists():
            audit.append(dict(case=case,status='missing_ct_prediction',mode='',removed='',seconds=''))
            continue
        existing=data/'prefetch'/case/'cached_score.json'
        if not (args.prefetch or args.interim or args.trial) and existing.exists():
            report=json.loads(existing.read_text('utf8'))
            for key in ('ct_baseline',report['audit']['mode']):
                original=data/'prefetch'/key/case/'instances.nii.gz'
                target=dest/key/case/'instances.nii.gz'
                target.parent.mkdir(parents=True,exist_ok=True)
                if not target.exists():os.link(original,target)
            rows.extend(report['rows'])
            detail.extend(report['detail'])
            audit.append(report['audit'])
            print(case,'reused verified prefetch',flush=True)
            continue
        start_rows,start_detail=len(rows),len(detail)
        t=time.perf_counter()
        full=sitk.ReadImage(str(ct_stage/'ct0.nii.gz'))
        ref=sitk.ReadImage(str(ct_stage/meta['groups'][0]['ct']))
        ct=sitk.GetArrayViewFromImage(ref)
        sp=np.array(ref.GetSpacing()[::-1])
        ct_binary=array(cp,ref,True)>0
        ct_grid,nc=label_mask(ct_binary)
        truth=[]
        for path in sorted((folder/'labels').glob('*.nii.gz')):
            coords=np.flatnonzero(array(path,full,True))
            if not len(coords): raise ValueError((case,path.name,'empty reference after alignment'))
            truth.append((path.name.removesuffix('.nii.gz'),coords))
        union=np.unique(np.concatenate([c for _,c in truth]))
        base_image=write(dest/'ct_baseline'/case/'instances.nii.gz',ct_grid,ref)
        row,d=score(case,'BAMF_CT',base_image,full,truth,union)
        rows.append(row);detail.extend(d)
        if pp.exists() and not args.interim:
            pet_grid,np_=label_mask(array(pp,ref,True)>0)
            lung=array(data/'bamf_ct_folds'/f'{case}_ct0'/'nsclc_0.nii.gz',ref,True)>0
            ids,_,_=fuse(ct_grid,nc,pet_grid,np_,sp.prod(),Rules(ct_min_lung_fraction=.50),
                         spacing_zyx=sp,lung=lung)
            aligned_pet=data/'bamf_pet_folds'/case/'pet.nii.gz'
            pet=array(aligned_pet,ref)*meta['petct']['suv_factor']
            mode='V15_CT_PET_adapted'
        else:
            ids=ct_grid
            pet=None
            mode='V15_CT_fallback'
        seed=ids.copy()
        grid=ids.copy()
        removed=[]
        for i,b in enumerate(ndi.find_objects(grid),1):
            if not b:continue
            xyz=np.argwhere(grid[b]==i)+[s.start for s in b]
            x=features(ct,xyz,sp)
            if reviewer['model'].predict_proba([x])[0,1]<reviewer['cutoff']:
                removed.append(i)
        if removed:grid[np.isin(grid,removed)]=0
        _,_,edges=bridge_plan(data,case,ref,grid)
        grid=merge(grid,{}, {},edges,'connected')
        _,plans,_=graph_plan(data,case,ref,grid)
        grid=graph_apply(grid,{},plans,[],'graphcut')
        if pet is not None:
            grid=local_refine(grid,seed,ct,pet,sp,learned)
        image=write(dest/mode/case/'instances.nii.gz',grid,ref)
        row,d=score(case,mode,image,full,truth,union)
        rows.append(row);detail.extend(d)
        audit.append(dict(case=case,status='pet_missing_prediction' if pet is None and 'petct' in meta else 'completed',
                          mode=mode,removed=','.join(map(str,removed)),seconds=round(time.perf_counter()-t,2)))
        write_csv(dest/'per_case.csv',rows);write_csv(dest/'lesions.csv',detail);write_csv(dest/'run_status.csv',audit)
        if args.prefetch:
            existing.parent.mkdir(parents=True,exist_ok=True)
            temp=existing.with_suffix('.tmp')
            temp.write_text(json.dumps(dict(rows=rows[start_rows:],detail=detail[start_detail:],audit=audit[-1])),encoding='utf8')
            temp.replace(existing)
        print(case,mode,row['tp'],row['fp'],row['fn'],flush=True)
    subsets={'BAMF_CT':[r for r in rows if r['mode']=='BAMF_CT'],
             'V15_mixed':[r for r in rows if r['mode']!='BAMF_CT']}
    subsets.update({name:[r for r in rows if r['mode']==name] for name in ('V15_CT_PET_adapted','V15_CT_fallback')})
    summaries=[]
    for m,cases in subsets.items():
        if not cases:continue
        tp,fp,fn,g,pred,hit=(sum(x[k] for x in cases) for k in ('tp','fp','fn','gt','pred','hit'))
        modes={(c['mode'],c['case']) for c in cases}
        match=[x for x in detail if (x['mode'],x['case']) in modes and x['candidate']!='']
        diam=np.array([abs(x['diameter_relative_error']) for x in match])
        vol=np.array([abs(x['volume_relative_error']) for x in match])
        summaries.append(dict(mode=m,cases=len(cases),tp=tp,fp=fp,fn=fn,precision=tp/(tp+fp) if tp+fp else '',
          recall=tp/(tp+fn),miss=fn/(tp+fn),f1=2*tp/(2*tp+fp+fn),dice=2*hit/(g+pred),coverage=hit/g,
          fp_per_case=fp/len(cases),cases_fp_under_20=sum(c['fp_ratio'] is not None and c['fp_ratio']<.20 for c in cases),
          diameter_within_5=int((diam<=.05).sum()),median_diameter_error=float(np.median(diam)) if diam.size else '',
          volume_within_10=int((vol<=.1).sum()),median_volume_error=float(np.median(vol)) if vol.size else ''))
    if summaries:write_csv(dest/'summary.csv',summaries)
    if audit:write_csv(dest/'run_status.csv',audit)

if __name__=='__main__':
    with threadpool_limits(limits=3):
        main()





