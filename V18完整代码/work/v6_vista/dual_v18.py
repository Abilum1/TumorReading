"""V18 dual-cohort candidate verification using cross-source support and patient-held scores."""
import collections, itertools, json
from pathlib import Path
import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from anatomy_v7 import pathology_truth
from dual_v16 import BASE,ST,SRC,ORIG,mapped,match,stats,votes
from dual_v16_replay import read
from fusion_v17 import details
from monai_score_v17 import pixels
from nodule_v17 import OUT as V17,arrays,write
from select_rule import write_csv
from verify import evaluate

OUT=SRC/'dual_cohort_v18'
TUMOR=BASE/'bamf_v15_instance/development_result/masks'
RULES=[(1.01,0,0),*itertools.product((.48,.60,.72,.82,.90),(1,2), (0,.08))]

def source_paths(case,nodule):
    d=ST if nodule else BASE
    fold=next((d/'bamf_ct_folds').glob(case+'_ct*'))
    ctd=d/'images'/case
    ref_path=V17/'joint/balanced'/case/'instances.nii.gz' if nodule else TUMOR/case/'instances.nii.gz'
    ct_path=ctd/(fold.name.split('_')[-1]+'.nii.gz')
    return d,fold,ref_path,ct_path

def labels_for(case,nodule,ref):
    return arrays(case,ref) if nodule else pathology_truth(BASE,ORIG,case,ref)

def raw_proposals(case,nodule,grid,ref):
    if nodule:
        f=V17/'monai'/f'{case}.json'
        raw=json.loads(f.read_text())
        for r in raw:
            low,high=np.array(r['low']),np.array(r['high'])
            for k in (.85,1.20):
                idx=pixels(ref,grid,low,high,k,'ellipsoid')
                if len(idx)>=4:yield 'monai',idx,r['score']
        for branch in ('dense','monai_rank'):
            chosen=read(V17/branch/'chosen.csv')
            keys={k for r in chosen if r['case']==case and r['quota']=='8' for k in r['ids'].split('|') if k}
            folder='dense_cache' if branch=='dense' else 'monai_rank_cache'
            with np.load(V17/folder/f'{case}.npz') as pack:
                for key in sorted(keys):
                    idx=pack[key]
                    idx=idx[grid.ravel()[idx]==0]
                    if len(idx)>=4:yield branch,idx,0.
    else:
        d=SRC/'dual_cohort_v16_extended/cache'
        data=json.loads((d/f'{case}.json').read_text())
        with np.load(d/f'{case}.npz') as pack:
            for p in data['proposals']:
                if p['size']>100000:continue
                idx=pack[p['key']]
                if len(idx)>=4:
                    idx=idx[grid.ravel()[idx]==0]
                    if len(idx)>=4:yield 'prior_'+p['source'],idx,p['cross']

def build(case,nodule):
    d,fold,path,ctp=source_paths(case,nodule)
    ref=sitk.ReadImage(str(path))
    grid=sitk.GetArrayViewFromImage(ref)
    ctimg=sitk.ReadImage(str(ctp))
    if not ctimg.IsSameImageGeometryAs(ref):
        ctimg=sitk.Resample(ctimg,ref,sitk.Transform(),sitk.sitkLinear,-1024,sitk.sitkFloat32)
    hu=sitk.GetArrayViewFromImage(ctimg)
    sp=np.array(ref.GetSpacing()[::-1])
    lung=mapped(fold/'nsclc_0.nii.gz',ref)>0
    ctf=sorted(fold.glob('nodules_*.nii.gz'))
    ct=votes(ctf,ref,1).ravel()
    pf=sorted((d/'bamf_pet_folds'/case).glob('lesion_*.nii.gz'))
    pet=votes(pf,ref,9).ravel() if pf else None
    clnf=list((d/'predictions/CLN').glob(case+'_ct*.nii.gz'))
    cln=mapped(clnf[0],ref).ravel()>0 if clnf else None
    truth,union=labels_for(case,nodule,ref)
    names=[n for n,_ in truth]
    g=[len(t) for _,t in truth]+[len(union)]
    gt=np.zeros(grid.size,np.uint32)
    for i,(_,z) in enumerate(truth):gt[z]|=np.uint32(1<<i)
    def prop(idx):
        v=gt[idx]
        return [len(idx),*[int(np.count_nonzero(v&(1<<i))) for i in range(len(truth))],int(np.count_nonzero(v))]
    base=list(details(grid))
    base_props=[prop(z) for _,z in base]
    old=match(base_props,g)
    proposals=[('existing',z,0.) for _,z in base]
    proposals.extend(raw_proposals(case,nodule,grid,ref))
    rows=[];arrays={}
    for i,(mode,z,raw) in enumerate(proposals):
        coords=np.column_stack(np.unravel_index(z,grid.shape))
        vals=np.clip(hu.ravel()[z],-1024,500)
        lo=np.maximum(coords.min(0)-np.ceil(7/sp).astype(int),0)
        hi=np.minimum(coords.max(0)+np.ceil(7/sp).astype(int)+1,grid.shape)
        box=tuple(slice(a,b) for a,b in zip(lo,hi))
        center=np.median(coords,axis=0)
        extent=(np.ptp(coords,axis=0)+1)*sp
        local=np.zeros(tuple(hi-lo),bool)
        local[tuple((coords-lo).T)]=True
        distance=ndi.distance_transform_edt(~local,sampling=sp)
        ring=(distance>=2)&(distance<=6)&(grid[box]==0)
        med=float(np.median(np.clip(hu[box][ring],-1024,500))) if ring.any() else float(np.median(vals))
        lung_frac=float(lung.ravel()[z].mean())
        nf=lung[box]
        nr=ndi.distance_transform_edt(~nf,sampling=sp)[local] if nf.any() else np.full(len(z),12.)
        shape=np.linalg.svd((coords-center)*sp,compute_uv=False)
        ratios=np.pad(shape,(0,3-len(shape)))/(1+shape[0])
        supports=[float((ct[z]>0).mean()),float(ct[z].mean()/max(1,len(ctf))),
                  float((pet[z]>=2).mean()) if pet is not None else 0,
                  float(cln[z].mean()) if cln is not None else 0]
        val=prop(z)
        cross=val[1:-1]
        iou=np.asarray(cross)/(len(z)+np.asarray(g[:-1])-cross)
        target=bool((iou>=.10).any())
        features=[*supports,lung_frac,float((nr<=3).mean()),float((nr<=8).mean()),raw,
                  *np.quantile(vals,[.1,.5,.9]),float(np.std(vals)),med,float(np.median(vals)-med),
                  float(np.log1p(len(z)*sp.prod())),*extent,*ratios,sp[0],float(pet is not None),
                  float(mode=='existing'),float(mode=='monai'),float(mode=='dense'),float(mode=='monai_rank')]
        ident=base[i][0] if i<len(base) else 12000+i
        rows.append(dict(id=int(ident),mode=mode,x=list(map(float,features)),target=int(target),m=val,
                         novel=int(bool(set(np.flatnonzero(iou>=.10))-set(old['found'])))))
        arrays[str(ident)]=z
    np.savez_compressed(OUT/'cache'/f'{case}.npz',**arrays)
    data=dict(case=case,cohort='nodule' if nodule else 'tumor',ref=str(path),g=g,names=names,rows=rows)
    (OUT/'cache'/f'{case}.json').write_text(json.dumps(data,separators=(',',':')))
    print('prepared',case,len(rows),flush=True)
    return data

def fit(rows,held):
    xx=[];yy=[];weights=[]
    for c in rows:
        if c['case'] in held:continue
        for r in c['rows']:
            xx.append(r['x']); yy.append(r['target']); weights.append(1/max(12,len(c['rows'])))
    model=make_pipeline(StandardScaler(),LogisticRegression(C=.45,class_weight='balanced',max_iter=350))
    model.fit(xx,yy,logisticregression__sample_weight=weights)
    return model

def main():
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(3)
    (OUT/'cache').mkdir(parents=True,exist_ok=True)
    cohorts=[(True,V17/'joint/balanced'),(False,TUMOR)]
    rows=[]
    for nodule,folder in cohorts:
        for p in sorted(folder.iterdir()):
            f=OUT/'cache'/f'{p.name}.json'
            rows.append(json.loads(f.read_text()) if f.exists() else build(p.name,nodule))
    assert len(rows)==24
    data={c['case']:c for c in rows}
    group={c['case']:c['cohort'] for c in rows}
    scores={}
    def evaluate_rule(case,prob,rule):
        s,cap,veto=rule
        d=data[case]
        arr=d['rows']
        existing=[r for r in arr if r['mode']=='existing']
        base_ids={r['id'] for r in existing}
        if (case,rule) not in conflict:
            raise RuntimeError('Missing overlap data')
        removed=[r['id'] for r,p in zip(arr,prob) if r['id'] in base_ids and p<veto]
        nov=sorted(((p,r) for p,r in zip(prob,arr) if r['id'] not in base_ids and p>=s),key=lambda t:-t[0])
        added=[]
        neighbors=conflict[case,rule]
        for p,r in nov:
            if len(added)>=cap:break
            if not neighbors[r['id']]&set(added):added.append(r['id'])
        kept=[r['m'] for r in arr if (r['id'] in base_ids and r['id'] not in removed) or r['id'] in added]
        return match(kept,d['g']),removed,added
    conflict={}
    for c in rows:
        case=c['case']
        with np.load(OUT/'cache'/f'{case}.npz') as p:
            new={r['id']:p[str(r['id'])] for r in c['rows'] if r['mode']!='existing'}
        bounds={i:(z[0],z[-1]) for i,z in new.items()}
        overlaps={i:set() for i in new}
        for i,j in itertools.combinations(new,2):
            if bounds[i][0]<=bounds[j][1] and bounds[j][0]<=bounds[i][1] and np.intersect1d(new[i],new[j],assume_unique=True).size:
                overlaps[i].add(j);overlaps[j].add(i)
        for r in RULES:conflict[case,r]=overlaps
    members=list(data)
    baseline={case:evaluate_rule(case,np.ones(len(c['rows'])),RULES[0])[0] for case,c in data.items()}
    for case in members:
        outer=fit(rows,{case})
        scores[case]=outer.predict_proba([r['x'] for r in data[case]['rows']])[:,1]
    mats={rule:{case:evaluate_rule(case,scores[case],rule)[0] for case in members} for rule in RULES}
    def choose(evals,train,policy):
        def obj(rule):
            groups={g:stats([evals[rule][case] for case in train if group[case]==g]) for g in ('nodule','tumor')}
            original_tumor=stats([baseline[case] for case in train if group[case]=='tumor'])
            lost=sum(len(set(baseline[c]['found'])-set(evals[rule][c]['found'])) for c in train)
            n,t=groups['nodule'],groups['tumor']
            if policy=='recall':return -lost,n['recall'],t['recall'],n['precision'],t['precision']
            return -lost,t['f1']>=original_tumor['f1'] and t['dice']>=original_tumor['dice']-.002,n['f1'],t['f1'],n['dice']
        return max(RULES,key=obj)
    sweep=[]
    for rule,res in mats.items():
        for g in ('nodule','tumor'):
            sweep.append(dict(rule=str(rule),cohort=g,**stats([x for c,x in res.items() if group[c]==g])))
    write_csv(OUT/'sweep.csv',sweep)
    selection={}
    for mode in ('balanced','recall'):
        rule=choose(mats,members,mode)
        selection[mode]={c:rule for c in members}
        selection[mode+'_nested']={}
    for case in members:
        train=[c for c in members if c!=case]
        pr={}
        for other in train:
            model=fit(rows,{case,other})
            pr[other]=model.predict_proba([r['x'] for r in data[other]['rows']])[:,1]
        internal={rule:{c:evaluate_rule(c,pr[c],rule)[0] for c in train} for rule in RULES}
        for mode in ('balanced','recall'):
            selection[mode+'_nested'][case]=choose(internal,train,mode)
        print('calibrated',case,flush=True)
    selection['baseline']={c:RULES[0] for c in members}
    out=[];all_les=[];all_cases=[];audit=[]
    for mode,plan in selection.items():
        results=collections.defaultdict(list); measured=collections.defaultdict(list)
        for case,rule in plan.items():
            c=data[case];cohort=group[case]
            prediction,removed,added=evaluate_rule(case,scores[case],rule)
            ref=sitk.ReadImage(c['ref'])
            arr=sitk.GetArrayFromImage(ref)
            filepath=Path(c['ref'])
            if removed or added:
                with np.load(OUT/'cache'/f'{case}.npz') as p:
                    for i in removed:arr.flat[p[str(i)]]=0
                    for i in added:arr.flat[p[str(i)]]=i
                filepath=OUT/'masks'/mode/case/'instances.nii.gz'
                filepath.parent.mkdir(parents=True,exist_ok=True)
                write(filepath,arr,ref)
            disk=sitk.ReadImage(str(filepath))
            if not disk.IsSameImageGeometryAs(ref):raise ValueError(filepath)
            truth,union=labels_for(case,cohort=='nodule',ref)
            stat,detail=evaluate(None,case,disk,sitk.GetArrayViewFromImage(disk),truth,union)
            assert all(stat[k]==prediction[k] for k in ('tp','fp','fn','pred','hit')),(mode,case)
            results[cohort].append(stat);measured[cohort].extend(detail)
            audit.append(dict(variant=mode,cohort=cohort,case=case,rule=str(rule),removed=str(removed),added=str(added),mask=str(filepath)))
        for c,r in results.items():
            all_cases.extend(dict(variant=mode,cohort=c,**x) for x in r)
            det=measured[c]
            all_les.extend(dict(variant=mode,cohort=c,**x) for x in det)
            diam=[abs(x['diameter_relative_error']) for x in det if x['candidate']]
            vol=[abs(x['volume_relative_error']) for x in det if x['candidate']]
            out.append(dict(variant=mode,cohort=c,**stats(r),fp_per_case=sum(x['fp'] for x in r)/12,
                cases_fp_lt20=sum(x['fp_ratio'] is not None and x['fp_ratio']<.2 for x in r),
                diameter_ok=sum(e<=.05 for e in diam),diameter_median=float(np.median(diam)),
                volume_ok=sum(e<=.10 for e in vol),volume_median=float(np.median(vol))))
        print('verified',mode,flush=True)
    write_csv(OUT/'summary.csv',out);write_csv(OUT/'per_case.csv',all_cases)
    write_csv(OUT/'lesions.csv',all_les);write_csv(OUT/'manifest.csv',audit)
if __name__=='__main__':
    with threadpool_limits(limits=3):main()
