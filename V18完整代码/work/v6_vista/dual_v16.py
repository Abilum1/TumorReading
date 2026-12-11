"""Dual-cohort candidate recall experiments. Training labels never enter candidate generation."""
import argparse,csv,itertools,json,os,shutil
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
import SimpleITK as sitk
from anatomy_v7 import pathology_truth
from select_rule import write_csv

SRC=Path('E:/017graduate/TumorReading')
BASE=SRC/'lung_model_benchmark'
ST=SRC/'stage1_v15_retest'
OUT=Path(os.environ.get('DUAL_COHORT_OUTPUT',str(SRC/'dual_cohort_v16')))
EXTRA=os.environ.get('DUAL_EXTRA_FOLDS')=='1'
WIDE=EXTRA or os.environ.get('DUAL_WIDE_RANGE')=='1'
ORIG=SRC/'肿瘤11例已标注病例数据.rar/病例数据'
def mapped(path,ref):
    src=sitk.ReadImage(str(path))
    if not ref.IsSameImageGeometryAs(src):
        src=sitk.Resample(src,ref,sitk.Transform(),sitk.sitkNearestNeighbor,0,sitk.sitkUInt8)
    return sitk.GetArrayFromImage(src)
def votes(paths,ref,kind):
    out=np.zeros(sitk.GetArrayViewFromImage(ref).shape,'u1')
    for f in paths:
        out+=mapped(f,ref)==kind
    return out
def measure(coords,truth):
    return [len(coords),*[len(np.intersect1d(coords,c,assume_unique=True)) for c in truth]]
def collect(cohort,case):
    nodule=cohort=='stage1'
    data=ST if nodule else BASE
    f=next((data/'bamf_ct_folds').glob(case+'_ct*'))
    if nodule:
        row=next(r for r in csv.DictReader((ST/'final_mixed/run_status.csv').open(encoding='utf-8-sig')) if r['case']==case)
        seed=ST/'final_mixed'/row['mode']/case/'instances.nii.gz'
        ref=sitk.ReadImage(str(ST/'images'/case/'ct0.nii.gz'))
        truth=[(p.name.removesuffix('.nii.gz'),np.flatnonzero(mapped(p,ref))) for p in sorted((ST/'reference'/case/'labels').glob('*.nii.gz'))]
        union=np.unique(np.concatenate([c for _,c in truth]))
    else:
        seed=BASE/'bamf_v15_instance/development_result/masks'/case/'instances.nii.gz'
        ref=sitk.ReadImage(str(seed))
        truth,union=pathology_truth(BASE,ORIG,case,ref)
    gx=[c for _,c in truth]+[union]
    base=mapped(seed,ref)
    lung=mapped(f/'nsclc_0.nii.gz',ref)>0
    ct_files=sorted(f.glob('nodules_*.nii.gz')) if EXTRA or not nodule else [f/'nodules_0.nii.gz']
    ct=votes(ct_files,ref,1)
    pet=votes(sorted((data/'bamf_pet_folds'/case).glob('lesion_*.nii.gz')),ref,9)
    cf=list((data/'predictions/CLN').glob(case+'_ct*.nii.gz'))
    cln=mapped(cf[0],ref)>0 if cf else np.zeros(base.shape,bool)
    spacing=np.array(ref.GetSpacing()[::-1])
    base_instances=[measure(np.flatnonzero(base==i),gx) for i in np.unique(base) if i]
    proposals=[]
    # Prefer independent CT evidence, then PET with at least two votes.
    pool={}
    for source,mask in [('CT',ct>0),('CLN',cln),('PET',pet>=2)]:
        cc,num=ndi.label(mask,np.ones((3,3,3),bool))
        for i,box in enumerate(ndi.find_objects(cc),1):
            local=cc[box]==i
            points=np.argwhere(local)
            if not len(points):continue
            positions=points+[s.start for s in box]
            coords=np.ravel_multi_index(positions.T,base.shape)
            size=len(coords)*spacing.prod()
            if size<3 or size>(800000 if WIDE else 20000):continue
            prev=base.ravel()[coords]
            if (prev>0).mean()>.12:continue
            coords=coords[prev==0]
            low=np.maximum(positions.min(0)-np.ceil(12/spacing).astype(int),0)
            high=np.minimum(positions.max(0)+np.ceil(12/spacing).astype(int)+1,base.shape)
            crop=tuple(slice(x,y) for x,y in zip(low,high))
            near=np.full(len(positions),100.)
            if lung[crop].any():
                dist=ndi.distance_transform_edt(~lung[crop],sampling=spacing)
                near=dist[tuple((positions-low).T)]
            ix=tuple(positions.T)
            cross={'CT':cln[ix].mean(),'CLN':(ct[ix]>0).mean(),'PET':((ct[ix]>0)|cln[ix]).mean()}[source]
            data_row=dict(source=source,size=float(size),d=float(np.cbrt(6*size/np.pi)),
                          near3=float(np.mean(near<=3)),near8=float(np.mean(near<=8)),cross=float(cross),
                          vote=float(pet[ix].max()), ct_vote=float(ct[ix].max()),
                          evid=measure(coords,gx))
            key=f'{source}_{i}'
            pool[key]=coords
            proposals.append(dict(key=key,**data_row))
    np.savez_compressed(OUT/'cache'/f'{case}.npz',**pool)
    out=dict(case=case,cohort=cohort,truth=[len(x) for x in gx],names=[n for n,_ in truth],
             base=base_instances,proposals=proposals,seed=str(seed),ref=str(ST/'images'/case/'ct0.nii.gz') if nodule else str(seed),cln=bool(cf))
    (OUT/'cache'/f'{case}.json').write_text(json.dumps(out))
    print(case,cohort,len(proposals),'CLN',bool(cf),flush=True)
    return out

def match(records,truth):
    gt=np.array(truth[:-1])
    a=np.asarray(records,dtype=int).reshape(-1,len(gt)+2)
    iou=a[:,1:-1]/(a[:,0,None]+gt[None,:]-a[:,1:-1])
    valid=iou>=.10
    x,y=linear_sum_assignment(valid*(1+iou/(1+len(gt))),maximize=True)
    found={int(j) for i,j in zip(x,y) if valid[i,j]}
    return dict(tp=len(found),fp=len(a)-len(found),fn=len(gt)-len(found),pred=int(a[:,0].sum()),
                gt=int(truth[-1]),hit=int(a[:,-1].sum()),found=sorted(found))
def accept(p,rule):
    sources,near,cross,maximum,pet_votes,*bounds=rule
    if bounds and p['d']<bounds[0]: return False
    if EXTRA and pet_votes==3 and p['source']=='CT' and p['ct_vote']<2:
        return False
    return p['source'] in sources and p['near8']>=near and p['cross']>=cross and p['d']<=maximum and (p['source']!='PET' or p['vote']>=pet_votes)

def stats(rows):
    tp,fp,fn,pred,gt,hit=(sum(r[k] for r in rows) for k in ('tp','fp','fn','pred','gt','hit'))
    return dict(tp=tp,fp=fp,fn=fn,recall=tp/(tp+fn),precision=tp/(tp+fp) if tp+fp else 0,
                f1=2*tp/(2*tp+fp+fn),dice=2*hit/(pred+gt),coverage=hit/gt)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--collect-only',action='store_true')
    p.add_argument('--reuse',action='store_true')
    a=p.parse_args()
    (OUT/'cache').mkdir(parents=True,exist_ok=True)
    cases=[]
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(3)
    for cohort,paths in [('stage1',sorted((ST/'reference').iterdir())),('tumor',sorted((BASE/'bamf_v15_instance/development_result/masks').iterdir()))]:
        for d in paths:
            case=d.name
            f=OUT/'cache'/f'{case}.json'
            previous=SRC/'dual_cohort_v16_wide/cache'/f.name
            if EXTRA and cohort=='tumor' and previous.exists() and not f.exists():
                shutil.copyfile(previous,f)
                shutil.copyfile(previous.with_suffix('.npz'),f.with_suffix('.npz'))
            cached=json.loads(f.read_text()) if f.exists() and (a.reuse or (EXTRA and cohort=='tumor')) else None
            incoming=any(((ST if cohort=='stage1' else BASE)/'predictions/CLN').glob(case+'_ct*.nii.gz'))
            cases.append(cached if cached is not None and cached['cln']==incoming else collect(cohort,case))
    if a.collect_only:return
    none=('',0,0,50,2)
    rules=[none,*itertools.product(('CT','CLN','PET','CT+CLN','CT+CLN+PET'),(0,.5,.9),(0,.1,.35),(9,18,35,80,130) if WIDE else (9,18,35),(2,3))]
    if WIDE:
        rules.extend(('CLN',near,0,150,2,minimum) for near,minimum in itertools.product((0,.5,.9),(15,25,35,45,60)))
        rules.extend(('CT+CLN+PET',near,0,150,2,minimum) for near,minimum in itertools.product((0,.5,.9),(15,25,35,45,60)))
    scores={}
    audit=[]
    for c in cases:
        # Build non-overlapping proposals. Resolve duplicates using independent support,
        # then modality order. Keep entire masks only when disjoint.
        with np.load(OUT/'cache'/f"{c['case']}.npz") as pack:
            coords={p['key']:pack[p['key']] for p in c['proposals']}
        ordered=sorted(c['proposals'],key=lambda p:(-p['cross'],p['source']=='PET',-p['vote'],p['key']))
        conflict={p['key']:{q['key'] for q in ordered[:i] if len(np.intersect1d(coords[p['key']],coords[q['key']],assume_unique=True))}
                  for i,p in enumerate(ordered)}
        memo={}
        for i,r in enumerate(rules):
            accepted=set()
            for q in ordered:
                if accept(q,r) and not conflict[q['key']] & accepted:
                    accepted.add(q['key'])
            key=tuple(sorted(accepted))
            if key not in memo:
                memo[key]=match(c['base']+[q['evid'] for q in ordered if q['key'] in accepted],c['truth'])
            scores[c['case'],i]=(memo[key],key)
        before=set(scores[c['case'],0][0]['found'])
        for i,label in enumerate(c['names']):
            best={s:0. for s in ('CT','CLN','PET')}
            for q in ordered:
                z=q['evid'][i+1]
                best[q['source']]=max(best[q['source']],z/(q['evid'][0]+c['truth'][i]-z))
            audit.append(dict(cohort=c['cohort'],case=c['case'],label=label,found_base=int(i in before),**best))
    write_csv(OUT/'proposal_ceiling.csv',audit)
    def choose(pool,policy):
        def key(i):
            per={z:stats([scores[c['case'],i][0] for c in pool if c['cohort']==z]) for z in ('stage1','tumor')}
            tumor=per['tumor']; nod=per['stage1']
            base_t=stats([scores[c['case'],0][0] for c in pool if c['cohort']=='tumor'])
            lost=sum(len(set(scores[c['case'],0][0]['found'])-set(scores[c['case'],i][0]['found'])) for c in pool)
            if policy=='recall': return -lost,nod['recall'],tumor['recall'],nod['f1'],tumor['f1']
            if policy=='bal': return -lost,(nod['f1']+tumor['f1'])/2,min(nod['f1'],tumor['f1'])
            return -lost,tumor['f1']>=base_t['f1'] and tumor['dice']>=base_t['dice']-.002,nod['f1'],nod['recall'],tumor['f1']
        return max(range(len(rules)),key=key)
    choices={'baseline':{c['case']:0 for c in cases}}
    for policy in ('recall','bal','protect_tumor'):
        fixed=choose(cases,policy)
        choices[policy]={c['case']:fixed for c in cases}
        choices[policy+'_leave_case_out']={c['case']:choose([q for q in cases if q['case']!=c['case']],policy) for c in cases}
    summary=[];details=[]
    for variant,by in choices.items():
        for cohort in ('stage1','tumor'):
            chosen=[c for c in cases if c['cohort']==cohort]
            rows=[scores[c['case'],by[c['case']]][0] for c in chosen]
            summary.append(dict(variant=variant,cohort=cohort,**stats(rows)))
            for c,r in zip(chosen,rows):
                name=c['case'];rule=by[name];before=set(scores[name,0][0]['found'])
                details.append(dict(variant=variant,cohort=cohort,case=name,tp=r['tp'],fp=r['fp'],fn=r['fn'],
                                    rule=str(rules[rule]),lost='|'.join(c['names'][i] for i in sorted(before-set(r['found']))),
                                    recovered='|'.join(c['names'][i] for i in sorted(set(r['found'])-before)),
                                    added='|'.join(scores[name,rule][1])))
    write_csv(OUT/'summary.csv',summary)
    write_csv(OUT/'per_case.csv',details)
    sweep=[]
    for i,rule in enumerate(rules):
        for cohort in ('stage1','tumor'):
            sub=[scores[c['case'],i][0] for c in cases if c['cohort']==cohort]
            sweep.append(dict(rule=str(rule),cohort=cohort,**stats(sub)))
    write_csv(OUT/'sweep.csv',sweep)
if __name__=='__main__': main()






