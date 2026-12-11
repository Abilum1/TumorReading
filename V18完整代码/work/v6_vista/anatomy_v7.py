"""Test pulmonary location, tubular continuity and fragment grouping on 12 cases."""
import argparse
import csv
import hashlib
import json
import shutil
from itertools import combinations, product
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from measure import align, get_truth, properties
from select_rule import measure, totals, write_csv
from verify import evaluate


BASE = ('base','base',0,0,0)
SPECIAL = {'PT26032703','PT26051102'}
CONNECT = np.ones((3,3,3),bool)


def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def inputs(root, case):
    if case in SPECIAL:
        return root/'bamf_v2_case_refinement_stage2'/case/'instances.nii.gz'
    return root/'bamf_v6_lung2_combined'/case/'instances.nii.gz'


def provenance(root,case):
    if case not in SPECIAL:
        return {int(r['id']):(r['source'],r['protected']=='True')
                for r in rows(root/'bamf_v5_multimodel_veto'/case/'audit.csv')}
    source = rows(root/'bamf_fusion_v2_cohort_confidence/masks'/case/'instances.csv')
    by_id = {int(r['instance_id']):(r['evidence'],bool(r['protected_from_pet_component'])) for r in source}
    info = {}
    for r in rows(root/'bamf_v2_case_refinement_stage2'/case/'id_mapping.csv'):
        idx = int(r['refined_instance_id'])
        if idx:
            value = by_id[int(r['v2_instance_id'])]
            if idx not in info:
                info[idx] = value
            elif info[idx] != value:
                info[idx] = ('both',True)
    return info


def array(path,ref,nearest=False):
    src = sitk.ReadImage(str(path))
    if not src.IsSameImageGeometryAs(ref):
        src = sitk.Resample(src,ref,sitk.Transform(),sitk.sitkNearestNeighbor if nearest else sitk.sitkLinear,
                            0,sitk.sitkUInt8 if nearest else sitk.sitkFloat32)
    return sitk.GetArrayFromImage(src)


def pathology_truth(root, original, case, ref):
    truth, _ = get_truth(root,case,ref)
    if case=='PT26032703':
        src = original/case/'医生标注'
        updated=[]
        for path in sorted(src.glob('*-lesion*-label.nii.gz')):
            name=path.name.split('-')[-2]
            snapshot=root/'bamf_v7_reference_12'/case/f'{name}.nii.gz'
            snapshot.parent.mkdir(parents=True,exist_ok=True)
            payload=path.read_bytes()
            if snapshot.exists() and snapshot.read_bytes()!=payload:
                snapshot=snapshot.with_name(f'{name}-{hashlib.sha256(payload).hexdigest()[:12]}.nii.gz')
            if not snapshot.exists():
                shutil.copyfile(path,snapshot)
            old=root/'images'/case/f'{name}.nii.gz'
            if old.exists():
                same=hashlib.sha256(old.read_bytes()).digest()==hashlib.sha256(payload).digest()
                print('reference',name,'same bytes' if same else 'updated bytes',flush=True)
            coords=np.flatnonzero(align(sitk.ReadImage(str(snapshot)),ref))
            assert coords.size, path
            updated.append((name,coords))
        assert len(updated)==20 and {'lesion20','lesion21'} <= {n for n,_ in updated},src
        truth=updated
    return truth,np.unique(np.concatenate([c for _,c in truth]))


def local_bounds(points,spacing,shape,radius):
    margin=np.ceil(radius/spacing).astype(int)
    low=np.maximum(points.min(0)-margin,0)
    high=np.minimum(points.max(0)+margin+1,shape)
    return low,tuple(slice(a,b) for a,b in zip(low,high))


def lung_stats(mask,points,spacing,shape):
    low,sl=local_bounds(points,spacing,shape,46)
    local=mask[sl]
    if not local.any():
        return 46.,0.
    vals=ndi.distance_transform_edt(~local,sampling=spacing)[tuple((points-low).T)]
    return round(float(np.quantile(vals,.10)),3), round(float(np.mean(vals==0)),3)


def tubular(ct,points,spacing):
    low,sl=local_bounds(points,spacing,ct.shape,10)
    cc,n=ndi.label(ct[sl]>-350,CONNECT)
    local=points-low
    hist=np.bincount(cc[tuple(local.T)],minlength=n+1);hist[0]=0
    if hist.max()<len(points)*.5:
        return 0.,0.
    body=np.argwhere(cc==hist.argmax())*spacing
    if len(body)<8:
        return 0.,0.
    d,v=np.linalg.eigh(np.cov(body,rowvar=False))
    major=v[:,-1]; anchor=(local*spacing)@major; projection=body@major
    return float(np.sqrt(d[-1]/max(d[1],1e-6))),float(min(anchor.min()-projection.min(),projection.max()-anchor.max()))


def links(points,selected,spacing,ct,probability):
    center={j:points[j].mean(0)*spacing for j in selected}
    edges=[]
    for i,j in combinations(selected,2):
        if np.linalg.norm(center[i]-center[j])>25:
            continue
        u,v=points[i],points[j]
        distances,nn=cKDTree(v*spacing).query(u*spacing)
        k=int(distances.argmin()); gap=float(distances[k])
        if gap>10:
            continue
        path=np.linspace(u[k],v[nn[k]],max(3,int(np.ceil(2*gap/min(spacing)))+1)).T
        score=float(ndi.map_coordinates(probability,path,order=1,mode='nearest').mean())
        soft=float(np.mean(ndi.map_coordinates(ct,path,order=1,mode='nearest')>-500))
        if soft>=.75:
            edges.append([gap,i,j,score])
    return sorted(edges),{j:center[j].tolist() for j in center}


def features(root,case,ref,labels):
    folder=next((root/'bamf_ct_folds').glob(f'{case}_ct*'))
    plane=folder.name.rsplit('_',1)[-1]
    ct=array(root/'images'/case/f'{plane}.nii.gz',ref)
    probability=array(root/'bamf_fusion_v2_ct_prob'/f'{case}.nii.gz',ref)
    anatomy=array(root/'bamf_pet_folds'/case/'organs_0.nii.gz',ref,True)
    lobes=(anatomy>=13)&(anatomy<=17)
    del anatomy
    ct_lung=array(folder/'nsclc_0.nii.gz',ref,True)>0
    spacing=np.asarray(ref.GetSpacing()[::-1]); info=provenance(root,case)
    evidence=[]; points={}
    for idx,box in enumerate(ndi.find_objects(labels),1):
        if box is None:
            continue
        pts=np.argwhere(labels[box]==idx)+np.asarray([s.start for s in box]);points[idx]=pts
        source,protected=info.get(idx,('rescue',True))
        d1,f1=lung_stats(lobes,pts,spacing,ct.shape)
        d2,f2=lung_stats(ct_lung,pts,spacing,ct.shape)
        tube,reach=tubular(ct,pts,spacing) if source=='CT' and not protected else (0.,0.)
        c=tuple(pts.T)
        evidence.append(dict(id=idx,source=source,protected=protected,p=float(probability[c].mean()),
                             hu=float(np.median(ct[c])),distance_lobes=d1,distance_ct=d2,
                             lung_lobes=f1,lung_ct=f2,tube=tube,reach=reach))
    viable=[r['id'] for r in evidence if r['source']=='CT' and not r['protected'] and len(points[r['id']])<10000]
    edges,centers=links(points,viable,spacing,ct,probability)
    return evidence,points,edges,centers


def score(cache, rule, gaps):
    groups={idx:{idx} for idx in [r['id'] for r in cache['records'] if keep(r,rule)]}
    gap,bridge,span=gaps
    for distance,i,j,p in cache['edges']:
        if distance>gap or p<bridge or i not in groups or j not in groups or groups[i] is groups[j]:
            continue
        merged=groups[i]|groups[j]
        pts=np.asarray([cache['centers'][str(j)] for j in merged])
        if np.linalg.norm(pts[:,None]-pts[None,:],axis=-1).max()<=span:
            groups.update(dict.fromkeys(merged,merged))
    mapping={idx:min(group) for idx,group in groups.items()}
    aggregates={}
    for r in cache['records']:
        if r['id'] not in mapping:
            continue
        j=mapping[r['id']]
        aggregates[j]=np.asarray(r['flat'])+aggregates.get(j,0)
    n=len(cache['gt']); records=[dict(base=[int(v[0]),int(v[1]),v[2:2+n].tolist()]) for v in aggregates.values()]
    return measure(dict(cache,records=records),BASE),mapping


def keep(r,rule):
    outer,prob,ratio,extension=rule
    if outer and min(r['distance_lobes'],r['distance_ct'])>outer:
        return False
    return (r['source']!='CT' or r['protected'] or r['p']>=prob or
            r['tube']<ratio or r['reach']<extension)


def main():
    p=argparse.ArgumentParser()
    for n in ('root','original','out'):
        p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(4)
    files=sorted((a.root/'bamf_fusion_v2_cohort_confidence/masks').glob('*/instances.nii.gz'))
    assert len(files)==12
    cached=[]
    for base in files:
        case=base.parent.name; cache=a.out/f'{case}.json'
        if cache.exists():
            cached.append(json.loads(cache.read_text()));continue
        ref=sitk.ReadImage(str(inputs(a.root,case))); labels=sitk.GetArrayViewFromImage(ref)
        evidence,points,edges,centers=features(a.root,case,ref,labels)
        truth,union=pathology_truth(a.root,a.original,case,ref)
        for r in evidence:
            v=properties(np.ravel_multi_index(points[r['id']].T,labels.shape),truth,union)
            r['flat']=[*v[:2],*v[2]]
        original=sitk.ReadImage(str(base)); assert original.IsSameImageGeometryAs(ref)
        initial=sitk.GetArrayViewFromImage(original).ravel()
        raw=dict(case=case,gt=[len(c) for _,c in truth],gt_union=len(union),
                 records=[dict(base=properties(np.flatnonzero(initial==j),truth,union)) for j in np.unique(initial[initial>0])])
        data=dict(case=case,gt=raw['gt'],gt_union=len(union),names=[n for n,_ in truth],
                  records=evidence,edges=edges,centers={str(j):v for j,v in centers.items()},
                  v2=measure(raw,BASE))
        cache.write_text(json.dumps(data));cached.append(data)
        print(case,'extracted',len(evidence),len(truth),flush=True)
    assert sum(len(c['gt']) for c in cached)==54
    baseline_rule=(0,0,0,0); base_gap=(0,0,0)
    baseline=[score(c,baseline_rule,base_gap)[0] for c in cached]
    print('V2',totals([c['v2'] for c in cached]),'baseline',totals(baseline),flush=True)
    settings=list(product((0,15,25,35,40),(0,.80,.85,.90),(1.7,2.0),(2.,3.)))
    groupings=[base_gap,(4,.22,12),(6,.15,15),(8,.10,18),(10,.10,25)]
    configs=list(product(settings,groupings))
    values={cfg:[score(c,*cfg)[0] for c in cached] for cfg in configs}

    def choose(indices):
        safe=[]
        for cfg, stats in values.items():
            if any(not set(stats[i]['matched']).issuperset(baseline[i]['matched']) for i in indices):
                continue
            summary=totals([stats[i] for i in indices])
            # Prefer fewer changes when the counts and overlap are tied.
            safe.append(((-summary['tp'],summary['fp'],-summary['dice'],bool(cfg[1][0]),
                          bool(cfg[0][1]),-cfg[0][0]),cfg))
        return min(safe)[1]

    all_idx=list(range(len(cached))); selected=choose(all_idx)
    loo=[values[choose([j for j in all_idx if i!=j])][i] for i in all_idx]
    trial=[]
    for (rule,gap),v in values.items():
        lost=sum(len(set(b['matched'])-set(r['matched'])) for b,r in zip(baseline,v))
        trial.append(dict(rule=str(rule),group=str(gap),lost=lost,**totals(v)))
    write_csv(a.out/'screen.csv',trial)
    write_csv(a.out/'leave_one_case_out.csv',loo)
    print('selected',selected,totals(values[selected]),'LOO',totals(loo),flush=True)
    verified=[]; lesions=[]; audit=[]
    for data,base_row,expected in zip(cached,baseline,values[selected]):
        case=data['case']; ref=sitk.ReadImage(str(inputs(a.root,case))); original=sitk.GetArrayViewFromImage(ref)
        _,mapping=score(data,*selected)
        lookup=np.zeros(int(original.max())+1,dtype=np.uint16)
        for idx,result in mapping.items():lookup[idx]=result
        result=sitk.GetImageFromArray(lookup[original]);result.CopyInformation(ref)
        dest=a.out/'masks'/case;dest.mkdir(parents=True,exist_ok=True)
        path=dest/'instances.nii.gz';sitk.WriteImage(result,str(path),True)
        readback=sitk.ReadImage(str(path));assert readback.IsSameImageGeometryAs(ref)
        truth,union=pathology_truth(a.root,a.original,case,ref)
        for version,img in [('current',original),('V7',sitk.GetArrayViewFromImage(readback))]:
            m,details=evaluate(a.root,case,ref,img,truth,union)
            for k in ('tp','fp','fn','pred','gt','hit'):
                assert m[k]==(base_row if version=='current' else expected)[k],(case,version,k,m)
            verified.append(dict(version=version,**m));lesions.extend(dict(version=version,**r) for r in details)
        audit.extend(dict(case=case,output_id=mapping.get(r['id'],0),**{k:v for k,v in r.items() if k!='flat'}) for r in data['records'])
        print('verified',case,expected['tp'],expected['fp'],expected['fn'],flush=True)
    write_csv(a.out/'per_case.csv',verified);write_csv(a.out/'lesions.csv',lesions);write_csv(a.out/'decisions.csv',audit)
    summary={}
    for ver in ('current','V7'):
        s=totals([dict(r,changes=0) for r in verified if r['version']==ver]); tests=[r for r in lesions if r['version']==ver and r['candidate']!='']
        s.update(recall=s['tp']/(s['tp']+s['fn']),precision=s['tp']/(s['tp']+s['fp']),
                 diameter_median=float(np.median([abs(r['diameter_relative_error']) for r in tests])),
                 volume_median=float(np.median([abs(r['volume_relative_error']) for r in tests])),
                 diameter_pass=int(sum(abs(r['diameter_relative_error'])<=.05 for r in tests)),
                 volume_pass=int(sum(abs(r['volume_relative_error'])<=.10 for r in tests)),
                 case_fp_pass=sum(r['fp_ratio'] is not None and r['fp_ratio']<.20 for r in verified if r['version']==ver))
        summary[ver]=s
    (a.out/'summary.json').write_text(json.dumps(dict(rule=selected,summary=summary,loo=totals(loo)),indent=2))
    print(summary,flush=True)


if __name__=='__main__':
    main()
