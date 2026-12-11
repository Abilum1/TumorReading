"""Fit new candidate scores on the other patients and evaluate locked operating points."""
import argparse,json,collections
from pathlib import Path
import numpy as np
import SimpleITK as sitk
from sklearn.ensemble import HistGradientBoostingClassifier,ExtraTreesClassifier
from threadpoolctl import threadpool_limits

from nodule_v17 import ST,OUT,arrays,write
from dual_v16 import match,stats
from dual_v16_replay import read
from select_rule import write_csv
from verify import evaluate

def train(samples,held,kind):
    x=[];y=[]
    rng=np.random.default_rng(787)
    for case,d in samples.items():
        if held==case:continue
        xx,yy=d['x'],d['y']
        pos=np.flatnonzero(yy)
        neg=np.flatnonzero(~yy)
        ix=np.concatenate([pos,rng.choice(neg,min(len(neg),1500),replace=False)])
        x.extend(xx[ix]);y.extend(yy[ix])
    if kind=='hist':
        model=HistGradientBoostingClassifier(max_iter=85,max_leaf_nodes=15,l2_regularization=3,
                      class_weight='balanced',random_state=42)
    else:
        model=ExtraTreesClassifier(n_estimators=125,min_samples_leaf=5,max_features=.6,
                                   class_weight='balanced',random_state=44,n_jobs=3)
    model.fit(x,y)
    return model
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--candidate-dir',type=Path,default=OUT/'cache')
    ap.add_argument('--result-name',default='axial')
    a=ap.parse_args()
    dest=OUT/a.result_name
    dest.mkdir(parents=True,exist_ok=True)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(3)
    samples={}
    for f in sorted(a.candidate_dir.glob('*.json')):
        entries=json.loads(f.read_text())
        if not entries:raise ValueError(f)
        samples[f.stem]=dict(p=entries,x=np.array([r['x'] for r in entries],dtype='f'),
                            y=np.array([r['m']>=.10 for r in entries]))
    assert len(samples)==12
    result=collections.defaultdict(list); audit=[]; detections=[]; ceiling=[]
    quotas=(0,2,4,8,16,32,64,120,240)
    policies=[(kind,count) for kind in ('hist','trees') for count in quotas]
    for case,d in samples.items():
        paths=OUT/'base'/f'{case}.nii.gz'
        ref=sitk.ReadImage(str(paths));grid=sitk.GetArrayViewFromImage(ref)
        truth,union=arrays(case,ref)
        coords=[c for _,c in truth]
        names=[n for n,_ in truth]
        sizes=np.array([len(c) for c in coords])
        old=[]
        for i in np.unique(grid):
            if not i:continue
            pts=np.flatnonzero(grid==i)
            old.append([len(pts),*[np.count_nonzero(grid.flat[c]==i) for c in coords],len(np.intersect1d(pts,union,assume_unique=True))])
        b=match(old,[*sizes,len(union)])
        for j,label in enumerate(names):
            best=max(q['hit'][j]/(q['n']+sizes[j]-q['hit'][j]) for q in d['p'])
            ceiling.append(dict(case=case,label=label,baseline=int(j in b['found']),best_iou=best))
        sp=np.asarray(ref.GetSpacing()[::-1])
        with np.load(a.candidate_dir/f'{case}.npz') as pack:
            for kind in ('hist','trees'):
                model=train(samples,case,kind)
                raw=model.predict_proba(d['x'])[:,1]
                order=np.argsort(-raw)
                occupied=set();accepted=[];centers=[];measures=[]
                masks={}
                for ix in order:
                    q=d['p'][ix]
                    xyz=np.asarray(q['xyz'])*sp
                    if any(np.linalg.norm(xyz-pos)<5 for pos in centers):
                        continue
                    pix=pack[str(q['key'])]
                    if any(int(p) in occupied for p in pix):continue
                    centers.append(xyz);accepted.append((int(q['key']),float(raw[ix])))
                    hit=q['hit']
                    union_hit=(sum(hit) if sum(hit)<=1 else len(np.intersect1d(pix,union,assume_unique=True)))
                    measures.append([q['n'],*hit,union_hit])
                    occupied.update(map(int,pix))
                    if len(accepted)>=max(quotas):break
                for count in quotas:
                    r=match(old+measures[:count],[*sizes,len(union)])
                    result[kind,count].append(r)
                    recovered=set(r['found'])-set(b['found'])
                    lost=set(b['found'])-set(r['found'])
                    audit.append(dict(model=kind,quota=count,case=case,TP=r['tp'],FP=r['fp'],FN=r['fn'],
                                      added=len(accepted[:count]),lost='|'.join(names[j] for j in sorted(lost)),
                                      recovered='|'.join(names[j] for j in sorted(recovered))))
                    detections.append(dict(model=kind,quota=count,case=case,ids='|'.join(str(k) for k,_ in accepted[:count])))
        print(case,'complete',flush=True)
    rows=[dict(model=m,quota=q,**stats(result[m,q])) for m,q in policies]
    write_csv(dest/'summary.csv',rows)
    write_csv(dest/'per_case.csv',audit)
    write_csv(dest/'chosen.csv',detections)
    write_csv(dest/'ceiling.csv',ceiling)
if __name__=='__main__':
    with threadpool_limits(limits=3):main()
