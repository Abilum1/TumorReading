"""Conservative proposal acceptance learned across both cohorts with nested patient separation."""
import json
from collections import defaultdict
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from dual_v16 import OUT,match,stats
from select_rule import write_csv

def main():
    patients=[json.loads(f.read_text()) for f in sorted((OUT/'cache').glob('*.json'))]
    assert len(patients)==24 and all(p['cln'] for p in patients if p['cohort']=='stage1')
    groups=[];data=[];targets=[]
    disjoint={}; proposals={}
    for c in patients:
        case=c['case'];truth=np.array(c['truth'][:-1])
        found=match(c['base'],c['truth'])['found']
        f=np.array([j for j in range(len(truth)) if j not in found],int)
        proposals[case]=c['proposals']
        coords=np.load(OUT/'cache'/f'{case}.npz')
        disjoint[case]={p['key']:{q['key'] for q in c['proposals'] if q['key']!=p['key'] and
                                  np.intersect1d(coords[p['key']],coords[q['key']],assume_unique=True).size}
                        for p in c['proposals']}
        coords.close()
        for p in c['proposals']:
            evidence=np.asarray(p['evid'])
            iou=evidence[1:-1]/(evidence[0]+truth-evidence[1:-1])
            targets.append(int(np.any(iou[f]>=.10)))
            data.append([np.log1p(p['size']),p['near3'],p['near8'],p['cross'],p['vote']/5,p['ct_vote']/5,
                         *[int(p['source']==s) for s in ('CT','CLN','PET')]])
            groups.append(case)
    X=np.asarray(data); y=np.asarray(targets);g=np.asarray(groups)
    cutoffs=(.30,.45,.55,.65,.75,.85,.95,1.01)
    def predict(train,case):
        i=np.flatnonzero(g==case)
        if not i.size or len(np.unique(y[train]))<2:return np.zeros(i.size)
        model=make_pipeline(StandardScaler(),LogisticRegression(C=.2,class_weight='balanced',max_iter=500))
        model.fit(X[train],y[train])
        return model.predict_proba(X[i])[:,1]
    def apply(c,prob,t):
        ids=[]
        for i in np.argsort(-prob):
            if prob[i]<t:break
            key=proposals[c['case']][i]['key']
            if not set(ids)&disjoint[c['case']][key]: ids.append(key)
        rows=[p['evid'] for p in proposals[c['case']] if p['key'] in ids]
        return match(c['base']+rows,c['truth']),ids
    out=[]
    for held in patients:
        case=held['case']
        others=[p for p in patients if p['case']!=case]
        valid=[(p,predict((g!=case)&(g!=p['case']),p['case'])) for p in others]
        baseline_t=stats([match(c['base'],c['truth']) for c in others if c['cohort']=='tumor'])
        def obj(t):
            groups=defaultdict(list); lost=0
            for c,prob in valid:
                row,ids=apply(c,prob,t)
                groups[c['cohort']].append(row)
                lost+=len(set(match(c['base'],c['truth'])['found'])-set(row['found']))
            tumor=stats(groups['tumor']); nodule=stats(groups['stage1'])
            return -lost,tumor['f1']>=baseline_t['f1'] and tumor['dice']>=baseline_t['dice']-.002,nodule['f1'],tumor['f1'],t
        cut=max(cutoffs,key=obj)
        r,k=apply(held,predict(g!=case,case),cut)
        out.append(dict(case=case,cohort=held['cohort'],cutoff=cut,**r,added='|'.join(k)))
    write_csv(OUT/'learned_cases.csv',out)
    write_csv(OUT/'learned_summary.csv',[dict(cohort=c,**stats([r for r in out if r['cohort']==c])) for c in ('stage1','tumor')])
if __name__=='__main__':
    with threadpool_limits(limits=3):main()
