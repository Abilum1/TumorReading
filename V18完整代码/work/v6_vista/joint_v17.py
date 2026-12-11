"""Joint low- and high-recall replay combining CT consensus, external detector and axial candidates."""
import collections,itertools
import numpy as np
import SimpleITK as sitk
from nodule_v17 import OUT,arrays,write
from fusion_v17 import details
from dual_v16 import match,stats
from dual_v16_replay import read
from select_rule import write_csv
from verify import evaluate

def main():
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(3)
    plans=list(itertools.product(('none','raw','rank2','rank8'),(0,1),(0,4,120,240)))
    select_dense={(r['case'],int(r['quota'])):r['ids'] for r in read(OUT/'dense/chosen.csv') if r['model']=='trees'}
    select_monai={(r['case'],int(r['quota'])):r['ids'] for r in read(OUT/'monai_rank/chosen.csv') if r['model']=='trees'}
    paths=sorted((OUT/'base').glob('*.nii.gz'))
    assert len(paths)==12
    outcomes=collections.defaultdict(list); manifests={}; per=[]
    for f in paths:
        case=f.name.removesuffix('.nii.gz')
        ref=sitk.ReadImage(str(f))
        grid=sitk.GetArrayViewFromImage(ref)
        truth,union=arrays(case,ref)
        gt=[len(c) for _,c in truth]+[len(union)]
        label=np.zeros(grid.size,'u1')
        for i,(_,c) in enumerate(truth):label[c]|=1<<i
        def st(p):
            v=label[p]
            return [len(p),*[int(np.count_nonzero(v&(1<<i))) for i in range(len(truth))],int(np.count_nonzero(v))]
        def rr(path,minimum):
            img=sitk.ReadImage(str(path))
            return [(p,st(p)) for i,p in details(sitk.GetArrayViewFromImage(img)) if i>=minimum]
        baseline=[st(p) for i,p in details(grid)]
        old=match(baseline,gt)
        raw=rr(OUT/'monai_eval/recall'/case/'instances.nii.gz',8001)
        ct=rr(OUT/'consensus_best'/case/'instances.nii.gz',9001)
        with np.load(OUT/'dense_cache'/f'{case}.npz') as fpack:
            v={int(k):fpack[k] for k in select_dense[case,240].split('|') if k}
            dense={q:[(v[int(k)],st(v[int(k)])) for k in select_dense[case,q].split('|') if k] for q in (0,4,120,240)}
        with np.load(OUT/'monai_rank_cache'/f'{case}.npz') as fpack:
            reranks={}
            for q in (2,8):
                packs=[fpack[k] for k in select_monai[case,q].split('|') if k]
                reranks[f'rank{q}']=[(p,st(p)) for p in packs]
        sources=dict(none=[],raw=raw,**reranks)
        for plan in plans:
            mode,con,ax=plan
            used=set();accepted=[];vals=[]
            for p,m in (ct if con else [])+sources[mode]+dense[ax]:
                if any(int(i) in used for i in p):continue
                used.update(map(int,p));accepted.append(p);vals.append(m)
            score=match(baseline+vals,gt)
            outcomes[plan].append(score)
            manifests[case,plan]=accepted
            per.append(dict(case=case,monai=mode,ct=con,axial_cap=ax,tp=score['tp'],fp=score['fp'],fn=score['fn'],
                            lost='|'.join(truth[i][0] for i in sorted(set(old['found'])-set(score['found'])))))
        print(case,flush=True)
    summary=[dict(monai=m,ct=c,axial_cap=a,**stats(rs)) for (m,c,a),rs in outcomes.items()]
    write_csv(OUT/'joint_sweep.csv',summary)
    write_csv(OUT/'joint_per_case.csv',per)
    for kind in ('balanced','recall'):
        key=(lambda k:(stats(outcomes[k])['f1'],stats(outcomes[k])['recall'])) if kind=='balanced' else (lambda k:(stats(outcomes[k])['recall'],stats(outcomes[k])['precision']))
        choice=max(plans,key=key)
        rows=[];lesions=[]
        for f in paths:
            case=f.name.removesuffix('.nii.gz')
            ref=sitk.ReadImage(str(f))
            vol=sitk.GetArrayFromImage(ref)
            for i,p in enumerate(manifests[case,choice],10001):vol.flat[p]=i
            dest=OUT/'joint'/kind/case/'instances.nii.gz'
            dest.parent.mkdir(parents=True,exist_ok=True);write(dest,vol,ref)
            image=sitk.ReadImage(str(dest));t,u=arrays(case,ref)
            r,d=evaluate(None,case,image,sitk.GetArrayViewFromImage(image),t,u)
            rows.append(r);lesions.extend(d)
        assert stats(rows)==stats(outcomes[choice])
        write_csv(OUT/f'joint_{kind}_cases.csv',rows)
        write_csv(OUT/f'joint_{kind}_lesions.csv',lesions)
        print(kind,choice,stats(rows),flush=True)
if __name__=='__main__':main()
