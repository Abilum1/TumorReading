"""Audit operating points and quantify the proposal-coverage ceiling without using it for inference."""
import math
from pathlib import Path
import numpy as np
from nodule_v17 import OUT,PREV
from dual_v16_replay import read
from select_rule import write_csv

def main():
    src=read(PREV/'replay_lesions.csv')
    base=[r for r in src if r['variant']=='protect_tumor_thick_2mm' and r['cohort']=='stage1']
    methods=[('V16',base,[r for r in read(PREV/'replay_cases.csv') if r['variant']=='protect_tumor_thick_2mm' and r['cohort']=='stage1'])]
    for branch in ('monai','heatmap'):
        d=OUT/f'{branch}_eval'
        if not (d/'summary.csv').exists():continue
        for name in ('balanced','recall','balanced_leave_out','recall_leave_out'):
            methods.append((f'{branch}/{name}',[r for r in read(d/'lesions.csv') if r['variant']==name],
             [r for r in read(d/'per_case.csv') if r['variant']==name]))
    if (OUT/'consensus_best_lesions.csv').exists():
        methods.append(('CT_consensus',read(OUT/'consensus_best_lesions.csv'),read(OUT/'consensus_best_cases.csv')))
    old={(r['case'],r['label']) for r in base if r['candidate']}
    summary=[]
    for name,lesions,cases in methods:
        assert len(cases)==12 and len(lesions)==40
        tp,fp,fn,gt,pred,hit=(sum(int(r[k]) for r in cases) for k in ('tp','fp','fn','gt','pred','hit'))
        got={(r['case'],r['label']) for r in lesions if r['candidate']}
        diam=[abs(float(r['diameter_relative_error'])) for r in lesions if r['candidate']]
        vol=[abs(float(r['volume_relative_error'])) for r in lesions if r['candidate']]
        summary.append(dict(variant=name,tp=tp,fp=fp,fn=fn,recall=tp/(tp+fn),precision=tp/(tp+fp),
          f1=2*tp/(2*tp+fp+fn),dice=2*hit/(gt+pred),coverage=hit/gt,fp_per_case=fp/12,
          cases_fp_ratio_lt20=sum(bool(r['fp_ratio']) and float(r['fp_ratio'])<.2 for r in cases),
          diameter_ok=sum(x<=.05 for x in diam),median_diameter=float(np.median(diam)),
          volume_ok=sum(x<=.1 for x in vol),median_volume=float(np.median(vol)),
          gained=len(got-old),lost=len(old-got)))
    write_csv(OUT/'acceptance.csv',summary)
    evidence={}
    for key,f in [('axial',OUT/'dense/ceiling.csv'),('heatmap',OUT/'heatmap_eval/ceiling.csv'),
                  ('MONAI',OUT/'monai_eval/ceiling.csv'),('model_masks',OUT/'model_pool_ceiling.csv')]:
        if not f.exists():continue
        evidence[key]={(r['case'],r['label']):float(r['best_iou']) if 'best_iou' in r else max(float(r['CT']),float(r['Lung2'])) for r in read(f)}
    misses=[]
    for row in base:
        i=(row['case'],row['label'])
        if i in old:continue
        values={k:dic.get(i,0.0) for k,dic in evidence.items()}
        misses.append(dict(case=i[0],label=i[1],**values,reachable=int(max(values.values(),default=0)>=.10)))
    write_csv(OUT/'remaining_candidate_audit.csv',misses)
    print('coverage ceiling',len(old)+sum(r['reachable'] for r in misses),'of',len(base),'from',list(evidence))
if __name__=='__main__':main()

