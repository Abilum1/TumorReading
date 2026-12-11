"""Produce the per-cohort delivery metrics and paired lesion retention for V18."""
import csv
from pathlib import Path
from dual_v18 import OUT
from dual_v16_replay import read
from select_rule import write_csv

def main():
    summary=read(OUT/'summary.csv')
    duo=OUT/'contour/summary.csv'
    if duo.exists(): summary+=read(duo)
    cohort_names={'nodule':'肺结节偏重','tumor':'肺肿瘤偏重'}
    cases=read(OUT/'per_case.csv')
    if (OUT/'contour/per_case.csv').exists(): cases.extend(dict(variant='local_contour',**x) for x in read(OUT/'contour/per_case.csv'))
    rows=[]
    for r in summary:
        y=r['cohort'];tp=int(r['tp']);gt=tp+int(r['fn'])
        min_tp=(gt*80)//100+1
        sub=[x for x in cases if x['cohort']==y and x['variant']==r['variant']]
        assert len(sub)==12
        required=sum(max(0,int(x['fp'])-((int(x['tp'])-1)//4)) for x in sub if int(x['tp'])>0)
        zero_tp=sum(int(x['tp'])==0 for x in sub)
        rows.append({'版本':r['variant'],'队列':cohort_names[y],'病例数':12,'标注病灶数':gt,
                      'TP':tp,'FP':r['fp'],'FN':r['fn'],'病灶召回率':r['recall'],'精确率':r['precision'],
                      'F1':r['f1'],'汇总体素Dice':r['dice'],'覆盖召回率':r['coverage'],'平均每例FP':r['fp_per_case'],
                      '单例FP比例小于20%的例数':r['cases_fp_lt20'],
                      '召回率达到80%还需检出':max(0,(gt*80+99)//100-tp),'召回率严格超过80%还需检出':max(0,min_tp-tp),
                      '当前已有TP病例过线至少需减少FP':required,'当前无TP病例数':zero_tp,'Dice距离0.90':max(0,.9-float(r['dice'])),
                      '最大径合格灶数':r['diameter_ok'],'最大径绝对相对误差中位数':r['diameter_median'],
                      '体积合格灶数':r['volume_ok'],'体积绝对相对误差中位数':r['volume_median'],
                      'SUV误差':'待阅片软件同ROI配对','HU误差':'待阅片软件同ROI配对',
                      '单例耗时':'待从原始DICOM计时','异常失败率':'缺异常集','阴性误报率':'缺独立阴性组'})
    write_csv(OUT/'双队列验收达成度.csv',rows)
    v=read(OUT/'lesions.csv')
    if (OUT/'contour/lesions.csv').exists():
        v.extend(dict(variant='local_contour',**x) for x in read(OUT/'contour/lesions.csv'))
    base={(r['cohort'],r['case'],r['label']) for r in v if r['variant']=='baseline' and r['candidate']}
    audit=[]
    for method in sorted({r['variant'] for r in v}):
        for c in ('nodule','tumor'):
            init={k for k in base if k[0]==c}
            rr=[r for r in v if r['variant']==method and r['cohort']==c]
            assert len(rr)==(40 if c=='nodule' else 54),(method,c,len(rr))
            found={(r['cohort'],r['case'],r['label']) for r in rr if r['candidate']}
            audit.append(dict(variant=method,cohort=c,retained=len(init&found),lost=len(init-found),new=len(found-init),
                              lost_labels='|'.join(f'{k[1]}/{k[2]}' for k in sorted(init-found)),
                              recovered_labels='|'.join(f'{k[1]}/{k[2]}' for k in sorted(found-init))))
    write_csv(OUT/'lesion_regression.csv',audit)
if __name__=='__main__':main()

