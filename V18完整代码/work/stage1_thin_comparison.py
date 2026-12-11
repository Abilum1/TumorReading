"""Build paired thin-versus-previous metrics and the fixed two-cohort report."""
import csv,json
from pathlib import Path
import numpy as np
from stage1_thin_score import D,OLD,read
from select_rule import write_csv

def overall(rows):
    tp,fp,fn,pred,gt,hit=(sum(int(x[k]) for x in rows) for k in ('tp','fp','fn','pred','gt','hit'))
    return dict(cases=len(rows),tp=tp,fp=fp,fn=fn,recall=tp/(tp+fn),precision=tp/(tp+fp) if tp+fp else '',
                f1=2*tp/(2*tp+fp+fn),dice=2*hit/(pred+gt),coverage=hit/gt,
                fp_per_case=fp/len(rows),cases_fp_lt20=sum(bool(x['fp_ratio']) and float(x['fp_ratio'])<.2 for x in rows))
def main():
    ref=[r for r in read(OLD/'contour/per_case.csv') if r['cohort']=='nodule']
    rr=read(D/'results/per_case.csv')
    les=read(D/'results/lesions.csv')
    meta={p.parent.name:json.loads(p.read_text()) for p in (D/'images').glob('*/manifest.json')}
    oldcases={x['case']:x for x in ref}
    required=set(oldcases)
    assert len(required)==12 and len(meta)==12 and sum(len(m['labels']) for m in meta.values())==40
    for k in ('old_V18_on_new_thin_grid','thin_BAMF_CT_fold0','thin_V15','thin_V17','thin_V18'):
        assert {r['case'] for r in rr if r['mode']==k}==required
        assert sum(1 for r in les if r['mode']==k)==40
    def map_by(k):return {x['case']:x for x in rr if x['mode']==k}
    a,b=map_by('old_V18_on_new_thin_grid'),map_by('thin_V18')
    pairs=[]
    for case in sorted(required):
        old=oldcases[case];same=a[case];new=b[case];m=meta[case]
        pairs.append(dict(case=case,old_tp=old['tp'],old_fp=old['fp'],old_fn=old['fn'],
                          old_on_thin_tp=same['tp'],old_on_thin_fp=same['fp'],old_on_thin_fn=same['fn'],
                          thin_tp=new['tp'],thin_fp=new['fp'],thin_fn=new['fn'],
                          old_dice=old['dice'],old_on_thin_dice=same['dice'],thin_dice=new['dice'],
                          delta_tp=int(new['tp'])-int(old['tp']),delta_fp=int(new['fp'])-int(old['fp']),
                          pet_status=m['pet_status'],native_ct_z=m['thin_spacing'][2],
                          min_label_crop_fraction=min(t['crop_voxels']/t['reference_voxels'] for t in m['labels'])))
    write_csv(D/'逐例薄层对照.csv',pairs)
    older={(x['case'],x['label']) for x in read(OLD/'contour/lesions.csv') if x['cohort']=='nodule' and x['candidate']}
    mapped={(x['case'],x['label']) for x in les if x['mode']=='old_V18_on_new_thin_grid' and x['candidate']}
    newest={(x['case'],x['label']) for x in les if x['mode']=='thin_V18' and x['candidate']}
    delta=[]
    for x in les:
        if x['mode']!='thin_V18':continue
        key=(x['case'],x['label'])
        delta.append(dict(case=key[0],label=key[1],old_detected=int(key in older),old_on_thin_detected=int(key in mapped),new_detected=int(key in newest),thin_iou=x['iou']))
    write_csv(D/'逐病灶薄层对照.csv',delta)
    old_sum={r['cohort']:r for r in read(OLD/'contour/summary.csv')}
    thin=[r for r in read(D/'results/summary.csv') if r['mode']=='thin_V18'][0]
    report=[]
    for cohort,variant,r,flag in [('肺结节','旧V18原网格',old_sum['nodule'],'历史重新汇总'),('肺结节','V18薄层复测',thin,'本轮薄层输入'),('肺肿瘤','V18对照',old_sum['tumor'],'沿用已核验V18，无换序列')]:
        tp=int(r['tp']); gt=tp+int(r['fn'])
        report.append(dict(cohort=cohort,variant=variant,scope=flag,cases=12,reference_lesions=gt,
            **{k:r[k] for k in ('tp','fp','fn','recall','precision','f1','dice','coverage','fp_per_case','cases_fp_lt20','diameter_ok','diameter_median','volume_ok','volume_median')},
            recall_shortfall_to_80=max(0,(gt*80+99)//100-tp),
            dice_shortfall=max(0,.90-float(r['dice'])),
            suv_hu='待阅片软件同ROI配对',time='待固定环境原始DICOM端到端计时',abnormal_negative='待独立异常与阴性集'))
    write_csv(D/'双队列验收达成度.csv',report)
    print('old->thin:',len(newest-older),len(older-newest), 'same_grid:',len(newest-mapped),len(mapped-newest))
if __name__=='__main__':main()
