"""Summarize mask readback metrics and check every original matched lesion."""
import argparse
import csv
from pathlib import Path

import numpy as np

from select_rule import write_csv


def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def summary(case_file,lesion_file,baseline):
    cases=read(case_file)
    lesions=read(lesion_file)
    assert len(cases)==12 and len(lesions)==54
    cumulative={k:sum(int(x[k]) for x in cases) for k in ('tp','fp','fn','pred','gt','hit')}
    found={(x['case'],x['label']) for x in lesions if x['candidate']}
    result=dict(**cumulative,lost=len(baseline-found),gained=len(found-baseline),
                recall=cumulative['tp']/(cumulative['tp']+cumulative['fn']),
                precision=cumulative['tp']/(cumulative['tp']+cumulative['fp']),
                dice=2*cumulative['hit']/(cumulative['pred']+cumulative['gt']),
                coverage=cumulative['hit']/cumulative['gt'],
                fp_per_case=cumulative['fp']/len(cases),
                cases_with_fp_ratio_under_20=sum(float(x['fp_ratio'])<.2 for x in cases if x['fp_ratio']))
    for name,limit in [('diameter',.05),('volume',.10)]:
        err=np.abs([float(x[f'{name}_relative_error']) for x in lesions if x['candidate']])
        result[f'{name}_median_error']=float(np.median(err))
        result[f'{name}_within_limit']=int(np.sum(err<=limit))
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--v10',required=True,type=Path)
    a=p.parse_args()
    reference={(x['case'],x['label']) for x in read(a.v10/'lesions.csv') if x['candidate']}
    folders={'V10':a.v10}
    folders.update({x:a.out/x for x in ('anatomy','contour_holdout','expanded_development')})
    output=[]
    for name,folder in folders.items():
        stats=summary(folder/'per_case.csv',folder/'lesions.csv',reference)
        assert stats['lost']==0, name
        output.append(dict(variant=name,**stats))
    write_csv(a.out/'acceptance_comparison.csv',output)


if __name__=='__main__':
    main()
