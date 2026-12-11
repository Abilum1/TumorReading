"""Summarize size strata, candidate diagnosis and observed operating points."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
import numpy as np
import SimpleITK as sitk
from dual_v16 import ST,BASE,OUT
from dual_v16_replay import read
from select_rule import write_csv

def main():
    args=argparse.ArgumentParser()
    args.add_argument('--out',type=Path,default=OUT)
    d=args.parse_args().out
    tables=[
      ('V15','stage1',[r for r in read(ST/'final_mixed/lesions.csv') if r['mode']!='BAMF_CT']),
      ('V15','tumor',read(BASE/'bamf_v15_instance/supervised/learned/lesions.csv'))]
    if (d/'replay_lesions.csv').exists():
        scored=read(d/'replay_lesions.csv')
        tables.extend((v,c,[r for r in scored if r['cohort']==c and r['variant']==v])
            for v in ('protect_tumor','recall','protect_tumor_leave_case_out') for c in ('stage1','tumor'))
    bins=[(0,6,'<6 mm'),(6,10,'6–<10 mm'),(10,20,'10–<20 mm'),(20,30,'20–<30 mm'),(30,float('inf'),'≥30 mm')]
    rows=[]
    for variant,cohort,lesions in tables:
        values=np.cbrt([6*float(r['volume_ref_mm3'])/np.pi for r in lesions])
        for low,high,b in bins:
            items=[r for r,x in zip(lesions,values) if low<=x<high]
            tp=sum(bool(r['candidate']) for r in items)
            rows.append(dict(variant=variant,cohort=cohort,d_eq=b,total=len(items),tp=tp,
                             recall=tp/len(items) if items else ''))
    write_csv(d/'size_strata.csv',rows)
    inventory=read(d/'proposal_ceiling.csv')
    rows=[]
    for c in ('stage1','tumor'):
        subset=[r for r in inventory if r['cohort']==c]
        base=sum(int(r['found_base']) for r in subset)
        missed=[r for r in subset if r['found_base']=='0']
        candidates=sum(max(float(r[s]) for s in ('CT','CLN','PET'))>=.10 for r in missed)
        rows.append(dict(cohort=c,total=len(subset),base_tp=base,missed=len(missed),
                    available=candidates,candidate_bound=(base+candidates)/len(subset)))
    write_csv(d/'bank_bound.csv',rows)
    raw=read(d/'sweep.csv')
    combined=[]
    rules=list(dict.fromkeys(r['rule'] for r in raw))
    for c in ('stage1','tumor'):
        group=[r for r in raw if r['cohort']==c]
        for metric in ('recall','precision','f1','dice'):
            row=max(group,key=lambda r:(float(r[metric]),float(r['f1']),float(r['dice'])))
            combined.append(dict(maximizes=metric,**row))
    write_csv(d/'envelope.csv',combined)

if __name__=='__main__':main()
