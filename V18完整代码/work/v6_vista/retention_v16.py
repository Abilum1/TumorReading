"""Calculate lesion retention and acceptance per route against the unchanged V15 baselines."""
import numpy as np
from dual_v16 import BASE,ST,OUT
from dual_v16_replay import read
from select_rule import write_csv

def main():
    base={
        'stage1':[r for r in read(ST/'final_mixed/lesions.csv') if r['mode']!='BAMF_CT'],
        'tumor':read(BASE/'bamf_v15_instance/supervised/learned/lesions.csv')}
    new=read(OUT/'replay_lesions.csv')
    out=[]
    for v in sorted({r['variant'] for r in new}):
        for c,b in base.items():
            ref={(r['case'],r['label']) for r in b if r['candidate']}
            scores=[r for r in new if r['variant']==v and r['cohort']==c]
            got={(r['case'],r['label']) for r in scores if r['candidate']}
            if len(scores)!=len(b): raise ValueError((v,c,len(scores),len(b)))
            out.append(dict(variant=v,cohort=c,retained=len(ref&got),lost=len(ref-got),new=len(got-ref),
                            lost_lesions='|'.join(f'{case}/{l}' for case,l in sorted(ref-got)),
                            recovered_lesions='|'.join(f'{case}/{l}' for case,l in sorted(got-ref))))
    write_csv(OUT/'retention.csv',out)
if __name__=='__main__':main()
