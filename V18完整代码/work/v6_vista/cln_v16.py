"""Evaluate CLN standalone and a mask-independent per-size comparison."""
import argparse
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
import SimpleITK as sitk
from dual_v16 import BASE,ST,OUT,ORIG,mapped,stats
from anatomy_v7 import pathology_truth
from dual_v16_replay import read
from select_rule import write_csv
from verify import evaluate

def main():
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(3)
    rows=[];labels=[]
    for d in sorted((ST/'reference').iterdir()):
        case=d.name
        cln=ST/'predictions/CLN'/f'{case}_ct0.nii.gz'
        if not cln.exists():continue
        ref=sitk.ReadImage(str(ST/'images'/case/'ct0.nii.gz'))
        truth=[(f.name.removesuffix('.nii.gz'),np.flatnonzero(mapped(f,ref))) for f in sorted((d/'labels').glob('*.nii.gz'))]
        union=np.unique(np.concatenate([x for _,x in truth]))
        cc,n=ndi.label(mapped(cln,ref)>0,np.ones((3,3,3),bool))
        score,lesions=evaluate(None,case,ref,cc,truth,union)
        rows.append(score);labels.extend(lesions)
        print(case,score['tp'],score['fp'],score['fn'],flush=True)
    if rows:
        write_csv(OUT/'cln_cases.csv',rows)
        write_csv(OUT/'cln_lesions.csv',labels)
        write_csv(OUT/'cln_summary.csv',[dict(cases=len(rows),**stats(rows))])

if __name__=='__main__':main()
