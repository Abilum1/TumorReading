"""Run all five CT nodule folds and the lung-localization fold for staged cases."""
import os,traceback
import torch
import SimpleITK as sitk
import numpy as np
from cohort_paths import BASE,WEIGHTS,cases
from run_bamf_ct_native import predict_folds,cleanup,lung_filter
np.int=int
np.float=float
torch.set_num_threads(4)
sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(4)
w=WEIGHTS/'BAMF-checkpoints/3d_fullres'
trainer='nnUNetTrainerV2__nnUNetPlansv2.1'
p=BASE/'predictions/BAMF-CT'
p.mkdir(parents=True,exist_ok=True)
for case,inputs in cases('ct'):
    dest=BASE/'bamf_ct_folds'/case
    dest.mkdir(parents=True,exist_ok=True)
    print('START',case,flush=True)
    try:
        predict_folds(w/'Task777_CT_Nodules'/trainer,inputs,dest,'nodules',(0,1,2,3,4))
        predict_folds(w/'Task775_CT_NSCLC_RG'/trainer,inputs,dest,'nsclc',(0,))
        output=p/f'{case}.nii.gz'
        if not output.exists():sitk.WriteImage(lung_filter(dest,inputs[0],(0,)),str(output),True)
        print('DONE',case,flush=True)
    except Exception:
        traceback.print_exc()
    finally:cleanup()
