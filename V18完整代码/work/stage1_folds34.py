"""Run extra folds from the original CT nodule checkpoint without re-running lung masks."""
import gc
import numpy as np
import SimpleITK as sitk
import torch
from cohort_paths import BASE,WEIGHTS,cases
from run_bamf_ct_native import predict_folds,cleanup
np.int=int
np.float=float
sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(4)
torch.set_num_threads(4)
weights=WEIGHTS/'BAMF-checkpoints/3d_fullres/Task777_CT_Nodules/nnUNetTrainerV2__nnUNetPlansv2.1'
for case,inputs in cases('ct'):
    print(case,'extra folds started',flush=True)
    try:
        predict_folds(weights,inputs,BASE/'bamf_ct_folds'/case,'nodules',(3,4))
    except Exception as e:
        print(case,type(e).__name__,str(e),flush=True)
    cleanup()

