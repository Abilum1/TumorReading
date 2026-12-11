import gc
import importlib.util
import sys
import traceback

import numpy as np
import SimpleITK as sitk
import torch

from cohort_paths import BASE, WEIGHTS, cases
from run_bamf_ct_native import predict_folds
from bamf_registration import register_ct
from nnunet.training import model_restore
from nnunet.training.network_training.nnUNetTrainerV2 import nnUNetTrainerV2

SOURCE = WEIGHTS / "BAMF-PETCT/app/src"
sys.path.insert(0, str(SOURCE))

spec = importlib.util.spec_from_file_location("bamf_pet_lung_processor", SOURCE / "lung_processor.py")
post_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(post_module)


def register_organs_trainer():
    find = model_restore.recursive_find_python_class

    def find_trainer(folder, trainer_name, current_module):
        if trainer_name == "nnUNetTrainerV2_ep4000_nomirror":
            return nnUNetTrainerV2
        return find(folder, trainer_name, current_module)

    model_restore.recursive_find_python_class = find_trainer


def convert(folder, output):
    if output.exists():
        return
    files = [str(path) for path in sorted(folder.glob("*.dcm"))]
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(files)
    sitk.WriteImage(reader.Execute(), str(output))


if __name__ == "__main__":
    np.float = float
    np.int = int
    register_organs_trainer()
    torch.set_num_threads(5)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(4)
    checkpoints = WEIGHTS / "BAMF-checkpoints/3d_fullres"
    trainer = "nnUNetTrainerV2__nnUNetPlansv2.1"
    organ_folders = list((WEIGHTS / "TotalSegmentator-Task251").rglob("plans.pkl"))
    if len(organ_folders) != 1:
        raise ValueError("TotalSegmentator v1 organ checkpoint unavailable")
    organs = organ_folders[0].parent
    out = BASE / "predictions/BAMF-PETCT"
    out.mkdir(parents=True, exist_ok=True)
    for case, _ in cases("petct"):
        output = out / f"{case}.nii.gz"
        if output.exists():
            continue
        try:
            print("BAMF-PETCT", case, "started", flush=True)
            raw = BASE / "dicom" / case
            work = BASE / "bamf_pet_folds" / case
            work.mkdir(parents=True, exist_ok=True)
            ct, pet, registered = (work / name for name in ("ct.nii.gz", "pet.nii.gz", "ct_registered.nii.gz"))
            convert(raw / "wb", ct)
            convert(raw / "pet", pet)
            if not registered.exists():
                register_ct(pet, ct, registered)
            predict_folds(checkpoints / "Task762_PET_CT_Breast" / trainer,
                          [str(registered), str(pet)], work, "lesion")
            gc.collect()
            torch.cuda.empty_cache()
            predict_folds(organs, [str(registered)], work, "organs", (0,))
            gc.collect()
            torch.cuda.empty_cache()
            labelled = work / "combined.nii.gz"
            post_module.LungPostProcessor().postprocessing(
                str(work), str(registered), str(work / "organs_0.nii.gz"), str(labelled), "lesion", 9)
            staging = out / f"{case}.tmp.nii.gz"
            sitk.WriteImage(sitk.Cast(sitk.ReadImage(str(labelled)) == 2, sitk.sitkUInt8), str(staging))
            staging.replace(output)
            print("BAMF-PETCT", case, "success", flush=True)
        except Exception:
            traceback.print_exc()
