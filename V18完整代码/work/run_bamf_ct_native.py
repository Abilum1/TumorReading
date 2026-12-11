import gc
import ctypes
import math
import sys
import traceback

import numpy as np
import SimpleITK as sitk
import torch
from scipy import ndimage

from cohort_paths import BASE, WEIGHTS, cases

sys.path[:0] = [str(BASE / "nnunetv1"), str(WEIGHTS / "BAMF-CT/app/src")]
from nnunet.training.model_restore import load_model_and_checkpoint_files
from nnunet.training.network_training.network_trainer import NetworkTrainer
from run_carles import log_inference
from nnunet_v1_resampling import install, save_classes

NetworkTrainer.print_to_log_file = log_inference
install()


def predict_folds(weights, inputs, folder, prefix, fold_ids=(0, 1, 2, 3, 4)):
    outputs = [folder / f"{prefix}_{i}.nii.gz" for i in fold_ids]
    if all(path.exists() for path in outputs):
        return
    trainer, checkpoints = load_model_and_checkpoint_files(
        str(weights), [fold_ids[0]], mixed_precision=True, checkpoint_name="model_final_checkpoint")
    trainer.network._bench_probabilities_only = True
    del checkpoints
    data, _, properties = trainer.preprocess_patient(inputs)
    settings = trainer.plans.get("segmentation_export_params", {})
    for output, fold in zip(outputs, fold_ids):
        if output.exists():
            continue
        filename = weights / f"fold_{fold}/model_final_checkpoint.model"
        checkpoint = torch.load(filename, map_location="cpu", weights_only=False)
        trainer.load_checkpoint_ram(checkpoint, train=False)
        del checkpoint
        segmentation, probabilities = trainer.predict_preprocessed_data_return_seg_and_softmax(
            data, do_mirroring=False, mirror_axes=(), use_sliding_window=True, step_size=0.75, use_gaussian=True,
            all_in_gpu=False, mixed_precision=True)
        del segmentation
        if not all(np.isfinite(channel).all() for channel in probabilities):
            raise ValueError(f"Nonfinite probabilities for {prefix} fold {fold}")
        probabilities = probabilities.transpose([0] + [i + 1 for i in trainer.transpose_backward])
        staging = folder / (prefix + ".tmp.nii.gz")
        save_classes(probabilities, str(staging), properties, settings, trainer.regions_class_order)
        del probabilities
        staging.replace(output)
        print(prefix, output.name, flush=True)
        cleanup()


def cleanup():
    gc.collect()
    if sys.platform.startswith("linux"):
        ctypes.CDLL(None).malloc_trim(0)
    torch.cuda.empty_cache()


def get_votes(folder, prefix, predicate, fold_ids):
    votes = None
    for fold in fold_ids:
        image = sitk.ReadImage(str(folder / f"{prefix}_{fold}.nii.gz"), sitk.sitkUInt8)
        selected = predicate(sitk.GetArrayViewFromImage(image))
        if votes is None:
            votes = selected.astype(np.uint8)
        else:
            votes += selected
    return votes >= math.ceil(0.6 * len(fold_ids))


def lung_filter(folder, reference, fold_ids):
    lungs = get_votes(folder, "nsclc", lambda labels: labels > 0, fold_ids)
    components, _ = ndimage.label(lungs, structure=np.ones((3, 3, 3), dtype=bool))
    ids, sizes = np.unique(components, return_counts=True)
    order = np.argsort(-sizes, kind="stable")[1:3]
    lung_roi = np.isin(components, ids[order][sizes[order] > 20])
    del components, lungs
    nodules = get_votes(folder, "nodules", lambda labels: labels == 1, fold_ids)
    result = sitk.GetImageFromArray((lung_roi & nodules).astype(np.uint8))
    header = sitk.ImageFileReader()
    header.SetFileName(reference)
    header.ReadImageInformation()
    result.SetOrigin(header.GetOrigin())
    result.SetSpacing(header.GetSpacing())
    result.SetDirection(header.GetDirection())
    return result


if __name__ == "__main__":
    np.float = float
    np.int = int
    torch.set_num_threads(5)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(4)
    weights = WEIGHTS / "BAMF-checkpoints/3d_fullres"
    trainer = "nnUNetTrainerV2__nnUNetPlansv2.1"
    requested_folds = BASE / "bamf_ct_eval_folds.txt"
    fold_ids = tuple(map(int, requested_folds.read_text().split())) if requested_folds.exists() else tuple(range(5))
    print("BAMF-CT folds", fold_ids, flush=True)
    dest = BASE / "predictions/BAMF-CT"
    dest.mkdir(parents=True, exist_ok=True)
    for case, inputs in cases("ct"):
        output = dest / f"{case}.nii.gz"
        if output.exists():
            continue
        try:
            print("BAMF-CT", case, "started", flush=True)
            folds = BASE / "bamf_ct_folds" / case
            folds.mkdir(parents=True, exist_ok=True)
            predict_folds(weights / "Task777_CT_Nodules" / trainer, inputs, folds, "nodules", fold_ids)
            cleanup()
            predict_folds(weights / "Task775_CT_NSCLC_RG" / trainer, inputs, folds, "nsclc", fold_ids)
            cleanup()
            staging = dest / f"{case}.tmp.nii.gz"
            sitk.WriteImage(lung_filter(folds, inputs[0], fold_ids), str(staging))
            staging.replace(output)
            print("BAMF-CT", case, "success", flush=True)
        except Exception:
            traceback.print_exc()
