import ctypes
import gc
import os
import sys
import traceback

import SimpleITK as sitk
import torch
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
from cohort_paths import BASE, WEIGHTS, cases


def register_lesiontracer_architecture():
    import nnunetv2
    from nnunetv2.inference import predict_from_raw_data
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
    from nnunetv2.utilities.get_network_from_plans import get_network_from_plans

    nnunetv2.__path__.append(str(BASE / "lesion_official/nnunetv2"))

    class LesionTracerInferenceTrainer(nnUNetTrainer):
        @staticmethod
        def build_network_architecture(architecture_class_name, arch_init_kwargs, arch_init_kwargs_req_import,
                                       num_input_channels, num_output_channels, enable_deep_supervision=True):
            architecture = "nnunetv2.architecture.ResidualEncoderUNetOrgan.ResidualEncoderUNetOrgan"
            return get_network_from_plans(architecture, arch_init_kwargs, arch_init_kwargs_req_import,
                                          num_input_channels, num_output_channels,
                                          allow_init=True, deep_supervision=enable_deep_supervision)

    if hasattr(predict_from_raw_data, "recursive_find_trainer_class_by_name"):
        find_by_name = predict_from_raw_data.recursive_find_trainer_class_by_name

        def find_trainer_by_name(name):
            if name == "autoPET3_Trainer":
                return LesionTracerInferenceTrainer
            return find_by_name(name)

        predict_from_raw_data.recursive_find_trainer_class_by_name = find_trainer_by_name
    else:
        find = predict_from_raw_data.recursive_find_python_class

        def find_trainer(folder, name, package):
            if name == "autoPET3_Trainer":
                return LesionTracerInferenceTrainer
            return find(folder, name, package)

        predict_from_raw_data.recursive_find_python_class = find_trainer


def main():
    model = sys.argv[1]
    folders = {"CLN": ("ct", WEIGHTS / "CLN", (0,), "checkpoint_best.pth"),
               "GLOW-FDG": ("petct", WEIGHTS / "GLOW-FDG", tuple(range(5)), "checkpoint_final.pth"),
               "LesionTracer": ("petct", WEIGHTS / "LesionTracer", tuple(range(5)), "checkpoint_final.pth")}
    modality, weights, folds, checkpoint = folders[model]
    if model == "LesionTracer":
        register_lesiontracer_architecture()
        folds = tuple(fold for fold in folds if (weights / f"fold_{fold}" / checkpoint).is_file())
        if not folds:
            raise FileNotFoundError("LesionTracer checkpoint unavailable")
    print(model, "folds", folds, flush=True)
    dest = BASE / "predictions" / model
    dest.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(6)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    predictor = nnUNetPredictor(device=device, perform_everything_on_device=False,
                                 tile_step_size=0.75, use_mirroring=False,
                                 allow_tqdm=False, verbose=True)
    predictor.initialize_from_trained_model_folder(str(weights), use_folds=folds,
                                                    checkpoint_name=checkpoint)
    if modality == "petct" and device.type == "cuda" and torch.cuda.get_device_properties(device).total_memory < 5 * 2**30:
        predictor.configuration_manager.configuration["patch_size"] = [128, 128, 128]
    for case, inputs in cases(modality):
        output = dest / f"{case}.nii.gz"
        if output.exists():
            continue
        try:
            print(model, case, "started", flush=True)
            x, props = predictor.plans_manager.image_reader_writer_class().read_images(inputs)
            staging = dest / (case + ".tmp")
            predictor.predict_single_npy_array(x, props, None, str(staging), False)
            staging.with_suffix(".tmp.nii.gz").replace(output)
            print(model, case, "success", flush=True)
        except Exception:
            traceback.print_exc()
        finally:
            x = props = None
            gc.collect()
            if sys.platform.startswith("linux"):
                ctypes.CDLL(None).malloc_trim(0)
            if device.type == "cuda":
                torch.cuda.empty_cache()


if __name__ == "__main__":
    os.environ.setdefault("nnUNet_raw", str(BASE / "nnunet_raw"))
    os.environ.setdefault("nnUNet_preprocessed", str(BASE / "nnunet_preprocessed"))
    os.environ.setdefault("nnUNet_results", str(BASE / "predictions"))
    main()
