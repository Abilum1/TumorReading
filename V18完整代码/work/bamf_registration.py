from itertools import product
import sys

import numpy as np
import SimpleITK as sitk

from cohort_paths import WEIGHTS

sys.path.insert(0, str(WEIGHTS / "BAMF-PETCT/app/src"))
from registration_utils import registration


def extent(image):
    return np.asarray([image.TransformIndexToPhysicalPoint(index)
                       for index in product(*[(0, n - 1) for n in image.GetSize()])])


def register_ct(pet, ct, destination):
    staging = destination.with_name("ct_registered.tmp.nii.gz")
    try:
        registration(str(pet), str(ct), str(staging))
    except RuntimeError as error:
        if "All samples map outside moving image buffer" not in str(error):
            raise
        fixed = sitk.ReadImage(str(pet), sitk.sitkFloat32)
        moving = sitk.ReadImage(str(ct), sitk.sitkFloat32)
        fixed_bounds, moving_bounds = extent(fixed), extent(moving)
        intersection = np.minimum(fixed_bounds.max(0), moving_bounds.max(0)) - np.maximum(
            fixed_bounds.min(0), moving_bounds.min(0))
        smaller = np.minimum(np.ptp(fixed_bounds, axis=0), np.ptp(moving_bounds, axis=0))
        if np.any(intersection < 0.85 * smaller):
            raise
        outside = float(sitk.GetArrayViewFromImage(moving).min())
        aligned = sitk.Resample(moving, fixed, sitk.Transform(), sitk.sitkLinear, outside, sitk.sitkFloat32)
        sitk.WriteImage(aligned, str(staging))
        destination.with_suffix(".identity-registration.txt").write_text("Overlapping DICOM frame fallback")
        print("Used overlapping DICOM frame after optimizer failure", flush=True)
    staging.replace(destination)
