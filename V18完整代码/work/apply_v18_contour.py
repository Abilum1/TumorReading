"""Apply the tested V18 contour correction to existing labelled instances."""
import argparse
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parent / "v6_vista"))
from local_edge_v14 import refine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ct", type=Path, required=True)
    parser.add_argument("--instances", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.resolve() in {args.ct.resolve(), args.instances.resolve()}:
        parser.error("--out must differ from both input files")
    if not args.out.name.lower().endswith((".nii", ".nii.gz")):
        parser.error("--out must end with .nii or .nii.gz")

    reference = sitk.ReadImage(str(args.instances))
    ct = sitk.ReadImage(str(args.ct))
    if any(img.GetDimension() != 3 or img.GetNumberOfComponentsPerPixel() != 1 for img in (ct, reference)):
        parser.error("Both inputs must be scalar 3-D images")
    labels = sitk.GetArrayViewFromImage(reference)
    if labels.dtype.kind not in "iu" or labels.min() < 0:
        parser.error("Instance IDs must be non-negative integers")

    if not ct.IsSameImageGeometryAs(reference):
        ct = sitk.Resample(ct, reference, sitk.Transform(3, sitk.sitkIdentity),
                           sitk.sitkLinear, -1024, sitk.sitkFloat32)
    result, edits = refine(labels, sitk.GetArrayViewFromImage(ct), np.asarray(reference.GetSpacing()[::-1]))
    output = sitk.GetImageFromArray(result)
    output.CopyInformation(reference)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(output, str(args.out), True)
    reopened = sitk.ReadImage(str(args.out))
    if not reopened.IsSameImageGeometryAs(reference) or not np.array_equal(sitk.GetArrayViewFromImage(reopened), result):
        raise RuntimeError("Output failed mask and geometry verification")
    print(f"Saved {args.out}; modified instances: {sum(bool(add or cut) for _, add, cut in edits)}")


if __name__ == "__main__":
    main()
