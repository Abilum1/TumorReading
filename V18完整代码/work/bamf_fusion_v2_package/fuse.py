"""Fuse previously generated BAMF CT and PET/CT binary NIfTI masks."""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy import ndimage

CONNECTIVITY = np.ones((3, 3, 3), dtype=bool)


@dataclass(frozen=True)
class Rules:
    pet_min_mm: float = 10.0
    pet_outline_mm: float = 20.0
    duplicate_iou: float = 0.15
    duplicate_cover: float = 0.65
    duplicate_volume_ratio: float = 0.15
    min_remaining_fraction: float = 0.50
    ct_min_lung_fraction: float = 0.0
    pet_min_lung_fraction: float = 0.0
    ct_min_confidence: float = 0.0
    pet_min_confidence: float = 0.0
    protected_ct_cover: float = 0.50
    protected_ct_offset_radii: float = 1.0


def align(path, reference, *, linear=False):
    path = Path(path)
    image = sitk.ReadImage(str(path))
    if image.GetDimension() != 3 or image.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError(f"Expected a 3D scalar image: {path}")
    mode = sitk.sitkLinear if linear else sitk.sitkNearestNeighbor
    mapped = sitk.Resample(image, reference, sitk.Transform(3, sitk.sitkIdentity), mode,
                           0.0, sitk.sitkFloat32 if linear else image.GetPixelID())
    values = sitk.GetArrayFromImage(mapped)
    if linear and (not np.isfinite(values).all() or values.min() < 0 or values.max() > 1.00001):
        raise ValueError(f"Expected finite probabilities in [0,1]: {path}")
    return values if linear else values > 0


def label_mask(mask):
    """Both benchmarks use 26-neighbor connectivity."""
    try:
        return ndimage.label(mask, structure=CONNECTIVITY, output=np.uint16)
    except RuntimeError:
        return ndimage.label(mask, structure=CONNECTIVITY, output=np.uint32)


def diameter(voxels, voxel_mm3):
    return (6 * voxels * voxel_mm3 / math.pi) ** (1 / 3)


@dataclass
class Candidate:
    source: str
    number: int
    flat: np.ndarray
    diameter_mm: float
    lung_fraction: float | None
    confidence: float | None
    center_zyx: tuple[float, float, float]


def candidates(component_image, count, source, voxel_mm3, lung, probability):
    items = []
    stride_y, stride_x = component_image.shape[1:]
    for number, region in enumerate(ndimage.find_objects(component_image, max_label=count), 1):
        if region is None:
            continue
        z, y, x = np.nonzero(component_image[region] == number)
        z, y, x = (axis + part.start for axis, part in zip((z, y, x), region))
        flat = (z * stride_y + y) * stride_x + x
        items.append(Candidate(source, number, flat, diameter(flat.size, voxel_mm3),
                               None if lung is None else float(np.mean(lung.ravel()[flat])),
                               None if probability is None else float(np.mean(probability.ravel()[flat])),
                               (float(z.mean()), float(y.mean()), float(x.mean()))))
    return items


def passes(candidate, rules):
    prefix = "ct" if candidate.source == "CT" else "pet"
    tests = (
        ("below_minimum_lung_fraction", candidate.lung_fraction, getattr(rules, prefix + "_min_lung_fraction")),
        ("below_minimum_confidence", candidate.confidence, getattr(rules, prefix + "_min_confidence")),
    )
    if candidate.source == "PETCT" and candidate.diameter_mm < rules.pet_min_mm:
        return "below_minimum_diameter"
    for reason, value, minimum in tests:
        if minimum > 0 and value is None:
            raise ValueError(f"Missing required image for {candidate.source}: {reason}")
        if value is not None and value < minimum:
            return reason
    return "accepted"


def fuse(ct_components, ct_count, pet_components, pet_count, voxel_mm3, rules,
         *, spacing_zyx, lung=None, ct_probability=None, pet_probability=None):
    ct = candidates(ct_components, ct_count, "CT", voxel_mm3, lung, ct_probability)
    pet = candidates(pet_components, pet_count, "PETCT", voxel_mm3, lung, pet_probability)
    decisions = {}
    selected = []
    paired_ct, paired_pet = set(), set()
    edges = []
    pet_overlaps = {}
    ct_reviews = {}
    for c in ct:
        ct_reviews[c.number] = passes(c, rules)
        touching = pet_components.ravel()[c.flat]
        nums, counts = np.unique(touching[touching > 0], return_counts=True)
        for number, overlap in zip(nums, counts):
            p = pet[int(number) - 1]
            small, large = sorted((c.flat.size, p.flat.size))
            iou = overlap / (small + large - overlap)
            cover, ratio = overlap / small, small / large
            duplicate = iou >= rules.duplicate_iou or (
                cover >= rules.duplicate_cover and ratio >= rules.duplicate_volume_ratio)
            if duplicate:
                if ct_reviews[c.number] == "accepted":
                    edges.append((float(iou), float(cover), c.number, p.number))
            if p.diameter_mm >= rules.pet_outline_mm and not duplicate:
                delta = np.subtract(c.center_zyx, p.center_zyx) * spacing_zyx
                distance = float(np.linalg.norm(delta))
                ct_cover = float(overlap / c.flat.size)
                pet_overlaps.setdefault(c.number, []).append((p.number, ct_cover, distance, distance / (p.diameter_mm / 2)))
    for iou, cover, cnum, pnum in sorted(edges, key=lambda e: (-e[0], -e[1], e[2], e[3])):
        if cnum in paired_ct or pnum in paired_pet:
            continue
        c, p = ct[cnum - 1], pet[pnum - 1]
        if max(c.diameter_mm, p.diameter_mm) >= rules.pet_outline_mm:
            chosen = p
        else:
            chosen = c
        paired_ct.add(cnum)
        paired_pet.add(pnum)
        selected.append((chosen, "both", cnum, pnum))
        decisions[c.source, cnum] = ["paired", pnum, iou, cover, None]
        decisions[p.source, pnum] = ["paired", cnum, iou, cover, None]
    for source_items, taken in ((ct, paired_ct), (pet, paired_pet)):
        for item in source_items:
            if item.number in taken:
                continue
            status = ct_reviews[item.number] if item.source == "CT" else passes(item, rules)
            decisions[item.source, item.number] = [status, None, None, None, None]
            if status == "accepted":
                selected.append((item, item.source, None, None))

    # A nonduplicate CT region sufficiently offset within a large PET region
    # can be its own instance. Reserve its voxels before writing the PET label.
    active_pet = {item.number for item, _, _, _ in selected if item.source == "PETCT"}
    protected = {}
    position = {}
    for cnum, overlaps in pet_overlaps.items():
        best = max(overlaps, key=lambda entry: (entry[1], entry[2], -entry[0]))
        position[cnum] = best
        eligible = [
            entry for entry in overlaps
            if entry[0] in active_pet and entry[1] >= rules.protected_ct_cover
            and entry[3] >= rules.protected_ct_offset_radii
        ]
        if cnum not in paired_ct and ct_reviews[cnum] == "accepted" and eligible:
            protected[cnum] = max(eligible, key=lambda entry: (entry[1], entry[2], -entry[0]))
    selected.sort(key=lambda row: (not (row[0].source == "CT" and row[0].number in protected),
                                   row[1] != "both",
                                   not (row[0].source == "PETCT" and row[0].diameter_mm >= rules.pet_outline_mm),
                                   -row[0].flat.size, row[0].source, row[0].number))
    instances = np.zeros(ct_components.shape, dtype=np.uint32)
    index = instances.ravel()
    output = []
    for item, evidence, cnum, pnum in selected:
        free = item.flat[index[item.flat] == 0]
        fraction = free.size / item.flat.size
        decision = decisions[item.source, item.number]
        if not free.size or fraction < rules.min_remaining_fraction:
            decision[0] = "suppressed_overlap"
            if evidence == "both":
                other = ("PETCT", pnum) if item.source == "CT" else ("CT", cnum)
                decisions[other][0] = "suppressed_overlap"
            continue
        instance_id = len(output) + 1
        index[free] = instance_id
        decision[-1] = instance_id
        protection = protected.get(item.number) if item.source == "CT" else None
        if protection is not None:
            decision[0] = "protected_ct_instance"
        if evidence == "both":
            other = ("PETCT", pnum) if item.source == "CT" else ("CT", cnum)
            decisions[other][-1] = instance_id
        output.append(dict(instance_id=instance_id, evidence=evidence, mask_from=item.source,
                           source_component=item.number, ct_pair=cnum, pet_pair=pnum,
                           output_voxels=free.size, output_diameter_mm=diameter(free.size, voxel_mm3),
                           retained_fraction=fraction,
                           protected_from_pet_component=None if protection is None else protection[0]))
    audit = []
    for item in ct + pet:
        status, partner, iou, cover, instance = decisions[item.source, item.number]
        spatial = (protected.get(item.number) or position.get(item.number)) if item.source == "CT" else None
        host, ct_cover, offset, relative = spatial or (None, None, None, None)
        audit.append(dict(source=item.source, component=item.number, diameter_mm=item.diameter_mm,
                          lung_fraction=item.lung_fraction, confidence=item.confidence,
                          confidence_available=item.confidence is not None,
                          location_available=item.lung_fraction is not None,
                          decision=status, duplicate_partner=partner, duplicate_iou=iou,
                          duplicate_cover=cover, output_instance=instance,
                          review_pet_component=host, ct_covered_fraction=ct_cover,
                          centroid_offset_mm=offset, centroid_offset_pet_radii=relative))
    return instances, output, audit


def csv_rows(path, rows):
    if not rows:
        Path(path).write_text("", encoding="utf-8-sig")
        return
    with Path(path).open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_outputs(destination, reference, instances, output, audit, rules):
    destination.mkdir(parents=True, exist_ok=True)
    for name, array in (("instances", instances), ("binary", (instances > 0).astype(np.uint8))):
        image = sitk.GetImageFromArray(array)
        image.CopyInformation(reference)
        staging = destination / f"{name}.tmp.nii.gz"
        sitk.WriteImage(image, str(staging), True)
        staging.replace(destination / f"{name}.nii.gz")
    csv_rows(destination / "instances.csv", output)
    csv_rows(destination / "candidate_audit.csv", audit)
    (destination / "rules.json").write_text(json.dumps(asdict(rules), indent=2) + "\n", encoding="utf-8")


def add_rule_arguments(parser):
    for key, default in asdict(Rules()).items():
        parser.add_argument("--" + key.replace("_", "-"), type=float, default=default)


def read_rules(parser, args):
    rules = Rules(**{key: getattr(args, key) for key in asdict(Rules())})
    for key, value in asdict(rules).items():
        if not math.isfinite(value) or value < 0 or (not key.endswith(("_mm", "_radii")) and value > 1):
            parser.error(f"Invalid rule value: {key}={value}")
    return rules


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "ct-mask", "pet-mask", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("lung-mask", "ct-probability", "pet-probability"):
        parser.add_argument("--" + name, type=Path)
    add_rule_arguments(parser)
    args = parser.parse_args()
    rules = read_rules(parser, args)
    for source, minimum, path in (("lung", max(rules.ct_min_lung_fraction, rules.pet_min_lung_fraction), args.lung_mask),
                                  ("CT probability", rules.ct_min_confidence, args.ct_probability),
                                  ("PET probability", rules.pet_min_confidence, args.pet_probability)):
        if minimum > 0 and path is None:
            parser.error(f"A positive {source} threshold requires its corresponding image")
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(4)
    reference = sitk.ReadImage(str(args.reference))
    ct, nc = label_mask(align(args.ct_mask, reference))
    pet, npet = label_mask(align(args.pet_mask, reference))
    result = fuse(ct, nc, pet, npet, math.prod(reference.GetSpacing()), rules,
                  spacing_zyx=reference.GetSpacing()[::-1],
                  lung=None if args.lung_mask is None else align(args.lung_mask, reference),
                  ct_probability=None if args.ct_probability is None else align(args.ct_probability, reference, linear=True),
                  pet_probability=None if args.pet_probability is None else align(args.pet_probability, reference, linear=True))
    write_outputs(args.out, reference, *result, rules)
    print(f"{len(result[1])} fused instances written to {args.out}")


if __name__ == "__main__":
    main()
