import json
import re
import shutil
import sys
from collections import defaultdict
from datetime import datetime
from itertools import product
from pathlib import Path

import pydicom
import SimpleITK as sitk
import numpy as np

ROOT = Path(r"E:\017graduate\TumorReading")
SOURCE = ROOT / "肿瘤11例已标注病例数据.rar" / "病例数据"
DEST = ROOT / "lung_model_benchmark" / "images"


def series_image(files):
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(files)
    reader.SetOutputPixelType(sitk.sitkFloat32)
    return reader.Execute()


def physical_extent(image):
    size, spacing, origin, direction = (image.GetSize(), image.GetSpacing(),
                                         image.GetOrigin(), image.GetDirection())
    points = [tuple(origin[i] + sum(direction[3*i+j]*spacing[j]*index[j] for j in range(3))
                    for i in range(3)) for index in product(*[(0, n - 1) for n in size])]
    return [v for values in zip(*points) for v in (min(values), max(values))]


def dicom_time(day, clock):
    return datetime.combine(
        datetime.strptime(str(day), "%Y%m%d").date(),
        datetime.strptime(str(clock).split(".")[0].ljust(6, "0"), "%H%M%S").time(),
    )


def suv_factor(ds):
    agent = ds.RadiopharmaceuticalInformationSequence[0]
    if str(getattr(agent, "Radiopharmaceutical", "")).strip():
        tracer = str(agent.Radiopharmaceutical)
    elif getattr(agent, "RadiopharmaceuticalCodeSequence", None):
        tracer = str(agent.RadiopharmaceuticalCodeSequence[0].CodeMeaning)
    else:
        tracer = "unknown"
    if getattr(ds, "Units", "") == "GML" and getattr(ds, "SUVType", "BW") == "BW":
        return 1.0, tracer
    if ds.Units != "BQML" or ds.DecayCorrection != "START":
        raise ValueError(f"Unsupported PET units/decay: {ds.Units}, {ds.DecayCorrection}")
    start = dicom_time(ds.SeriesDate, ds.SeriesTime)
    if getattr(agent, "RadiopharmaceuticalStartDateTime", None):
        raw = str(agent.RadiopharmaceuticalStartDateTime)
        injected = dicom_time(raw[:8], raw[8:14])
    else:
        injected = dicom_time(ds.SeriesDate, agent.RadiopharmaceuticalStartTime)
    dt = (start - injected).total_seconds()
    if not 0 <= dt <= 14400:
        raise ValueError(f"Unverified injection-to-series interval: {dt} s")
    dose = float(agent.RadionuclideTotalDose) * 2 ** (-dt / float(agent.RadionuclideHalfLife))
    return float(ds.PatientWeight) * 1000 / dose, tracer


def image_header(path):
    reader = sitk.ImageFileReader()
    reader.SetFileName(str(path))
    reader.ReadImageInformation()
    return reader


def index_series(folder):
    grouped = defaultdict(list)
    tags = ["SeriesInstanceUID", "ImagePositionPatient", "ImageOrientationPatient"]
    for file in folder.iterdir():
        if not file.is_file():
            continue
        try:
            ds = pydicom.dcmread(file, stop_before_pixels=True, specific_tags=tags)
        except pydicom.errors.InvalidDicomError:
            continue
        if hasattr(ds, "ImagePositionPatient") and hasattr(ds, "ImageOrientationPatient"):
            grouped[str(ds.SeriesInstanceUID)].append((str(file), ds))
    series = {}
    for uid, slices in grouped.items():
        orientation = np.asarray(slices[0][1].ImageOrientationPatient, dtype=float)
        normal = np.cross(orientation[:3], orientation[3:])
        ordered = sorted(slices, key=lambda item: np.dot(normal, np.asarray(item[1].ImagePositionPatient, dtype=float)))
        files = [file for file, _ in ordered]
        series[uid] = (files, pydicom.dcmread(files[0], stop_before_pixels=True))
    return series


def prepare(case, phase):
    notes = (case / "对应说明.txt").read_text(encoding="utf-8-sig")
    mapped = re.findall(r"^- (.+?)：.*?\n\s*序列UID[：:]\s*([\d.]+)", notes, re.M)
    pet_uids = re.findall(r"^常规全身PET.*?\n\s*序列UID[：:]\s*([\d.]+)", notes, re.M)
    if not mapped:
        raise ValueError("No CT series listed")
    raw = case / "原始影像" / "DICOMIMG"
    folder = DEST / case.name
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / "manifest.json"
    existing = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else None
    if phase == "ct" and existing:
        return existing
    if phase == "pet" and existing and "petct" in existing:
        return existing
    if phase == "pet" and not existing:
        raise ValueError("CT preparation pending")
    series = index_series(raw)

    labels = sorted((case / "医生标注").glob("*.nii.gz"))
    groups = []
    selected = set()
    for idx, (described, uid) in enumerate(mapped if not existing else []):
        files, ds = series[uid]
        if ds.Modality != "CT":
            raise ValueError("Reference is not CT")
        ids = set(re.findall(r"lesion(\d+)", described))
        matches = [p for p in labels if len(mapped) == 1 or
                   (match := re.search(r"lesion(\d+)-label", p.name, re.I)) and match[1] in ids]
        ct_path = folder / f"ct{idx}.nii.gz"
        if not ct_path.exists():
            temporary = folder / f"ct{idx}.tmp.nii.gz"
            sitk.WriteImage(series_image(files), str(temporary), True, 1)
            temporary.replace(ct_path)
        ct = image_header(ct_path)
        if not matches or selected.intersection(matches):
            raise ValueError("Missing or repeated labels")
        selected.update(matches)
        ref_paths = []
        for position, path in enumerate(matches):
            match = re.search(r"lesion(\d+)", path.name, re.I)
            lesion = match[1] if match else f"_group{idx}_{position}"
            local = folder / f"lesion{lesion}.nii.gz"
            if not local.exists():
                shutil.copyfile(path, local)
            ref = image_header(local)
            if (sorted(ref.GetSize()) != sorted(ct.GetSize()) or
                max(abs(a-b) for a,b in zip(physical_extent(ref), physical_extent(ct))) > 0.5):
                raise ValueError(f"Label geometry differs for lesion {lesion}: {ref.GetSize()} vs {ct.GetSize()}")
            ref_paths.append(str(local))
        groups.append({"ct": str(ct_path), "labels": ref_paths})
    if not existing and set(labels) != selected:
        raise ValueError("Some masks lack a CT assignment")
    info = existing or {"case": case.name, "groups": groups}
    if pet_uids and phase == "pet":
        try:
            pet_files, pet_ds = series[pet_uids[0]]
            candidates = [(files, ds) for files, ds in series.values()
                          if ds.Modality == "CT" and
                          "WB" in str(getattr(ds, "SeriesDescription", "")).upper() and
                          "SOFT" in str(getattr(ds, "SeriesDescription", "")).upper()]
            if not candidates:
                raise ValueError("Whole-body soft tissue CT was not found")
            wb_files, wb_ds = max(candidates, key=lambda item: len(item[0]))
            if wb_ds.FrameOfReferenceUID != pet_ds.FrameOfReferenceUID:
                raise ValueError("Whole-body CT and PET FrameOfReferenceUID differ")
            factor, tracer = suv_factor(pet_ds)
            ct_path, pet_path = (folder / name for name in ("petct_0000.nii.gz", "petct_0001.nii.gz"))
            if not (ct_path.exists() and pet_path.exists()):
                ct = series_image(wb_files)
                pet = series_image(pet_files) * factor
                pet = sitk.Resample(pet, ct, sitk.Transform(), sitk.sitkLinear, 0, sitk.sitkFloat32)
                sitk.WriteImage(ct, str(ct_path))
                sitk.WriteImage(pet, str(pet_path))
            info["petct"] = {"ct": str(ct_path), "pet": str(pet_path), "tracer": tracer}
            info.pop("pet_error", None)
        except Exception as exc:
            info["pet_error"] = str(exc)
    return info


if __name__ == "__main__":
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(4)
    DEST.mkdir(parents=True, exist_ok=True)
    phase = sys.argv[1]
    for case in sorted(SOURCE.iterdir()):
        if case.is_dir():
            try:
                info = prepare(case, phase)
                manifest = DEST / case.name / "manifest.json"
                staging = manifest.with_suffix(".tmp")
                staging.write_text(json.dumps(info, ensure_ascii=False), encoding="utf-8")
                staging.replace(manifest)
                print(case.name, "CT groups", len(info["groups"]), "PET", info.get("pet_error", info.get("petct", {}).get("tracer")), flush=True)
            except Exception as exc:
                print(case.name, type(exc).__name__, str(exc), flush=True)
