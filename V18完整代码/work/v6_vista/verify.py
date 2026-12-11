"""Read written production masks and independently measure acceptance metrics."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy.optimize import linear_sum_assignment
from scipy.spatial import ConvexHull
from scipy.spatial.distance import pdist

from measure import get_truth
from select_rule import write_csv


def feret(coords, shape, spacing):
    if len(coords) < 2:
        return 0.0
    xy = np.column_stack(np.unravel_index(coords, shape)) * spacing
    xy -= xy.mean(axis=0)
    _, values, basis = np.linalg.svd(xy, full_matrices=False)
    rank = np.count_nonzero(values > 1e-7)
    if rank < 2:
        return float(np.ptp(xy @ basis[0]))
    indexes = ConvexHull(xy @ basis[:rank].T).vertices
    return float(pdist(xy[indexes]).max())


def evaluate(root, case, reference, labels, truth, union):
    flat = labels.ravel()
    ids, frequency = np.unique(flat[flat > 0], return_counts=True)
    gt_sizes = np.asarray([len(c) for _, c in truth])
    lookup = np.zeros(int(flat.max()) + 1, dtype=np.intp)
    lookup[ids] = np.arange(len(ids)) + 1
    intersections = np.asarray([np.bincount(lookup[flat[c]], minlength=len(ids)+1)[1:] for _, c in truth])
    iou = intersections / (gt_sizes[:, None] + frequency - intersections)
    valid = iou >= .10
    row, col = linear_sum_assignment(valid * (1 + iou/(1+len(truth))), maximize=True)
    pair = {i:j for i,j in zip(row,col) if valid[i,j]}
    hit = int(np.count_nonzero(flat[union]))
    pred = int(sum(frequency))
    gt = len(union)
    fp = len(ids)-len(pair)
    cases = dict(case=case, tp=len(pair), fp=fp, fn=len(truth)-len(pair), gt=gt, pred=pred,
                 hit=hit, recall=len(pair)/len(truth), precision=len(pair)/len(ids) if len(ids) else None,
                 fp_ratio=fp/len(ids) if len(ids) else None, dice=2*hit/(gt+pred), coverage=hit/gt)
    detail = []
    spacing = np.asarray(reference.GetSpacing()[::-1])
    for i, (name, coords) in enumerate(truth):
        j = pair.get(i)
        base = dict(case=case, label=name, candidate='', iou='', diameter_ref_mm='', diameter_pred_mm='',
                    diameter_relative_error='', volume_ref_mm3=len(coords)*np.prod(spacing),
                    volume_pred_mm3='', volume_relative_error='')
        if j is not None:
            dg = feret(coords, labels.shape, spacing)
            dp = feret(np.flatnonzero(flat == ids[j]), labels.shape, spacing)
            base.update(candidate=int(ids[j]), iou=iou[i,j], diameter_ref_mm=dg,
                        diameter_pred_mm=dp, diameter_relative_error=dp/dg-1,
                        volume_pred_mm3=int(frequency[j])*np.prod(spacing),
                        volume_relative_error=frequency[j]/gt_sizes[i]-1)
        detail.append(base)
    return cases, detail


def main():
    p = argparse.ArgumentParser()
    for key in ('root','masks','out'):
        p.add_argument('--'+key, type=Path, required=True)
    p.add_argument('--rescue', action='store_true')
    p.add_argument('--compare-dir',type=Path)
    p.add_argument('--veto',action='store_true')
    p.add_argument('--combined',action='store_true')
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(4)
    cases, lesions = [], []
    baseline_name = 'V6候选回收' if a.compare_dir else 'V5'
    new_version = ('Lung2联合复核' if a.combined else 'Lung2候选复核' if a.veto
                   else 'Lung2轮廓试验' if a.compare_dir else 'V6候选回收' if a.rescue else 'V6')
    baseline_path = a.compare_dir or a.root/'bamf_v5_multimodel_veto'
    for path in sorted(a.masks.glob('*/instances.nii.gz')):
        name = path.parent.name
        v5 = sitk.ReadImage(str(baseline_path/name/'instances.nii.gz'))
        v6 = sitk.ReadImage(str(path))
        assert v6.IsSameImageGeometryAs(v5)
        before, after = (sitk.GetArrayViewFromImage(img) for img in (v5,v6))
        if a.veto or a.combined:
            rejected = set(np.unique(before)) - set(np.unique(after))
            if a.combined:
                assert all(np.array_equal(np.where(np.isin(old, list(rejected)), 0,old)[old>0],new[old>0])
                           for old,new in zip(before,after))
            else:
                assert all(np.array_equal(np.where(np.isin(old, list(rejected)), 0,old),new)
                           for old,new in zip(before,after))
        else:
            assert all(np.array_equal(old[old > 0], new[old > 0]) for old,new in zip(before,after))
        truth, union = get_truth(a.root, name, v5)
        matched = []
        for mode, grid in [(baseline_name,before),(new_version,after)]:
            stats, details = evaluate(a.root, name, v5, grid, truth, union)
            matched.append({r['label'] for r in details if r['candidate'] != ''})
            cases.append(dict(version=mode, mask_sha256=hashlib.sha256(path.read_bytes()).hexdigest()
                              if mode == new_version else '', **stats))
            lesions.extend(dict(version=mode, **r) for r in details)
        assert matched[1].issuperset(matched[0]), (name, matched)
        if not a.rescue:
            assert matched[0] == matched[1], (name, matched)
        print(name, [(r['tp'],r['fp'],r['fn'],round(r['dice'],6)) for r in cases[-2:]], flush=True)
    assert len(cases) == 20
    write_csv(a.out/'verified_cases.csv', cases)
    write_csv(a.out/'verified_lesions.csv', lesions)
    summary = []
    for mode in (baseline_name,new_version):
        rows = [r for r in cases if r['version'] == mode]
        tp, fp, fn, hit, gt, pred = (sum(r[k] for r in rows) for k in ('tp','fp','fn','hit','gt','pred'))
        tests = [r for r in lesions if r['version'] == mode and r['candidate'] != '']
        d = np.abs([r['diameter_relative_error'] for r in tests])
        v = np.abs([r['volume_relative_error'] for r in tests])
        stats = dict(version=mode,tp=tp,fp=fp,fn=fn,recall=tp/(tp+fn),precision=tp/(tp+fp),
                     pooled_fp_ratio=fp/(tp+fp),fp_case_pass=sum(r['fp_ratio'] is not None and r['fp_ratio'] < .20 for r in rows),
                     fp_case_fail=sum(r['fp_ratio'] is not None and r['fp_ratio'] >= .20 for r in rows),
                     fp_case_undefined=sum(r['fp_ratio'] is None for r in rows),dice=2*hit/(gt+pred),coverage=hit/gt,
                     diameter_median_abs=float(np.median(d)),diameter_pass=int(sum(d<=.05)),
                     volume_median_abs=float(np.median(v)),volume_pass=int(sum(v<=.10)))
        summary.append(stats)
        print(json.dumps(stats), flush=True)
    write_csv(a.out/'verified_summary.csv', summary)


if __name__ == '__main__':
    main()
