"""Isolated contour experiment on both cohorts using local CT evidence."""
import collections
import numpy as np
import SimpleITK as sitk
from dual_v18 import OUT,TUMOR,V17,source_paths,labels_for
from dual_v16 import stats
from local_edge_v14 import refine
from select_rule import write_csv
from nodule_v17 import write
from verify import evaluate

def main():
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(3)
    results=collections.defaultdict(list);lesions=[];manifest=[]
    target=OUT/'contour'
    target.mkdir(parents=True,exist_ok=True)
    for nodule,root in ((True,V17/'joint/balanced'),(False,TUMOR)):
        group='nodule' if nodule else 'tumor'
        for d in sorted(root.iterdir()):
            name=d.name
            _,_,refpath,ctpath=source_paths(name,nodule)
            ref=sitk.ReadImage(str(refpath))
            grid=sitk.GetArrayViewFromImage(ref)
            ct=sitk.ReadImage(str(ctpath))
            if not ref.IsSameImageGeometryAs(ct):
                ct=sitk.Resample(ct,ref,sitk.Transform(),sitk.sitkLinear,-1024,sitk.sitkFloat32)
            output,audit=refine(grid,sitk.GetArrayViewFromImage(ct),np.array(ref.GetSpacing()[::-1]))
            if not np.array_equal(grid,output):
                refpath=target/'masks'/name/'instances.nii.gz'
                refpath.parent.mkdir(parents=True,exist_ok=True)
                write(refpath,output,ref)
            disk=sitk.ReadImage(str(refpath))
            assert np.array_equal(output,sitk.GetArrayViewFromImage(disk))
            truth,union=labels_for(name,nodule,disk)
            r,det=evaluate(None,name,disk,sitk.GetArrayViewFromImage(disk),truth,union)
            results[group].append(r);lesions.extend(dict(cohort=group,**x) for x in det)
            manifest.append(dict(case=name,cohort=group,edits=str(audit),mask=str(refpath)))
            print(name,r['dice'],flush=True)
    rows=[]
    for c,r in results.items():
        det=[x for x in lesions if x['cohort']==c and x['candidate']]
        diam=[abs(x['diameter_relative_error']) for x in det]
        vol=[abs(x['volume_relative_error']) for x in det]
        rows.append(dict(variant='local_contour',cohort=c,**stats(r),fp_per_case=sum(x['fp'] for x in r)/12,
                         cases_fp_lt20=sum(x['fp_ratio'] is not None and x['fp_ratio']<.2 for x in r),
                         diameter_ok=sum(e<=.05 for e in diam),diameter_median=float(np.median(diam)),
                         volume_ok=sum(e<=.10 for e in vol),volume_median=float(np.median(vol))))
    write_csv(target/'summary.csv',rows)
    write_csv(target/'per_case.csv',[dict(cohort=c,**x) for c,r in results.items() for x in r])
    write_csv(target/'lesions.csv',lesions);write_csv(target/'manifest.csv',manifest)
if __name__=='__main__':main()
