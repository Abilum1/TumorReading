"""Run a local BAMF Lung2-CT fold in the CT lung region with no manual prompts."""
import argparse
import gc
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi
import torch
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor


def crop(image, region):
    aligned = sitk.Resample(region,image,sitk.Transform(),sitk.sitkNearestNeighbor,0,sitk.sitkUInt8)
    lungs = sitk.GetArrayFromImage(aligned)>0
    labels, n = ndi.label(lungs)
    sizes = np.bincount(labels.ravel(),minlength=n+1)
    biggest = [i for i in np.argsort(sizes[1:])[-2:]+1 if sizes[i]>=1000]
    if not biggest:
        return image
    lung_boxes = [b for i,b in enumerate(ndi.find_objects(labels,max_label=n),1) if i in biggest]
    padding = np.ceil(25/np.asarray(image.GetSpacing()[::-1])).astype(int)
    low = np.maximum(np.min([[a.start for a in box] for box in lung_boxes],axis=0)-padding,0)
    high = np.minimum(np.max([[a.stop for a in box] for box in lung_boxes],axis=0)+padding,lungs.shape)
    return sitk.RegionOfInterest(image,(high-low)[::-1].tolist(),low[::-1].tolist())


def main():
    p = argparse.ArgumentParser()
    for key in ('root','weights','out'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--case',action='append')
    p.add_argument('--cohort',type=Path,help='Directory containing the requested case folders')
    a = p.parse_args()
    os.environ.setdefault('nnUNet_results',str(a.out))
    torch.set_num_threads(5)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(4)
    a.out.mkdir(exist_ok=True,parents=True)
    predictor = nnUNetPredictor(tile_step_size=.75,use_mirroring=False,perform_everything_on_device=False,
                                 device=torch.device('cuda'),allow_tqdm=False,verbose=False)
    predictor.initialize_from_trained_model_folder(str(a.weights),use_folds=(4,),checkpoint_name='checkpoint_final.pth')
    assert predictor.dataset_json['labels']['tumor'] == 2
    cohort=a.cohort or a.root/'bamf_v6_rescue'
    for folder in sorted(cohort.iterdir()):
        if not folder.is_dir(): continue
        case = folder.name
        if a.case and case not in a.case:
            continue
        dest = a.out/f'{case}.nii.gz'
        if dest.exists():
            continue
        t = time.perf_counter()
        folds = next((a.root/'bamf_ct_folds').glob(f'{case}_ct*'))
        ct = sitk.ReadImage(str(a.root/'images'/case/'ct_lung_input.nii.gz'))
        region = sitk.ReadImage(str(folds/'nsclc_0.nii.gz'))
        roi = crop(ct,region)
        print(case, 'ROI', roi.GetSize(), flush=True)
        with tempfile.TemporaryDirectory(dir=a.out) as work:
            cropped = Path(work)/'ct.nii.gz'
            sitk.WriteImage(roi,str(cropped),True)
            data, props = predictor.plans_manager.image_reader_writer_class().read_images([str(cropped)])
            prefix = Path(work)/'prediction'
            predictor.predict_single_npy_array(data,props,None,str(prefix),False)
            seg = sitk.ReadImage(str(prefix.with_suffix('.nii.gz')))
            mask = sitk.BinaryThreshold(seg,2,2,1,0)
            stage = dest.with_name(case+'.partial.nii.gz')
            sitk.WriteImage(mask,str(stage),True)
            stage.replace(dest)
        del data,ct,roi,seg,region,mask
        gc.collect()
        torch.cuda.empty_cache()
        print(case,'Lung2-CT completed',round(time.perf_counter()-t,2),flush=True)


if __name__ == '__main__':
    main()

