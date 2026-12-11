"""Stage the designated thin chest CT series and original masks for a separate benchmark."""
import concurrent.futures, json, os
from pathlib import Path
import shutil
import numpy as np
import pydicom
import SimpleITK as sitk
from scipy import ndimage as ndi

ROOT=Path('E:/017graduate/TumorReading')
SRC=ROOT/'阶段1肺结节测试/0/images/images_test/20260710'
OLD=ROOT/'stage1_v15_retest'
DATA=ROOT/'stage1_thin_retest'

def link(src,dst):
    dst.parent.mkdir(parents=True,exist_ok=True)
    if not dst.exists():
        try: os.link(src,dst)
        except OSError: shutil.copyfile(src,dst)

def crop_image(image):
    a=sitk.GetArrayViewFromImage(image)
    sp=np.asarray(image.GetSpacing()[::-1])
    step=np.maximum(1,np.rint(3/sp).astype(int))
    small=a[tuple(slice(None,None,int(i)) for i in step)]
    inner=np.zeros(small.shape,bool)
    for z,pixels in enumerate(small):
        body,n=ndi.label(pixels>-450)
        if n==0:continue
        biggest=np.bincount(body.ravel())[1:].argmax()+1
        support=ndi.binary_fill_holes(ndi.binary_closing(body==biggest,iterations=2))
        inner[z]=support&(pixels< -450)
    cc,n=ndi.label(inner)
    sizes=np.bincount(cc.ravel())[1:]
    if not len(sizes):return image
    ids=np.flatnonzero(sizes>=max(100,.15*sizes.max()))+1
    coords=np.argwhere(np.isin(cc,ids))*step
    if not len(coords):return image
    pad=np.ceil(28/sp).astype(int)
    low=np.maximum(coords.min(0)-pad,0)
    high=np.minimum(coords.max(0)+pad+step,a.shape)
    return sitk.RegionOfInterest(image,(high-low)[::-1].tolist(),low[::-1].tolist())

def prepare(case):
    src=SRC/case/'CT'
    dest=DATA/'images'/case
    manifest=dest/'manifest.json'
    if manifest.exists():return json.loads(manifest.read_text('utf8'))
    dest.mkdir(parents=True,exist_ok=True)
    ids=sitk.ImageSeriesReader.GetGDCMSeriesIDs(str(src))
    ranked=[(u,sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(src),u)) for u in ids]
    uid,files=max(ranked,key=lambda p:len(p[1]))
    tag=pydicom.dcmread(files[len(files)//2],stop_before_pixels=True)
    if (dest/'ct0.nii.gz').exists() and (dest/'ct_lung_input.nii.gz').exists():
        image=sitk.ReadImage(str(dest/'ct0.nii.gz'))
        crop=sitk.ReadImage(str(dest/'ct_lung_input.nii.gz'))
    else:
        reader=sitk.ImageSeriesReader();reader.SetFileNames(files)
        image=reader.Execute()
        assert .60<=image.GetSpacing()[2]<=.65,(case,image.GetSpacing())
        crop=crop_image(image)
        sitk.WriteImage(image,str(dest/'ct0.nii.gz'),True)
        sitk.WriteImage(crop,str(dest/'ct_lung_input.nii.gz'),True)
    kept=[]
    for f in sorted((OLD/'reference'/case/'labels').glob('*.nii.gz')):
        m=sitk.Cast(sitk.ReadImage(str(f))!=0,sitk.sitkUInt8)
        full=sitk.Resample(m,image,sitk.Transform(),sitk.sitkNearestNeighbor,0,sitk.sitkUInt8)
        roi=sitk.Resample(m,crop,sitk.Transform(),sitk.sitkNearestNeighbor,0,sitk.sitkUInt8)
        total=int(np.count_nonzero(sitk.GetArrayViewFromImage(full)))
        inside=int(np.count_nonzero(sitk.GetArrayViewFromImage(roi)))
        assert total>0,(case,f)
        kept.append(dict(label=f.name,reference_voxels=total,crop_voxels=inside,native_spacing_z=m.GetSpacing()[2]))
        link(f,DATA/'reference'/case/'labels'/f.name)
    meta=dict(case=case,groups=[{'ct':'ct_lung_input.nii.gz'}],thin_uid=str(uid),thin_spacing=list(image.GetSpacing()),
              slices=len(files),crop_size=list(crop.GetSize()),labels=kept,pet_status='no_pet')
    prior=json.loads((OLD/'images'/case/'manifest.json').read_text('utf8'))
    if 'petct' in prior:
        pfile=next((OLD/'dicom'/case/'pet').glob('*.dcm'))
        pet=pydicom.dcmread(pfile,stop_before_pixels=True,specific_tags=['FrameOfReferenceUID'])
        if getattr(tag,'FrameOfReferenceUID',None) and tag.FrameOfReferenceUID==getattr(pet,'FrameOfReferenceUID',None):
            meta['petct']=prior['petct'];meta['pet_status']='reused_pet_same_frame'
            link(OLD/'predictions/BAMF-PETCT'/f'{case}.nii.gz',DATA/'predictions/BAMF-PETCT'/f'{case}.nii.gz')
            link(OLD/'bamf_pet_folds'/case/'pet.nii.gz',DATA/'bamf_pet_folds'/case/'pet.nii.gz')
        else:
            meta['pet_status']='different_frame'
    temp=manifest.with_suffix('.tmp')
    temp.write_text(json.dumps(meta),'utf8');temp.replace(manifest)
    print(case,len(files),meta['pet_status'],crop.GetSize(),sum(row['crop_voxels'] for row in kept),sum(row['reference_voxels'] for row in kept),flush=True)
    return meta

if __name__=='__main__':
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    DATA.mkdir(exist_ok=True)
    (DATA/'bamf_ct_eval_folds.txt').write_text('0\n','utf8')
    names=[p.name for p in sorted(SRC.iterdir()) if p.is_dir()]
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        report=list(pool.map(prepare,names))
    (DATA/'staging_report.json').write_text(json.dumps(report,indent=2),'utf8')
    (DATA/'prep.finished').touch()

