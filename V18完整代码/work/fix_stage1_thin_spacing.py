"""Restore missing inter-slice positions in the thin CT before inference."""
import json
import numpy as np
import SimpleITK as sitk
from stage1_thin_prep import DATA,SRC,OLD,crop_image
from pathlib import Path

case='PT24120202'
sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(3)
src=SRC/case/'CT'
f=DATA/'images'/case
ids=sitk.ImageSeriesReader.GetGDCMSeriesIDs(str(src))
files=max((sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(src),i) for i in ids),key=len)
reader=sitk.ImageSeriesReader()
reader.SetFileNames(files)
reader.MetaDataDictionaryArrayUpdateOn()
img=reader.Execute()
direction=np.asarray(img.GetDirection()).reshape(3,3)
normal=direction[:,2]
orig=np.asarray(img.GetOrigin())
positions=np.array([np.fromstring(reader.GetMetaData(i,'0020|0032'),sep='\\') for i in range(len(files))])
location=(positions-orig)@normal
step=float(np.median(np.diff(location)))
assert step>0 and np.all(np.diff(location)>0)
grid=np.arange(round(location[-1]/step)+1)*step
arr=sitk.GetArrayViewFromImage(img)
out=np.empty((len(grid),*arr.shape[1:]),dtype=arr.dtype)
for i,p in enumerate(grid):
    j=np.searchsorted(location,p)
    if j==0:out[i]=arr[0]
    elif j>=len(location):out[i]=arr[-1]
    else:
        t=(p-location[j-1])/(location[j]-location[j-1])
        out[i]=np.round((1-t)*arr[j-1]+t*arr[j]).astype(arr.dtype)
fixed=sitk.GetImageFromArray(out)
fixed.SetOrigin(img.GetOrigin());fixed.SetDirection(img.GetDirection())
fixed.SetSpacing((*img.GetSpacing()[:2],step))
crop=crop_image(fixed)
for key,v in [('ct0',fixed),('ct_lung_input',crop)]:
    p=f/(key+'.corrected.nii.gz')
    sitk.WriteImage(v,str(p),True)
    p.replace(f/(key+'.nii.gz'))
mp=f/'manifest.json'
m=json.loads(mp.read_text())
m['thin_spacing']=list(fixed.GetSpacing())
m['crop_size']=list(crop.GetSize())
m['uniform_slices']=len(grid)
m['inserted_slice_positions']=len(grid)-len(files)
m['max_slice_gap_mm']=float(np.diff(location).max())
for item in m['labels']:
    mask=sitk.Cast(sitk.ReadImage(str(DATA/'reference'/case/'labels'/item['label']))!=0,sitk.sitkUInt8)
    for name,target in [('reference_voxels',fixed),('crop_voxels',crop)]:
        z=sitk.Resample(mask,target,sitk.Transform(),sitk.sitkNearestNeighbor,0,sitk.sitkUInt8)
        item[name]=int(np.count_nonzero(sitk.GetArrayViewFromImage(z)))
tmp=mp.with_suffix('.tmp');tmp.write_text(json.dumps(m),'utf8');tmp.replace(mp)
print(case,len(files),len(grid),step,float(np.diff(location).max()),flush=True)
