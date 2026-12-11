"""Stage-1 nodule candidate generation on native CT, with patient-held-out scoring."""
import json,sys
from pathlib import Path
import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from dual_v16 import ST,SRC,mapped
from dual_v16_replay import read,refine
from select_rule import write_csv

OUT=SRC/'stage1_v17'
PREV=SRC/'dual_cohort_v16_extended'
RADII=(2.0,3.2,4.5,6.5,9.5,14.)

def write(path,grid,ref):
    img=sitk.GetImageFromArray(grid)
    img.CopyInformation(ref)
    sitk.WriteImage(img,str(path),True)

def baseline(case,ref,c):
    grid=mapped(c['seed'],ref).astype('u2',copy=False)
    rows=read(PREV/'per_case.csv')
    selected=next(r for r in rows if r['case']==case and r['variant']=='protect_tumor')
    if selected['added']:
        with np.load(PREV/'cache'/f'{case}.npz') as additions:
            for i,k in enumerate(selected['added'].split('|'),5001):
                grid.flat[additions[k]]=i
    sp=np.asarray(ref.GetSpacing()[::-1])
    return refine(grid,sp,2 if sp[0]>=3 else 0)

def arrays(case,ref):
    truth=[(f.name.removesuffix('.nii.gz'),np.flatnonzero(mapped(f,ref))) for f in sorted((ST/'reference'/case/'labels').glob('*.nii.gz'))]
    return truth,np.unique(np.concatenate([c for _,c in truth]))

def maxima(response,region,threshold,budget):
    keep=(ndi.maximum_filter(response,size=(1,5,5))==response)&region&(response>threshold)
    coords=np.argwhere(keep)
    values=response[tuple(coords.T)]
    return coords[np.argsort(values)[-budget:]], sorted(values)[-budget:]

def propose(hu,near,sp):
    region=near<=12
    dims=tuple(np.maximum(0.35,np.array([.4,1.,1.])/sp))
    base=ndi.gaussian_filter(hu,dims)
    responses=[];peaks=[]
    # Axial blob responses stay on the acquired slice grid.
    for r in (1.5,2.5,4.,6.,9.):
        sig=np.array([0,r,r])/sp
        n=ndi.gaussian_filter(base,sig)
        far=ndi.gaussian_filter(base,1.8*sig)
        response=n-far
        responses.append(response)
        for gate,budget in ((region,170), (region&(n< -600)&(n> -940),200), (region&(n< -770)&(n> -950),170)):
            for p,v in zip(*maxima(response,gate,5,budget)):
                peaks.append((tuple(p),float(v),r))
    # Cross-slice evidence uses spacing-aware Gaussian filtering.
    for r in (2.5,5.5):
        sig=r/sp
        response=ndi.gaussian_filter(hu,sig)-ndi.gaussian_filter(hu,1.9*sig)
        responses.append(response)
        for p,v in zip(*maxima(response,region,10,220)):
            peaks.append((tuple(p),float(v),r))
    unique={}
    for pos,v,r in peaks:
        if pos not in unique or v>unique[pos][0]:
            unique[pos]=(v,r)
    return responses,unique

def features(hu,pet,near,sp,pos,res,v,r):
    x=[sp[0],v,r,near[tuple(pos)],pet[tuple(pos)],*[q[tuple(pos)] for q in res]]
    for dim in range(3):
        orth=[i for i in range(3) if i!=dim]
        for radius in (3,7):
            q=np.broadcast_to(pos[:,None,None],(3,9,9)).astype(float).copy()
            q[orth[0]]+=np.linspace(-radius,radius,9)[:,None]/sp[orth[0]]
            q[orth[1]]+=np.linspace(-radius,radius,9)[None,:]/sp[orth[1]]
            pl=ndi.map_coordinates(hu,q,order=1,mode='nearest')
            center=pl[3:6,3:6]
            ann=pl.copy();ann[2:7,2:7]=np.nan
            x.extend([np.mean(center),np.std(center),np.nanmean(ann),np.nanstd(ann),
                      np.abs(np.diff(pl,axis=0)).mean(),np.abs(np.diff(pl,axis=1)).mean()])
    return x

def generate(case,full,ctref,grid,truth,union):
    starts=np.rint(full.TransformPhysicalPointToContinuousIndex(ctref.GetOrigin())).astype(int)[::-1]
    sp=np.array(full.GetSpacing()[::-1])
    hu=sitk.GetArrayFromImage(ctref).astype('f').clip(-1000,500)
    roi=tuple(slice(int(x),int(x)+n) for x,n in zip(starts,hu.shape))
    local=grid[roi]
    fold=ST/'bamf_ct_folds'/f'{case}_ct0'
    lungs=mapped(fold/'nsclc_0.nii.gz',ctref)>0
    near=ndi.distance_transform_edt(~lungs,sampling=sp).astype('f')
    res,peaks=propose(hu,near,sp)
    path=ST/'bamf_pet_folds'/case/'pet.nii.gz'
    if path.exists():
        pet=sitk.GetArrayFromImage(sitk.Resample(sitk.ReadImage(str(path)),ctref,sitk.Transform(),sitk.sitkLinear,0,sitk.sitkFloat32))
        pet=np.clip(pet/max(1,np.percentile(pet[pet>0],90) if np.any(pet>0) else 1),0,8)
    else:
        pet=np.zeros(hu.shape,'f')
    labels=np.zeros(grid.size,'u1')
    for j,(_,idx) in enumerate(truth): labels[idx]|=1<<j
    gt_sizes=np.array([len(t) for _,t in truth])
    data=[]
    packs={}
    for pos,(value,r) in peaks.items():
        if local[pos]>0:
            continue
        pos=np.array(pos)
        x=features(hu,pet,near,sp,pos,res,value,r)
        for j,rad in enumerate(RADII):
            pad=np.ceil(rad/sp).astype(int)
            low=np.maximum(pos-pad,0); high=np.minimum(pos+pad+1,hu.shape)
            box=tuple(slice(a,b) for a,b in zip(low,high))
            axes=np.ogrid[tuple(slice(a-p,b-p) for a,b,p in zip(low,high,pos))]
            ball=sum((a*s)**2 for a,s in zip(axes,sp))<=rad**2
            region=ball&(local[box]==0)
            if region.sum()<4 or region.sum()<.48*ball.sum():
                continue
            # A physical ball and a CT-constrained alternative cover different contour appearances.
            hu_roi=hu[box]
            for mode in (0,1):
                mask=region
                if mode:
                    robust=max(-650,float(hu[tuple(pos)])-260)
                    cc,n=ndi.label(region&(hu_roi>=robust))
                    k=cc[tuple(pos-low)]
                    if not k:continue
                    mask=cc==k
                    if mask.sum()<4 or mask.sum()==region.sum():continue
                ijk=np.argwhere(mask)+low+starts
                coords=np.ravel_multi_index(ijk.T,grid.shape)
                # Count overlap without scanning complete reference masks.
                found=labels[coords]
                hits=[int(np.count_nonzero(found & (1<<j))) for j in range(len(truth))]
                size=len(coords)
                scores=np.array(hits)/(size+gt_sizes-hits)
                key=len(data)
                packs[str(key)]=coords
                data.append(dict(key=key,xyz=(pos+starts).tolist(),x=[*map(float,x),rad,float(mode),
                     float(np.mean(hu_roi[mask])),float(np.std(hu_roi[mask])),float(np.log1p(size*sp.prod()))],
                     n=size,hit=hits,m=float(scores.max())))
    # Large per-candidate masks are compressed separately from features.
    np.savez_compressed(OUT/'dense_cache'/f'{case}.npz',**packs)
    (OUT/'dense_cache'/f'{case}.json').write_text(json.dumps(data,separators=(',',':')))
    return data

def main():
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(3)
    for folder in (OUT/'dense_cache',OUT/'base'):folder.mkdir(parents=True,exist_ok=True)
    for folder in sorted((ST/'reference').iterdir()):
        case=folder.name
        if (OUT/'dense_cache'/f'{case}.json').exists():continue
        ct=ST/'images'/case
        full=sitk.ReadImage(str(ct/'ct0.nii.gz'))
        roi=sitk.ReadImage(str(ct/'ct_lung_input.nii.gz'))
        c=json.loads((PREV/'cache'/f'{case}.json').read_text())
        grid=baseline(case,full,c)
        write(OUT/'base'/f'{case}.nii.gz',grid,full)
        truth,union=arrays(case,full)
        entries=generate(case,full,roi,grid,truth,union)
        print(case,len(entries),sum(q['m']>=.10 for q in entries),flush=True)
if __name__=='__main__':main()

