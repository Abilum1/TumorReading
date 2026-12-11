"""Patient-wise evaluation of component-guided instance merging and targeted voting."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from anatomy_v7 import array, pathology_truth
from acceptance_v11 import read, summary
from select_rule import write_csv
from verify import evaluate

MODELS=('Carles-CT','LungTumorMask','LesionTracer','GLOW-FDG')
MODES=('strict_merge','supported_merge','vote','joint')
def make_plans(root,case,ref,grid):
    objs=ndi.find_objects(grid)
    coords={}
    for i,box in enumerate(objs,1):
        if box:
            coords[i]=np.argwhere(grid[box]==i)+[s.start for s in box]
    spacing=np.asarray(ref.GetSpacing()[::-1])
    votes={}
    affinities={}
    for model in MODELS:
        files=list((root/'predictions'/model).glob(case+'*.nii.gz'))
        if len(files)!=1:
            raise ValueError((model,case,files))
        mask=array(files[0],ref,True)>0
        cc,n=ndi.label(mask,np.ones((3,3,3),bool))
        del mask
        boxes=ndi.find_objects(cc)
        component_sizes=np.bincount(cc.ravel())
        support={}
        for i,xyz in coords.items():
            counts=np.bincount(cc[tuple(xyz.T)],minlength=n+1)
            if n==0 or counts[1:].max()==0:
                continue
            k=1+np.argmax(counts[1:])
            hits=counts[k]
            if hits/len(xyz)>=.5:
                support[i]=k
            iou=hits/(component_sizes[k]+len(xyz)-hits)
            if len(xyz)*spacing.prod()>=5000 and iou>=.15 and .25<=component_sizes[k]/len(xyz)<=4:
                box=boxes[k-1]
                pts=np.argwhere(cc[box]==k)+[s.start for s in box]
                votes.setdefault(i,[]).append(np.ravel_multi_index(pts.T,grid.shape))
        for i,j in itertools.combinations(support,2):
            if support[i]==support[j]:
                affinities[i,j]=affinities.get((i,j),0)+1
        del cc
    edges=[]
    for (i,j),count in affinities.items():
        a,b=coords[i]*spacing,coords[j]*spacing
        gap=np.maximum(0,np.maximum(a.min(0)-b.max(0),b.min(0)-a.max(0)))
        if np.linalg.norm(gap)>6:
            continue
        dist=float(cKDTree(a).query(b,k=1)[0].min())
        if dist<=6:
            edges.append((i,j,count,dist))
    return coords,votes,edges

def apply(grid,coords,votes,edges,mode):
    out=grid.copy()
    if mode in ('vote','joint'):
        for i,components in votes.items():
            if len(components)<2:
                continue
            seed=np.ravel_multi_index(coords[i].T,grid.shape)
            idx,counts=np.unique(np.concatenate([seed,*components]),return_counts=True)
            selected=idx[counts>(len(components)+1)/2]
            selected=selected[((grid.flat[selected]==0)|(grid.flat[selected]==i))&
                              ((out.flat[selected]==0)|(out.flat[selected]==i))]
            if .5*len(seed)<=len(selected)<=2*len(seed):
                out.flat[seed]=0
                out.flat[selected]=i
    if mode!='vote':
        # No transitive chains. Prefer stronger votes and closer partners.
        used=set()
        for i,j,count,distance in sorted(edges,key=lambda e:(-e[2],e[3])):
            if i in used or j in used:
                continue
            strict=mode=='strict_merge'
            if count<(2 if strict else 1) or distance>(3 if strict else 6):
                continue
            out[out==j]=i
            used.update((i,j))
    return out

def main(modes=MODES, planner=make_plans, transform=apply):
    p=argparse.ArgumentParser()
    for key in ('root','original','out'):
        p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args()
    base=a.root/'bamf_v13_targeted/all_targeted_development'
    a.out.mkdir(parents=True,exist_ok=True)
    baseline=read(base/'per_case.csv')
    lesions=read(base/'lesions.csv')
    report={m:([],[]) for m in modes}
    audit=[]
    for row in baseline:
        name=row['case']
        src=base/'masks'/name/'instances.nii.gz'
        ref=sitk.ReadImage(str(src))
        grid=sitk.GetArrayViewFromImage(ref)
        coords,votes,edges=planner(a.root,name,ref,grid)
        truth=None
        for m in modes:
            out=transform(grid,coords,votes,edges,m)
            path=src
            n=int(np.count_nonzero(out!=grid))
            if n:
                path=a.out/m/'masks'/name/'instances.nii.gz'
                path.parent.mkdir(parents=True,exist_ok=True)
                img=sitk.GetImageFromArray(out)
                img.CopyInformation(ref)
                sitk.WriteImage(img,str(path),True)
                disk=sitk.ReadImage(str(path))
                assert disk.IsSameImageGeometryAs(ref) and np.array_equal(out,sitk.GetArrayViewFromImage(disk))
                if truth is None:
                    truth,union=pathology_truth(a.root,a.original,name,ref)
                stat,det=evaluate(a.root,name,disk,out,truth,union)
            else:
                stat=row
                det=[r for r in lesions if r['case']==name]
            report[m][0].append(stat)
            report[m][1].extend(det)
            audit.append(dict(case=name,mode=m,changed=n,mask=str(path),edges=json.dumps(edges),supported_instances=str(list(votes))))
        print(name,[(m,report[m][0][-1]['tp'],report[m][0][-1]['fp']) for m in modes],flush=True)
    found={(r['case'],r['label']) for r in lesions if r['candidate']}
    results=[]
    for m,(rows,det) in report.items():
        d=a.out/m
        d.mkdir(exist_ok=True)
        write_csv(d/'per_case.csv',rows)
        write_csv(d/'lesions.csv',det)
        results.append(dict(mode=m,**summary(d/'per_case.csv',d/'lesions.csv',found)))
    write_csv(a.out/'summary.csv',results)
    write_csv(a.out/'manifest.csv',audit)
if __name__=='__main__':
    main()

