"""Merge nearby small instances if sampled CT along their closest bridge supports tissue."""
import itertools
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from anatomy_v7 import array
from instance_v15 import main

def plan(root,case,ref,grid):
    spacing=np.array(ref.GetSpacing()[::-1])
    frame=next((root/'bamf_ct_folds').glob(case+'_ct*')).name.split('_')[-1]
    ct=array(root/'images'/case/(frame+'.nii.gz'),ref)
    objects={}
    for i,box in enumerate(ndi.find_objects(grid),1):
        if not box:
            continue
        inside=grid[box]==i
        if inside.sum()*spacing.prod()>2000:
            continue
        points=np.argwhere(inside)+[s.start for s in box]
        objects[i]=(points,points*spacing,cKDTree(points*spacing),float(np.median(ct[tuple(points.T)])))
    edges=[]
    for i,j in itertools.combinations(objects,2):
        a,pa,tree,hu=objects[i]
        b,pb,_,hv=objects[j]
        if np.linalg.norm(np.maximum(0,np.maximum(pa.min(0)-pb.max(0),pb.min(0)-pa.max(0))))>6:
            continue
        distances,ind=tree.query(pb)
        k=distances.argmin()
        dist=float(distances[k])
        if dist>6:
            continue
        line=np.linspace(a[ind[k]],b[k],11)[1:-1].T
        bridge=float(np.percentile(ndi.map_coordinates(ct,line,order=1),20))
        edges.append((i,j,dist,bridge,hu,hv))
    return {},{},edges

def merge(grid,coords,votes,edges,mode):
    out=grid.copy()
    parents={}
    def parent(i):
        while i in parents:
            i=parents[i]
        return i
    cap=2 if mode=='close_pairs' else 6
    used=set()
    for i,j,dist,bridge,hu,hv in sorted(edges,key=lambda e:e[2]):
        if dist>cap or abs(hu-hv)>250 or bridge<max(-650,min(hu,hv)-200):
            continue
        if mode!='connected' and (i in used or j in used):
            continue
        x,y=parent(i),parent(j)
        if x!=y:
            parents[max(x,y)]=min(x,y)
            used.update((i,j))
    for i in parents:
        out[grid==i]=parent(i)
    return out

if __name__=='__main__':
    main(('close_pairs','supported_pairs','connected'),plan,merge)
