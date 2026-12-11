"""CT instance resegmentation by a binary s-t cut in a physical crop; no manual seed at inference."""
import numpy as np
from scipy import ndimage as ndi
from scipy.special import expit
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_flow,breadth_first_order
from anatomy_v7 import array
from instance_v15 import main

def cut(hu,seed,spacing):
    signed=ndi.distance_transform_edt(seed,sampling=spacing)-ndi.distance_transform_edt(~seed,sampling=spacing)
    fg=hu[signed>=3]
    bg=hu[(signed<=-3)&(signed>=-12)]
    if min(len(fg),len(bg))<12:
        return seed
    def logdensity(values):
        # Smoothed HU histogram preserves multimodal surrounding tissue.
        h,_=np.histogram(np.clip(values,-1000,500),bins=40,range=(-1000,501))
        h=ndi.gaussian_filter1d(h.astype(float),1)+.5
        indices=np.clip(((np.clip(hu,-1000,500)+1000)*40/1501).astype(int),0,39)
        return np.log(h[indices]/h.sum())
    odds=(logdensity(fg)-logdensity(bg)).clip(-4,4)+signed/4
    prob=expit(odds)
    idx=np.arange(seed.size,dtype=np.int32).reshape(seed.shape)
    n=idx.size
    src,dst=n,n+1
    starts=[np.full(n,src),idx.ravel()]
    ends=[idx.ravel(),np.full(n,dst)]
    weights=[np.where(signed>9,10000,-100*np.log(np.clip(1-prob,1e-6,1))).ravel(),
             np.where(signed< -9,10000,-100*np.log(np.clip(prob,1e-6,1))).ravel()]
    for dim in range(3):
        s=[slice(None)]*3
        t=s.copy()
        s[dim]=slice(1,None);t[dim]=slice(None,-1)
        i,j=idx[tuple(s)].ravel(),idx[tuple(t)].ravel()
        delta=hu[tuple(s)]-hu[tuple(t)]
        w=(35*np.exp(-.5*(delta/100)**2)+1).ravel()
        starts.extend([i,j]);ends.extend([j,i]);weights.extend([w,w])
    graph=coo_matrix((np.concatenate(weights).astype(np.int32),(np.concatenate(starts),np.concatenate(ends))),shape=(n+2,n+2)).tocsr()
    res=graph-maximum_flow(graph,src,dst).flow
    res.eliminate_zeros()
    reached=breadth_first_order(res,src,directed=True,return_predecessors=False)
    selected=np.zeros(n,bool)
    selected[reached[reached<n]]=True
    return selected.reshape(seed.shape)

def plan(root,case,ref,grid):
    spacing=np.array(ref.GetSpacing()[::-1])
    frame=next((root/'bamf_ct_folds').glob(case+'_ct*')).name.split('_')[-1]
    ct=array(root/'images'/case/(frame+'.nii.gz'),ref)
    plans={}
    for i,b in enumerate(ndi.find_objects(grid),1):
        if not b or np.sum(grid[b]==i)*spacing.prod()<5000:
            continue
        box=tuple(slice(max(0,s.start-int(np.ceil(13/h))),min(n,s.stop+int(np.ceil(13/h)))) for s,h,n in zip(b,spacing,grid.shape))
        seed=grid[box]==i
        step=np.maximum(1,np.ceil(2/spacing)).astype(int)
        while np.prod(np.ceil(np.array(seed.shape)/step))>180000:
            step[np.argmin(spacing*step)]+=1
        sub=tuple(slice(None,None,int(h)) for h in step)
        seg=cut(ct[box][sub].astype(float),seed[sub],spacing*step)
        if np.array_equal(seg,seed[sub]):
            continue
        # Interpolate the correction only, preserving full-resolution detail outside changed cells.
        delta=seg.astype(float)-seed[sub]
        shift=ndi.affine_transform(delta,np.diag(1/step),output_shape=seed.shape,order=1,mode='nearest')
        result=(seed & (shift>-.5)) | ((~seed)&(shift>.5)&(grid[box]==0))
        if .5*seed.sum()<result.sum()<1.8*seed.sum():
            plans[i]=(box,result)
    return {},plans,[]

def transform(grid,coords,plans,edges,mode):
    out=grid.copy()
    for i,(box,result) in plans.items():
        local=out[box]
        local[(local==i)&~result]=0
        local[result&(local==0)]=i
    return out
if __name__=='__main__':
    main(('graphcut',),plan,transform)
