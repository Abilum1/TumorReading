"""Light 2.5-D heatmap learning using native axial slices, with patient-held-out fit."""
import json
import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi
import torch
from torch import nn
from nodule_v17 import ST,OUT,arrays
from dual_v16 import mapped

class Detector(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer=nn.Sequential(nn.Conv2d(3,12,5,padding=2),nn.GroupNorm(3,12),nn.SiLU(),
            nn.Conv2d(12,16,3,padding=2,dilation=2),nn.GroupNorm(4,16),nn.SiLU(),
            nn.Conv2d(16,16,3,padding=3,dilation=3),nn.GroupNorm(4,16),nn.SiLU(),nn.Conv2d(16,1,1))
    def forward(self,x):return self.layer(x)[:,0]

def prepare(case):
    ref=sitk.ReadImage(str(ST/'images'/case/'ct_lung_input.nii.gz'))
    dz,dy,dx=ref.GetSpacing()[::-1]
    strides=(max(1,int(round(2.4/dz))),max(1,int(round(1.7/dy))),max(1,int(round(1.7/dx))))
    zslice,yslice,xslice=(slice(None,None,i) for i in strides)
    ct=sitk.GetArrayFromImage(ref)
    target=np.zeros_like(ct,dtype='u1')
    for f in sorted((ST/'reference'/case/'labels').glob('*.nii.gz')):
        pts=np.argwhere(mapped(f,ref)>0)
        if not len(pts):continue
        p=np.median(pts,axis=0).round().astype(int)
        grows=np.maximum(1,np.ceil(np.asarray(strides)*.7).astype(int))
        lo=np.maximum(p-grows,0);hi=np.minimum(p+grows+1,ct.shape)
        target[tuple(slice(a,b) for a,b in zip(lo,hi))]=1
    roi=mapped(ST/'bamf_ct_folds'/f'{case}_ct0/nsclc_0.nii.gz',ref)>0
    roi=ni_roi(roi[zslice,yslice,xslice],np.array([dz,dy,dx])*strides)
    ct=(ct[zslice,yslice,xslice].astype('f').clip(-1000,250)+1000)/1250
    shape=ct.shape
    delta=max(1,int(round(4/(dz*strides[0]))))
    centers=np.arange(ct.shape[0])
    xx=np.stack([ct[np.clip(centers+k*delta,0,ct.shape[0]-1)] for k in (-1,0,1)],axis=1)
    yy=target[zslice,yslice,xslice]
    return ref,np.array(strides),xx,yy,roi
def ni_roi(region,sp):
    return ndi.distance_transform_edt(~region,sampling=sp)<=10
def sample(image, truth, lung, rng):
    ps=np.argwhere(truth)
    ns=np.argwhere(lung&(image[:,1]>.04)&(image[:,1]<.72)&(truth==0))
    if not len(ns):ns=np.argwhere(truth==0)
    out=[];lbl=[]
    for set_,count in ((ps,32),(ns,40)):
        if not len(set_):continue
        coords=set_[rng.choice(len(set_),count,replace=len(set_)<count)]
        for z,y,x in coords:
            y=np.clip(y+rng.integers(-6,7),16,image.shape[-2]-16)
            x=np.clip(x+rng.integers(-6,7),16,image.shape[-1]-16)
            xx=image[z,:,y-16:y+16,x-16:x+16].copy()
            yy=truth[z,y-16:y+16,x-16:x+16].copy()
            if rng.random()<.5:xx=xx[:,:,::-1].copy();yy=yy[:,::-1].copy()
            out.append(xx);lbl.append(yy)
    return np.array(out),np.array(lbl)
def main():
    torch.manual_seed(504)
    torch.set_num_threads(3)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(3)
    folder=OUT/'heatmap';folder.mkdir(exist_ok=True)
    train={}
    for d in sorted((ST/'reference').iterdir()):
        case=d.name
        _,_,x,y,roi=prepare(case)
        train[case]=sample(x,y,roi,np.random.default_rng(81))
        print('sampled',case,flush=True)
    for held in train:
        model=Detector()
        optimizer=torch.optim.AdamW(model.parameters(),lr=.002)
        x=np.concatenate([v[0] for k,v in train.items() if k!=held])
        y=np.concatenate([v[1] for k,v in train.items() if k!=held])
        rng=np.random.default_rng(187)
        for step in range(115):
            ii=rng.choice(len(x),12,replace=False)
            pred=model(torch.from_numpy(x[ii]))
            tar=torch.from_numpy(y[ii].astype('f'))
            err=nn.functional.binary_cross_entropy_with_logits(pred,tar,reduction='none')
            loss=torch.mean(err*(1+24*tar)*(torch.where(tar>0,1-pred.sigmoid(),pred.sigmoid()).square()+.04))
            optimizer.zero_grad();loss.backward();optimizer.step()
        ref,st,x,_,roi=prepare(held)
        model.eval(); probs=[]
        with torch.inference_mode():
            for z in range(0,len(x),8):
                probs.append(model(torch.from_numpy(x[z:z+8])).sigmoid().numpy())
        prob=np.concatenate(probs)
        sel=roi&(ndi.maximum_filter(prob,size=(3,7,7))==prob)&(prob>.01)
        points=np.argwhere(sel)
        values=prob[tuple(points.T)]
        rows=[]
        for i in np.argsort(values)[-350:][::-1]:
            z=points[i]*st
            pos=np.array(ref.TransformIndexToPhysicalPoint(tuple(int(v) for v in z[::-1])))
            for r in (3.,5.,7.):
                rad=np.array([r,r,max(r,ref.GetSpacing()[2]/1.7)])
                rows.append(dict(low=(pos-rad).tolist(),high=(pos+rad).tolist(),score=float(values[i])))
        (folder/f'{held}.json').write_text(json.dumps(rows))
        print('held',held,len(rows),flush=True)
if __name__=='__main__':main()
