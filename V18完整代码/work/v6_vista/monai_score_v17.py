"""Score an independent 3-D detector and fixed/nested ROI contour policies on native CT."""
import argparse,collections,itertools,json
from pathlib import Path
import numpy as np
import SimpleITK as sitk

from nodule_v17 import ST,OUT,arrays,write,baseline,PREV
from dual_v16 import match,stats
from select_rule import write_csv
from verify import evaluate

def pixels(ref,grid,low,high,scale,shape):
    center=np.array(ref.TransformPhysicalPointToContinuousIndex(tuple((low+high)/2)))[::-1]
    sp=np.array(ref.GetSpacing()[::-1])
    rad=np.maximum(.5*scale*(high-low)[::-1]/sp,.55)
    a=np.maximum(np.floor(center-rad).astype(int),0);b=np.minimum(np.ceil(center+rad).astype(int)+1,grid.shape)
    if np.any(a>=b):return np.array([],dtype=int)
    box=tuple(slice(l,h) for l,h in zip(a,b))
    coords=np.ogrid[tuple(slice(l,h) for l,h in zip(a,b))]
    dist=[((q-p)/r)**2 for q,p,r in zip(coords,center,rad)]
    mask=sum(dist)<=1 if shape=='ellipsoid' else np.maximum(np.maximum(*dist[:2]),dist[2])<=1
    p=np.argwhere(mask&(grid[box]==0))+a
    return np.ravel_multi_index(p.T,grid.shape)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--partial',action='store_true')
    p.add_argument('--source',default='monai')
    a=p.parse_args()
    dest=OUT/(a.source+('_eval_partial' if a.partial else '_eval'))
    dest.mkdir(exist_ok=True)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(3)
    raw=sorted((OUT/a.source).glob('*.json'))
    if not a.partial:assert len(raw)==12
    params=list(itertools.product((.01,.03,.06,.10,.18,.30,.5),(.8,1.,1.3),('ellipsoid','box'),(5,15,60)))
    params.insert(0,(1.1,1.,'ellipsoid',0))
    scored={};paths={};ceiling=[]
    for f in raw:
        case=f.stem
        base_path=OUT/'base'/f'{case}.nii.gz'
        if not base_path.exists():
            full=sitk.ReadImage(str(ST/'images'/case/'ct0.nii.gz'))
            c=json.loads((PREV/'cache'/f'{case}.json').read_text())
            write(base_path,baseline(case,full,c),full)
        ref=sitk.ReadImage(str(base_path))
        grid=sitk.GetArrayViewFromImage(ref)
        truth,union=arrays(case,ref)
        gt=[len(c) for _,c in truth]+[len(union)]
        truth_map=np.zeros(grid.size,'u1')
        for i,(_,c) in enumerate(truth):truth_map[c]|=1<<i
        def describe(pts):
            t=truth_map[pts]
            return [len(pts),*[int(np.count_nonzero(t&(1<<i))) for i in range(len(truth))],int(np.count_nonzero(t))]
        seq=[describe(np.flatnonzero(grid==i)) for i in np.unique(grid) if i]
        data=sorted(json.loads(f.read_text()),key=lambda x:-x['score'])
        bank={}
        peaks=np.zeros(len(truth))
        for scale,mode in sorted({(r[1],r[2]) for r in params}):
            pack=[]
            for i,row in enumerate(data):
                z=pixels(ref,grid,np.array(row['low']),np.array(row['high']),scale,mode)
                if len(z)<3:continue
                st=describe(z)
                pack.append((i,z,st))
                hits=np.asarray(st[1:-1])
                peaks=np.maximum(peaks,hits/(len(z)+np.asarray(gt[:-1])-hits))
            bank[scale,mode]=pack
        before=match(seq,gt)
        for i,(thr,scale,mode,cap) in enumerate(params):
            used=set();more=[];added=[]
            for j,z,st in bank[scale,mode]:
                if len(added)>=cap or data[j]['score']<thr:
                    break
                if any(int(v) in used for v in z):continue
                used.update(map(int,z));more.append(st);added.append(j)
            scored[case,i]=match(seq+more,gt)
            paths[case,i]=added
        ceiling.extend(dict(case=case,label=name,baseline=int(i in before['found']),best_iou=float(peaks[i]))
                       for i,(name,_) in enumerate(truth))
        print(case,len(data),flush=True)
    cases=[x.stem for x in raw]
    sweep=[dict(rule=str(p),cases=len(cases),**stats([scored[c,i] for c in cases])) for i,p in enumerate(params)]
    write_csv(dest/'sweep.csv',sweep)
    write_csv(dest/'ceiling.csv',ceiling)
    def choose(group,mode):
        def value(i):
            ms=[scored[c,i] for c in group]
            s=stats(ms)
            lost=sum(len(set(scored[c,0]['found'])-set(scored[c,i]['found'])) for c in group)
            if mode=='recall':return -lost,s['recall'],s['precision'],s['dice']
            return -lost,s['f1'],s['dice']
        return max(range(len(params)),key=value)
    rows=[];per=[];lesions=[]
    if a.partial:return
    for mode in ('balanced','recall'):
        fixed=choose(cases,mode)
        for held in (False,True):
            tag=mode+('_leave_out' if held else '')
            results=[]
            for case in cases:
                k=choose([c for c in cases if c!=case],mode) if held else fixed
                old_ref=sitk.ReadImage(str(OUT/'base'/f'{case}.nii.gz'))
                grid=sitk.GetArrayFromImage(old_ref)
                original=grid.copy()
                data=sorted(json.loads((OUT/a.source/f'{case}.json').read_text()),key=lambda x:-x['score'])
                for ident,j in enumerate(paths[case,k],8001):
                    pick=data[j]
                    z=pixels(old_ref,original,np.array(pick['low']),np.array(pick['high']),params[k][1],params[k][2])
                    grid.flat[z]=ident
                f=dest/tag/case/'instances.nii.gz'
                f.parent.mkdir(parents=True,exist_ok=True);write(f,grid,old_ref)
                image=sitk.ReadImage(str(f));truth,union=arrays(case,old_ref)
                e,d=evaluate(None,case,image,sitk.GetArrayViewFromImage(image),truth,union)
                assert all(e[x]==scored[case,k][x] for x in ('tp','fp','fn','hit','pred'))
                per.append(dict(variant=tag,rule=str(params[k]),**e));lesions.extend(dict(variant=tag,**x) for x in d);results.append(e)
            rows.append(dict(variant=tag,**stats(results)))
    write_csv(dest/'summary.csv',rows);write_csv(dest/'per_case.csv',per);write_csv(dest/'lesions.csv',lesions)

if __name__=='__main__':main()


