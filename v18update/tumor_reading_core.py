"""Frozen candidate geometry and anatomy rules. This module never loads reference annotations."""


import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi
from scipy.spatial import cKDTree


CONNECT = np.ones((3, 3, 3), dtype=bool)
STRUCTURES = {1: "airway_lumen", 2: "airway_wall", 3: "artery", 4: "vein"}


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


def local_bounds(points,spacing,shape,radius):
    margin=np.ceil(radius/spacing).astype(int)
    low=np.maximum(points.min(0)-margin,0)
    high=np.minimum(points.max(0)+margin+1,shape)
    return low,tuple(slice(a,b) for a,b in zip(low,high))


def axis_stats(path,seed):
    if len(path)<8 or len(seed)<1:
        return 0.,0.
    eigen,vectors=np.linalg.eigh(np.cov(path,rowvar=False))
    elongation=float(np.sqrt(eigen[-1]/max(eigen[-2],.05)))
    main=vectors[:,-1]
    full=path@main; core=seed@main
    bilateral=float(min(core.min()-full.min(),full.max()-core.max()))
    return elongation,max(bilateral,0.)


def plane_evidence(component,core,hu,spacing,anatomy_id):
    anchor=np.argwhere(component&core)
    if not len(anchor):return [0.,0.,0.]
    center=anchor[np.argmin(np.linalg.norm((anchor-anchor.mean(0))*spacing,axis=1))]
    eligible=hu < -500 if anatomy_id==1 else hu > -400
    evidence=[]
    for axis in range(3):
        remain=[d for d in range(3) if d!=axis]
        cut=[slice(None)]*3;cut[axis]=int(center[axis]);cut=tuple(cut)
        on_plane=component[cut]; core_plane=core[cut]; seed=on_plane&core_plane
        if not seed.any():
            evidence.append(0.);continue
        binary=eligible[cut]
        regions,_=ndi.label(binary,np.ones((3,3),bool))
        codes,counts=np.unique(regions[seed & binary],return_counts=True)
        if not len(codes):
            evidence.append(0.);continue
        support=on_plane & (regions==codes[counts.argmax()]); pix=np.asarray(spacing)[remain]
        elongation,extension=axis_stats(np.argwhere(support)*pix,np.argwhere(core_plane)*pix)
        evidence.append(extension if elongation>=1.4 else 0.)
    return evidence


def anatomical_evidence(hu,seg,core,spacing):
    structure=[]
    for code,name in STRUCTURES.items():
        foreground=(seg==code) if code not in (1,2) else np.isin(seg,[1,2])
        direct=float(np.mean(seg[core]==code))
        cc,n=ndi.label(foreground,CONNECT)
        hist=np.bincount(cc[core],minlength=n+1);hist[0]=0
        if not hist.any():
            structure.append(dict(name=name,overlap=direct,touch=0.,extension=0.,elongation=0.,views=[0.,0.,0.]));continue
        connected=cc==hist.argmax()
        anchor=connected&core
        axis=axis_stats(np.argwhere(connected)*spacing,np.argwhere(core)*spacing)
        views=plane_evidence(connected,core,hu,spacing,code)
        structure.append(dict(name=name,overlap=direct,touch=float(anchor.sum()/core.sum()),
                              extension=axis[1],elongation=axis[0],views=views))
    return structure


def neighbors(grid, hu, core, points, spacing, sizes, ident):
    all_ids = np.unique(grid)
    observations = []
    md = float(np.median(hu[core]))
    for other in all_ids:
        if not other or other == ident:
            continue
        target = grid == other
        distance = ndi.distance_transform_edt(~target,sampling=spacing)
        dist = distance[tuple(points.T)]
        if dist.min() > 6:
            continue
        measurements = dict(id=int(other),distance=float(dist.min()),near2=float((dist<=2).mean()),
                            near3=float((dist<=3).mean()),ratio=float(core.sum()/sizes[other]),
                            hu_delta=abs(md-float(np.median(hu[target]))))
        observations.append(measurements)
    return sorted(observations,key=lambda x:(x['distance'],-x['near2'],x['id']))


def extract(ref,grid,hu,anatomy):
    spacing = np.asarray(ref.GetSpacing()[::-1])
    sizes = np.bincount(grid.ravel())
    output = {}
    for ident,box in enumerate(ndi.find_objects(grid),1):
        if box is None:
            continue
        pts = np.argwhere(grid[box]==ident)+np.array([s.start for s in box])
        low,sl = local_bounds(pts,spacing,grid.shape,12)
        core = grid[sl]==ident
        related = neighbors(grid[sl],hu[sl],core,pts-low,spacing,sizes,ident)
        evidence = anatomical_evidence(hu[sl],anatomy[sl],core,spacing)
        main = max(evidence,key=lambda a:(a['touch'],a['extension']))
        center = pts[np.argmin(np.linalg.norm((pts-np.median(pts,axis=0))*spacing,axis=1))]
        output[ident] = dict(core_voxels=len(pts),volume_mm3=float(len(pts)*spacing.prod()),
            components=ndi.label(grid[box]==ident,np.ones((3,3,3),bool))[1],
            center=center.tolist(),hu=[float(x) for x in np.quantile(hu[sl][core],[.1,.5,.9])],
            structure=main,anatomy=evidence,neighbors=related)
    return output


def anatomical_gate(r,config):
    touch,extension,multiplane = config
    return any(a['touch']>=touch and a['extension']>=extension and a['elongation']>=1.6
               and sum(x>=2.0 for x in a['views'])>=multiplane for a in r['anatomy'])


def strong_vessel_gate(r):
    return any(a['name'] in ('artery','vein') and a['touch']>=.70 and a['extension']>=12
               and max(a['views'])>=3 and a['elongation']>=1.25 for a in r['anatomy'])


def anatomy_exclusions(rows, rule, include_strong_vessels):
    return {
        ident: 0 for ident, record in rows.items()
        if anatomical_gate(record, rule)
        or (include_strong_vessels and strong_vessel_gate(record))
    }


def fragment_assignments(rows, excluded, rule):
    gap, contact, ratio, hu = rule
    proposed = {}
    for ident, record in rows.items():
        if ident in excluded:
            continue
        owners = [
            other for other in record['neighbors']
            if other['id'] not in excluded and other['distance'] <= gap
            and other['near3'] >= contact and other['ratio'] <= ratio and other['hu_delta'] <= hu
        ]
        if len(owners) == 1:
            proposed[ident] = owners[0]['id']
    return {child: owner for child, owner in proposed.items() if owner not in proposed}


def enclosure_fraction(grid,child,owner):
    points = np.argwhere(grid==child)
    box = tuple(slice(max(0,int(lo)-18),min(n,int(hi)+19))
                for lo,hi,n in zip(points.min(0),points.max(0),grid.shape))
    local = grid[box]
    parent = local==owner
    seed = local==child
    sides = np.zeros(len(points),dtype=np.uint8)
    for axis in range(3):
        left = np.maximum.accumulate(parent,axis=axis)
        right = np.flip(np.maximum.accumulate(np.flip(parent,axis=axis),axis=axis),axis=axis)
        sides += (left & right)[seed]
    return float(np.mean(sides>=2))


def protected_actions(grid,features):
    proposals = anatomy_exclusions(features, (.55, 4., 2), include_strong_vessels=True)
    proposals.update(fragment_assignments(features, proposals, (2., .40, .30, 180.)))
    allowed, audit = {}, []
    for child, owner in proposals.items():
        components = features[child]['components']
        enclosure = enclosure_fraction(grid,child,owner) if owner else None
        keep = components==1 and (not owner or enclosure>=.60)
        if keep:
            allowed[child] = owner
        audit.append(dict(instance=child,owner=owner,components=components,enclosure_fraction=enclosure,
                          approved=keep))
    return allowed,audit


def eligible(r,min_score,min_partner,min_lung,anatomy,short_rank,allow_heat,gate):
    if r['family']!='alternate' or r['contour']!='box' or r['rank']>short_rank:
        return False
    x=r['x']
    evidence=r['support'][0]
    if allow_heat and r['support'][2]>=.40:
        evidence=max(evidence,r['support'][2]/18)
    if gate=='weak_stable' or gate.startswith('reopen_'):
        if r['raw']<2.5*r['support'][0] or r['support'][0]>.15 or x[7]>-.50:
            return False
    if gate.startswith('reopen_') and r['raw']>float(gate.split('_')[1]):
        return False
    if gate=='tiny_heatmap':
        if not (max(np.expm1(x[2:5]))<=5.5 and r['support'][2]>=.45 and x[7]<=-.50):
            return False
    return (r['raw']>=min_score and evidence>=min_partner and x[9]>=min_lung
            and x[10]>=.8 and max(x[11],x[12])<anatomy and x[8]<.58)


NODULE_RULE = (.02, .025, .75, .35, 20, True, 'reopen_0.18')


def aligned(path, reference, nearest=False):
    img=sitk.ReadImage(str(path))
    if not img.IsSameImageGeometryAs(reference):
        img=sitk.Resample(img,reference,sitk.Transform(),
            sitk.sitkNearestNeighbor if nearest else sitk.sitkLinear,0,
            img.GetPixelID() if nearest else sitk.sitkFloat32)
    return sitk.GetArrayFromImage(img)


def boxes(path,radius5=False):
    rows=json.loads(Path(path).read_text(encoding='utf-8'))
    if radius5:
        rows=[r for r in rows if abs((r['high'][0]-r['low'][0])/2-5)<.01][:230]
    return [(np.asarray(r['low']),np.asarray(r['high']),r['score']) for r in rows]


def support_at(center,size,data,tree):
    if tree is None:
        return 0.
    ids=tree.query_ball_point(center,max(4.,min(12.,size*.35)))
    return max((data[i][2] for i in ids),default=0.)


def apply_nodule(ref,grid,hu,anatomy,lung,standard,alternate,heatmap):
    regular=boxes(standard)
    thermal=boxes(heatmap,radius5=True)
    branch_trees=[cKDTree([(a+b)/2 for a,b,_ in src]) if src else None for src in (regular,thermal)]
    wider=ndi.binary_dilation(lung,iterations=6).ravel()
    candidates=[]
    for rank,(lo,hi,raw) in enumerate(boxes(alternate)[:20],1):
        center=(lo+hi)/2
        size=float(max(hi-lo))
        old,heat=[support_at(center,size,src,tree) for src,tree in zip((regular,thermal),branch_trees)]
        ids=pixels(ref,grid,lo,hi,1.2,'ellipsoid')
        if len(ids)<4 or wider[ids].mean()<.45:
            continue
        q=np.quantile(hu.ravel()[ids].clip(-1000,450),(.1,.5,.9))/500
        x=[0]*13
        x[6:9]=q
        x[9:13]=[lung.ravel()[ids].mean(),wider[ids].mean(),
                  np.isin(anatomy.ravel()[ids],(1,2)).mean(),np.isin(anatomy.ravel()[ids],(3,4)).mean()]
        record=dict(family='alternate',contour='box',rank=rank,raw=raw,support=(old,0.,heat,0.),x=x)
        if eligible(record,*NODULE_RULE):
            candidates.append((raw*.7+old*.3,rank,center,ids))
    result=grid.copy()
    taken=[]
    log=[]
    label=max(17000,int(grid.max())+1)
    for _,rank,center,ids in sorted(candidates,key=lambda c:-c[0]):
        if len(taken)==2:
            break
        if result.ravel()[ids].any() or any(np.linalg.norm(center-c)<5 for c in taken):
            continue
        if label>np.iinfo(grid.dtype).max:
            raise ValueError('Instance label type has insufficient capacity')
        result.ravel()[ids]=label
        log.append(dict(instance=label,alternate_rank=rank,voxels=len(ids),center_lps=center.tolist()))
        label+=1
        taken.append(center)
    return result,log


def apply_tumor(ref,grid,hu,anatomy):
    features=extract(ref,grid,hu,anatomy)
    changes,audit=protected_actions(grid,features)
    lookup=np.arange(int(grid.max())+1,dtype=grid.dtype)
    for child,owner in changes.items():
        lookup[child]=owner
    return lookup[grid],audit
