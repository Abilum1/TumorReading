"""Score thin-layer input and the old outputs on the same destination grid."""
import argparse,collections,csv,json,sys
from pathlib import Path
import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi

sys.path.insert(0,str(Path(__file__).parent/'v6_vista'))
from anatomy_v7 import array
from dual_v16 import stats,votes
from local_edge_v14 import refine
from select_rule import write_csv
from stage1_v15_eval import write
from verify import evaluate

R=Path('E:/017graduate/TumorReading')
D=R/'stage1_thin_retest'
OLD=R/'dual_cohort_v18'

def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def select_components(mask):
    labels,n=ndi.label(mask,np.ones((3,3,3),bool))
    for i,box in enumerate(ndi.find_objects(labels),1):
        if box is None:continue
        pos=np.argwhere(labels[box]==i)+[s.start for s in box]
        yield np.ravel_multi_index(pos.T,mask.shape),pos
def projections(img,ref):
    return sitk.Resample(img,ref,sitk.Transform(),sitk.sitkNearestNeighbor,0,img.GetPixelID())

def apply_frozen(case,ref,grid,ct,add_cln):
    sp=np.asarray(ref.GetSpacing()[::-1])
    folder=D/'bamf_ct_folds'/f'{case}_ct0'
    lung=array(folder/'nsclc_0.nii.gz',ref,True)>0
    out=grid.copy().astype('u2')
    new_id=max(8000,int(out.max()))
    changes=[]
    if add_cln:
        cln=D/'predictions/CLN'/f'{case}_ct0.nii.gz'
        if not cln.exists():raise ValueError(f'CLN missing: {case}')
        for z,pos in select_components(array(cln,ref,True)>0):
            eq=np.cbrt(6*len(z)*sp.prod()/np.pi)
            if not 35<=eq<=150 or np.mean(out.ravel()[z]>0)>.12:continue
            margin=np.ceil(8/sp).astype(int)+1
            a=np.maximum(pos.min(0)-margin,0)
            b=np.minimum(pos.max(0)+margin+1,lung.shape)
            box=tuple(slice(x,y) for x,y in zip(a,b))
            if not lung[box].any():continue
            dist=ndi.distance_transform_edt(~lung[box],sampling=sp)[tuple((pos-a).T)]
            if np.mean(dist<=8)<.5:continue
            new_id+=1
            out.flat[z[out.ravel()[z]==0]]=new_id
            changes.append(('CLN',new_id))
    folds=sorted(folder.glob('nodules_*.nii.gz'))
    if len(folds)!=5:raise ValueError((case,len(folds)))
    count=votes(folds,ref,1)
    for z,pos in select_components(count>=3):
        if len(z)<3 or lung.ravel()[z].mean()<.9 or np.mean(out.ravel()[z]>0)>.15:continue
        new_id+=1
        out.flat[z[out.ravel()[z]==0]]=new_id
        changes.append(('CT_consensus',new_id))
    pre=out
    final,edits=refine(pre,ct,sp)
    return pre,final,changes,edits

def summarize(rows,details):
    output=[]
    for mode in sorted({r['mode'] for r in rows}):
        rr=[r for r in rows if r['mode']==mode]
        ds=[r for r in details if r['mode']==mode and r['candidate']]
        dg=[abs(r['diameter_relative_error']) for r in ds]
        vm=[abs(r['volume_relative_error']) for r in ds]
        output.append(dict(mode=mode,cases=len(rr),**stats(rr),
          fp_per_case=sum(x['fp'] for x in rr)/len(rr),cases_fp_lt20=sum(x['fp_ratio'] is not None and x['fp_ratio']<.2 for x in rr),
          diameter_ok=sum(x<=.05 for x in dg),diameter_median=float(np.median(dg)) if dg else '',
          volume_ok=sum(x<=.1 for x in vm),volume_median=float(np.median(vm)) if vm else ''))
    return output

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--projection-only',action='store_true')
    p.add_argument('--without-cln',action='store_true')
    args=p.parse_args()
    dest=D/('projection_audit' if args.projection_only else 'without_cln' if args.without_cln else 'results')
    dest.mkdir(exist_ok=True)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(3)
    prior={r['case']:r['mask'] for r in read(OLD/'contour/manifest.csv') if r['cohort']=='nodule'}
    rows=[];details=[];checks=[]
    for case in sorted(prior):
        imgfolder=D/'images'/case
        meta_path=imgfolder/'manifest.json'
        if not meta_path.exists():continue
        meta=json.loads(meta_path.read_text('utf8'))
        true_ref=sitk.ReadImage(str(imgfolder/'ct0.nii.gz'))
        truth=[(p.name.removesuffix('.nii.gz'),np.flatnonzero(array(p,true_ref,True))) for p in sorted((D/'reference'/case/'labels').glob('*.nii.gz'))]
        assert all(len(v) for _,v in truth)
        union=np.unique(np.concatenate([v for _,v in truth]))
        def score(mode,image):
            img=projections(image,true_ref)
            rr,dd=evaluate(None,case,img,sitk.GetArrayViewFromImage(img),truth,union)
            rows.append(dict(mode=mode,**rr))
            details.extend(dict(mode=mode,**x) for x in dd)
        score('old_V18_on_new_thin_grid',sitk.ReadImage(prior[case]))
        if args.projection_only:
            print(case,'old projected',flush=True)
            continue
        cp=D/'predictions/BAMF-CT'/f'{case}_ct0.nii.gz'
        score('thin_BAMF_CT_fold0',sitk.ReadImage(str(cp)))
        mode='V15_CT_PET_adapted' if 'petct' in meta else 'V15_CT_fallback'
        vp=D/'final_mixed'/mode/case/'instances.nii.gz'
        ref=sitk.ReadImage(str(vp))
        ct=array(imgfolder/'ct0.nii.gz',ref)
        grid=sitk.GetArrayViewFromImage(ref)
        score('thin_V15',ref)
        p1,p2,additions,edits=apply_frozen(case,ref,grid,ct,not args.without_cln)
        for key,result in [('thin_V17',p1),('thin_V18',p2)]:
            img=write(dest/key/case/'instances.nii.gz',result,ref)
            assert ref.IsSameImageGeometryAs(img) and np.array_equal(result,sitk.GetArrayViewFromImage(img))
            score(key,img)
        checks.append(dict(case=case,pet_status=meta['pet_status'],added=str(additions),edits=str(edits)))
        print(case,mode,[(x['mode'],x['tp'],x['fp'],x['fn']) for x in rows[-4:]],flush=True)
    if not args.projection_only:assert len(checks)==12
    write_csv(dest/'per_case.csv',rows)
    write_csv(dest/'lesions.csv',details)
    write_csv(dest/'summary.csv',summarize(rows,details))
    if checks:write_csv(dest/'audit.csv',checks)
if __name__=='__main__':main()
