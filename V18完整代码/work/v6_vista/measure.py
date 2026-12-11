"""Measure MONAI VISTA3D candidates against the existing 10-case reference."""
import argparse,csv,json
from pathlib import Path
import numpy as np
import SimpleITK as sitk
from scipy.optimize import linear_sum_assignment

def align(source,reference):
    image=sitk.Resample(source,reference,sitk.Transform(3,sitk.sitkIdentity),sitk.sitkNearestNeighbor,0,sitk.sitkUInt8)
    return sitk.GetArrayFromImage(image)>0

def get_truth(root,case,ref):
    p=root/'images'/case
    data=json.loads((p/'manifest.json').read_text(encoding='utf-8'))
    sets=[]
    for group in data['groups']:
        for name in group['labels']:
            name=Path(name.replace(chr(92),'/')).name
            coords=np.flatnonzero(align(sitk.ReadImage(str(p/name)),ref))
            sets.append((name.split('.')[0],coords))
    return sets,np.unique(np.concatenate([x for _,x in sets]))

def properties(c,gt,union):
    return [int(c.size),int(np.intersect1d(c,union,assume_unique=True).size),
            [int(np.intersect1d(c,g,assume_unique=True).size) for _,g in gt]]

def main():
    p=argparse.ArgumentParser()
    for k in ('root','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(4)
    a.out.mkdir(parents=True,exist_ok=True)
    for mask in sorted((a.root/'bamf_v5_multimodel_veto').glob('*/instances.nii.gz')):
        case=mask.parent.name
        ref=sitk.ReadImage(str(mask))
        label=sitk.GetArrayViewFromImage(ref).ravel()
        gt,union=get_truth(a.root,case,ref)
        values=[]
        for i in np.unique(label[label>0]):
            current=np.flatnonzero(label==i)
            r=dict(id=int(i),base=properties(current,gt,union))
            other={}
            for name,path in [('point','bamf_v6_vista_prompts'),('class','bamf_v6_vista_class_prompts')]:
                f=a.root/path/case/f'{i}.nii.gz'
                alt=np.flatnonzero(align(sitk.ReadImage(str(f)),ref))
                alt=alt[(label[alt]==0)|(label[alt]==i)]
                x=np.intersect1d(current,alt,assume_unique=True)
                other[name]=alt
                r[name]=dict(ratio=len(alt)/len(current),iou=len(x)/(len(alt)+len(current)-len(x)),
                             full=properties(alt,gt,union),
                             intersection=properties(x,gt,union),
                             union=properties(np.union1d(current,alt),gt,union))
            both=np.intersect1d(other['point'],other['class'],assume_unique=True)
            r['agreement']=properties(both,gt,union)
            values.append(r)
        (a.out/f'{case}.json').write_text(json.dumps(dict(case=case,names=[n for n,_ in gt],
              gt=[len(x) for _,x in gt],gt_union=len(union),records=values)),encoding='utf-8')
        print(case,len(values),flush=True)
if __name__=='__main__':main()
