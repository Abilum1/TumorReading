"""Apply the locked V15 multi-view reviewer to a new CT and integer instance mask."""
import argparse
from pathlib import Path
import joblib
import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi
from anatomy_v7 import array
from select_rule import write_csv
from view_review_v15 import features

def main():
    parser=argparse.ArgumentParser()
    for name in ('model','ct','instances','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    a=parser.parse_args()
    if a.out.resolve() in (a.ct.resolve(),a.instances.resolve()):
        raise ValueError('Use a separate output mask.')
    bundle=joblib.load(a.model)
    ref=sitk.ReadImage(str(a.instances))
    grid=sitk.GetArrayFromImage(ref)
    if not np.issubdtype(grid.dtype,np.integer) or grid.min()<0:
        raise ValueError('Expected non-negative integer instance IDs.')
    ct=array(a.ct,ref)
    removed=[];audit=[]
    for i,box in enumerate(ndi.find_objects(grid),1):
        if box:
            points=np.argwhere(grid[box]==i)+[s.start for s in box]
            x=features(ct,points,np.array(ref.GetSpacing()[::-1]))
            score=float(bundle['model'].predict_proba([x])[0,1])
            reject=score<bundle['cutoff']
            if reject:
                removed.append(i)
            audit.append(dict(id=i,score=score,cutoff=bundle['cutoff'],removed=reject))
    if removed:
        grid[np.isin(grid,removed)]=0
    out=sitk.GetImageFromArray(grid);out.CopyInformation(ref)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    sitk.WriteImage(out,str(a.out),True)
    if audit:
        write_csv(a.out.with_suffix('.scores.csv'),audit)
if __name__=='__main__':
    main()
