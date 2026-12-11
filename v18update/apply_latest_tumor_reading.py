"""Apply the frozen latest postprocessing to an upstream instance mask without labels."""
import argparse
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from tumor_reading_core import aligned, apply_nodule, apply_tumor

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cohort',choices=('nodule','tumor'),required=True)
    for x in ('ct','instances','anatomy','out'):
        p.add_argument('--'+x,type=Path,required=True)
    for x in ('lung','standard','alternate','heatmap'):
        p.add_argument('--'+x,type=Path)
    args=p.parse_args()
    if args.cohort=='nodule' and not all((args.lung,args.standard,args.alternate,args.heatmap)):
        p.error('nodule requires --lung, --standard, --alternate and --heatmap')
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(3)
    ref=sitk.ReadImage(str(args.instances))
    grid=sitk.GetArrayViewFromImage(ref)
    if grid.ndim!=3 or not np.issubdtype(grid.dtype,np.integer) or grid.min()<0 or grid.max()>65535:
        p.error('nonnegative three-dimensional uint16-compatible instance mask required')
    grid=grid.astype(np.uint16,copy=False)
    ct=aligned(args.ct,ref)
    anatomy=aligned(args.anatomy,ref,nearest=True)
    if args.cohort=='nodule':
        output,audit=apply_nodule(ref,grid,ct,anatomy,aligned(args.lung,ref,nearest=True)>0,
                                args.standard,args.alternate,args.heatmap)
    else:
        output,audit=apply_tumor(ref,grid,ct,anatomy)
    image=sitk.GetImageFromArray(output)
    image.CopyInformation(ref)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    sitk.WriteImage(image,str(args.out),True)
    args.out.with_name(args.out.name+'.audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
