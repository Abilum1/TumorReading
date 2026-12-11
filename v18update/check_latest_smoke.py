"""Exercise the frozen rules on generated intensities and labels only."""
import json
from pathlib import Path
import tempfile

import numpy as np
import SimpleITK as sitk

from apply_latest_tumor_reading import apply_nodule, apply_tumor


def main():
    grid=np.zeros((32,32,32),np.uint16)
    grid[3:7,3:7,3:7]=27
    hu=np.full(grid.shape,-430,np.int16)
    lung=np.ones(grid.shape,bool)
    anatomy=np.zeros(grid.shape,np.uint8)
    ref=sitk.GetImageFromArray(grid)
    with tempfile.TemporaryDirectory() as scratch:
        paths=[Path(scratch)/f'{i}.json' for i in range(3)]
        box=dict(low=[14.,14.,14.], high=[19.,19.,19.])
        for path,s in zip(paths,(.04,.12,.62)):
            path.write_text(json.dumps([box|dict(score=s)]),encoding='utf-8')
        new,audit=apply_nodule(ref,grid,hu,anatomy,lung,*paths)
        assert len(audit)==1 and (new==17000).sum()>0
        assert np.array_equal(new[grid>0],grid[grid>0])
        control,changes=apply_tumor(ref,grid,hu,anatomy)
        assert not changes and np.array_equal(control,grid)
    print('PASS: frozen nodule and tumor postprocessing on synthetic arrays')


if __name__=='__main__':
    main()
