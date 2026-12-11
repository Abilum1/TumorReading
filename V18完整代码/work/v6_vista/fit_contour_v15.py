"""Train the full-data contour weights for prospective use after completing held-out evaluation."""
import argparse
from pathlib import Path
import numpy as np
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    d=p.parse_args().out
    xs,ys,cases=[],[],[]
    for f in sorted((d/'cache').glob('*-train.npz')):
        with np.load(f) as data:
            xs.append(data['x']);ys.append(data['y']);cases.append(f.stem.split('-')[0])
    assert len(cases)==12
    model=HistGradientBoostingClassifier(max_iter=65,max_leaf_nodes=12,l2_regularization=2,random_state=42,early_stopping=False)
    model.fit(np.vstack(xs),np.concatenate(ys))
    joblib.dump(dict(model=model,training_cases=cases),d/'contour_full.joblib')
if __name__=='__main__':
    with threadpool_limits(limits=3):
        main()
