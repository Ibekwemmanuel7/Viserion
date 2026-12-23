"""Spatially cross-fitted industrial review using a single overpass."""
from pathlib import Path
import json
from functools import lru_cache

import numpy as np
from scipy.spatial import cKDTree
from xgboost import XGBClassifier

from .portable import spatial, predictors

DIRECTORY = Path(__file__).resolve().parents[1]/"models/visit"
BLOCK = 100000


def folds(xy):
    x,y = np.floor(xy/BLOCK).astype(int).T
    return (13*x+7*y)%5


def eligible(xy,k):
    # Exclude a 2 km halo around every held-out block, including corners.
    ok = np.ones(len(xy),bool)
    for dx in (-2000,0,2000):
        for dy in (-2000,0,2000):
            ok &= folds(xy+[dx,dy])!=k
    return ok


@lru_cache(maxsize=1)
def urban_tree():
    encoded = np.fromfile(DIRECTORY/"urban.bin",dtype="<u4")
    return cKDTree(np.column_stack([encoded//50000,encoded%50000])+.5)


def context(d):
    lat = d.latitude.to_numpy(float)
    x = (180+d.longitude.to_numpy(float)*np.cos(np.radians(lat)))*240
    y = (90-lat)*240
    f = predictors(d)
    distances = urban_tree().query(np.column_stack([x,y]),k=[1,5,25])[0]
    for i,k in enumerate([1,5,25]):
        f[f"urban_{k}"] = distances[:,i].astype("float32")
    return f


def assess(frame):
    """Never use the historic index, outcome labels or facility IDs."""
    x = context(frame)
    routing = folds(spatial(frame)[0])
    spec = json.loads((DIRECTORY/"policy.json").read_text())
    if list(x)!=spec["features"]:
        raise ValueError("Feature schema mismatch")
    values = np.zeros(len(frame))
    cut = np.zeros(len(frame))
    advisory = cut.copy()
    for k in np.unique(routing):
        model = XGBClassifier(n_jobs=2)
        model.load_model(DIRECTORY/f"block{k}.ubj")
        rows = routing==k
        values[rows] = model.predict_proba(x[rows])[:,1]
        advisory[rows] = spec["folds"][str(k)]["advisory"]
        cut[rows] = spec["folds"][str(k)]["threshold"]
    review = (values>=cut)&(x.neighbors5000.to_numpy()<=3)
    return values,review,(values>=advisory)&(x.neighbors5000.to_numpy()<=3)


def annotate(frame):
    import pandas as pd
    score,strict,advisory = assess(frame)
    return pd.DataFrame({"industrial_score":score,"industrial_advisory":advisory,
                         "strict_industrial_signal":strict},index=frame.index)


if __name__=="__main__":
    import argparse
    import pandas as pd
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    d = pd.read_parquet(args.input).reset_index(drop=True)
    from .infrastructure import triage
    d.join(annotate(d)).join(triage(d,single=True)).to_csv(args.output,index=False,mode="x")
