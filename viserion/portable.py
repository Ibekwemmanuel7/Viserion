"""Portable VIIRS + MODIS detector. Requires complete overpass groups."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.spatial import cKDTree
from xgboost import XGBClassifier

MODEL = Path(__file__).resolve().parents[1]/"models/portable"
PROJECT = Transformer.from_crs(4326,5070,always_xy=True).transform
BANDS = ["BT_I4","BT_I5","BT_I4_bg","BT_I5_bg","MAD_I4","MAD_I5","frp_mw","sol_zen","view_zen"]
REQUIRED = ["granule_id","latitude","longitude","igbp",*BANDS]


def spatial(frame):
    x,y = PROJECT(frame.longitude.to_numpy(),frame.latitude.to_numpy())
    bx,by = np.floor(x/100000).astype(int),np.floor(y/100000).astype(int)
    return np.column_stack((x,y)), (bx*13+by*7)%5==0


def predictors(frame):
    d = frame.reset_index(drop=True)
    missing = sorted(set(REQUIRED)-set(d))
    if missing or d.empty:
        raise ValueError(f"Empty table or missing columns {missing}")
    if d.granule_id.isna().any() or not np.isfinite(d[REQUIRED[1:]].to_numpy(dtype=float)).all():
        raise ValueError("Missing acquisition or nonfinite measurements")
    if not (d.latitude.between(32,49)&d.longitude.between(-125,-109)&d.igbp.isin(range(1,18))).all():
        raise ValueError("Outside study area or invalid IGBP land cover")
    if not (d.BT_I4.between(150,500)&d.BT_I5.between(150,500)&d.sol_zen.between(0,180)
            &d.view_zen.between(0,90)&(d.frp_mw>=0)).all():
        raise ValueError("Invalid temperature, angle or power")
    features = d[BANDS].astype("float32").copy()
    features["btd"] = d.BT_I4-d.BT_I5
    for band in ["BT_I4","BT_I5"]:
        bg = d[band+"_bg"]
        features[band+"_excess"] = (d[band]-bg).where(bg>0,0.)
    for i in range(1,18):
        features[f"igbp{i}"] = (d.igbp==i).astype("uint8")
    coords,_ = spatial(d)
    for radius in [1500,5000]:
        count = np.zeros(len(d),dtype=int)
        for idx in d.groupby("granule_id").indices.values():
            tree = cKDTree(coords[idx])
            count[idx] = tree.query_ball_point(coords[idx],radius,return_length=True)-1
        features[f"neighbors{radius}"] = count
    return features


def persistence_index(data):
    """Freeze pre-2023 recurrent 500 m cells with observations months apart."""
    summary = data.groupby("site").date.agg(["min","max","nunique"])
    span = (pd.to_datetime(summary["max"])-pd.to_datetime(summary["min"])).dt.days
    return sorted(summary.index[(span>=90)&(summary["nunique"]>=4)].tolist())


def persistent(frame, cells):
    xy,_ = spatial(frame)
    if not len(cells):
        return np.zeros(len(xy),dtype=bool)
    ids = np.asarray(cells,dtype="int64")
    centers = (np.column_stack((ids//100000,ids%100000))+.5)*500
    return cKDTree(centers).query(xy)[0]<=500


def overpass(frame, directory=MODEL):
    spec = json.loads((directory/"policy.json").read_text())
    x = predictors(frame)
    if x.columns.tolist()!=spec["columns"]:
        raise ValueError("Incompatible model feature schema")
    scores = []
    for file in spec["members"]:
        model = XGBClassifier(n_jobs=2)
        model.load_model(directory/file)
        scores.append(model.predict_proba(x)[:,1])
    p = np.mean(scores,axis=0)
    return p,scores[0],spec


def score(frame, directory=MODEL, *, compare=False):
    p,control,spec = overpass(frame,directory)
    known = persistent(frame,spec["persistent_cells"])
    decision = p>=np.where(known,spec["persistent_cutoff"],spec["cutoff"])
    if compare:
        return p,decision,control
    return p,decision


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    data = pd.read_parquet(args.table)
    from .infrastructure import triage
    results = triage(data)
    data[results.columns] = results
    data.to_csv(args.output,index=False,mode="x")
