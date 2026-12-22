"""Dated WFIGS associations and explicitly separate recurrence proxies."""
import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer
from shapely.geometry import shape
from shapely.ops import transform

ROOT = Path("data/processed/dated_v2")
PROJ = Transformer.from_crs(4326,5070,always_xy=True).transform
ATM = ["era5_t2m","era5_pbl","era5_sp","era5_t_850hPa","era5_q_850hPa"]
SURFACE = ["dist_powerplant_km","dist_industrial_km","sol_zen","is_day"]
THERMAL = ["BT_I4","BT_I5","BTD","view_zen"]
FEATURES = ATM+SURFACE+THERMAL


def references(frame, features, radius=750, *, prepared=None):
    x,y = PROJ(frame.longitude.values,frame.latitude.values)
    points = shapely.points(x,y)
    geoms, events = buffered(features,radius) if prepared is None else prepared
    e = pd.DataFrame(events)
    # Dated membership is evaluated after the spatial query.
    def dates(field):
        return pd.to_datetime(e[field], unit="ms", utc=True).dt.normalize()
    start = dates("attr_FireDiscoveryDateTime")
    end = dates("attr_FireOutDateTime").fillna(dates("attr_ControlDateTime")).fillna(
        dates("attr_ContainmentDateTime")).fillna(dates("poly_DateCurrent"))
    obs = pd.to_datetime(frame.date,utc=True).dt.normalize()
    j,i = shapely.STRtree(points).query(geoms,predicate="intersects")
    valid = (obs.values[i]>=start.values[j]) & (obs.values[i]<=end.values[j])
    near = np.zeros(len(frame),bool)
    near[i] = True
    event = e.attr_UniqueFireIdentifier.replace("",np.nan).values[j[valid]]
    pairs = pd.DataFrame({"row":i[valid],"incident":event}).dropna().drop_duplicates()
    pairs = pairs[~pairs.row.duplicated(keep=False)]
    site = np.floor(x/500).astype("int64")*100000 + np.floor(y/500).astype("int64")
    history = pd.DataFrame(dict(site=site,date=obs.values,near=near)).groupby("site")
    recurring = (history.date.transform("nunique")>=3) & ~history.near.transform("any")
    ref = np.full(len(frame),-1)
    ref[recurring] = 0
    ref[pairs.row.to_numpy(dtype=int)] = 1
    frame["incident"] = pairs.set_index("row").incident.reindex(range(len(frame))).values
    frame["reference"] = ref
    frame["site"] = site
    return frame


def prepare(archive,tables,year):
    ROOT.mkdir(exist_ok=True,parents=True)
    source = Path(f"data/raw/wf{year}.geojson")
    d = pd.read_parquet(tables/f"viirs_fp_v2_{year}.parquet")
    keys = ["date","granule_id","latitude","longitude"]
    d["date"] = pd.to_datetime(d.date).dt.strftime("%Y-%m-%d")
    with h5py.File(archive,"r") as f:
        idx = np.flatnonzero(f["meta/year"][:]==year)
        sl = slice(idx[0],idx[-1]+1)
        meta = pd.DataFrame({k:f["meta/"+k].asstr()[sl] for k in keys[:2]})
        for k,v in zip(keys[2:],["center_lat","center_lon"]):
            d[k] = d[k].astype("float32")
            meta[k] = f["meta/"+v][sl]
        meta["patch"] = idx
    frame = meta.merge(d,on=keys,validate="one_to_one")
    if len(frame)!=len(idx) or len(d)!=len(frame):
        raise ValueError("Unmatched acquisition")
    data = source.read_bytes()
    frame = references(frame,json.loads(data)["features"])
    frame["snapshot"] = hashlib.sha256(data).hexdigest()
    if not np.isfinite(frame[FEATURES]).all().all() or not frame.beer_lambert_proxy.between(0,1).all():
        raise ValueError("Missing predictors or invalid raw proxy")
    frame.to_parquet(ROOT/f"{year}.parquet",index=False)
    print(year,frame.reference.value_counts().to_dict(),frame.incident.nunique(),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("tables",type=Path)
    args = parser.parse_args()
    for year in (2023,2022,2021):
        prepare(args.archive,args.tables,year)


def buffered(features, radius=750):
    geoms, events = [], []
    for feature in features:
        p = feature["properties"]
        if p["attr_IncidentTypeCategory"] != "WF" or not feature["geometry"]:
            continue
        g = transform(PROJ,shape(feature["geometry"]))
        geoms.append(shapely.make_valid(g).buffer(radius))
        events.append(p)
    return geoms,events


if __name__=="__main__":
    main()
