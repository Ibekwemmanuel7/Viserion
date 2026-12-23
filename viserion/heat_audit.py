"""Reconcile each unresolved detection with external reports and NOAA-20/21."""
import json
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
from pyproj import Geod

ROOT = Path("data/raw/audit")
EARTH = Geod(ellps="WGS84")


def timestamp(name):
    return pd.to_datetime(name.split(".")[1][1:]+"."+name.split(".")[2],format="%Y%j.%H%M")


def check(row):
    t = timestamp(row.granule_id)
    key = f"{row.granule_id[10:22]}_{row.latitude:.4f}_{row.longitude:.4f}"
    files = json.loads((ROOT/(key+".json")).read_text())
    files += json.loads((ROOT/(key+"_21.json")).read_text())
    reports = json.loads((ROOT/(key+"_points.json")).read_text())
    matches = []
    for feature in reports:
        a,g = feature["attributes"],feature["geometry"]
        seconds = (pd.to_datetime(a["FireDiscoveryDateTime"],unit="ms")-t).total_seconds()
        dist = EARTH.inv(row.longitude,row.latitude,g["x"],g["y"])[2]
        if a["IncidentTypeCategory"]=="WF" and dist<=1000 and abs(seconds)<=3600:
            matches.append(dict(id=a["UniqueFireIdentifier"],name=a["IncidentName"],
                                meters=round(dist),seconds=int(seconds)))
    heat = []
    for name in files:
        minutes = (timestamp(name)-t).total_seconds()/60
        if abs(minutes)>180:
            continue
        with h5py.File(ROOT/name) as f:
            if "FP_latitude" not in f or not f["FP_latitude"].size:
                continue
            x,y = f["FP_longitude"][:],f["FP_latitude"][:]
            dist = EARTH.inv(np.full(len(x),row.longitude),np.full(len(y),row.latitude),x,y)[2]
            for i in np.flatnonzero(dist<=750):
                heat.append(dict(granule=name,meters=round(dist[i]),minutes=int(minutes),
                                 confidence=int(f["FP_confidence"][i])))
    return dict(utc=t.isoformat()+"Z",latitude=round(row.latitude,5),longitude=round(row.longitude,5),
        granule=row.granule_id,original=row.original,revised=row.revised,standard=row.standard,
        single=row.single,reports=matches,heat=heat,catalog=files)


if __name__=="__main__":
    data = pd.read_csv(ROOT/"cases.csv")
    results = [check(r) for r in data.itertuples()]
    for group in (results,[r for r in results if r["original"]],[r for r in results if r["revised"]]):
        print(len(group),{k:sum(bool(r[k]) for r in group) for k in ["reports","heat","catalog"]})
    print([r["reports"] for r in results if r["reports"]])
    Path("docs/heat_audit.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
