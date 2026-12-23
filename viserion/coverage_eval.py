"""Fixed-cohort validation for the 803 previously unobserved facilities."""
import hashlib
import json
from pathlib import Path
import sys

import h5py
import numpy as np
import pandas as pd
import shapely

from .evaluate import measures
from .industrial import industrial
from .infrastructure import triage
from .portable import spatial, cKDTree
from .registry import RAW
from .visit_eval import first_granule
from .wfigs import references

OUT = Path("docs/coverage")
PRODUCTS = ("VNP14IMG","VJ114IMG")


def footprints(root, targets):
    """Nominal footprint days only. Cloud or missing pixels can still obscure sites."""
    catalog = (root/"manifest.json").read_bytes()
    names = {".".join(n.split(".")[:3]):n for n in sorted(json.loads(catalog))}
    points = shapely.points(targets.longitude,targets.latitude)
    days = {}
    for name in names.values():
        with h5py.File(root/name) as f:
            order = np.argsort(f.attrs["GRingPointSequenceNo"])
            lon = f.attrs["GRingPointLongitude"][order]
            lat = f.attrs["GRingPointLatitude"][order]
            # Unwrap around the western US to avoid antimeridian artifacts.
            ring = shapely.Polygon(np.column_stack(((lon+297)%360-297,lat)))
            if not ring.is_valid:
                raise ValueError(name)
            day = name.split(".")[1]
            days.setdefault(day,np.zeros(len(points),bool))
            days[day] |= shapely.covers(ring,points)
    return np.sum(list(days.values()),axis=0),dict(granules=len(names),dates=len(days),
        manifest_sha256=hashlib.sha256(catalog).hexdigest())


def counts(d):
    return dict(sites=int(d.facility.nunique()),rows=len(d),
                before=int(d.before.sum()),after=int(d.after.sum()))


def evaluate(key,root,sites,targets,parts):
    root.mkdir(exist_ok=True,parents=True)
    reports = {}
    days = np.zeros(len(targets),dtype=int)
    frames = []
    for part in parts:
        count,meta = footprints(part,targets)
        days += count
        reports[part.relative_to(RAW).as_posix()] = meta
        if (part/"snapshot.txt").read_bytes()!=(parts[0]/"snapshot.txt").read_bytes():
            raise ValueError("Different WFIGS snapshots")
        frames.append(pd.read_parquet(part/"reference.parquet"))
    if sum(x.date.nunique() for x in frames)!=pd.concat(frames).date.nunique():
        raise ValueError("Overlapping windows")
    polygons = list(shapely.from_wkb((parts[0]/"perimeters.wkb").read_bytes()).geoms)
    events = json.loads((parts[0]/"events.json").read_text())
    d = references(pd.concat(frames,ignore_index=True),[],prepared=(polygons,events))
    report = dict(rows=len(d),wfigs=(parts[0]/"snapshot.txt").read_text().strip(),
                  granules=sum(r["granules"] for r in reports.values()),parts=reports)
    profile = targets[["source","id","latitude","longitude"]].copy()
    profile["footprint_days"] = days
    xy = spatial(targets)[0]
    tree = cKDTree(spatial(d)[0])
    profile["nearest_m"] = tree.query(xy)[0].round(2)
    for radius in (500,1000,2000,5000):
        profile[f"rows_{radius}m"] = tree.query_ball_point(xy,radius,return_length=True)
    dist,ids,near = industrial(d,sites,polygons)
    unique = (dist[:,0]<=500)&(dist[:,1]>500)&~near
    in_target = np.isin(ids,targets.index)
    audit = np.zeros(len(d),bool)
    for mode in ("single","priority"):
        flags = triage(d,single=mode=="single")
        rows = d[["granule_id","latitude","longitude","reference"]].assign(
            facility=ids,target=in_target,before=flags.previous_candidate,after=flags.candidate)
        first = first_granule(rows.loc[unique])
        moved = rows.before & ~rows.after
        audit |= moved.to_numpy()
        report[mode] = dict(before=measures(d,rows.before.to_numpy()),after=measures(d,rows.after.to_numpy()),
            wildfire_diversions=int((moved & d.reference.eq(1)).sum()),
            all_first=counts(first),target_first=counts(first[first.target]),
            recurring_first=counts(first[first.reference==0]),
            target_recurring=counts(first[first.target & first.reference.eq(0)]))
        if mode=="single":
            first.to_csv(OUT/f"{key}_first.csv",index=False,lineterminator="\n")
            profile["matched_rows"] = rows[unique].groupby("facility").size().reindex(profile.index,fill_value=0)
            profile.to_csv(OUT/f"{key}_sites.csv",index_label="facility",lineterminator="\n")
    checks = d.loc[audit,["granule_id","latitude","longitude"]]
    checks.to_csv(root/"audit.csv",index=False,float_format="%.9f")
    report["audited"] = len(checks)
    print(key,report["single"]["target_first"],len(checks),flush=True)
    return report


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    sites = pd.read_parquet(RAW/"spring_sites.parquet")
    registry = pd.read_csv("docs/spring_sites.csv",dtype={"id":str})
    targets = sites.loc[sites.added].loc[registry.strict.to_numpy()]
    expected = registry.loc[registry.strict]
    if len(targets)!=803 or not np.array_equal(targets.id,expected.id) or not np.allclose(
            spatial(targets)[0],spatial(expected)[0],rtol=0,atol=.01):
        raise ValueError("Cohort changed")
    for window in ("paired","annual"):
        for sensor in sys.argv[1:] or PRODUCTS:
            if sensor not in PRODUCTS:
                raise ValueError(sensor)
            key = f"{window}_{sensor}"
            root = RAW/"coverage"/window/sensor/"2025"
            folders = ["winter","spring","autumn"]
            if window=="annual" and sensor=="VJ114IMG":
                folders.extend(["early","summer","late"])
            parts = [RAW/"coverage"/w/sensor/"2025" for w in folders]
            if window=="annual" and sensor=="VNP14IMG":
                parts.append(RAW/"viirs_test/2025")
            result = evaluate(key,root,sites,targets,parts)
            (OUT/f"{key}.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
