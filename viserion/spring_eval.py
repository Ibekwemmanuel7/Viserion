"""Frozen 1f6130a policy on the March-April 2026 time holdout."""
import hashlib
import sys
from .portable import spatial, cKDTree
import json
from pathlib import Path

import numpy as np
import pandas as pd
import shapely

from .evaluate import measures
from .industrial import industrial
from .infrastructure import triage
from .registry import RAW
from .visit_eval import first_granule


def summarize(rows):
    result = dict(sites=int(rows.facility.nunique()),rows=len(rows))
    for key in ("before","pre_daytime","after","guarded"):
        result[key] = int(rows[key].sum())
        result[key+"_sites"] = int(rows.loc[rows[key],"facility"].nunique())
    return result


def groups(rows,sites):
    first = first_granule(rows)
    s = sites.iloc[first.facility.to_numpy()].reset_index(drop=True)
    unmapped = (s.inventory_m>1000)&~s.inside_solar
    cold = unmapped & (s.prior_m>500)
    fresh = cold & (s.development_m>500)
    repeated = first.reference.eq(0).to_numpy()
    masks = dict(all_sites=np.ones(len(s),bool),added=s.added,recurring=repeated,
                 added_recurring=s.added & repeated,cold=cold,fresh=fresh,
                 fresh_added=fresh&s.added,fresh_recurring=fresh&repeated,
                 wide=unmapped&(s.prior_m>1000)&(s.development_m>1000))
    return {key:summarize(first.loc[np.asarray(mask)]) for key,mask in masks.items()}


def evaluate(sensor,sites,season,prepare):
    root = RAW/season/sensor/"2026"
    d = pd.read_parquet(root/"reference.parquet")
    manifest = (root/"manifest.json").read_bytes()
    result = dict(rows=len(d),days=int(d.date.nunique()),
                  catalog_sha256=hashlib.sha256(manifest).hexdigest(),
                  granules=len({".".join(n.split(".")[:3]) for n in json.loads(manifest)}),
                  wfigs=(root/"snapshot.txt").read_text().strip())
    polygons = list(shapely.from_wkb((root/"perimeters.wkb").read_bytes()).geoms)
    dist,ids,near = industrial(d,sites,polygons)
    unique = (dist[:,0]<=500)&(dist[:,1]>500)&~near
    retained = np.zeros(len(d),dtype=bool)
    audit = np.zeros(len(d),dtype=bool)
    for mode in ("single","priority"):
        flags = triage(d,single=mode=="single")
        frozen = triage(d,single=mode=="single",guard_angle=False)
        if (frozen.candidate & ~flags.candidate).any():
            raise ValueError("Guard must only restore candidates")
        rows = d[["granule_id","latitude","longitude","reference"]].assign(
            facility=ids,before=flags.previous_candidate,after=frozen.candidate,guarded=flags.candidate,
            pre_daytime=frozen.candidate|frozen.contrast_review)
        moved = rows.before & ~rows.after
        result[mode] = dict(groups=groups(rows.loc[unique],sites),
            diverted=int(moved.sum()),wildfires=int((moved & d.reference.eq(1)).sum()),
            **{key:measures(d,rows[key].to_numpy()) for key in ("before","pre_daytime","after","guarded")})
        audit |= moved.to_numpy()
        retained |= (rows.before & ~rows.guarded).to_numpy()
        if mode=="single":
            visits = first_granule(rows.loc[unique]).copy()
            visits["added"] = sites.added.to_numpy()[visits.facility]
            matched = sites.iloc[visits.facility.to_numpy()]
            visits["strict"] = ((matched.prior_m>500)&(matched.development_m>500)&
                                (matched.inventory_m>1000)&~matched.inside_solar).to_numpy()
            visits.to_csv(f"docs/{season}_{sensor}.csv",index=False,lineterminator="\n")
        print(sensor,mode,result[mode]["groups"]["fresh"],result[mode]["wildfires"],flush=True)
    d.loc[audit,["granule_id","latitude","longitude"]].to_csv(root/"audit.csv",index=False,float_format="%.9f")
    if prepare:
        return None
    checks = json.loads(Path(f"docs/{season}_checks.json").read_text())[sensor]
    pairs = list(zip(checks,d.loc[audit].itertuples(),strict=True))
    for check,row in pairs:
        if check["granule"]!=row.granule_id or abs(check["latitude"]-row.latitude)>.00001 or abs(check["longitude"]-row.longitude)>.00001:
            raise ValueError("Audit observation mismatch")
    result["point_matches"] = sum(bool(c["reports"]) for c,r in pairs)
    result["remaining_matches"] = sum(bool(c["reports"]) and bool(retained[r.Index]) for c,r in pairs)
    result["guarded_rows"] = int(retained.sum())
    result["audit_rows"] = int(audit.sum())
    return result


if __name__=="__main__":
    sites = pd.read_parquet(RAW/"spring_sites.parquet")
    season = "winter" if "--winter" in sys.argv else "spring"
    prepare = "--prepare" in sys.argv
    if season=="winter":
        for sensor in ("VNP14IMG","VJ114IMG"):
            d = pd.read_parquet(RAW/"spring"/sensor/"2026/reference.parquet",columns=["latitude","longitude"])
            sites["development_m"] = np.minimum(sites.development_m,cKDTree(spatial(d)[0]).query(spatial(sites)[0])[0])
    strict = (sites.prior_m>500)&(sites.development_m>500)&(sites.inventory_m>1000)&~sites.inside_solar
    if season=="spring":
        sites.loc[sites.added,["source","id","latitude","longitude","sector"]].assign(
            strict=strict[sites.added]).to_csv("docs/spring_sites.csv",index=False,lineterminator="\n")
    report = dict(strict=int(strict.sum()),strict_added=int((strict&sites.added).sum()),policy="1f6130a",locations=len(sites),added=int(sites.added.sum()))
    for sensor in ("VNP14IMG","VJ114IMG"):
        report[sensor] = evaluate(sensor,sites,season,prepare)
    if not prepare:
        Path(f"docs/{season}.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
