"""Paired cold-start evaluation on sites excluded from static point inventories."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import shapely
from .emissions_eval import compare
from .evaluate import measures
from .industrial import industrial
from .infrastructure import triage, small_tree, reporting_tree, emissions_tree, array_tree
from .unseen_eval import WINDOWS, RAW
from .visit_eval import first_granule, prior_distance
from .portable import spatial, cKDTree


def sites_and_distances(tables,sites=None):
    if sites is None:
        sites = pd.concat([pd.read_parquet(RAW/"expanded.parquet"),pd.read_csv("docs/site_cohort.csv")],
                      ignore_index=True)
    xy = spatial(sites)[0]
    prior = prior_distance(tables,sites)
    for key in ("2024","2025"):
        d = pd.read_parquet(RAW/WINDOWS[key]/"reference.parquet",columns=["latitude","longitude"])
        prior = np.minimum(prior,cKDTree(spatial(d)[0]).query(xy)[0])
    gap = np.minimum.reduce([tree.query(xy)[0] for tree in (small_tree(),reporting_tree(),emissions_tree())])
    solar = np.zeros(len(sites),dtype=bool)
    solar[array_tree().query(shapely.points(sites.longitude,sites.latitude),predicate="intersects")[0]]=True
    return sites.assign(prior_m=prior,inventory_m=gap,inside_solar=solar)


def evaluate(root,sites):
    d = pd.read_parquet(root/"reference.parquet")
    s = triage(d,guard_angle=False)
    single = triage(d,single=True,guard_angle=False)
    result = dict(rows=len(d),dates=int(d.date.nunique()))
    sample = pd.DataFrame(dict(granule_id=d.granule_id,extra=single.contrast_review,facility=d.site))
    for key,flags in [("single",single),("priority",s)]:
        added = flags.contrast_review
        sample[key] = flags.candidate | added
        result[key] = dict(before=measures(d,sample[key].to_numpy()),after=measures(d,flags.candidate.to_numpy()),
                           added=int(added.sum()),wildfires=int((added & d.reference.eq(1)).sum()),
                           unresolved=int((added & d.reference.lt(0)).sum()))
    if (s.contrast_review & ~single.contrast_review).any():
        raise ValueError("Unexpected queue ordering")
    d.loc[single.contrast_review,["latitude","longitude","granule_id","reference"]].to_csv(
        root/"contrast_checks.csv",index=False,float_format="%.9f")
    polygons = list(shapely.from_wkb((root/"perimeters.wkb").read_bytes()).geoms)
    dist,ids,near = industrial(d,sites,polygons)
    sample["facility"] = ids
    eligible = (dist[:,0]<=500)&(dist[:,1]>500)&~near
    print(root,result["single"]["added"],result["single"]["wildfires"],flush=True)
    return result,sample.loc[eligible]


def cohorts(samples,sites):
    first = first_granule(pd.concat(samples,ignore_index=True))
    s = sites.iloc[first.facility.to_numpy()]
    isolated = ((s.inventory_m>1000)&~s.inside_solar).to_numpy()
    return {name:compare(first.loc[mask]) for name,mask in [
        ("no_history",(s.prior_m>500).to_numpy()),
        ("cold",isolated & (s.prior_m>500).to_numpy()),
        ("wide",isolated & (s.prior_m>1000).to_numpy())]}


def run(tables,noaa,output):
    sites = sites_and_distances(tables)
    results = {}
    samples = []
    folders = {"NOAA20":"noaa20/2026"} if noaa else WINDOWS
    for k,folder in folders.items():
        results[k],m = evaluate(RAW/folder,sites)
        if k not in ("2024","2025"):
            samples.append(m)
    results["cohorts"] = cohorts(samples,sites)
    print(results["cohorts"],flush=True)
    path = Path("docs") / (output + ("-noaa20.json" if noaa else "-snpp.json"))
    Path(path).write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    run(Path(sys.argv[1]),"--noaa" in sys.argv,"compact")
