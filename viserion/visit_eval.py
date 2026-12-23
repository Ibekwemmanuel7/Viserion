"""Evaluate the no-history classifier separately from the published priority queue."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score

from .evaluate import measures
from .first_visit import DIRECTORY, assess
from .industrial import industrial, inventory
from .portable import spatial
from .repeat import screen
from .seasons import BASE


def first_granule(f):
    """One complete first overpass per facility in chronological order."""
    first = f.groupby("facility").granule_id.transform("min")
    return f.loc[f.granule_id==first]


def totals(f):
    return dict(rows=len(f),sites=int(f.facility.nunique()),
                review_rows=int(f.review.sum()),sites_flagged=int(f.loc[f.review,"facility"].nunique()),
                strict_sites=int(f.loc[f.strict,"facility"].nunique()),
                priority_rows=int(f.priority.sum()),priority_annotated=int((f.priority&f.review).sum()),
                no_history_flags=int(f.no_history.sum()),no_history_annotated=int((f.no_history&f.review).sum()))


def prior_distance(tables,sites):
    dist = np.full(len(sites),np.inf)
    for y in range(2018,2024):
        d = pd.read_parquet(tables/f"viirs_fp_v2_{y}.parquet",columns=["latitude","longitude"])
        dist = np.minimum(dist,cKDTree(spatial(d)[0]).query(spatial(sites)[0])[0])
    return dist


def run(tables):
    sites = inventory()
    past = prior_distance(tables,sites)
    records = []
    report = {"sha256":{f.name:hashlib.sha256(f.read_bytes().replace(b'\r\n',b'\n') if f.suffix=='.json' else f.read_bytes()).hexdigest()
                       for f in sorted(DIRECTORY.iterdir()) if f.is_file()}}
    original = json.loads(Path("docs/industrial.json").read_text())
    for year in (2024,2025):
        root = BASE/str(year)
        d = pd.read_parquet(root/"reference.parquet")
        values,strict,review = assess(d)
        history = screen(d)
        priority = history.candidate.values
        if measures(d,priority)!=original[str(year)]["updated"]:
            raise ValueError("Original queue mismatch")
        polygons = list(shapely.from_wkb((root/"perimeters.wkb").read_bytes()).geoms)
        distance,ids,near = industrial(d,sites,polygons)
        fire = d.reference.to_numpy()==1
        matches = (distance[:,0]<=500)&(distance[:,1]>500)&~near
        records.append(pd.DataFrame(dict(granule_id=d.granule_id,facility=ids,
            distance=distance[:,0],second=distance[:,1],near=near,score=values,review=review,
            priority=priority,fire=fire,strict=strict,no_history=history.score>=.27,
            baseline_rank=1-history.score,day_zero=history.prior_days==0)))
        report[str(year)] = dict(before=measures(d,priority),
            if_vetoed=measures(d,priority&~review),industrial=totals(records[-1][matches]),
            review=int(review.sum()),wildfire_review=int((review&fire).sum()),
            priority_review=int((review&priority).sum()),
            unresolved_priority_review=int((review&priority&(d.reference.to_numpy()<0)).sum()))
        print(year,report[str(year)],flush=True)
    data = pd.concat(records,ignore_index=True)
    # Diagnostic comparator only, never used in the application.
    fire = data[data.fire]
    budget = int(fire.review.sum())
    cutoff = np.sort(fire.baseline_rank.values)[-budget] if budget else np.inf
    data["comparison"] = data.baseline_rank>=cutoff
    report["fire_budget"] = dict(advisory=budget, baseline=int(data.comparison[data.fire].sum()))
    for radius in (375,500,750):
        mask = (data.distance<=radius)&(data.second>radius)&~data.near
        f = data[mask]
        first = first_granule(f)
        new = first[past[first.facility.values]>radius]
        report[str(radius)] = dict(all=totals(f),first=totals(first),
            comparator_first_sites=int(first.loc[first.comparison,"facility"].nunique()),
            comparator_novel_sites=int(new.loc[new.comparison,"facility"].nunique()),
            first_auc=float(roc_auc_score(np.r_[np.ones(len(first)),np.zeros(len(fire))],
                                          np.r_[first.score,fire.score])),
            first_baseline_auc=float(roc_auc_score(np.r_[np.ones(len(first)),np.zeros(len(fire))],
                                                   np.r_[first.baseline_rank,fire.baseline_rank])),
            no_earlier_match=totals(new),no_prior_days=totals(f[f.day_zero]),
            baseline_auc=float(roc_auc_score(mask[mask|data.fire],data.baseline_rank[mask|data.fire])),
            auc=float(roc_auc_score(mask[mask|data.fire],data.score[mask|data.fire])))
        print(radius,report[str(radius)],flush=True)
    Path("docs/first_visit.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tables",type=Path)
    run(parser.parse_args().tables)
