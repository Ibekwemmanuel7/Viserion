"""Paired test of the frozen infrastructure policy, using evaluation-only registries."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import shapely

from .evaluate import measures
from .industrial import industrial
from .infrastructure import assess
from .registry import RAW, SOURCES
from .repeat import screen
from .seasons import BASE
from .visit_eval import first_granule, prior_distance


def counts(frame):
    result = dict(rows=len(frame),sites=int(frame.facility.nunique()))
    for key in ["single","priority"]:
        before = frame[key]
        after = before&~frame.review
        result[key] = dict(before=int(before.sum()),after=int(after.sum()),
            sites_before=int(frame.facility[before].nunique()),sites_after=int(frame.facility[after].nunique()))
    return result


def run(tables):
    sites = pd.read_parquet(RAW/"expanded.parquet")
    past = prior_distance(tables,sites)
    records = []
    report = dict(sites=sites.source.value_counts().to_dict(),
        files={k:hashlib.sha256((RAW/k).read_bytes()).hexdigest() for k in SOURCES})
    for year in (2024,2025):
        root = BASE/str(year)
        d = pd.read_parquet(root/"reference.parquet")
        e = assess(d)
        prior = screen(d)
        decision = prior.candidate.to_numpy()
        previous = json.loads(Path("docs/industrial.json").read_text())[str(year)]["updated"]
        if measures(d,decision)!=previous:
            raise ValueError("Prior policy replay mismatch")
        review = e.infrastructure_review.to_numpy()
        single = prior.score.to_numpy()>=.27
        polygons = list(shapely.from_wkb((root/"perimeters.wkb").read_bytes()).geoms)
        distances,ids,near = industrial(d,sites,polygons)
        records.append(pd.DataFrame(dict(granule_id=d.granule_id,facility=ids,
            source=sites.source.to_numpy()[ids],distance=distances[:,0],second=distances[:,1],
            near=near,review=review,single=single,priority=decision)))
        result = dict(missing=int(e.built_index.isna().sum()),before=previous,
            after=measures(d,decision&~review),single_before=measures(d,single),
            single_after=measures(d,single&~review),review_rows=int((review&decision).sum()),
            wildfire_rows_moved=int((review&decision&(d.reference.values==1)).sum()),
            unresolved_moved=int((review&decision&(d.reference.values<0)).sum()))
        report[str(year)] = result
        print(year,result["after"],result["wildfire_rows_moved"],flush=True)
    combined = pd.concat(records,ignore_index=True)
    for radius in [375,500,750]:
        matches = combined[(combined.distance<=radius)&(combined.second>radius)&~combined.near]
        group = {}
        for key,subset in [("all",matches),("additional",matches[matches.source!="GHGRP"])] + [
                (k,matches[matches.source==k]) for k in ("TRI","EIA","GHGRP")]:
            first = first_granule(subset)
            never = first[past[first.facility.values]>radius]
            group[key] = dict(all=counts(subset),first=counts(first),no_earlier=counts(never))
        report[str(radius)] = group
        print(radius,group["additional"],flush=True)
    Path("docs/infrastructure.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tables",type=Path)
    run(parser.parse_args().tables)
