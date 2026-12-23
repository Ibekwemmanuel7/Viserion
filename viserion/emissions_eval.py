"""Paired evaluation of fixed NEI context without changing the historical experiments."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import shapely
from .infrastructure import assess, emissions_review
from .industrial import industrial
from .repeat import screen
from .evaluate import measures
from .visit_eval import first_granule, prior_distance
from .portable import spatial, cKDTree
from .registry import RAW


def compare(sample):
    summary = dict(rows=len(sample),sites=int(sample.facility.nunique()))
    for key in ("single","priority"):
        old = sample[key]
        new = old & ~sample.extra
        if key+"_restored" in sample:
            new |= sample[key+"_restored"]
        summary[key] = dict(before=int(old.sum()),after=int(new.sum()),
            sites_before=int(sample.loc[old,"facility"].nunique()),
            sites_after=int(sample.loc[new,"facility"].nunique()))
    return summary


def evaluate(root, sites, *, facility=False, solar=False):
    d = pd.read_parquet(root/"reference.parquet")
    ev = assess(d)
    scores = screen(d)
    distance, extra = emissions_review(d,ev,scores.score)
    if facility or solar:
        from .infrastructure import facility_review
        ev["infrastructure_review"] |= extra
        _, extra = facility_review(d,ev,scores.score)
        extra &= ~ev.infrastructure_review
    if solar:
        from .infrastructure import small_source_review, protect_night
        ev["infrastructure_review"] |= extra
        restore = ev.infrastructure_review & protect_night(d,scores.score)
        extra = small_source_review(d,ev,scores.score) & ~ev.infrastructure_review
    summary = dict(rows=len(d),dates=sorted(d.date.unique().tolist()),
                   snapshot=(root/"snapshot.txt").read_text())
    manifest = json.loads((root/"manifest.json").read_text())
    starts = {tuple(n.split(".")[:3]) for n in manifest}
    cached = {tuple(n.split(".")[:3]) for n in manifest if (root/n).exists()}
    summary.update(acquisitions=len(starts),missing=len(starts-cached))
    sample = pd.DataFrame(dict(granule_id=d.granule_id,facility=d.site,extra=extra))
    for key,flag in (("single",scores.score>=.27),("priority",scores.candidate)):
        old = flag & ~ev.infrastructure_review
        new = old & ~extra
        if solar:
            returned = flag & restore
            new |= returned
            sample[key+"_restored"] = returned
        sample[key] = old
        summary[key] = dict(before=measures(d,old.to_numpy()),after=measures(d,new.to_numpy()),
            added=int((old & extra).sum()),unresolved=int((old & extra & d.reference.lt(0)).sum()),
            fires=int((old & extra & d.reference.eq(1)).sum()))
        if solar:
            summary[key]["restored"] = int(returned.sum())
    first = first_granule(sample)
    summary["first_recurring"] = compare(first.loc[d.reference.loc[first.index].eq(0)])
    polygons = list(shapely.from_wkb((root/"perimeters.wkb").read_bytes()).geoms)
    dist,ids,near = industrial(d,sites,polygons)
    sample["facility"] = ids
    matches = sample[(dist[:,0]<=500)&(dist[:,1]>500)&~near].copy()
    matches["source"] = sites.source.to_numpy()[ids[matches.index]]
    summary["first_registry"] = compare(first_granule(matches))
    unknown = d.loc[sample.single & extra & (d.reference<0),["latitude","longitude","granule_id"]]
    unknown.to_csv(root/("solar_checks.csv" if solar else "facility_checks.csv" if facility else "new_checks.csv"),index=False,float_format="%.9f")
    print(root,summary["single"]["fires"],summary["priority"]["fires"],
          summary["first_recurring"],summary["first_registry"],flush=True)
    return summary,matches


def run(tables):
    # Earliest July-October sighting versus the available 2018-25 archives.
    sites = pd.read_parquet(RAW/"expanded.parquet")
    out = {}
    cohorts = []
    for period,folder in [("2024","viirs_test/2024"),("2025","viirs_test/2025"),
                          ("July","july_sample/2026"),("Aug-Oct","late_sample/2026")]:
        out[period],matches = evaluate(RAW/folder,sites)
        cohorts.append(matches)
    for key,parts in [("2024-25",cohorts[:2]),("2026",cohorts[2:])]:
        first = first_granule(pd.concat(parts,ignore_index=True))
        out[key] = dict(all=compare(first),additional=compare(first[first.source!="GHGRP"]))
    first = first_granule(pd.concat(cohorts[2:],ignore_index=True))
    past = prior_distance(tables,sites)
    xy = spatial(sites)[0]
    for year in (2024,2025):
        history = pd.read_parquet(RAW/"viirs_test"/str(year)/"reference.parquet",columns=["latitude","longitude"])
        past = np.minimum(past,cKDTree(spatial(history)[0]).query(xy)[0])
    out["2026"]["no_earlier"] = compare(first[past[first.facility.values]>500])
    Path("docs/emissions.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    import sys
    run(Path(sys.argv[1]))
