"""Replay a single published initialization with the previously frozen VIIRS screen."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import shapely

from .brightband import annotate, load_forecast
from .evaluate import measures
from .industrial import industrial
from .infrastructure import triage
from .wfigs import references

INIT = "2026-08-07T00"
RAW = Path("data/raw")
SHA = "fd0b33cfa39c578133cbb61703c6d23357b8106fbac16040cac33f1de6119de6"


def compare(d, baseline, weather, site_match):
    if not d.index.equals(weather.index) or not d.index.equals(baseline.index):
        raise ValueError("Observation order mismatch")
    # Pre-specified stress test. Neither labels nor registry membership are inputs.
    diverted = baseline & weather.bbpop_moist_calm.ge(.75)
    trial = baseline & ~diverted
    def stats(mask):
        return dict(**measures(d,mask.to_numpy()),
                    candidates=int(mask.sum()),site_flags=int((mask & site_match).sum()),
                    wildfire_hits=int((mask & d.reference.eq(1)).sum()))
    return dict(baseline=stats(baseline),experiment=stats(trial),
                diverted=int(diverted.sum()),unresolved=int((diverted & d.reference.lt(0)).sum()),
                dry_windy_candidates=int((baseline & weather.bbpop_dry_windy.ge(.75)).sum()))


def sample(folder,sites):
    root = RAW/folder/"2026"
    frame = pd.read_parquet(root/"reference.parquet")
    frame = frame.loc[frame.date.between("2026-08-01","2026-10-31")].reset_index(drop=True)
    polys = list(shapely.from_wkb((root/"perimeters.wkb").read_bytes()).geoms)
    events = json.loads((root/"events.json").read_text())
    labeled = references(frame,[],prepared=(polys,events))
    d = labeled.loc[labeled.date.eq(INIT[:10])].reset_index(drop=True)
    if d.empty:
        raise ValueError("Missing validation observations")
    dist,ids,near = industrial(d,sites,polys)
    match = (dist[:,0]<=500)&(dist[:,1]>500)&~near
    return d,match,ids,(root/"snapshot.txt").read_text().strip()


def main(args):
    import torch
    torch.set_num_threads(5)
    with args.weights.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=SHA:
            raise ValueError("Unexpected BB-POP checkpoint")
    fc = load_forecast(str(args.weights),str(args.obs_root),INIT,4,4,42,args.cache)
    sites = pd.read_parquet(RAW/"spring_sites.parquet")
    report = dict(init=INIT+"Z",members=4,seed=42,steps=4,sha256=SHA,policy="1b617e4",sensors={})
    checks = []
    for product,folder in [("VNP14IMG","late_sample"),("VJ114IMG","noaa20")]:
        d,match,ids,snapshot = sample(folder,sites)
        flags = triage(d,single=True)
        weather = annotate(d,fc)
        record = dict(rows=len(d),granules=int(d.granule_id.nunique()),wfigs=snapshot,
            matched_sites=int(np.unique(ids[match]).size),site_rows=int(match.sum()),
            **compare(d,flags.candidate,weather,match))
        diverted = flags.candidate & weather.bbpop_moist_calm.ge(.75)
        checks.append(d.loc[diverted,["granule_id","latitude","longitude","reference"]])
        record["granule_results"] = []
        for name,group in d.groupby("granule_id"):
            idx = group.index
            initial = flags.candidate.loc[idx]
            review = initial & weather.bbpop_moist_calm.loc[idx].ge(.75)
            record["granule_results"].append(dict(
                granule=name,rows=len(idx),initial=int(initial.sum()),diverted=int(review.sum()),
                recurring_diverted=int((review & group.reference.eq(0)).sum()),
                wildfire_diverted=int((review & group.reference.eq(1)).sum()),
                unresolved_diverted=int((review & group.reference.lt(0)).sum())))
        print(product,record["diverted"],flush=True)
        report["sensors"][product] = record
    pd.concat(checks,ignore_index=True).to_csv(RAW/"bbpop_checks.csv",index=False,float_format="%.9f")
    args.out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights",type=Path,required=True)
    parser.add_argument("--obs-root",type=Path,required=True)
    parser.add_argument("--cache",type=Path,help="Private local forecast cache")
    parser.add_argument("--out",type=Path,default=Path("docs/brightband.json"))
    main(parser.parse_args())
