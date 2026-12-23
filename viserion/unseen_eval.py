"""Assess first qualifying granules at registered sites with no earlier archive match."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from .emissions_eval import evaluate, compare
from .infrastructure import MODEL
from .registry import RAW
from .portable import spatial, cKDTree
from .visit_eval import prior_distance, first_granule

WINDOWS = {"2024":"viirs_test/2024","2025":"viirs_test/2025","May-Jun":"early_sample/2026",
           "July":"july_sample/2026","Aug-Oct":"late_sample/2026"}


def run(tables, *, solar=False):
    sites = pd.read_parquet(RAW/"expanded.parquet")
    if solar:
        extra = pd.read_csv(MODEL/"evaluation_sites.csv").assign(source="NEI23")
        sites = pd.concat([sites,extra],ignore_index=True)
    else:
        sites.loc[sites.source=="GHGRP",["latitude","longitude"]].to_csv(
            MODEL/"ghgrp2023.csv",index=False,lineterminator="\n")
    xy = spatial(sites)[0]
    past = prior_distance(tables,sites)
    report, samples = {}, {}
    for key,folder in WINDOWS.items():
        root = RAW/folder
        report[key],samples[key] = evaluate(root,sites,facility=True,solar=solar)
        if key in ("2024","2025"):
            history = pd.read_parquet(root/"reference.parquet",columns=["latitude","longitude"])
            past = np.minimum(past,cKDTree(spatial(history)[0]).query(xy)[0])
    for key,periods in [("early",["May-Jun"]),("previous",["July","Aug-Oct"]),
                        ("full",["May-Jun","July","Aug-Oct"])]:
        first = first_granule(pd.concat([samples[k] for k in periods],ignore_index=True))
        unseen = first[past[first.facility.values]>500]
        report[key] = dict(all=compare(first),unseen=compare(unseen),
                           other_registry=compare(unseen[unseen.source!="GHGRP"]))
        if solar:
            added = first[first.source=="NEI23"]
            report[key]["added"] = compare(added)
            report[key]["added_unseen"] = compare(added[past[added.facility.values]>500])
            eligible = np.where((past>500)&(sites.source.to_numpy()=="NEI23"))[0]
            report[key]["eligible_added"] = len(eligible)
            if key=="full":
                extra.assign(no_earlier=past[-len(extra):]>500).to_csv("docs/site_cohort.csv",index=False,lineterminator="\n")
        print(key,report[key],flush=True)
    Path("docs/solar.json" if solar else "docs/unseen.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    run(Path(sys.argv[1]),solar="--solar" in sys.argv)
