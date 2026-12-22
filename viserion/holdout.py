"""Score the frozen model and a conventional row-weighted control on identical rows."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluate import measures
from .portable import MODEL, score, spatial, persistent
from .seasons import BASE, match
from .uncertainty import interval
from .wfigs import ROOT


def compare(d, decision, control):
    return {"ensemble":measures(d,decision),"control":measures(d,control)}


def evaluate(year, history):
    root = BASE/str(year)
    manifest = json.loads((root/"manifest.json").read_text())
    expected = {".".join(name.split(".")[:3]) for name in manifest}
    available = {".".join(name.split(".")[:3]) for name in manifest if (root/name).is_file()}
    if expected!=available:
        raise ValueError(f"Missing acquisitions: {sorted(expected-available)}")
    match(year)
    d = pd.read_parquet(root/"reference.parquet")
    if set(d.incident.dropna()) & set(history.incident.dropna()):
        raise ValueError("Development incident IDs in holdout")
    p,decision,plain = score(d,compare=True)
    control = plain>=.5
    _,reserved = spatial(d)
    unseen = ~d.site.isin(history.site)
    policy = json.loads((MODEL/"policy.json").read_text())
    independent = reserved & ~persistent(d,policy["persistent_cells"])
    days = pd.to_datetime([k.split(".")[1] for k in expected],format="A%Y%j")
    absent = pd.date_range(f"{year}-05-01",f"{year}-10-31").difference(days)
    out = dict(missing_catalog_days=absent.strftime("%Y-%m-%d").tolist(),granules=len(available),catalog_files=len(manifest),days=int(d.date.nunique()),
        rows=len(d),unresolved=int((d.reference<0).sum()),
        unresolved_flagged=int(decision[d.reference<0].sum()),
        snapshot_sha256=(root/"snapshot.txt").read_text(),
        catalog_sha256=hashlib.sha256((root/"manifest.json").read_bytes()).hexdigest(),
        all=compare(d,decision,control),
        wildfire_ci=interval(d,decision,True),recurring_ci=interval(d,decision,False))
    for key,mask in [("reserved_blocks",reserved),("new_cells",unseen),
                     ("reserved_without_history",independent)]:
        out[key] = compare(d[mask],decision[mask],control[mask])
    return out


if __name__=="__main__":
    history = pd.concat([pd.read_parquet(ROOT/f"{year}.parquet",columns=["site","incident"])
                         for year in [2021,2022,2023]])
    results = {"policy_sha256":hashlib.sha256((MODEL/"policy.json").read_bytes().replace(b"\r\n",b"\n")).hexdigest()}
    for y in (2024,2025):
        results[str(y)] = evaluate(y,history)
        print(y,results[str(y)]["all"],flush=True)
    Path("docs/holdout.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
