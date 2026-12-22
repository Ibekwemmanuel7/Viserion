"""Precompute the original WFIGS protocol independently of model selection."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import shapely

from .landcover import sample
from .wfigs import buffered, references

BASE = Path("data/raw/viirs_test")


def prepare(year):
    polygons = Path(f"data/raw/wf{year}.geojson").read_bytes()
    geoms, events = buffered(json.loads(polygons)["features"])
    root = BASE/str(year)
    root.mkdir(exist_ok=True,parents=True)
    (root/"events.json").write_text(json.dumps(events))
    (root/"perimeters.wkb").write_bytes(shapely.to_wkb(shapely.GeometryCollection(geoms)))
    (root/"snapshot.txt").write_text(hashlib.sha256(polygons).hexdigest())
    print(year,len(geoms),flush=True)


def match(year):
    root = BASE/str(year)
    frame = pd.read_parquet(root/"pixels.parquet")
    frame["igbp"] = sample(frame)
    geoms = shapely.from_wkb((root/"perimeters.wkb").read_bytes()).geoms
    events = json.loads((root/"events.json").read_text())
    if len(events)!=len(geoms):
        raise ValueError("Mismatched perimeters")
    matched = references(frame,[],prepared=(list(geoms),events))
    matched.to_parquet(root/"reference.parquet",index=False)


if __name__=="__main__":
    for year in [2024,2025]:
        prepare(year)
