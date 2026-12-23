"""Recover previously unused 2025 observations in the mapped western region."""
from pathlib import Path
import json
import shutil
import sys
from scripts import viirs_seasons as viirs
from viserion import seasons


def fetch(product,window,start,end):
    year = 2025
    viirs.RAW = seasons.BASE = Path("data/raw/coverage")/window/product
    root = viirs.RAW/str(year)
    viirs.acquire(year,(f"{year}-{start}T00:00:00Z",f"{year}-{end}T23:59:59Z"),product)
    names = json.loads((root/"manifest.json").read_text())
    latest = {".".join(n.split(".")[:3]):n for n in sorted(names)}
    if any(not (root/n).is_file() for n in latest.values()):
        raise RuntimeError("Incomplete acquisition")
    viirs.extract(year,months=range(int(start[:2]),int(end[:2])+1))
    for name in ("events.json","perimeters.wkb","snapshot.txt"):
        shutil.copyfile(Path("data/raw/viirs_test/2025")/name,root/name)
    seasons.match(year)


if __name__=="__main__":
    sensor = sys.argv[1]
    if sensor not in ("VNP14IMG","VJ114IMG"):
        raise ValueError(sensor)
    fetch(sensor,"winter","01-01","02-28")
    fetch(sensor,"spring","03-01","04-30")
    fetch(sensor,"autumn","11-01","12-31")
    if sensor=="VJ114IMG":
        fetch(sensor,"early","05-01","06-30")
        fetch(sensor,"late","08-01","10-31")
        fetch(sensor,"summer","07-01","07-31")
