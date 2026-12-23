"""Prepare a fresh NOAA-20 sample, preserving the July WFIGS snapshot."""
import shutil
from pathlib import Path
from scripts import viirs_seasons as viirs
from viserion import seasons


if __name__=="__main__":
    viirs.RAW = seasons.BASE = Path("data/raw/noaa20")
    viirs.acquire(2026, product="VJ114IMG")
    viirs.extract(2026)
    for name in ("events.json","perimeters.wkb","snapshot.txt"):
        shutil.copyfile(Path("data/raw/july_sample/2026")/name,viirs.RAW/"2026"/name)
    seasons.match(2026)
