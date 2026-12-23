"""Separate July 2026 validation sample. Keep partial season caches isolated."""
from pathlib import Path
from scripts import viirs_seasons as viirs, fetch_wfigs
from viserion import seasons

if __name__=="__main__":
    viirs.RAW = seasons.BASE = Path("data/raw/july_sample")
    viirs.acquire(2026, ("2026-07-01T00:00:00Z","2026-07-31T23:59:59Z"))
    viirs.extract(2026)
    fetch_wfigs.fetch(2026,Path("data/raw"))
    seasons.prepare(2026)
    seasons.match(2026)
