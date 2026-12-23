"""New March-April temporal holdout, no changes to scoring."""
import json
import sys
import shutil
from pathlib import Path
from scripts import viirs_seasons as viirs
from viserion import seasons

if __name__ == "__main__":
    winter = "--winter" in sys.argv
    folder = "winter" if winter else "spring"
    period = ("2026-01-01T00:00:00Z","2026-02-28T23:59:59Z") if winter else (
        "2026-03-01T00:00:00Z","2026-04-30T23:59:59Z")
    for sensor in ("VNP14IMG","VJ114IMG"):
        viirs.RAW = seasons.BASE = Path("data/raw")/folder/sensor
        root = viirs.RAW/"2026"
        viirs.acquire(2026,period,sensor)
        files = json.loads((root/"manifest.json").read_text())
        latest = {".".join(n.split(".")[:3]):n for n in sorted(files)}
        if any(not (root/n).is_file() for n in latest.values()):
            raise ValueError("Missing granules")
        viirs.extract(2026, months=(1,2) if winter else (3,4))
        for name in ("events.json","perimeters.wkb","snapshot.txt"):
            shutil.copyfile(Path("data/raw/july_sample/2026")/name,root/name)
        seasons.match(2026)
