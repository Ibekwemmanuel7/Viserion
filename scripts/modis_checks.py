"""Check residual cases against Terra and Aqua active fire pixels."""
from pathlib import Path
import json
import earthaccess as ea
import pandas as pd
from pyhdf.SD import SD, SDC
from pyproj import Geod
from scripts.goes_check import targets

ROOT = Path("data/raw/modis_checks")


def check(r):
    t = pd.Timestamp(r["utc"]).tz_localize(None)
    delta = pd.Timedelta(hours=4)
    x,y = r["longitude"],r["latitude"]
    files = {}
    for product in ("MOD14","MYD14"):
        for g in ea.search_data(short_name=product,version="061",point=(x,y),
                temporal=((t-delta).isoformat(),(t+delta).isoformat())):
            files[g.data_links()[0].split("/")[-1]] = g
    missing = [g for k,g in files.items() if not (ROOT/k).exists()]
    if missing:
        ea.download(missing,str(ROOT),threads=4,show_progress=False)
    hits = []
    for name in sorted(files):
        f = SD(str(ROOT/name),SDC.READ)
        if "FP_latitude" in f.datasets() and f.datasets()["FP_latitude"][1][0]>0:
            for lat,lon in zip(f.select("FP_latitude")[:],f.select("FP_longitude")[:]):
                m = Geod(ellps="WGS84").inv(x,y,lon,lat)[2]
                if m<=1500:
                    hits.append(dict(file=name,meters=round(m)))
        f.end()
    print(t,len(files),hits,flush=True)
    return dict(**r,files=sorted(files),hits=hits)


if __name__=="__main__":
    ROOT.mkdir(exist_ok=True)
    if not ea.login(strategy="netrc").authenticated:
        raise RuntimeError("NASA login required")
    Path("docs/modis_checks.json").write_text(json.dumps([check(r) for r in targets()],indent=2)+"\n")
