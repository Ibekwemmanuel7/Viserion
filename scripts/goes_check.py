"""Download NOAA GOES-18 full disk scans bracketing the nine remaining detections."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import requests
import xml.etree.ElementTree as ET
import pandas as pd

DEST = Path("data/raw/goes")
BASE = "https://noaa-goes18.s3.amazonaws.com/"


def targets():
    return [r for r in json.loads(Path("docs/records.json").read_text())["rows"] if not r["matches"]]


def fetch(hour):
    prefix = hour.strftime("ABI-L2-FDCF/%Y/%j/%H/")
    r = requests.get(BASE,params={"list-type":2,"prefix":prefix},timeout=60)
    r.raise_for_status()
    for item in ET.fromstring(r.content).findall("{*}Contents"):
        key = item.findtext("{*}Key")
        path = DEST/Path(key).name
        if not path.exists() or path.stat().st_size!=int(item.findtext("{*}Size")):
            response = requests.get(BASE+key,timeout=90)
            response.raise_for_status()
            path.write_bytes(response.content)
    print(prefix,flush=True)


if __name__=="__main__":
    DEST.mkdir(parents=True,exist_ok=True)
    hours = {(pd.Timestamp(r["utc"])+pd.Timedelta(minutes=m)).floor("h")
             for r in targets() for m in (-30,0,30)}
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(fetch,sorted(hours)))
