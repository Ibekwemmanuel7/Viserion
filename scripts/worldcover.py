"""Prepare an ESA WorldCover 2020 v100 class-50 density layer for the VIIRS region."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path("data/raw/worldcover")
URL = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v100/2020/map/"
TILES = [(lat,west) for lat in range(30,49,3) for west in range(111,127,3)]


def fetch(pair):
    lat,west = pair
    name = f"ESA_WorldCover_10m_2020_v100_N{lat}W{west:03d}_Map.tif"
    path = ROOT/name
    if not path.exists():
        s = requests.Session()
        s.mount("https://",HTTPAdapter(max_retries=Retry(total=4,backoff_factor=1,
            status_forcelist=[429,500,502,503,504])))
        with s.get(URL+name,stream=True,timeout=150) as r:
            if r.status_code==404:
                print("No tile",name,flush=True)
                return name,None
            if r.status_code!=200:
                raise ValueError((name,r.status_code))
            with path.with_suffix(".partial").open("wb") as out:
                for block in r.iter_content(1024**2):
                    out.write(block)
        path.with_suffix(".partial").replace(path)
    with path.open("rb") as src:
        digest = hashlib.file_digest(src,"sha256").hexdigest()
    print(name,path.stat().st_size,flush=True)
    return name,digest


def aggregate():
    import rasterio
    from rasterio.windows import Window
    manifest = json.loads((ROOT/"manifest.json").read_text())
    for name,digest in manifest.items():
        if not digest:
            continue
        target = (ROOT/name).with_suffix(".npy")
        if target.exists():
            continue
        with rasterio.open(ROOT/name) as src:
            if src.shape!=(36000,36000) or src.crs.to_epsg()!=4326:
                raise ValueError(name)
            counts = np.empty((3000,3000),dtype=np.uint8)
            for i in range(0,3000,100):
                a = src.read(1,window=Window(0,i*12,36000,1200))
                counts[i:i+100] = (a==50).reshape(100,12,3000,12).sum((1,3))
            np.save(target,counts)
            print(name,counts.max(),flush=True)


if __name__=="__main__":
    ROOT.mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        manifest = dict(pool.map(fetch,TILES))
    (ROOT/"manifest.json").write_text(json.dumps(manifest,indent=2))
    aggregate()
