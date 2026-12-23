"""Cache complete May-October S-NPP seasons and extract original 375 m detections."""
import argparse
import time
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

RAW = Path("data/raw/viirs_test")
COLS = {"latitude":"latitude","longitude":"longitude","BT_I4":"T4","BT_I5":"T5",
        "BT_I4_bg":"MeanT4","BT_I5_bg":"MeanT5","MAD_I4":"MAD_T4","MAD_I5":"MAD_T5",
        "sol_zen":"SolZenAng","view_zen":"ViewZenAng","frp_mw":"power"}


def acquire(year, window=None, product="VNP14IMG"):
    import earthaccess as e
    if not e.login(strategy="netrc").authenticated:
        raise RuntimeError("Earthdata login required")
    dest = RAW/str(year)
    dest.mkdir(exist_ok=True,parents=True)
    granules = e.search_data(short_name=product,version="002",
        bounding_box=(-125,32,-109,49),temporal=window or (f"{year}-05-01T00:00:00Z",f"{year}-10-31T23:59:59Z"))
    files = {g.data_links()[0].split("/")[-1]:g for g in granules}
    if not files or len(files)!=len(granules):
        raise ValueError("Empty or duplicate catalog")
    (dest/"manifest.json").write_text(json.dumps(sorted(files),indent=2))
    print(year,len(files),round(sum(g.size for g in granules)),"MiB",flush=True)
    latest = {".".join(name.split(".")[:3]):name for name in sorted(files)}
    pending = [files[name] for name in latest.values() if not (dest/name).exists()]
    for i in range(0,len(pending),200):
        try:
            e.download(pending[i:i+200],str(dest),threads=8,show_progress=False)
        except Exception as exc:
            print(year,type(exc).__name__,"retrying missing files after batch",flush=True)
        print(year,min(i+200,len(pending)),len(pending),flush=True)


    for name in latest.values():
        granule = files[name]
        if not (dest/name).exists():
            time.sleep(1)
            try:
                e.download([granule],str(dest),threads=1,show_progress=False)
            except Exception as exc:
                print(name,type(exc).__name__,flush=True)


def extract(year, months=range(5,11)):
    directory = RAW/str(year)
    rows = []
    # CMR may list multiple production versions of one six-minute acquisition.
    versions = {}
    for name in sorted(json.loads((directory/"manifest.json").read_text())):
        key = ".".join(name.split(".")[:3])
        if (directory/name).is_file():
            versions[key] = name
    for name in versions.values():
        day = pd.to_datetime(name.split(".")[1],format="A%Y%j")
        if day.year!=year or day.month not in months:
            continue
        if not (directory/name).is_file():
            print("Unavailable",name,flush=True)
            continue
        with h5py.File(directory/name,"r") as f:
            if "FP_latitude" not in f or not f["FP_latitude"].size:
                continue
            lat,lon = f["FP_latitude"][:],f["FP_longitude"][:]
            keep = (lat>=32)&(lat<=49)&(lon>=-125)&(lon<=-109)
            if not keep.any():
                continue
            d = pd.DataFrame({col:f["FP_"+key][:][keep] for col,key in COLS.items()})
            d["date"] = day.strftime("%Y-%m-%d")
            d["granule_id"] = name
            rows.append(d)
    frame = pd.concat(rows,ignore_index=True)
    frame["BTD"] = frame.BT_I4-frame.BT_I5
    frame.to_parquet(directory/"pixels.parquet",index=False)
    print(year,len(frame),frame.date.nunique(),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline",action="store_true")
    args = parser.parse_args()
    for year in (2024,2025):
        if not args.offline:
            acquire(year)
    for year in (2024,2025):
        extract(year)
