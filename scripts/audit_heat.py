"""Collect independent NOAA-20 and NOAA-21 granules and WFIGS point reports for review."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
from threading import Lock

import pandas as pd
import requests
import earthaccess as ea

DOWNLOAD = Lock()
ROOT = Path("data/raw/audit")
URL = "https://services3.arcgis.com/T4QMspbfLg3qTGWY/arcgis/rest/services/WFIGS_Incident_Locations/FeatureServer/0/query"


def collect(row):
    t = pd.to_datetime(row.granule_id[10:22], format="%Y%j.%H%M")
    key = f"{row.granule_id[10:22]}_{row.latitude:.4f}_{row.longitude:.4f}"
    hrs = pd.Timedelta(hours=3)
    x,y = float(row.longitude),float(row.latitude)
    for product, suffix in [("VJ114IMG",""),("VJ214IMG","_21")]:
        catalog = ROOT/(key+suffix+".json")
        if catalog.exists():
            continue
        granules = ea.search_data(short_name=product,version="002",point=(x,y),
                                  temporal=((t-hrs).isoformat(),(t+hrs).isoformat()))
        files = {g.data_links()[0].split("/")[-1]:g for g in granules}
        with DOWNLOAD:
            pending = [g for name,g in files.items() if not (ROOT/name).exists()]
            if pending:
                ea.download(pending,str(ROOT),threads=3,show_progress=False)
            if not all((ROOT/name).exists() for name in files):
                raise RuntimeError("Incomplete download")
            catalog.write_text(json.dumps(sorted(files)))
    output = ROOT/(key+"_points.json")
    if not output.exists():
        day = pd.Timedelta(days=1)
        params = dict(f="json",geometry=f"{x},{y}",geometryType="esriGeometryPoint",inSR=4326,
            distance=3000,units="esriSRUnit_Meter",outSR=4326,spatialRel="esriSpatialRelIntersects",
            outFields="FireDiscoveryDateTime,IncidentName,IncidentTypeCategory,UniqueFireIdentifier",
            where=f"FireDiscoveryDateTime >= TIMESTAMP '{t-7*day}' AND FireDiscoveryDateTime <= TIMESTAMP '{t+day}'")
        data = requests.get(URL,params=params,timeout=60).json()
        if "features" not in data or data.get("exceededTransferLimit"):
            raise ValueError(str(data)[:200])
        output.write_text(json.dumps(data["features"]))
    print(key,catalog.exists(),len(json.loads(output.read_text())),flush=True)


def attempt(row):
    try:
        collect(row)
    except Exception as e:
        print(type(e).__name__,flush=True)
        return False
    return True


if __name__=="__main__":
    ROOT.mkdir(parents=True,exist_ok=True)
    if not ea.login(strategy="netrc").authenticated:
        raise RuntimeError("NASA login required")
    d = pd.read_csv(ROOT/"cases.csv")
    with ThreadPoolExecutor(4) as pool:
        if not all(list(pool.map(attempt,d.itertuples()))):
            raise RuntimeError("Incomplete audit. Rerun to resume.")
