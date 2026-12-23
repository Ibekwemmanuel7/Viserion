"""Check incremental diversions against WFIGS discovery points, without using them for inference."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import pandas as pd
import requests
from pyproj import Geod

from scripts.audit_heat import URL
from viserion.heat_audit import timestamp


def check(row):
    t = timestamp(row.granule_id)
    x,y = row.longitude,row.latitude
    hours = pd.Timedelta(hours=1)
    params = dict(f="json",geometry=f"{x},{y}",geometryType="esriGeometryPoint",inSR=4326,
        distance=1500,units="esriSRUnit_Meter",outSR=4326,spatialRel="esriSpatialRelIntersects",
        outFields="FireDiscoveryDateTime,IncidentTypeCategory,UniqueFireIdentifier",
        where=f"FireDiscoveryDateTime >= TIMESTAMP '{t-hours}' AND FireDiscoveryDateTime <= TIMESTAMP '{t+hours}'")
    data = requests.get(URL,params=params,timeout=60).json()
    if "features" not in data or data.get("exceededTransferLimit"):
        raise ValueError("Incomplete WFIGS response")
    matches = []
    for r in data["features"]:
        a,g = r["attributes"],r["geometry"]
        m = Geod(ellps="WGS84").inv(x,y,g["x"],g["y"])[2]
        if a["IncidentTypeCategory"]=="WF" and m<=1000:
            matches.append(a["UniqueFireIdentifier"])
    return dict(granule=row.granule_id,latitude=round(y,5),longitude=round(x,5),reports=matches)


if __name__=="__main__":
    import sys
    solar = "--solar" in sys.argv
    facility = "--facility" in sys.argv or solar
    folders = ["viirs_test/2024","viirs_test/2025","july_sample/2026","late_sample/2026"]
    if facility:
        folders.append("early_sample/2026")
    filename = "solar_checks.csv" if solar else "facility_checks.csv" if facility else "new_checks.csv"
    cases = pd.concat([pd.read_csv(Path("data/raw")/f/filename) for f in folders])
    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(check,cases.itertuples()))
    print(len(rows),[r for r in rows if r["reports"]])
    Path("docs/solar_checks.json" if solar else "docs/facility_checks.json" if facility else "docs/emissions_checks.json").write_text(json.dumps(rows,indent=2)+"\n")
