"""Recheck five cases without publishing raw NFIRS incident addresses."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyogrio
from pyproj import Geod
from shapely import Point, union_all
from shapely.ops import nearest_points
from viserion.unseen_eval import WINDOWS, RAW

# Follow-up leads selected by state, date, locality, call classification and street.
LEADS = {
    "2024-05-11":("49049","631",59,"S Spinnaker Bay Dr","Authorized burn"),
    "2024-09-07":("06081","551",-12,"I- 280","Police assistance"),
    "2025-06-03":("53015","611",25,"Meeker Dr","Canceled response"),
    "2025-06-09":("41047","153",-126,"Belle Passi Rd NE","Construction or demolition landfill fire"),
}
GEOD = Geod(ellps="WGS84")


def followup(r):
    key = r["utc"][:10]
    county,code,minutes,street,label = LEADS[key]
    reports = json.loads((RAW/f"nonmedical{key[:4]}.json").read_text())
    if not any(v["code"]==code and v["minutes"]==minutes and f"_{key[5:7]}{key[8:]}{key[:4]}_" in k
               for k,v in reports.items()):
        raise ValueError("Missing lead")
    roads = pyogrio.read_dataframe(RAW/"tiger"/f"tl_2024_{county}_edges.shp",
                                   where=f"FULLNAME = '{street}'")
    pt = Point(r["longitude"],r["latitude"])
    line = union_all(roads.geometry.values)
    close = nearest_points(pt,line)[1]
    distance = GEOD.inv(pt.x,pt.y,close.x,close.y)[2]
    return dict(utc=r["utc"],latitude=pt.y,longitude=pt.x,code=code,lead=label,
                alarm_minutes=minutes,road_m=round(distance),signals=[])


def run(tables):
    results = [followup(r) for r in json.loads(Path("docs/local_replay.json").read_text()) if not r["report"]]
    print(results,flush=True)
    sources = [(f"S-NPP {year}",tables/f"viirs_fp_v2_{year}.parquet") for year in range(2018,2024)]
    sources += [("S-NPP",RAW/f/"reference.parquet") for f in WINDOWS.values()]
    sources.append(("NOAA-20",RAW/"noaa20/2026/reference.parquet"))
    for label,file in sources:
        d = pd.read_parquet(file,columns=["granule_id","latitude","longitude","date"])
        for r in results:
            x,y = r["longitude"],r["latitude"]
            for a in d[(d.longitude-x).abs().lt(.01)&(d.latitude-y).abs().lt(.01)].itertuples():
                m = GEOD.inv(x,y,a.longitude,a.latitude)[2]
                date = str(a.date)[:10]
                if m<=500 and date!=r["utc"][:10]:
                    r["signals"].append(dict(sensor=label,date=date,meters=round(m),granule=a.granule_id))
    Path("docs/dispatch.json").write_text(json.dumps(results,indent=2)+"\n")


if __name__=="__main__":
    run(Path(sys.argv[1]))
