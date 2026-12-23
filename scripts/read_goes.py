"""Read GOES-18 fire masks using the geostationary projection in each granule."""
from pathlib import Path
import json
import netCDF4
import numpy as np
import pandas as pd
from pyproj import Proj, Geod
from scripts.goes_check import targets, DEST


def check(row):
    t = pd.Timestamp(row["utc"])
    scans = []
    for path in sorted(DEST.glob("*.nc")):
        start = pd.to_datetime(path.name.split("_s")[1][:13],format="%Y%j%H%M%S",utc=True)
        if abs(start-t)>pd.Timedelta(minutes=40):
            continue
        with netCDF4.Dataset(path) as f:
            mid = pd.Timestamp(f.time_coverage_start)+(pd.Timestamp(f.time_coverage_end)-pd.Timestamp(f.time_coverage_start))/2
            if abs(mid-t)>pd.Timedelta(minutes=30):
                continue
            p = f["goes_imager_projection"]
            h = p.perspective_point_height
            proj = Proj(proj="geos",h=h,lon_0=p.longitude_of_projection_origin,
                        a=p.semi_major_axis,b=p.semi_minor_axis,sweep=p.sweep_angle_axis)
            x,y = proj(row["longitude"],row["latitude"])
            xs,ys = np.asarray(f["x"][:],float)*h,np.asarray(f["y"][:],float)*h
            i,j = np.argmin(abs(ys-y)),np.argmin(abs(xs-x))
            mask = np.asarray(f["Mask"][i-3:i+4,j-3:j+4])
            lon,lat = proj(*np.meshgrid(xs[j-3:j+4],ys[i-3:i+4]),inverse=True)
            dist = Geod(ellps="WGS84").inv(np.full_like(lon,row["longitude"]),
                np.full_like(lat,row["latitude"]),lon,lat)[2]
            fire = (((mask>=10)&(mask<=15))|((mask>=30)&(mask<=35))) & (dist<=4000)
            hits = [dict(meters=round(dist[a,b]),code=int(mask[a,b])) for a,b in zip(*np.where(fire))]
            scans.append(dict(file=path.name,midpoint=mid.isoformat(),center=int(mask[3,3]),hits=hits))
    if not scans:
        raise ValueError("Missing GOES scans")
    print(t,len(scans),[a["center"] for a in scans], [a["hits"] for a in scans if a["hits"]])
    return dict(**row,scans=scans)


if __name__=="__main__":
    Path("docs/goes.json").write_text(json.dumps([check(r) for r in targets()],indent=2)+"\n")
