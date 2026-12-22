"""Paired evaluation on original holdouts and an independent EPA facility inventory."""
from pathlib import Path
import hashlib
import io
import json
import zipfile

import numpy as np
import pandas as pd
import shapely
from scipy.spatial import cKDTree

from .evaluate import measures
from .portable import spatial
from .repeat import screen
from .seasons import BASE
from .wfigs import ROOT

ARCHIVE = Path("data/raw/epa2023.zip")
URL = "https://www.epa.gov/system/files/other-files/2024-10/2023_data_summary_spreadsheets.zip"


def inventory():
    with zipfile.ZipFile(ARCHIVE) as z:
        data = pd.read_excel(io.BytesIO(z.read("ghgp_data_2023.xlsx")),
            sheet_name="Direct Point Emitters",header=3,
            usecols=["Facility Id","Latitude","Longitude","Primary NAICS Code",
                     "Total reported direct emissions"])
    data.columns = data.columns.str.lower()
    sites = data.loc[data["primary naics code"].astype(str).str[:2].isin(["21","22","31","32","33"])
                     & (data["total reported direct emissions"]>0)
                     & data.latitude.between(32,49)&data.longitude.between(-125,-109)]
    if sites["facility id"].duplicated().any() or sites.empty:
        raise ValueError("Invalid EPA facility keys")
    return sites.reset_index(drop=True)


def industrial(d,sites,polygons):
    xy,_ = spatial(d)
    facilities,_ = spatial(sites)
    tree = cKDTree(facilities)
    distance,index = tree.query(xy,k=2)
    # Exclude mapped fires at any date, regardless of recurrence labels.
    near = np.zeros(len(d),bool)
    _,point = shapely.STRtree(shapely.points(xy)).query(polygons,predicate="intersects")
    near[point] = True
    return distance,index[:,0],near


def paired(d,s,unseen):
    before,after = s.baseline.to_numpy(),s.candidate.to_numpy()
    report = {"baseline":measures(d,before),"updated":measures(d,after)}
    for name,mask in [("unseen",unseen),("all",np.ones(len(d),bool))]:
        recurrent = mask&(d.reference.to_numpy()==0)
        report[name] = dict(recurring=int(recurrent.sum()),before=int(before[recurrent].sum()),
                            after=int(after[recurrent].sum()),
                            unresolved_review=int((mask&(d.reference.to_numpy()<0)&before&~after).sum()))
    return report


def facility_metrics(mask,ids,s):
    base = s.baseline.to_numpy()[mask]
    new = s.candidate.to_numpy()[mask]
    return dict(rows=int(mask.sum()),sites=int(np.unique(ids[mask]).size),
                before=int(base.sum()),after=int(new.sum()),
                sites_changed=int(np.unique(ids[mask][base&~new]).size))


def evaluate(year,sites,history,earlier):
    root = BASE/str(year)
    d = pd.read_parquet(root/"reference.parquet")
    s = screen(d)
    unseen = ~d.site.isin(history).to_numpy()
    report = paired(d,s,unseen)
    # Do not count old hotspots as entirely new areas.
    novel = unseen & ~s.near_2018_20_site.to_numpy()
    report["outside_prior_index"] = paired(d,s,novel)["unseen"]
    strict = novel & ~d.site.isin(earlier).to_numpy()
    report["absent_2018_23"] = paired(d,s,strict)["unseen"]
    report["wildfire_rows_to_review"] = int(((d.reference==1)&s.repeat_review).sum())
    report["review_count"] = int(s.repeat_review.sum())
    report["new_cell_incidents"] = {k:measures(d[unseen],s.loc[unseen,k].values)
                                    for k in ("baseline","candidate")}
    reference = json.loads(Path("docs/holdout.json").read_text())[str(year)]
    if report["baseline"] != reference["all"]["ensemble"]:
        raise ValueError("Baseline replay differs from published metrics")
    polygons = shapely.from_wkb((root/"perimeters.wkb").read_bytes())
    distances,ids,near = industrial(d,sites,list(polygons.geoms))
    for radius in (375,500,750):
        valid = (distances[:,0]<=radius)&(distances[:,1]>radius)&~near
        report[str(radius)] = {key:facility_metrics(valid&mask,ids,s) for key,mask in
            [("all",np.ones(len(d),bool)),("unseen",unseen),("outside_prior_index",novel),("absent_2018_23",strict),("no_prior_days",s.prior_days.values==0)]}
    print(year,report["updated"],report["unseen"],report["500"],flush=True)
    return report


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tables",type=Path)
    args = parser.parse_args()
    old = []
    for year in [2018,2019,2020]:
        table = pd.read_parquet(args.tables/f"viirs_fp_v2_{year}.parquet",columns=["latitude","longitude"])
        xy,_ = spatial(table)
        x,y = np.floor(xy/500).astype(int).T
        old.append(x*100000+y)
    earlier = np.unique(np.concatenate(old))
    sites = inventory()
    history = pd.concat([pd.read_parquet(ROOT/f"{y}.parquet",columns=["site"]).site
                         for y in (2021,2022,2023)])
    report = dict(epa_url=URL,epa_sha256=hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
                  facilities=len(sites))
    for year in (2024,2025):
        report[str(year)] = evaluate(year,sites,history,earlier)
    Path("docs/industrial.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
