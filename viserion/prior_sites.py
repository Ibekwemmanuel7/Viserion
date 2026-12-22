"""Build an optional pre-training thermal history from 2018-2020 VIIRS only."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from .portable import MODEL, spatial


def build(tables):
    frames = []
    for year in (2018,2019,2020):
        d = pd.read_parquet(tables/f"viirs_fp_v2_{year}.parquet",columns=["date","latitude","longitude"])
        d["date"] = pd.to_datetime(d.date).dt.normalize()
        if not (d.date.dt.year==year).all():
            raise ValueError("Wrong source year")
        xy,_ = spatial(d)
        x,y = np.floor(xy/500).astype(int).T
        frames.append(pd.DataFrame(dict(day=d.date,year=year,site=x*100000+y)))
    summary = pd.concat(frames).groupby("site")[["day","year"]].nunique()
    cells = sorted(summary.index[(summary.year>=2)&(summary.day>=6)].tolist())
    (MODEL/"prior_sites.json").write_text(json.dumps(cells)+"\n")
    print(len(cells))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tables",type=Path)
    build(parser.parse_args().tables)
