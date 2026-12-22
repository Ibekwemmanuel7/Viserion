"""Compare annual source rows with the legacy HDF5 archive and cache."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd


def prior_days(frame):
    """Count distinct earlier UTC observation days in each supplied site."""
    days = pd.to_datetime(frame.date, utc=True, errors="raise").dt.normalize()
    if days.isna().any() or frame.site.isna().any():
        raise ValueError("Missing site or acquisition date")
    return days.groupby(frame.site).rank(method="dense").astype(int)-1


def audit(archive, tables, root):
    cache = root/"cache"
    aux = np.load(cache/"aux.npy", mmap_mode="r")
    labels = np.load(cache/"labels.npy", mmap_mode="r")
    result = {}
    with h5py.File(archive,"r") as f:
        years = f["meta/year"][:]
        if len(years)!=len(labels) or not np.array_equal(np.flatnonzero(years==2023),np.sort(np.load(root/"splits/val_index.npy"))):
            raise ValueError("Archive and validation indices disagree")
        for year in np.unique(years):
            d = pd.read_parquet(tables/f"viirs_fp_v2_{year}.parquet")
            i = np.flatnonzero(years==year)
            sl = slice(i[0],i[-1]+1)
            if len(d)!=len(i) or i[-1]-i[0]+1!=len(i):
                raise ValueError("Expected contiguous annual blocks with matching lengths")
            cols = ["date","granule_id","latitude","longitude"]
            meta = pd.DataFrame({k:f["meta/"+k].asstr()[sl] for k in cols[:2]})
            for k, field in zip(cols[2:],["center_lat","center_lon"]):
                meta[k] = f["meta/"+field][sl]
                d[k] = d[k].astype("float32")
            d["date"] = pd.to_datetime(d.date).dt.strftime("%Y-%m-%d")
            # Never guess between duplicate acquisitions or nearby pixels.
            unique = d.loc[~d.duplicated(cols,keep=False)].set_index(cols)
            idx = unique.index.get_indexer(pd.MultiIndex.from_frame(meta))
            ok = (idx>=0) & ~meta.duplicated(cols,keep=False).to_numpy()
            rows = unique.iloc[idx[ok]]
            actual = i[ok]
            mismatch = ~np.isclose(rows[["BT_I4","BTD"]].values,aux[actual,:2],atol=.001,rtol=0).all(1)
            result[str(year)] = dict(total=len(i),unique_matches=len(rows),
                center_disagreements=int(mismatch.sum()),
                label_disagreements=int((rows.label.values!=labels[actual]).sum()),
                class_zero=int((d.label==0).sum()),
                class_zero_confidence_7=int(((d.label==0)&(d.confidence==7)).sum()),
                all_missing=d.columns[d.isna().all()].tolist())
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("tables",type=Path)
    parser.add_argument("--root",type=Path,default=Path("data"))
    args = parser.parse_args()
    print(json.dumps(audit(args.archive,args.tables,args.root),indent=2))
