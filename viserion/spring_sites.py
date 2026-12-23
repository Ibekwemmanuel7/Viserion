"""Build an evaluation-only extension before reading spring outcomes."""
from pathlib import Path
import sys
import pandas as pd
import numpy as np
from .cold_eval import sites_and_distances
from .registry import region
from .records import nei
from .unseen_eval import WINDOWS, RAW
from .portable import spatial, cKDTree


def extension(base, candidates):
    xy = spatial(candidates)[0]
    gap = cKDTree(spatial(base)[0]).query(xy)[0]
    neighbor = cKDTree(xy).query(xy,k=2)[0][:,1]
    return candidates.loc[(gap>500)&(neighbor>250)].copy()


def build(tables):
    base = pd.concat([pd.read_parquet(RAW/"expanded.parquet"),pd.read_csv("docs/site_cohort.csv")],
                     ignore_index=True)
    tri = pd.read_csv(RAW/"tri2024.csv",encoding="latin1",dtype=str,
                      usecols=["2. TRIFD","3. FRS ID","12. LATITUDE","13. LONGITUDE","30. PRIMARY NAICS"])
    tri.columns = ["id","frs","latitude","longitude","sector"]
    tri = region(tri[tri.sector.str[:2].isin(["21","22","31","32","33"])])
    tri = tri.dropna(subset=["frs"]).drop_duplicates("id").drop_duplicates("frs")
    fields = ["source","id","latitude","longitude","sector"]
    candidates = pd.concat([nei(23).assign(source="NEI23")[fields],
                            tri.assign(source="TRI24")[fields]],ignore_index=True)
    extra = extension(base,candidates)
    sites = pd.concat([base.assign(added=False),extra.assign(added=True)],ignore_index=True)
    sites = sites_and_distances(tables,sites)
    xy = spatial(sites)[0]
    dev = np.full(len(sites),np.inf)
    for folder in [WINDOWS[k] for k in ("May-Jun","July","Aug-Oct")]+["noaa20/2026"]:
        data = pd.read_parquet(RAW/folder/"reference.parquet",columns=["latitude","longitude"])
        dev = np.minimum(dev,cKDTree(spatial(data)[0]).query(xy)[0])
    sites["development_m"] = dev
    sites["id"] = sites.id.astype(str)
    sites.to_parquet(RAW/"spring_sites.parquet",index=False)
    print(len(base),extra.source.value_counts(),len(sites),flush=True)


if __name__=="__main__":
    build(Path(sys.argv[1]))
