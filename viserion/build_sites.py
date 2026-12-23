"""Build spatially separated NEI evaluation sites and package pre-2024 solar boundaries."""
import json
import zipfile
import zlib
import shapely
from shapely.geometry import shape
import pandas as pd
from .infrastructure import MODEL
from .portable import spatial, cKDTree
from .records import nei, RAW


def separated(current, candidates):
    xy = spatial(candidates)[0]
    independent = cKDTree(spatial(current)[0]).query(xy)[0]>1000
    isolated = cKDTree(xy).query(xy,k=2)[0][:,1]>1000
    return candidates.loc[independent & isolated].copy()


def build():
    base = pd.read_parquet(RAW/"expanded.parquet")
    with zipfile.ZipFile(RAW/"solar.zip") as z:
        features = json.loads(z.read("uspvdb_v4_0_20260414.geojson"))["features"]
    polys = []
    for feature in features:
        p = feature["properties"]
        if 0 < (p["p_year"] or 0) <= 2023 and 32<=p["ylat"]<=49 and -125<=p["xlong"]<=-109:
            polys.append(shape(feature["geometry"]))
    (MODEL/"solar.wkb.zlib").write_bytes(zlib.compress(shapely.to_wkb(shapely.GeometryCollection(polys))))
    earlier = nei(20)
    earlier.loc[earlier.tons<1,["latitude","longitude"]].to_csv(MODEL/"small_sources.csv",index=False,lineterminator="\n")
    extra = separated(base,nei(23))
    extra["source"] = "NEI23"
    extra[["id","latitude","longitude"]].to_csv(MODEL/"evaluation_sites.csv",index=False,lineterminator="\n")
    print(len(base),len(extra),len(polys))


if __name__=="__main__":
    build()
