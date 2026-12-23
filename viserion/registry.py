"""Independent 2023 registry cohorts, with conservative spatial exclusions."""
import io
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from .industrial import ARCHIVE, inventory
from .portable import spatial

RAW = Path("data/raw")
SOURCES = {
    "tri2023.csv":"https://data.epa.gov/efservice/downloads/tri/mv_tri_basic_download/2023_US/csv",
    "eia8602023.zip":"https://www.eia.gov/electricity/data/eia860/archive/xls/eia8602023.zip",
}


def load_sheet(path, member, skip, columns):
    with zipfile.ZipFile(path) as archive:
        return pd.read_excel(io.BytesIO(archive.read(member)),header=skip,usecols=columns)


def region(d):
    d = d.copy()
    for col in ["latitude","longitude"]:
        d[col] = pd.to_numeric(d[col],errors="coerce")
    return d[d.latitude.between(32,49)&d.longitude.between(-125,-109)].copy()


def expanded():
    base = inventory()
    base["source"] = "GHGRP"
    frs = load_sheet(ARCHIVE,"ghgp_data_2023.xlsx",3,["Facility Id","FRS Id"])
    ids = frs.loc[frs["Facility Id"].isin(base["facility id"]),"FRS Id"].dropna().astype("int64").astype(str)
    tri = pd.read_csv(RAW/"tri2023.csv",encoding="latin1",dtype=str,
        usecols=["2. TRIFD","3. FRS ID","12. LATITUDE","13. LONGITUDE","30. PRIMARY NAICS"])
    tri.columns = ["id","frs","latitude","longitude","naics"]
    tri = region(tri[tri.naics.str[:2].isin(["21","22","31","32","33"])])
    tri = tri.drop_duplicates("id").dropna(subset=["frs"]).drop_duplicates("frs")
    tri = tri[~tri.frs.isin(ids)].copy()
    tri["source"] = "TRI"
    path = RAW/"eia8602023.zip"
    plants = load_sheet(path,"2___Plant_Y2023.xlsx",1,["Plant Code","Latitude","Longitude"])
    plants.columns = ["id","latitude","longitude"]
    gen = load_sheet(path,"3_1_Generator_Y2023.xlsx",1,["Plant Code","Prime Mover","Status","Energy Source 1"])
    fuels = {"NG","DFO","RFO","BIT","SUB","LIG","WC","PC","BFG","OG","LFG","OBG",
             "WDS","WDL","BLQ","MSW","OBS","OBL","KER","JF","PG","SGC","SGP"}
    operating = gen.loc[gen.Status.eq("OP")&gen["Energy Source 1"].isin(fuels)&gen["Prime Mover"].isin(["CT","GT","IC","ST","CA","CS","CC"]),"Plant Code"]
    plants = region(plants[plants.id.isin(operating)]).drop_duplicates("id")
    plants["source"] = "EIA"
    extra = pd.concat([tri,plants],ignore_index=True)
    xy = spatial(extra)[0]
    far = cKDTree(spatial(base)[0]).query(xy)[0]>1500
    # Retain isolated new sites only. Do not arbitrarily select among co-located reporters.
    isolated = cKDTree(xy).query(xy,k=2)[0][:,1]>1000
    added = extra.loc[far&isolated]
    if not len(added):
        raise ValueError("No independent sites")
    return pd.concat([base,added],ignore_index=True)[["source","latitude","longitude"]]


if __name__=="__main__":
    result = expanded()
    result.to_parquet(RAW/"expanded.parquet",index=False)
    print(result.source.value_counts())
