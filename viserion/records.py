"""Build static 2020 context and audit cases separately against later public records."""
import hashlib
import json
import zipfile
from pathlib import Path
import pandas as pd
from pyproj import Geod
from .registry import RAW, region, load_sheet
from .infrastructure import MODEL

SOURCES = {
    "nei23.zip": "https://gaftp.epa.gov/Air/nei/2023/data_summaries/eis_report_38234_2023NEI_facility_summary_21jul2026.zip",
    "nei20.zip": "https://gaftp.epa.gov/Air/nei/2020/data_summaries/Facility%20Level%20by%20Pollutant.zip",
    "denue02.zip": "https://www.inegi.org.mx/contenidos/masiva/denue/denue_02_csv.zip",
    "tri2024.csv": "https://data.epa.gov/efservice/downloads/tri/mv_tri_basic_download/2024_US/csv"
}
SOURCES.update({"eia923_2024.zip":"https://www.eia.gov/electricity/data/eia923/archive/xls/f923_2024.zip","eia923_2025.zip":"https://www.eia.gov/electricity/data/eia923/archive/xls/f923_2025.zip"})
SOURCES["eia8602023.zip"] = "https://www.eia.gov/electricity/data/eia860/archive/xls/eia8602023.zip"
SOURCES["solar.zip"] = "https://energy.usgs.gov/uspvdb/assets/data/uspvdbGeoJSON.zip"
INDUSTRIES = ("21","22","31","32","33","562")
DOCS = Path("docs")


def nei(year):
    cols = ["eis facility id","site name","primary naics code","site latitude","site longitude",
            "pollutant code","emissions uom","total emissions"]
    with zipfile.ZipFile(RAW/f"nei{year}.zip") as z:
        name, = [k for k in z.namelist() if k.endswith(".csv")]
        with z.open(name) as f:
            chunks = pd.read_csv(f,encoding="latin1",dtype=str,usecols=cols,chunksize=100000)
            a = pd.concat([c[c["pollutant code"].isin(["CO","NOX"])] for c in chunks])
    a = region(a.rename(columns=dict(zip(cols,["id","name","sector","latitude","longitude","code","unit","tons"]))))
    a = a[a.sector.str.startswith(INDUSTRIES,na=False) & (a.unit=="TON")].copy()
    a["tons"] = pd.to_numeric(a.tons)
    a = a[a.tons>0].sort_values("tons",ascending=False)
    return a.drop_duplicates("id")


def records():
    tri = pd.read_csv(RAW/"tri2024.csv",encoding="latin1",dtype=str,
        usecols=["2. TRIFD","4. FACILITY NAME","12. LATITUDE","13. LONGITUDE","30. PRIMARY NAICS"])
    tri.columns = ["id","name","latitude","longitude","sector"]
    with zipfile.ZipFile(RAW/"denue02.zip") as z:
        with z.open("conjunto_de_datos/denue_inegi_02_.csv") as f:
            mx = pd.read_csv(f,encoding="latin1",dtype=str,
                usecols=["ID","CODIGO_ACT","LATITUD","LONGITUD","FECHA_ALTA"])
    mx.columns = ["id","sector","latitude","longitude","listed"]
    return {"NEI 2023":nei(23),"TRI 2024":region(tri.drop_duplicates("id")),"DENUE 2026":region(mx)}


def add_solar(rows):
    import shapely
    from shapely.geometry import shape
    with zipfile.ZipFile(RAW/"solar.zip") as z:
        file, = [n for n in z.namelist() if n.endswith(".geojson")]
        features = json.loads(z.read(file))["features"]
    tree = shapely.STRtree([shape(feature["geometry"]) for feature in features])
    for row in rows:
        point = shapely.Point(row["longitude"],row["latitude"])
        for i in tree.query(point,predicate="intersects"):
            a = features[i]["properties"]
            if 0 < (a["p_year"] or 0) <= int(row["utc"][:4]):
                row["matches"].append(dict(source="USPVDB v4",name=a["p_name"],id=a["eia_id"],
                                           year=a["p_year"],meters=0))


def add_generation(rows):
    import openpyxl
    plants = load_sheet(RAW/"eia8602023.zip","2___Plant_Y2023.xlsx",1,
                        ["Plant Code","Plant Name","Latitude","Longitude"])
    plants.columns = ["id","name","latitude","longitude"]
    plants = region(plants)
    geod = Geod(ellps="WGS84")
    for year in (2024,2025):
        requests = {}
        for row in rows:
            if not row["utc"].startswith(str(year)):
                continue
            month = int(row["utc"][5:7])
            for hit in row["matches"]:
                if hit["source"]=="USPVDB v4":
                    requests.setdefault(hit["id"],[]).append((month,hit))
            for plant in plants.itertuples():
                m = geod.inv(row["longitude"],row["latitude"],plant.longitude,plant.latitude)[2]
                if m <= 500:
                    match = dict(source="EIA-860 2023",id=int(plant.id),name=plant.name,meters=round(m))
                    row["matches"].append(match)
                    requests.setdefault(int(plant.id),[]).append((month,match))
        if not requests:
            continue
        with zipfile.ZipFile(RAW/f"eia923_{year}.zip") as z:
            member, = [n for n in z.namelist() if "2_3_4_5" in n]
            with z.open(member) as f:
                book = openpyxl.load_workbook(f,read_only=True,data_only=True)
                it = book["Page 1 Generation and Fuel Data"].iter_rows(min_row=6,values_only=True)
                headers = next(it)
                for line in it:
                    for month,match in requests.get(line[0],[]):
                        col = headers.index("Netgen\n"+pd.Timestamp(year,month,1).month_name())
                        if isinstance(line[col],(float,int)):
                            match["monthly_mwh"] = round(match.get("monthly_mwh",0)+line[col],3)
                book.close()


def audit():
    prior = nei(20)
    context = prior[prior.tons>=1].sort_values("id")
    context[["latitude","longitude"]].to_csv(MODEL/"nei2020.csv",index=False,lineterminator="\n")
    print("context",len(context),flush=True)
    sources = records()
    rows = []
    geod = Geod(ellps="WGS84")
    for r in json.loads((DOCS/"heat_audit.json").read_text()):
        if not r["original"] or r["reports"] or r["heat"]:
            continue
        row = {k:r[k] for k in ["utc","latitude","longitude","granule"]}
        row["matches"] = []
        for source,d in sources.items():
            nearby = d[(d.latitude-r["latitude"]).abs().lt(.01)&(d.longitude-r["longitude"]).abs().lt(.015)
                       &d.sector.str.startswith(INDUSTRIES,na=False)]
            for site in nearby.itertuples():
                m = geod.inv(r["longitude"],r["latitude"],site.longitude,site.latitude)[2]
                if m>500 or (source=="DENUE 2026" and site.listed>r["utc"][:7]):
                    continue
                hit = dict(source=source,id=site.id,sector=site.sector,meters=round(m))
                if source=="DENUE 2026":
                    hit["listed"] = site.listed
                else:
                    hit["name"] = site.name
                row["matches"].append(hit)
        rows.append(row)
        if row["matches"]:
            print(row["utc"],row["matches"][:3])
    if len(rows)!=21:
        raise ValueError("Case set changed")
    add_solar(rows)
    add_generation(rows)
    meta = {k:dict(url=v,sha256=hashlib.sha256((RAW/k).read_bytes()).hexdigest()) for k,v in SOURCES.items()}
    (DOCS/"records.json").write_text(json.dumps(dict(sources=meta,rows=rows),allow_nan=False,indent=2)+"\n")


if __name__=="__main__":
    audit()
