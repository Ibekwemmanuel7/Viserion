"""Extract time-adjacent fire calls locally from USFA NFIRS Fire Hazmat extracts."""
from pathlib import Path
import csv, io, json, zipfile
from datetime import datetime, timedelta

ROOT = Path("data/raw")
PLACES = {"2024-05-11":("UT",6),"2024-05-13":("AZ",7),"2024-07-20":("CA",7),
          "2024-09-07":("CA",7),"2024-10-22":("CA",7),"2025-06-02":("CA",7),
          "2025-06-03":("WA",7),"2025-06-09":("OR",7)}


def extract(year,targets):
    with zipfile.ZipFile(ROOT/f"fire{year}.zip") as outer:
        z = zipfile.ZipFile(io.BytesIO(outer.read(next(n for n in outer.namelist() if n.endswith(".zip")))))
    def rows(table):
        with z.open(table+".txt") as f:
            yield from csv.DictReader(io.TextIOWrapper(f,encoding="latin1"),delimiter="^")
    deps = {(r["STATE"],r["FDID"]):r["FD_NAME"] for r in rows("fdheader")}
    times = {}
    for d in targets:
        state,offset = PLACES[d["utc"][:10]]
        local = datetime.fromisoformat(d["utc"][:19])-timedelta(hours=offset)
        times[state,local.strftime("%m%d%Y")] = local
    selected = {}
    for r in rows("basicincident"):
        t = times.get((r["STATE"],r["INC_DATE"]))
        if not t or not r["INC_TYPE"].startswith("1") or not r["ALARM"]:
            continue
        minutes = int((datetime.strptime(r["ALARM"],"%m%d%Y%H%M")-t).total_seconds()/60)
        if -180<=minutes<=60:
            selected[r["INCIDENT_KEY"]] = dict(dept=deps.get((r["STATE"],r["FDID"])),minutes=minutes,
                code=r["INC_TYPE"],clear=r["LU_CLEAR"],alarm=r["ALARM"])
    for r in rows("incidentaddress"):
        key = r["INCIDENT_KEY"]
        if key in selected:
            selected[key].update({k:r[k] for k in ("CITY","ZIP5","NUM_MILE","STREET_PRE","STREETNAME","STREETTYPE","STREETSUF","X_STREET")})
    z.close()
    (ROOT/f"calls{year}.json").write_text(json.dumps(selected))
    print(year,len(selected),flush=True)


if __name__=="__main__":
    for year in (2024,2025):
        extract(year,json.loads(Path("docs/goes.json").read_text()))
