"""Local-only NFIRS all-incident search. Do not publish intermediate records."""
import csv
from datetime import datetime
import io
import json
import shutil
import tempfile
import zipfile
import zipfile_deflate64
from scripts.local_calls import ROOT, PLACES


def run(year):
    cases = [r for r in json.loads(open("docs/local_replay.json").read()) if not r["report"]]
    times = {}
    for r in cases:
        if r["utc"].startswith(str(year)):
            state,offset = PLACES[r["utc"][:10]]
            utc = datetime.fromisoformat(r["utc"][:19])
            times[state,utc.strftime("%m%d%Y")] = (utc.hour-offset)*60+utc.minute
    states = tuple(b'"'+s.encode()+b'_' for s,_ in times)
    dates = tuple(("_"+d+"_").encode() for _,d in times)
    with tempfile.TemporaryFile(dir=ROOT) as temp, zipfile.ZipFile(ROOT/f"all{year}.zip") as source:
        with source.open(next(k for k in source.namelist() if k.lower().endswith(".zip"))) as packed:
            shutil.copyfileobj(packed,temp,1024*1024)
        z = zipfile.ZipFile(temp)
        def read(name):
            with z.open(name+".txt") as f:
                header = next(f).decode("latin1")
                def lines():
                    yield header
                    for line in io.BufferedReader(f,buffer_size=1024*1024):
                        if line.startswith(states) and any(day in line[:45] for day in dates):
                            yield line.decode("latin1")
                yield from csv.DictReader(lines(),delimiter="^")
        with z.open("fdheader.txt") as f:
            departments = {(r["STATE"],r["FDID"]):r["FD_NAME"] for r in csv.DictReader(io.TextIOWrapper(f,encoding="latin1"),delimiter="^")}
        print(year,"departments",len(departments),flush=True)
        selected = {}
        for r in read("basicincident"):
            local = times.get((r["STATE"],r["INC_DATE"]))
            if local is None or not r["ALARM"] or r["INC_TYPE"].startswith("3"):
                continue
            stamp = datetime.strptime(r["ALARM"],"%m%d%Y%H%M")
            minutes = stamp.hour*60+stamp.minute-local
            if -180<=minutes<=60:
                selected[r["INCIDENT_KEY"]] = dict(minutes=minutes,code=r["INC_TYPE"],dept=departments.get((r["STATE"],r["FDID"])))
        print(year,len(selected),flush=True)
        for r in read("incidentaddress"):
            key = r["INCIDENT_KEY"]
            if key in selected:
                selected[key].update({k:r[k] for k in ("CITY","ZIP5","STREETNAME","X_STREET")})
        (ROOT/f"nonmedical{year}.json").write_text(json.dumps(selected))
        z.close()


if __name__=="__main__":
    for year in (2024,2025):
        run(year)
