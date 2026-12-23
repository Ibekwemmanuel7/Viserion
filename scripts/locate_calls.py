"""Reconcile NFIRS street references with Census TIGER/Line edges without publishing addresses."""
import json
import zipfile
from pathlib import Path
import pyogrio
import shapely
from pyproj import Geod

RAW = Path("data/raw")
# Candidate keys selected after reviewing locality, street and alarm time.
CASES = {
    "2024-05-13":("04013","AZ_08203_05132024_203853_0"),
    "2024-07-20":("06067","CA_34090_07202024_4137534_0"),
    "2024-10-22":("06029","CA_15010_10222024_2449194_0"),
    "2025-06-02":("06029","CA_15010_06022025_2526080_0"),
}


def streets(county,x,y):
    folder = RAW/"tiger"
    folder.mkdir(exist_ok=True)
    stem = "tl_2024_"+county+"_edges"
    with zipfile.ZipFile(RAW/(county+"edges.zip")) as z:
        for ext in [".shp",".dbf",".shx",".prj"]:
            dest = folder/(stem+ext)
            if not dest.exists():
                dest.write_bytes(z.read(dest.name))
    return pyogrio.read_dataframe(folder/(stem+".shp"),bbox=(x-.02,y-.02,x+.02,y+.02))


def locate(r):
    date = r["utc"][:10]
    case = {k:r[k] for k in ("utc","latitude","longitude","granule")}
    case["report"] = None
    if date not in CASES:
        return case
    county,key = CASES[date]
    call = json.loads((RAW/("calls"+date[:4]+".json")).read_text())[key]
    x,y = r["longitude"],r["latitude"]
    roads = streets(county,x,y)
    def lines(name):
        return shapely.union_all(roads[roads.FULLNAME==name].geometry.values)
    name = call["STREETNAME"]
    if call["X_STREET"]:
        a = name.title()+" "+call["STREETTYPE"].title()
        b = call["X_STREET"].title().replace(" Av"," Ave")
    elif not call["NUM_MILE"]:
        tokens = name.title().split()
        a = " ".join(tokens[2:])+" "+call["STREETTYPE"].title()
        b = " ".join(tokens[:2])
    else:
        a = call["STREET_PRE"]+" "+name.title()+" "+call["STREETTYPE"].title()
        b = None
    if b:
        pt = lines(a).intersection(lines(b))
        if pt.is_empty or pt.geom_type!="Point":
            raise ValueError((date,str(pt),roads.FULLNAME.dropna().unique()[:20]))
        method = "street intersection"
    else:
        number = int(call["NUM_MILE"])
        ranges = []
        for road in roads[roads.FULLNAME==a].itertuples():
            for side in ("L","R"):
                lo,hi = (str(getattr(road,side+k)) for k in ("FROMADD","TOADD"))
                if lo.isdigit() and hi.isdigit():
                    ranges.append((int(lo),int(hi),road.geometry))
        best = min(ranges,key=lambda v:min(abs(v[0]-number),abs(v[1]-number)))
        addr = min(best[:2],key=lambda v:abs(v-number))
        if abs(addr-number)>50:
            raise ValueError("Address too far outside known range")
        pt = shapely.Point(best[2].coords[0 if addr==best[0] else -1])
        method = "nearby street range endpoint"
    meters = Geod(ellps="WGS84").inv(x,y,pt.x,pt.y)[2]
    case["report"] = dict(department=call["dept"],type=call["code"],minutes=call["minutes"],
                          meters=round(meters),method=method)
    print(date,case["report"],flush=True)
    return case


if __name__=="__main__":
    cases = [locate(r) for r in json.loads(Path("docs/goes.json").read_text())]
    Path("docs/local_calls.json").write_text(json.dumps(cases,indent=2)+"\n")
