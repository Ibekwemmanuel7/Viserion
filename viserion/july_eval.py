"""Score a separate July 2026 sample using frozen rules and a July-only history."""
from pathlib import Path
import json
import pandas as pd
import shapely
from .evaluate import measures
from .industrial import industrial
from .infrastructure import assess
from .infrastructure_eval import counts
from .repeat import screen
from .visit_eval import first_granule


def run():
    root = Path("data/raw/july_sample/2026")
    d = pd.read_parquet(root/"reference.parquet")
    manifest = json.loads((root/"manifest.json").read_text())
    if not d.date.between("2026-07-01","2026-07-31").all():
        raise ValueError("Sample outside July")
    e = assess(d)
    s = screen(d)
    report = dict(rows=len(d),dates=sorted(d.date.unique().tolist()),
                  perimeter_sha256=(root/"snapshot.txt").read_text(),catalog=len(manifest),
                  unavailable=sum(not (root/name).exists() for name in manifest))
    for key,flag in (("single",s.score>=.27),("priority",s.candidate)):
        m = {}
        for label,r in [("legacy",e.legacy_review),("revised",e.infrastructure_review)]:
            m[label] = measures(d,(flag & ~r).to_numpy())
            m[label]["fire_diversions"] = int((flag & r & d.reference.eq(1)).sum())
            m[label]["review_rows"] = int((flag & r).sum())
        report[key] = m
    sites = pd.read_parquet("data/raw/expanded.parquet")
    polygons = list(shapely.from_wkb((root/"perimeters.wkb").read_bytes()).geoms)
    dist,ids,near = industrial(d,sites,polygons)
    sample = pd.DataFrame(dict(granule_id=d.granule_id,facility=ids,single=s.score>=.27,
        priority=s.candidate,legacy=e.legacy_review,review=e.infrastructure_review))
    report["first_in_month"] = counts(first_granule(sample[(dist[:,0]<=500)&(dist[:,1]>500)&~near]))
    Path("docs/july_sample.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(report)


if __name__=="__main__":
    run()
