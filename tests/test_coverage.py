from pathlib import Path
import json
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]/"docs"
OUT = ROOT/"coverage"


@pytest.mark.parametrize("sensor",["VNP14IMG","VJ114IMG"])
@pytest.mark.parametrize("window",["paired","annual"])
def test_coverage(sensor,window):
    key = window+"_"+sensor
    d = pd.read_csv(OUT/f"{key}_sites.csv",dtype={"id":str})
    base = pd.read_csv(ROOT/"spring_sites.csv",dtype={"id":str}).query("strict")
    assert len(d)==803
    assert list(zip(d.source,d.id))==list(zip(base.source,base.id))
    assert (d.footprint_days.between(1,181 if window=="paired" else 365)).all()
    assert (d.matched_rows<=d.rows_500m).all()
    for a,b in [(500,1000),(1000,2000),(2000,5000)]:
        assert (d[f"rows_{a}m"]<=d[f"rows_{b}m"]).all()
    report = json.loads((OUT/f"{key}.json").read_text())
    checks = json.loads((OUT/f"{sensor}_checks.json").read_text())
    assert sum(r[window] for r in checks)==report["audited"]
    assert not any(r["reports"] for r in checks)
    first = pd.read_csv(OUT/f"{key}_first.csv")
    assert set(first[first.target].facility)==set(d[d.matched_rows>0].facility)
    for cohort,rows in [("all_first",first),("target_first",first[first.target])]:
        m = report["single"][cohort]
        assert (m["sites"],m["before"],m["after"])==(rows.facility.nunique(),rows.before.sum(),rows.after.sum())
    for mode in ("single","priority"):
        m = report[mode]
        assert m["wildfire_diversions"]==0
        for field in ("wildfire_recall","events_detected","first_day_detected"):
            assert m["before"][field]==m["after"][field]
