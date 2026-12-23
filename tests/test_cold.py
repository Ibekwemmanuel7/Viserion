"""Check the additional queue and independent replay denominators."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from viserion import infrastructure as infra, first_visit
from viserion.portable import BANDS

DOCS = Path(__file__).resolve().parents[1]/"docs"


def test_review_boundaries_and_complete_granules(monkeypatch):
    d = pd.DataFrame(dict(granule_id=["a","a","b","c"],latitude=[40.]*4,longitude=[-120.]*4,igbp=[13]*4))
    d[BANDS] = [335,300,320,299,1,1,5,32,20]
    d.loc[1,"BT_I4"] = 336
    d.loc[2,"BT_I5_bg"] = 0
    d.loc[3,"sol_zen"] = 100
    d.index = [11,19,24,29]
    def advisory(rows):
        assert rows.index.tolist()==[11,19]
        return None,None,np.ones(len(rows),dtype=bool)
    monkeypatch.setattr(first_visit,"assess",advisory)
    ev = pd.DataFrame(dict(review_eligible=True,built_index=.1),index=d.index)
    assert infra.contrast_review(d,ev).tolist()==[True,False,False,False]
    assert not infra.contrast_review(d,ev.assign(built_index=.09)).any()


def test_independent_results():
    total = 0
    for filename,counts in [("cold",(7,4,3)),("noaa20",(8,7,7))]:
        data = json.loads((DOCS/(filename+".json")).read_text())
        groups = data.pop("cohorts")
        group = groups["cold"]
        assert (group["sites"],group["single"]["before"],group["single"]["after"])==counts
        assert groups["wide"]["sites"]<=group["sites"]<=groups["no_history"]["sites"]
        for period in data.values():
            total += period["single"]["added"]
            for mode in ("single","priority"):
                m = period[mode]
                assert m["wildfires"]==0
                for key in ("events_detected","first_day_detected","wildfire_recall"):
                    assert m["before"][key]==m["after"][key]
    checks = json.loads((DOCS/"contrast_checks.json").read_text())
    assert total==len(checks)==9
    assert not any(r["reports"] for r in checks)


def test_five_cases():
    cases = json.loads((DOCS/"dispatch.json").read_text())
    prior = json.loads((DOCS/"local_replay.json").read_text())
    assert len(cases)==5
    assert {(r["utc"],r["latitude"]) for r in cases}=={(r["utc"],r["latitude"]) for r in prior if not r["report"]}
    for case in cases:
        assert case["signals"]
        assert all(s["meters"]<=500 and s["date"]!=case["utc"][:10] for s in case["signals"])

def test_compact_guards(monkeypatch):
    d = pd.DataFrame(dict(granule_id=["a"]*6))
    d[BANDS] = [340,300,320,299,1,1,3.,32,40.]
    d.loc[1,"view_zen"] = 55.61
    d.loc[2,"frp_mw"] = 3.1
    d.loc[3,"BT_I5"] = 302
    d.loc[4,"BT_I4_bg"] = 0
    def scores(rows):
        return np.array([.95]*5+[.94]),None,np.ones(6,dtype=bool)
    monkeypatch.setattr(first_visit,"assess",scores)
    ev = pd.DataFrame(dict(review_eligible=True,built_index=.20),index=d.index)
    assert infra.contrast_review(d,ev).tolist()==[True]+[False]*5


def test_guarded_replay():
    total = 0
    for sensor,prior,count in [("snpp","cold",3),("noaa20","noaa20",6)]:
        old = json.loads((DOCS/f"{prior}.json").read_text())
        data = json.loads((DOCS/f"compact-{sensor}.json").read_text())
        assert data.pop("cohorts")["cold"]["single"]["after"]==count
        for window,stats in data.items():
            total += stats["single"]["added"]
            for mode in ("single","priority"):
                assert stats[mode]["wildfires"]==0
                assert stats[mode]["before"]==old[window][mode]["before"]
                for metric in ("wildfire_recall","events_detected","first_day_detected"):
                    assert stats[mode]["after"][metric]==old[window][mode]["after"][metric]
    checks = json.loads((DOCS/"compact_checks.json").read_text())
    assert total==len(checks)==12 and not any(r["reports"] for r in checks)
    rejected = json.loads((DOCS/"rejected_checks.json").read_text())
    assert any(r["reports"] for r in rejected)
    assert all(r in rejected for r in checks)


def test_aerial_provenance():
    import hashlib
    scenes = json.loads((DOCS/"aerial/index.json").read_text())
    cases = json.loads((DOCS/"dispatch.json").read_text())
    assert len(scenes)==7
    for i,row in enumerate(scenes):
        if i<5:
            assert all(row[k]==cases[i][k] for k in ("utc","latitude","longitude"))
        assert row["sha256"]==hashlib.sha256((DOCS/f"aerial/{i}.png").read_bytes()).hexdigest()
