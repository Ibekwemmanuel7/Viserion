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
