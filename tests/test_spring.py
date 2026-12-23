"""Check published holdout denominators, geographic separation and paired results."""
from pathlib import Path
import json
import pandas as pd
import pytest
from viserion.portable import spatial, cKDTree

DOCS = Path(__file__).resolve().parents[1]/"docs"


def test_registry():
    d = pd.read_csv(DOCS/"spring_sites.csv")
    assert len(d)==4679 and d.strict.sum()==803
    assert not d.duplicated(["source","id"]).any()
    xy = spatial(d)[0]
    assert cKDTree(xy).query(xy,k=2)[0][:,1].min()>250
    old = pd.read_csv(DOCS/"site_cohort.csv")
    assert cKDTree(spatial(old)[0]).query(xy)[0].min()>500


@pytest.mark.parametrize("season",["spring","winter"])
def test_report(season):
    data = json.loads((DOCS/f"{season}.json").read_text())
    checks = json.loads((DOCS/f"{season}_checks.json").read_text())
    assert data["locations"]==9179
    for sensor in ("VNP14IMG","VJ114IMG"):
        r = data[sensor]
        visits = pd.read_csv(DOCS/f"{season}_{sensor}.csv")
        assert visits.groupby("facility").granule_id.nunique().eq(1).all()
        assert len(checks[sensor])==r["audit_rows"]>=r["guarded_rows"]
        assert sum(bool(x["reports"]) for x in checks[sensor])==r["point_matches"]
        for mode in ("priority","single"):
            m = r[mode]
            for key in ("events_detected","first_day_detected","wildfire_recall"):
                assert m["guarded"][key]==m["before"][key]
        for key,subset in [("all_sites",visits),("added",visits[visits.added]),
                           ("fresh",visits[visits.strict]),("recurring",visits[visits.reference==0])]:
            stats = r["single"]["groups"][key]
            assert stats["sites"]==subset.facility.nunique()
            for stage in ("before","pre_daytime","after","guarded"):
                assert stats[stage]==subset[stage].sum()
            assert stats["after"]<=stats["guarded"]<=stats["before"]


def test_holdout_controls():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(DOCS.parent/"dashboard/app.py")).run(timeout=60)
    assert not app.exception
    next(w for w in app.radio if w.label=="Satellite").set_value("NOAA-20")
    next(w for w in app.radio if w.label=="2026 validation window").set_value("spring")
    app.run(timeout=60)
    assert not app.exception
    assert next(m for m in app.metric if m.label=="Strictly unseen sites").value=="6"
