import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from viserion.portable import MODEL, BANDS, predictors, persistence_index, score, spatial


def sample():
    d = pd.DataFrame(dict(granule_id=["a","b","a"],latitude=[40.,40.,40.001],
                          longitude=[-120.]*3,igbp=[1,5,6]))
    d[BANDS] = [330,300,298,290,1,1,4,32,20]
    return d


def test_neighbors_cannot_cross_acquisitions():
    d = sample()
    features = predictors(d)
    assert features.neighbors1500.tolist()==[1,0,1]
    assert "latitude" not in features and "site" not in features
    assert np.array_equal(spatial(d)[1],spatial(d.iloc[::-1])[1][::-1])
    d.loc[0,"igbp"]=0
    with pytest.raises(ValueError,match="IGBP"):
        predictors(d)


def test_history_requires_distinct_dates_and_span():
    d = pd.DataFrame({"site":[1]*4+[2]*4,"date":["2021-05-01","2021-05-02","2021-05-03","2021-09-01",
                                              "2021-05-01","2021-05-01","2021-05-03","2021-09-01"]})
    assert persistence_index(d)==[1]


def test_published_policy():
    policy = json.loads((MODEL/"policy.json").read_text())
    report = json.loads((MODEL.parents[1]/"docs/holdout.json").read_text())
    assert hashlib.sha256((MODEL/"policy.json").read_bytes().replace(b"\r\n",b"\n")).hexdigest()==report["policy_sha256"]
    for name,digest in policy["sha256"].items():
        assert hashlib.sha256((MODEL/name).read_bytes()).hexdigest()==digest
    p,flags = score(sample())
    assert np.isfinite(p).all() and flags.dtype==bool
    np.testing.assert_allclose(score(sample().iloc[::-1])[0][::-1],p)
    for year in ("2024","2025"):
        entry = report[year]
        m = entry["all"]["ensemble"]
        assert m["events"]>=m["events_detected"]>=m["first_day_detected"]
        assert m["wildfire_rows"]+m["recurring_rows"]+entry["unresolved"]==entry["rows"]


def test_season_switch():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1]/"dashboard/app.py")).run(timeout=45)
    app.selectbox[0].select("2024")
    app.selectbox[1].select("new_cells")
    app.run(timeout=45)
    assert not app.exception
    assert len(app.metric)>=4
