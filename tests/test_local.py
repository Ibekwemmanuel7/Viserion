"""Regression tests for local fire checks and expanded industrial evaluation."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from scipy.spatial import cKDTree

from viserion import infrastructure as infra
from viserion.portable import BANDS, spatial

DOCS = Path(__file__).resolve().parents[1]/"docs"


def load(name):
    return json.loads((DOCS/f"{name}.json").read_text())


def test_local_reports():
    cases = load("local_replay")
    assert len(cases)==9
    assert [{k:r[k] for k in load("local_calls")[0]} for r in cases]==load("local_calls")
    linked = [r for r in cases if r["report"]]
    assert len(linked)==4
    for r in linked:
        assert r["report"]["meters"]<=200
        assert abs(r["report"]["minutes"])<=17
        for path in ("single","priority"):
            assert r[path]["candidate"]
    assert sum(r["priority"]["night_restored"] for r in linked)==2


def test_extra_sites():
    d = pd.read_csv(DOCS/"site_cohort.csv")
    assert len(d)==d.id.nunique()==2888
    assert d.no_earlier.sum()==2599
    xy = spatial(d)[0]
    assert cKDTree(xy).query(xy,k=2)[0][:,1].min()>1000
    assert len(infra.array_tree().geometries)==1146
    assert load("solar")["full"]["added_unseen"]["sites"]==18


def test_spatial_and_night_rules(monkeypatch):
    d = pd.DataFrame(dict(granule_id=["a","b"],latitude=[40.,40.],longitude=[-120.,-120.],igbp=[13,13]))
    d[BANDS] = [330,300,298,290,1,1,2,32,20]
    monkeypatch.setattr(infra,"fractions",lambda f:(np.zeros(len(f)),np.zeros(len(f))))
    ev = infra.assess(d)
    monkeypatch.setattr(infra,"array_tree",lambda:shapely.STRtree([shapely.box(-121,39,-119,41)]))
    assert infra.solar_advisory(d,ev,[.74,.75]).tolist()==[True,False]
    night = d.assign(sol_zen=110.)
    assert not infra.solar_advisory(night,ev,[.4,.4]).any()
    for name in ("small_tree","emissions_tree","reporting_tree"):
        monkeypatch.setattr(infra,name,lambda:cKDTree(spatial(d)[0]))
    assert infra.small_source_review(d,ev,[.49,.5]).tolist()==[True,False]
    assert not infra.protect_night(night,[.7,.8]).any()
    assert infra.protect_night(night.assign(latitude=41.),[.59,.6]).tolist()==[False,True]


def test_fire_retention():
    data = load("solar")
    for period in ("2024","2025","May-Jun","July","Aug-Oct"):
        for path in ("single","priority"):
            record = data[period][path]
            assert record["fires"]==0
            for k in ("events_detected","first_day_detected","wildfire_recall"):
                assert record["after"][k]>=record["before"][k]


def test_solar_signal_is_advisory_only(monkeypatch):
    from viserion import portable
    d = pd.DataFrame(dict(granule_id=["a"],latitude=[40.],longitude=[-120.],igbp=[13]))
    d[BANDS] = [330,300,298,290,1,1,4,32,20]
    monkeypatch.setattr(infra,"array_tree",lambda:shapely.STRtree([shapely.box(-121,39,-119,41)]))
    monkeypatch.setattr(infra,"fractions",lambda f:(np.zeros(1),np.zeros(1)))
    monkeypatch.setattr(portable,"overpass",lambda f:(np.array([.7]),None,{"cutoff":.27}))
    result = infra.triage(d,single=True)
    assert result.solar_advisory.all() and result.candidate.all()
    assert not result.infrastructure_review.any()
    assert any(r["reports"] for r in load("solar_trial"))
    final = load("solar_checks")
    assert len(final)==10 and not any(r["reports"] for r in final)
