import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from viserion import infrastructure as infra
from viserion.infrastructure_eval import counts
from viserion.portable import BANDS


def observations():
    d = pd.DataFrame(dict(granule_id=["a","b"],latitude=[40.,40.],longitude=[-120.,-120.],igbp=[13,13]))
    d[BANDS] = [330,300,298,290,1,1,4,32,20]
    return d


def test_density_and_missing(monkeypatch):
    tile = np.full((32,32),72,dtype=np.uint8)
    monkeypatch.setattr(infra,"layer",lambda:tile)
    d = observations().assign(latitude=49.,longitude=-125.)
    core,area = infra.fractions(d)
    np.testing.assert_allclose(core,.5)
    np.testing.assert_allclose(area,.5)
    tile[10,10] = 255
    assert not infra.assess(d).infrastructure_review.any()


def test_history_free_and_protected(monkeypatch):
    d = observations()
    monkeypatch.setattr(infra,"fractions",lambda x:(np.ones(len(x)),np.ones(len(x))))
    marks = infra.assess(d)
    assert marks.infrastructure_review.all()
    pd.testing.assert_frame_equal(marks,infra.assess(d.assign(prior_days=100,facility_id=1,date="2025-01-01")))
    assert not infra.assess(d.assign(frp_mw=15)).infrastructure_review.any()
    cluster = pd.concat([d,d],ignore_index=True).assign(granule_id="one")
    assert not infra.assess(cluster).infrastructure_review.any()


def test_count_sites_only_once():
    d = pd.DataFrame(dict(facility=[1,1,2],single=[True]*3,priority=[True]*3,review=[True,False,True]))
    m = counts(d)
    assert m["single"]==dict(before=3,after=1,sites_before=2,sites_after=1)


def test_infrastructure_release():
    root = Path(__file__).resolve().parents[1]
    policy = json.loads((infra.MODEL/"policy.json").read_text())
    assert hashlib.sha256((infra.MODEL/"density.zlib").read_bytes()).hexdigest()==policy["sha256"]
    d = json.loads((root/"docs/infrastructure.json").read_text())
    assert sum(d["sites"].values())>497
    for year in ("2024","2025"):
        r = d[year]
        for field in ("events_detected","first_day_detected"):
            assert r["before"][field]==r["after"][field]

def test_first_visit_partition(monkeypatch):
    from viserion import portable
    d = observations()
    monkeypatch.setattr(portable, "overpass", lambda frame: (np.array([.5, .1]), None, {"cutoff": .27}))
    monkeypatch.setattr(infra, "fractions", lambda frame: (np.ones(2), np.ones(2)))
    result = infra.triage(d, single=True)
    assert result.previous_candidate.tolist() == [True, False]
    assert result.infrastructure_review.tolist() == [True, False]
    assert not result.candidate.any()
    assert result.index.equals(d.index)
