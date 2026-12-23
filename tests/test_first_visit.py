import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from viserion.first_visit import DIRECTORY, annotate, eligible, folds
from viserion.fit_visit import partition
from viserion.portable import BANDS
from viserion.visit_eval import first_granule


def test_spatial_exclusion_includes_halo_and_whole_facility():
    xy = np.array([[50_000.,50_000.],[100_500.,50_000.],[150_000.,50_000.],
                   [150_000.,60_000.],[101_000.,101_000.]])
    assert folds(xy)[0]==0
    assert eligible(xy,0).tolist()==[False,False,True,True,False]
    data = pd.DataFrame(xy,columns=["x","y"])
    data["target"] = 1
    data["group"] = [1,2,2,3,4]
    assert partition(data,0).group.tolist()==[3]


def test_first_granule_groups_all_pixels():
    d = pd.DataFrame(dict(granule_id=["2025B","2024A","2024A","2025B"],facility=[1,1,1,2]))
    assert first_granule(d).index.tolist()==[1,2,3]


def test_independent_of_prior_observations_and_facility_metadata():
    data = pd.DataFrame(dict(granule_id=["a","a"],latitude=[40.,40.001],
                             longitude=[-120.,-120.],igbp=[13,12]))
    data[BANDS] = [330,300,298,290,1,1,4,32,20]
    expected = annotate(data)
    other = data.assign(granule_id="earlier",date="2021-05-01")
    full = pd.concat([data.assign(date="2024-05-01"),other],ignore_index=True)
    full["facility_id"] = 42
    full["prior_days"] = 800
    full["candidate"] = True
    actual = annotate(full)
    pd.testing.assert_frame_equal(expected,actual.iloc[:2])
    assert actual.industrial_score.between(0,1).all()
    assert full.candidate.all() and "candidate" not in actual


def test_visit_release():
    d = json.loads((Path(__file__).resolve().parents[1]/"docs/first_visit.json").read_text())
    for name,digest in d["sha256"].items():
        data = (DIRECTORY/name).read_bytes()
        if name.endswith(".json"):
            data = data.replace(b"\r\n",b"\n")
        assert hashlib.sha256(data).hexdigest()==digest
    for key in ["375","500","750"]:
        assert d[key]["first"]["sites"]==d[key]["all"]["sites"]
        assert d[key]["no_earlier_match"]["sites"]<=d[key]["first"]["sites"]
