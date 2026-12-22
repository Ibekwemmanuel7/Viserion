import json
from pathlib import Path

import numpy as np
import pandas as pd
from shapely.geometry import Point

from viserion.industrial import industrial
from viserion.portable import spatial
from viserion.repeat import history, policy


def test_no_future_or_same_day_history():
    frame = pd.DataFrame(dict(latitude=[40.]*6,longitude=[-120.]*5+[-119.],
        date=["2024-05-31","2024-05-02","2024-05-01","2024-05-02","2024-06-01","2024-05-31"]))
    days, age = history(frame)
    assert days.tolist()==[2,1,0,1,3,0]
    assert age.tolist()==[30,1,0,1,31,0]
    assert history(frame.iloc[:4])[0].tolist()==days[:4].tolist()


def test_policy_preserves_strong_and_clustered_detections():
    arrays = [np.array(x) for x in [
        [.8,.8,.95,.8,.8,.8,.8],[True]*6+[False],[3,3,3,2,3,0,3],
        [30,29,45,40,45,0,30],[False]*5+[True,False],
        [1,1,1,1,1,1,1],[3,3,3,3,4,1,1]]]
    assert policy(*arrays).tolist()==[False,True,True,True,True,False,False]


def test_site_match_ambiguity_and_fire_exclusion():
    sites = pd.DataFrame(dict(latitude=[40.,40.,40.],longitude=[-120.,-120.001,-118.]))
    points = sites.iloc[[0,2]]
    polygon = Point(*spatial(points)[0][1]).buffer(10)
    distance,_,near = industrial(points,sites,[polygon])
    assert (distance[:,1]>500).tolist()==[False,True]
    assert near.tolist()==[False,True]


def test_paired_incidents():
    root = Path(__file__).resolve().parents[1]
    report = json.loads((root/"docs/industrial.json").read_text())
    for year in ["2024","2025"]:
        r = report[year]
        for field in ["events_detected","first_day_detected"]:
            assert r["updated"][field]==r["baseline"][field]
            assert r["new_cell_incidents"]["candidate"][field]==r["new_cell_incidents"]["baseline"][field]
        assert r["absent_2018_23"]["after"] < r["absent_2018_23"]["before"]
        assert r["review_count"]==r["all"]["before"]-r["all"]["after"]+r["all"]["unresolved_review"]+r["wildfire_rows_to_review"]
