import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box, mapping

from viserion.binary import DEFAULT, classify
from viserion.evaluate import measures
from viserion.uncertainty import interval
from viserion.wfigs import FEATURES, references


def test_reference_ambiguity_dates_and_recurrence():
    d = pd.DataFrame(dict(latitude=[40.]*7,longitude=[-119.]*3+[-115.]*4,
        date=["2023-06-01","2023-06-02","2023-06-03","2023-06-02",
              "2023-06-02","2023-06-03","2023-06-04"]))
    date = pd.Timestamp("2023-06-02",tz="UTC").timestamp()*1000
    props = dict(attr_IncidentTypeCategory="WF",attr_UniqueFireIdentifier="a",
        attr_FireDiscoveryDateTime=date,attr_FireOutDateTime=date,
        attr_ControlDateTime=None,attr_ContainmentDateTime=None,poly_DateCurrent=None)
    f = dict(properties=props,geometry=mapping(box(-119.01,39.99,-118.99,40.01)))
    ref = references(d.copy(),[f])
    assert ref.reference.tolist()==[-1,1,-1,0,0,0,0]
    other = dict(f,properties=dict(props,attr_UniqueFireIdentifier="b"))
    assert references(d.copy(),[f,other]).reference.iloc[1]==-1


def test_metrics_count_incidents_once():
    d = pd.DataFrame(dict(reference=[1,1,1,0,-1],incident=["a","a","b",None,None],
                          date=[1,2,2,2,2],site=[1,2,3,4,5]))
    pred = np.array([0,1,1,-1,1])
    result = measures(d,pred)
    assert result["events_detected"]==2 and result["first_day_detected"]==1
    assert result["recurring_recall"]==0 and result["abstentions"]==1
    assert interval(d,pred,False)==[0.,0.]


def test_published_model():
    report = json.loads((Path(__file__).resolve().parents[1]/"docs/wfigs_results.json").read_text())
    assert hashlib.sha256(DEFAULT.read_bytes()).hexdigest()==report["weights_sha256"]
    frame = pd.DataFrame(1.,index=[0],columns=FEATURES)
    frame["observation_id"]="test"
    x = np.ones((1,4,32,32),dtype=np.float32)
    assert 0<=classify(frame,["test"],x).wildfire_score[0]<=1
    frame["BT_I5"]=30
    with pytest.raises(ValueError):
        classify(frame,["test"],x)
