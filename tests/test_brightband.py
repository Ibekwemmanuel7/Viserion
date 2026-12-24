"""BB-POP interface tests using deterministic fixtures, without downloading weights."""
import numpy as np
import pandas as pd
import pytest

from viserion.brightband import annotate, summarize
from viserion.brightband_eval import compare


class Stub:
    init_time = np.datetime64("2026-08-07T00")
    n_steps = 4

    def decode(self,product,lat,lon,time):
        assert product=="surface"
        assert time==np.datetime64("2026-08-07T08:12")
        return dict(TMDB=[[300.],[300.]],TMDP=[[297.],[290.]],U=[[0.],[3.]],V=[[1.],[4.]])


def test_surface_units_and_time():
    frame = pd.DataFrame(dict(granule_id=["VJ114IMG.A2026219.0812.002.example.nc"],
                              latitude=[40.],longitude=[-115.]),index=[9])
    result = annotate(frame,Stub()).loc[9]
    assert result.bbpop_temp_c==pytest.approx(26.85)
    assert result.bbpop_wind_ms==3
    assert result.bbpop_lead_h==pytest.approx(8.2)
    assert result.bbpop_moist_calm==result.bbpop_dry_windy==.5
    for name in ("VNP14IMG.A2026219.0259.nc","VJ114IMG.A2026220.0100.nc","other"):
        with pytest.raises(ValueError):
            annotate(frame.assign(granule_id=name),Stub())


def test_invalid_forecast():
    with pytest.raises(ValueError):
        summarize(dict(TMDB=[[300],[301]],TMDP=[[297],[290]],U=[[0],[np.nan]],V=[[1],[4]]),[0])


def test_experiment_isolated():
    d = pd.DataFrame(dict(incident=["one",None,None],reference=[1,0,-1],date=["2026-08-07"]*3))
    baseline = pd.Series([True,True,False])
    weather = pd.DataFrame(dict(bbpop_moist_calm=[.75,.5,1],bbpop_dry_windy=[0,0,0]))
    r = compare(d,baseline,weather,np.array([False,True,False]))
    assert r["baseline"]["events_detected"]==1 and r["experiment"]["events_detected"]==0
    assert r["experiment"]["recurring_alerts"]==1 and r["diverted"]==1
    assert baseline.tolist()==[True,True,False]


def test_published_weather_trial():
    import json
    from pathlib import Path
    docs = Path(__file__).resolve().parents[1]/"docs"
    report = json.loads((docs/"brightband.json").read_text())
    checks = json.loads((docs/"brightband_checks.json").read_text())
    assert report["members"]==4
    assert len(checks)==19 and not any(c["reports"] for c in checks)
    for sensor,item in report["sensors"].items():
        base,trial = item["baseline"],item["experiment"]
        assert base["events_detected"]==trial["events_detected"]
        assert base["wildfire_hits"]==trial["wildfire_hits"]
        assert base["candidates"]-trial["candidates"]==item["diverted"]
        assert sum(g["rows"] for g in item["granule_results"])==item["rows"]
        assert sum(g["diverted"] for g in item["granule_results"])==item["diverted"]
        sensor_checks = [c for c in checks if c["granule"].startswith(sensor)]
        assert len(sensor_checks)==item["diverted"]
        assert sum(c["reference"]==0 for c in sensor_checks)==base["recurring_alerts"]-trial["recurring_alerts"]
