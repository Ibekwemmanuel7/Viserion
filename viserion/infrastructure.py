"""Current-overpass infrastructure context from 2020 ESA WorldCover."""
from functools import lru_cache
from pathlib import Path
import json
import zlib

import numpy as np
import pandas as pd

from .portable import predictors

MODEL = Path(__file__).resolve().parents[1]/"models/infrastructure"
HEIGHT, WIDTH = 17020,16020


@lru_cache(maxsize=1)
def layer():
    return np.frombuffer(zlib.decompress((MODEL/"density.zlib").read_bytes()),
                         dtype=np.uint8).reshape(HEIGHT,WIDTH)


def fractions(d):
    x = np.floor((d.longitude.to_numpy(float)+125)*1000).astype(int)+10
    y = np.floor((49-d.latitude.to_numpy(float))*1000).astype(int)+10
    if ((x<10)|(x>16010)|(y<10)|(y>17010)).any():
        raise ValueError("Outside mapped bounds")
    density = layer()
    small = np.zeros(len(d),dtype=int)
    large = small.copy()
    missing = np.zeros(len(d),bool)
    for j in range(-4,5):
        for i in range(-4,5):
            values = density[y+j,x+i]
            missing |= values>144
            large += values
            if abs(i)<=1 and abs(j)<=1:
                small += values
    return np.where(missing,np.nan,small/(144*9)),np.where(missing,np.nan,large/(144*81))


def evidence(frame):
    x = predictors(frame)
    central,area = fractions(frame)
    isolated = (x.neighbors1500.values<=1)&(x.neighbors5000.values<=3)
    low_power = (x.frp_mw.values>0)&(x.frp_mw.values<=10)
    index = np.sqrt(central*area)
    return pd.DataFrame(dict(built_core=central,built_area=area,built_index=index,
        review_eligible=isolated&low_power&np.isfinite(index)),index=frame.index)


def assess(frame):
    ev = evidence(frame)
    threshold = json.loads((MODEL/"policy.json").read_text())["cutoff"]
    ev["infrastructure_review"] = ev.review_eligible & (ev.built_index>=threshold)
    return ev

def triage(frame, *, single=False):
    """Keep original decisions alongside a separately inspectable review queue."""
    if single:
        from .portable import overpass
        p,_,spec = overpass(frame)
        result = pd.DataFrame(dict(score=p,candidate=p>=spec["cutoff"]),index=frame.index)
    else:
        from .repeat import screen
        result = screen(frame)
    ev = assess(frame)
    result["previous_candidate"] = result.candidate
    result["infrastructure_review"] = result.candidate & ev.infrastructure_review
    result["candidate"] = result.candidate & ~result.infrastructure_review
    result["built_core"] = ev.built_core
    result["built_area"] = ev.built_area
    result["built_index"] = ev.built_index
    return result
