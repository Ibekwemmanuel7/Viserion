"""Current-overpass infrastructure context from 2020 ESA WorldCover."""
from functools import lru_cache
from pathlib import Path
import json
import zlib

import numpy as np
import pandas as pd

from scipy.spatial import cKDTree
from .portable import predictors, spatial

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
        neighbors_5km=x.neighbors5000.values,review_eligible=isolated&low_power&np.isfinite(index)),index=frame.index)


def review_reasons(frame, ev):
    power = frame.frp_mw.to_numpy(float)
    broad = (power <= 5) & (ev.built_area >= .35)
    compact = ((power <= .5) & (ev.built_core >= .2) & (ev.built_index >= .15)
               & (ev.built_core >= 2 * ev.built_area))
    compact |= (power <= 5) & (ev.built_core >= .8) & (ev.built_core >= 2 * ev.built_area)
    dense = ((power > 0) & (power <= 2) & (ev.neighbors_5km <= 3)
             & (ev.built_area >= .5) & (ev.built_core >= .5))
    return np.select([ev.review_eligible & broad, ev.review_eligible & compact, dense],
                     ["broad built-up area", "compact built-up core", "dense low-power group"], default="")


def revised_review(frame, ev):
    return pd.Series(review_reasons(frame, ev) != "", index=ev.index)


def assess(frame):
    ev = evidence(frame)
    threshold = json.loads((MODEL/"policy.json").read_text())["cutoff"]
    ev["legacy_review"] = ev.review_eligible & (ev.built_index>=threshold)
    ev["infrastructure_review"] = revised_review(frame, ev)
    return ev


@lru_cache(maxsize=1)
def emissions_tree():
    sites = pd.read_csv(MODEL/"nei2020.csv")
    return cKDTree(spatial(sites)[0])


def emissions_review(frame, ev, scores):
    """Additional low-score review. No prior thermal observations or live lookups."""
    distance = emissions_tree().query(spatial(frame)[0])[0]
    eligible = (ev.review_eligible & (distance <= 375) & (ev.built_index >= .03)
                & (frame.frp_mw.to_numpy(float) <= 5) & (np.asarray(scores) < .5))
    return distance, eligible & ~ev.infrastructure_review


@lru_cache(maxsize=1)
def reporting_tree():
    return cKDTree(spatial(pd.read_csv(MODEL/"ghgrp2023.csv"))[0])


def facility_review(frame, ev, scores):
    """Nighttime review near a single 2023 direct emitter, independent of thermal history."""
    distances = reporting_tree().query(spatial(frame)[0], k=2)[0]
    eligible = (ev.review_eligible & (distances[:,0] <= 250) & (distances[:,1] > 500)
                & (frame.sol_zen.to_numpy(float) >= 100) & (frame.frp_mw.to_numpy(float) <= 2)
                & (np.asarray(scores) < .5))
    return distances[:,0], eligible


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
    distance, additional = emissions_review(frame, ev, result.score)
    result["nei_distance_m"] = distance
    result["emissions_review"] = result.candidate & additional
    result["infrastructure_review"] = result.candidate & (ev.infrastructure_review | additional)
    distance, facility = facility_review(frame, ev, result.score)
    result["ghgrp_distance_m"] = distance
    result["facility_review"] = result.candidate & ~result.infrastructure_review & facility
    result["infrastructure_review"] |= result.facility_review
    result["candidate"] = result.candidate & ~result.infrastructure_review
    result["review_reason"] = np.where(result.infrastructure_review, review_reasons(frame, ev), "")
    result.loc[result.emissions_review,"review_reason"] = "near inventoried emissions source"
    result.loc[result.facility_review,"review_reason"] = "weak nighttime signal near direct emitter"
    result["built_core"] = ev.built_core
    result["built_area"] = ev.built_area
    result["built_index"] = ev.built_index
    return result
