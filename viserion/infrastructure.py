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


@lru_cache(maxsize=1)
def array_tree():
    import shapely
    data = zlib.decompress((MODEL/"solar.wkb.zlib").read_bytes())
    return shapely.STRtree(list(shapely.from_wkb(data).geoms))


def solar_advisory(frame, ev, scores):
    """Require an in-array daytime detection with low power and limited neighbors."""
    import shapely
    inside = np.zeros(len(frame),dtype=bool)
    points = shapely.points(frame.longitude.to_numpy(),frame.latitude.to_numpy())
    rows,_ = array_tree().query(points,predicate="within")
    inside[rows] = True
    return (ev.review_eligible & inside & (frame.sol_zen.to_numpy(float)<85)
            & (np.asarray(scores)<.75))


@lru_cache(maxsize=1)
def small_tree():
    return cKDTree(spatial(pd.read_csv(MODEL/"small_sources.csv"))[0])


def small_source_review(frame, ev, scores):
    """Tighter power and distance bounds for lower annual emitters."""
    xy = spatial(frame)[0]
    distance = np.minimum(small_tree().query(xy)[0],emissions_tree().query(xy)[0])
    return (ev.review_eligible & (distance <= 250) & (frame.frp_mw.to_numpy(float)<=2)
            & (np.asarray(scores)<.5))


def protect_night(frame, scores):
    xy = spatial(frame)[0]
    nearest = np.minimum.reduce([tree.query(xy)[0] for tree in (small_tree(),emissions_tree(),reporting_tree())])
    return (frame.sol_zen.to_numpy(float)>=100) & (np.asarray(scores)>=.6) & (nearest>1000)


def contrast_review(frame, ev):
    """Weak daytime contrast with independent cross-fitted industrial context."""
    from .first_visit import assess as industrial_scores
    t4 = frame.BT_I4.to_numpy(float)
    t5 = frame.BT_I5.to_numpy(float)
    bg4 = frame.BT_I4_bg.to_numpy(float)
    bg5 = frame.BT_I5_bg.to_numpy(float)
    possible = (ev.review_eligible.to_numpy() & (ev.built_index.to_numpy()>=.10)
                & (frame.frp_mw.to_numpy(float)<=5) & (frame.sol_zen.to_numpy(float)<70)
                & (bg4>0) & (bg5>0) & (t4>bg4) & (t4-bg4<=15) & (np.abs(t5-bg5)<=1))
    compact = (ev.review_eligible.to_numpy() & (ev.built_index.to_numpy()>=.20)
               & (frame.frp_mw.to_numpy(float)<=3) & (frame.sol_zen.to_numpy(float)<70)
               & (frame.view_zen.to_numpy(float)>=0) & (frame.view_zen.to_numpy(float)<=40)
               & (bg4>0) & (bg5>0) & (t4>bg4) & (t4-bg4<=25) & (np.abs(t5-bg5)<=2))
    result = np.zeros(len(frame),dtype=bool)
    if (possible | compact).any():
        use = frame.granule_id.isin(frame.granule_id.iloc[np.flatnonzero(possible | compact)]).to_numpy()
        scores,_,advisory = industrial_scores(frame.iloc[np.flatnonzero(use)])
        if compact.any():
            possible[use] |= compact[use] & (scores>=.95)
        result[use] = advisory & possible[use]
    return result


def triage(frame, *, single=False, guard_angle=True):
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
    result["night_restored"] = result.infrastructure_review & protect_night(frame,result.score)
    result["infrastructure_review"] &= ~result.night_restored
    result["small_source_review"] = result.candidate & ~result.infrastructure_review & small_source_review(frame,ev,result.score)
    result["infrastructure_review"] |= result.small_source_review
    result["solar_advisory"] = result.candidate & solar_advisory(frame,ev,result.score)
    result["contrast_review"] = result.candidate & ~result.infrastructure_review & contrast_review(frame,ev)
    result["infrastructure_review"] |= result.contrast_review
    # Preserve the original eligibility flags for the frozen evaluation.
    result["angle_restored"] = result.infrastructure_review & ~frame.view_zen.between(0,40) & guard_angle
    restored = result.angle_restored
    for column in ("infrastructure_review","emissions_review","facility_review",
                   "small_source_review","contrast_review"):
        result.loc[restored,column] = False
    result["candidate"] = result.candidate & ~result.infrastructure_review
    result["review_reason"] = np.where(result.infrastructure_review, review_reasons(frame, ev), "")
    result.loc[result.emissions_review,"review_reason"] = "near inventoried emissions source"
    result.loc[result.facility_review,"review_reason"] = "weak nighttime signal near direct emitter"
    result.loc[result.small_source_review,"review_reason"] = "weak signal near inventoried CO or NOx source"
    result.loc[result.contrast_review,"review_reason"] = "weak daytime contrast with industrial context"
    result["built_core"] = ev.built_core
    result["built_area"] = ev.built_area
    result["built_index"] = ev.built_index
    return result
