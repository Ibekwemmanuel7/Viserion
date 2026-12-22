"""Causal season screening. EPA and reference labels are never predictors."""
import json
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .portable import MODEL, persistent, predictors, score, spatial


def history(frame, radius=750):
    """Count distinct earlier UTC dates within radius of each observation."""
    dates = pd.to_datetime(frame["date"], utc=True, errors="raise").dt.normalize()
    if dates.isna().any() or dates.dt.year.nunique()!=1:
        raise ValueError("Supply one calendar year with valid UTC dates")
    days = dates.dt.dayofyear.to_numpy()
    xy,_ = spatial(frame)
    tree = cKDTree(xy)
    counts = np.zeros(len(frame),dtype=int)
    ages = counts.copy()
    for start in range(0,len(frame),512):
        neighbors = tree.query_ball_point(xy[start:start+512],radius)
        for i,indices in enumerate(neighbors,start):
            past = days[indices]
            prior = np.unique(past[past<days[i]])
            if len(prior):
                counts[i] = len(prior)
                ages[i] = days[i]-prior[0]
    return counts,ages


def policy(p,base,days,age,old,local,regional):
    repeat = (days>=3)&(age>=30)&(local<=1)
    return base & ~((repeat|old)&(regional<=3)&(p<.95))


def screen(frame):
    """Route repeat candidates to review while preserving the original decisions."""
    if "date" in frame:
        frame = frame.copy()
        frame["date"] = pd.to_datetime(frame.date,utc=True).dt.normalize()
        if frame.groupby("granule_id").date.nunique().gt(1).any():
            raise ValueError("Each granule_id must represent one acquisition")
        days,age = history(frame)
    else:
        days = age = np.zeros(len(frame),dtype=int)
    p,base = score(frame)
    x = predictors(frame)
    old = persistent(frame,json.loads((MODEL/"prior_sites.json").read_text()))
    flags = policy(p,base,days,age,old,x.neighbors1500.values,x.neighbors5000.values)
    return pd.DataFrame(dict(score=p,baseline=base,prior_days=days,history_span_days=age,
                             near_2018_20_site=old,repeat_review=base&~flags,candidate=flags),
                        index=frame.index)
