"""Cluster bootstrap resampling incidents or grid cells, never individual rows."""
import numpy as np
import pandas as pd


def interval(frame, predicted, positive):
    truth = int(positive)
    group = "incident" if positive else "site"
    selected = frame.reference==truth
    subset = frame.loc[selected,[group]].copy()
    subset["correct"] = predicted[selected]==truth
    counts = subset.groupby(group).correct.agg(["sum","size"]).to_numpy()
    if not len(counts):
        raise ValueError("Empty reference stratum")
    rng = np.random.default_rng(42)
    ratios = []
    for _ in range(20):
        ids = rng.integers(len(counts),size=(100,len(counts)))
        totals = counts[ids].sum(axis=1)
        ratios.extend(totals[:,0]/totals[:,1])
    return np.quantile(ratios,[.025,.975]).tolist()
