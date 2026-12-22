"""Develop on 2021–22 and freeze the incident policy on 2023 only."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from .evaluate import measures
from .landcover import sample
from .portable import MODEL, predictors, spatial, score, persistence_index, persistent
from .wfigs import ROOT


def development(year):
    if year not in [2021,2022,2023]:
        raise ValueError("Only development years allowed")
    d = pd.read_parquet(ROOT/f"{year}.parquet")
    d["igbp"] = sample(d)
    return d


def select(d, scores, known):
    # Training excludes 100 km blocks. Selection only sees 2023.
    # Prioritize first-day incidents subject to a 75% recurrence recall floor.
    candidates = []
    for t in np.arange(5,81,2)/100:
        for strict in [.85,.90,.95,.98,.995]:
            m = measures(d,scores>=np.where(known,strict,t))
            if m["recurring_recall"]>=.75 and m["wildfire_recall"]>=.975:
                candidates.append((m["first_day_detected"],m["events_detected"],
                                   m["recurring_recall"],t,strict))
    if not candidates:
        raise ValueError("No threshold reaches both constraints")
    return tuple(map(float,max(candidates)[-2:]))


def train():
    data = pd.concat([development(y) for y in [2021,2022]],ignore_index=True)
    valid = development(2023)
    x = predictors(data)
    _,held = spatial(data)
    # Keep complete incidents out of fitting if any row enters a reserved block.
    excluded = data.loc[held,"incident"].dropna().unique()
    use = (data.reference>=0)&~held&~data.incident.isin(excluded)
    rows = data[use]
    groups = rows.incident.fillna("cell"+rows.site.astype(str))
    n = groups.map(groups.value_counts()).to_numpy()
    MODEL.mkdir(exist_ok=True,parents=True)
    members = []
    predictions = []
    valid_x = predictors(valid)
    for i,alpha in enumerate([0,.35,.65]):
        model = XGBClassifier(n_estimators=110,max_depth=6,learning_rate=.09,
            min_child_weight=5,subsample=.85,colsample_bytree=.85,tree_method="hist",
            n_jobs=4,random_state=42+i)
        w = n.astype(float)**(-alpha)
        for label in [0,1]:
            subset = rows.reference.to_numpy()==label
            w[subset] /= w[subset].mean()
        model.fit(x[use],rows.reference,sample_weight=w)
        members.append(f"member{i}.ubj")
        model.save_model(MODEL/members[-1])
        predictions.append(model.predict_proba(valid_x)[:,1])
    avg = np.mean(predictions,axis=0)
    cells = persistence_index(data)
    cutoff,strict = select(valid,avg,persistent(valid,cells))
    spec = dict(columns=x.columns.tolist(),members=members,cutoff=cutoff,persistent_cells=cells,persistent_cutoff=strict,
        training_rows=len(rows),train_years=[2021,2022],selection_year=2023,
        sha256={m:hashlib.sha256((MODEL/m).read_bytes()).hexdigest() for m in members})
    (MODEL/"policy.json").write_text(json.dumps(spec,indent=2)+"\n")
    p,decisions = score(valid)
    np.testing.assert_array_equal(avg,p)
    _,block = spatial(valid)
    report = dict(chosen=measures(valid,decisions),row_only=measures(valid,predictions[0]>=.5),
                  reserved=measures(valid[block],decisions[block]),cutoff=cutoff,persistent_cutoff=strict)
    print(report)
    Path("docs/selection.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    train()
