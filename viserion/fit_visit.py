"""Fit regional industrial discriminators on 2021-22, choose cutoffs on 2023."""
import json
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from xgboost import XGBClassifier

from .first_visit import DIRECTORY, context, eligible
from .industrial import inventory
from .portable import spatial
from .wfigs import ROOT


def prepare(year,tree):
    d = pd.read_parquet(ROOT/f"{year}.parquet")
    land = pd.read_parquet(ROOT.parent/"dated"/f"igbp{year}.parquet")
    d["igbp"] = land.set_index("patch").igbp2019.loc[d.patch].values
    xy,_ = spatial(d)
    distances,indices = tree.query(xy,k=2)
    match = (distances[:,0]<=500)&(distances[:,1]>500)&(d.reference.values!=1)
    d["target"] = np.where(match,1,np.where(d.reference==1,0,-1))
    d["group"] = np.where(match,"facility_"+pd.Series(indices[:,0]).astype(str),d.incident)
    x = context(d)
    return pd.concat([x,d[["target","group"]],pd.DataFrame(xy,columns=["x","y"])],axis=1)


def partition(d,k):
    accept = eligible(d[["x","y"]].values,k)
    # Exclude entire groups even if a site or incident straddles a split.
    exclude = d.loc[~accept,"group"].dropna().unique()
    return d.loc[accept & ~d.group.isin(exclude)&(d.target>=0)].copy()


def fit():
    sites = inventory()
    tree = cKDTree(spatial(sites)[0])
    train = pd.concat([prepare(y,tree) for y in (2021,2022)],ignore_index=True)
    val = prepare(2023,tree)
    cols = list(val.columns[:-4])
    spec = dict(features=cols,folds={})
    for k in range(5):
        a,b = partition(train,k),partition(val,k)
        size = a.groupby("group").target.transform("size").values
        weight = 1/np.sqrt(size)
        for i in [0,1]:
            ix = a.target.values==i
            weight[ix] *= len(a)/(2*weight[ix].sum())
        model = XGBClassifier(max_depth=4,n_estimators=95,learning_rate=.08,n_jobs=3,
            min_child_weight=10,subsample=.85,colsample_bytree=.85,random_state=42,tree_method="hist")
        model.fit(a[cols],a.target,sample_weight=weight)
        model.save_model(DIRECTORY/f"block{k}.ubj")
        p = model.predict_proba(b[cols])[:,1]
        fire = b.target.values==0
        sparse = b.neighbors5000.values<=3
        # No eligible selection-year wildfire row may be sent to review.
        threshold = max(.90,float(np.nextafter(p[fire&sparse].max(),np.float32(np.inf))))
        # Independent annotation only. Limit to 0.5% of all development fire rows.
        risks = np.where(sparse,p,0)[fire]
        boundary = np.quantile(risks,.995,method="higher")
        advisory = max(.5,float(np.nextafter(boundary,np.float32(np.inf))))
        proposed = (p>=threshold)&sparse
        spec["folds"][str(k)] = dict(threshold=threshold,advisory=advisory,
            selection_fire_advisories=int((risks>=advisory).sum()),
            train_facilities=int(a.loc[a.target==1,"group"].nunique()),
            train_industrial_rows=int(a.target.sum()),train_fire_rows=int((a.target==0).sum()),
            selection_fire_rows=int(fire.sum()),selection_fire_review=int((proposed&fire).sum()),
            selection_industrial_rows=int((~fire).sum()),selection_industrial_review=int((proposed&~fire).sum()))
        print(k,spec["folds"][str(k)],flush=True)
    (DIRECTORY/"policy.json").write_text(json.dumps(spec,indent=2)+"\n")


if __name__=="__main__":
    fit()
