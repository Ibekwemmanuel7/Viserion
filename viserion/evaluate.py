"""Freeze calibration on 2022, then score 2023 without threshold tuning."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from safetensors.torch import save_file
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

from .wfigs import ROOT, FEATURES
from .uncertainty import interval


def measures(d,pred):
    # -1 denotes abstention. It is never credited as a correct classification.
    pos = d.reference.to_numpy()==1
    neg = d.reference.to_numpy()==0
    alarms = pd.DataFrame(dict(incident=d.incident,date=d.date,detected=pred==1))[pos]
    dates = alarms.groupby("incident").date.transform("min")
    first = alarms[alarms.date==dates].groupby("incident").detected.any()
    events = alarms.groupby("incident").detected.any()
    return dict(wildfire_rows=int(pos.sum()),recurring_rows=int(neg.sum()),
        wildfire_recall=float((pred[pos]==1).mean()),recurring_recall=float((pred[neg]==0).mean()),
        recurring_alerts=int((pred[neg]==1).sum()),abstentions=int(((pred==-1)&(neg|pos)).sum()),
        events=len(events),events_detected=int(events.sum()),first_day_detected=int(first.sum()))


def evaluate():
    frames = [pd.read_parquet(ROOT/f"{y}.parquet") for y in (2021,2022,2023)]
    train,cal,test = frames
    state = torch.load(ROOT/"binary.pt",weights_only=True,map_location="cpu")
    val = np.load(ROOT/"scores2022.npy")[:,0]
    ok = cal.reference>=0
    fit = LogisticRegression(C=1e6).fit(val[ok,None],cal.reference[ok])
    slope,offset = float(fit.coef_[0,0]),float(fit.intercept_[0])
    if slope <= 0:
        raise ValueError("Inverted calibration")
    logits,trans = np.load(ROOT/"scores2023.npy").T
    probs = expit(slope*logits+offset)
    use = test.reference>=0
    y = test.reference[use]
    unseen = ~test.site.isin(pd.concat([train.site,cal.site]))
    if set(test.incident.dropna()) & set(pd.concat([train.incident,cal.incident]).dropna()):
        raise ValueError("Incident overlap")
    pred = (probs>=.5).astype(int)
    legacy = np.load(ROOT/"legacy.npy")
    source = test.label.to_numpy()
    stats = {
        "target":"Dated WFIGS associations vs recurring outside-perimeter proxies",
        "years":{str(year):dict(reference_counts={str(k):int(v) for k,v in
            d.reference.value_counts().items()},snapshot_sha256=d.snapshot.iloc[0])
            for year,d in zip((2021,2022,2023),frames)},
        "train_per_class":state["per_class"],"losses":state["losses"],
        "calibration_2022":[slope,offset],"features":FEATURES,
        "test_2023":{
            "model":measures(test,pred),
            "wildfire_cluster_95":interval(test,pred,True),
            "recurring_cluster_95":interval(test,pred,False),
            "original":measures(test,np.choose(legacy,[-1,1,0])),
            "source_rule":measures(test,np.choose(source,[-1,1,0])),
            "model_unseen_cells":measures(test[unseen],pred[unseen]),
            "roc_auc":float(roc_auc_score(y,probs[use])),
            "raw_brier":float(brier_score_loss(y,expit(logits[use]))),
            "calibrated_brier":float(brier_score_loss(y,probs[use])),
            "transmission_proxy_mae":float(np.abs(test.beer_lambert_proxy-trans).mean()),
            "observed_days":int(test.date.nunique()),
            "unresolved_predicted_positive":int(pred[~use].sum())}}
    export = Path("models/viserion_binary.safetensors")
    save_file({**{k:v.contiguous() for k,v in state["weights"].items()},
               "center":state["center"],"scale":state["scale"],
               "calibration":torch.tensor([slope,offset],dtype=torch.float64)},str(export))
    stats["weights_sha256"] = hashlib.sha256(export.read_bytes()).hexdigest()
    Path("docs/wfigs_results.json").write_text(json.dumps(stats,indent=2,allow_nan=False)+"\n")
    print(stats["test_2023"])


if __name__=="__main__":
    evaluate()
