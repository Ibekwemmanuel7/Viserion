"""Evaluate temporal persistence on weak labels with a chronological cutoff."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix

from .provenance import prior_days


def experiment(folder):
    cols = ["latitude","longitude","date","label","BT_I4","BTD","is_industrial"]
    data = pd.concat([pd.read_parquet(p,columns=cols) for p in sorted(
        folder.glob("viirs_fp_v2_20[12][0-9].parquet"))],ignore_index=True)
    dates = pd.to_datetime(data.date,utc=True)
    if set(dates.dt.year) != set(range(2018,2024)):
        raise ValueError("Expected 2018 through 2023")
    # A coarse geographic index, not a verified facility or event identifier.
    data["site"] = (np.floor((data.latitude.astype(float)+90)*200).astype("int64")*100000
                    +np.floor((data.longitude.astype(float)+180)*200).astype("int64"))
    data["prior_days"] = prior_days(data)
    train = dates.dt.year < 2023
    seen = data.site.isin(data.loc[train,"site"])
    report = {"reference":"Source weak labels, chronological split. No patch cache labels."}
    for name, features in {
        "thermal":["BT_I4","BTD"],
        "thermal_history":["BT_I4","BTD","prior_days"],
        "thermal_industry":["BT_I4","BTD","is_industrial"],
        "thermal_industry_history":["BT_I4","BTD","is_industrial","prior_days"]
    }.items():
        clf = HistGradientBoostingClassifier(max_iter=60,random_state=42,early_stopping=False)
        clf.fit(data.loc[train,features],data.label[train])
        report[name] = {}
        for group, mask in {"all":~train,"unseen_cells":~train & ~seen}.items():
            truth = data.label[mask]
            pred = clf.predict(data.loc[mask,features])
            report[name][group] = dict(count=len(truth),confusion=confusion_matrix(
                truth,pred,labels=[0,1,2]).tolist(), metrics=classification_report(
                truth,pred,labels=[0,1,2],zero_division=0,output_dict=True))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tables",type=Path)
    print(json.dumps(experiment(parser.parse_args().tables),indent=2))
