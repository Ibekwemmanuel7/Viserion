"""Compare fixed-context tree models with and without pre-study land cover."""
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from .landcover import sample
from .wfigs import FEATURES, ROOT
from .evaluate import measures


def compare():
    frames = []
    results = {"igbp_counts":{}}
    for year in [2021,2022,2023]:
        d = pd.read_parquet(ROOT/f"{year}.parquet")
        codes = sample(d)
        results["igbp_counts"][str(year)] = np.bincount(codes,minlength=18).tolist()
        pd.DataFrame({"patch":d.patch,"igbp2019":codes}).to_parquet(ROOT/f"igbp{year}.parquet")
        d[[f"lc{i}" for i in range(18)]] = np.eye(18,dtype=np.uint8)[codes]
        frames.append(d[d.reference>=0])
    train,_,test = frames
    for key,cols in [("base",FEATURES),("igbp",FEATURES+[f"lc{i}" for i in range(18)])]:
        model = HistGradientBoostingClassifier(random_state=42,max_iter=80,early_stopping=False)
        model.fit(train[cols],train.reference)
        score = model.predict_proba(test[cols])[:,1]
        results[key] = measures(test,(score>=.5).astype(int))
        results[key]["auc"] = float(roc_auc_score(test.reference,score))
    print(results)
    with open("docs/landcover.json","w") as out:
        json.dump(results,out,indent=2,allow_nan=False)


if __name__=="__main__":
    compare()
