"""Score real raw VIIRS neighborhoods with the published binary checkpoint."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file
from scipy.special import expit

from .features import aligned_rows, normalize
from .retrain import network, scores
from .wfigs import FEATURES

DEFAULT = Path(__file__).resolve().parents[1]/"models/viserion_binary.safetensors"


def classify(frame, ids, raw, checkpoint=DEFAULT):
    d = aligned_rows(ids,frame)
    if raw.shape != (len(d),4,32,32):
        raise ValueError("Expected one four-channel patch per acquisition")
    if not np.isfinite(d[FEATURES].values).all():
        raise ValueError("Missing or nonfinite predictors")
    state = load_file(str(checkpoint))
    stats = {k:state.pop(k) for k in ("center","scale","calibration")}
    model = network()
    model.load_state_dict(state)
    outputs = []
    for i in range(0,len(d),256):
        block = d.iloc[i:i+256].copy()
        block["patch"] = np.arange(len(block))
        x = raw[i:i+256]
        if not np.allclose(x[:,1,16,16],block.BT_I5,atol=.001,rtol=0):
            raise ValueError("I5 center mismatch")
        outputs.append(scores(model,block,normalize(x),stats)[:,0])
    slope,offset = stats["calibration"].numpy()
    p = expit(slope*np.concatenate(outputs).astype(float)+offset)
    if not np.isfinite(p).all():
        raise ValueError("Invalid score")
    return pd.DataFrame(dict(observation_id=d.observation_id,wildfire_score=p))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["table","patches","output"]:
        parser.add_argument(name,type=Path)
    a = parser.parse_args()
    with np.load(a.patches,allow_pickle=False) as z:
        classify(pd.read_parquet(a.table),z["observation_id"],z["patches"]).to_csv(
            a.output,index=False,mode="x")
