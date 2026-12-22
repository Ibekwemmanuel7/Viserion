"""Check exported model parity and sensitivity to hypothetical thermal offsets."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import expit

from .binary import classify
from .wfigs import ROOT


def experiment(patches):
    torch.set_num_threads(3)
    frame = pd.read_parquet(ROOT/"2023.parquet")
    d = frame[frame.reference>=0].sample(4096,random_state=42).sort_index().copy()
    d["observation_id"] = d.patch.astype(str)
    raw = patches[d.patch.to_numpy()]*np.array([50,20,40,9],dtype="float32")[None,:,None,None]
    raw += np.array([300,290,0,0],dtype="float32")[None,:,None,None]
    report = json.loads(Path("docs/wfigs_results.json").read_text())
    a,b = report["calibration_2022"]
    expected = expit(a*np.load(ROOT/"scores2023.npy")[d.index,0].astype(float)+b)
    results = {}
    for offset in [0,-2,2]:
        x = raw.copy()
        x[:,[0,2]] += offset
        mod = d.copy()
        mod[["BT_I4","BTD"]] += offset
        p = classify(mod,mod.observation_id,x).wildfire_score.to_numpy()
        if not offset:
            np.testing.assert_allclose(p,expected,atol=.0001,rtol=0)
        results[str(offset)] = dict(rows=len(p),flips=int(((p>=.5)!=(expected>=.5)).sum()),
            max_score_change=float(np.abs(p-expected).max()))
    Path("docs/sensitivity.json").write_text(json.dumps(results,indent=2)+"\n")
    print(results)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("patches",type=Path)
    experiment(np.load(parser.parse_args().patches,mmap_mode="r"))
