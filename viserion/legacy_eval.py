"""Evaluate historical weights on the identical dated reference rows."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import Viserion, predict
from .wfigs import ROOT


def original(patches):
    torch.set_num_threads(3)
    model = Viserion.from_checkpoint("models/firesight_pinn_best.pt")
    d = pd.read_parquet(ROOT/"2023.parquet")
    rows = d.patch.to_numpy()
    if not np.array_equal(rows,np.sort(np.load("data/splits/val_index.npy"))):
        raise ValueError("Unexpected archive row order")
    arrays = [np.load(f"data/cache/{k}.npy","r") for k in ("atm","srf","derived")]
    out = []
    for i in range(0,len(rows),256):
        idx = rows[i:i+256]
        x = patches[idx]
        np.testing.assert_allclose(x[:,[0,2],16,16]*[50,40]+[300,0],
            d.iloc[i:i+256][["BT_I4","BTD"]].values,rtol=0,atol=.001)
        out.append(predict(model,x,*(a[idx] for a in arrays))[0])
    np.save(ROOT/"legacy.npy",np.concatenate(out))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("patches",type=Path)
    original(np.load(parser.parse_args().patches,mmap_mode="r"))
