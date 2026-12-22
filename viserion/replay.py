"""Replay historical validation from a normalized patch cache and local weights."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix

from . import Viserion, predict


def replay(root, patches, checkpoint):
    idx = np.load(root / "splits/val_index.npy")
    def load(name):
        return np.load(root / "cache" / (name + ".npy"), mmap_mode="r")
    aux, labels, atm, srf, derived = map(load, ("aux","labels","atm","srf","derived"))
    x = np.load(patches, mmap_mode="r")
    if x.shape != (len(labels),4,32,32):
        raise ValueError("Incompatible patch dimensions")
    model = Viserion.from_checkpoint(checkpoint)
    preds = []
    for start in range(0,len(idx),256):
        rows = idx[start:start+256]
        block = x[rows]
        np.testing.assert_allclose(block[:,[0,2],16,16]*[50,40]+[300,0], aux[rows,:2], atol=1e-4)
        if not np.isfinite(block).all():
            raise ValueError("Nonfinite image data")
        pred, scores, _ = predict(model, block, atm[rows], srf[rows], derived[rows])
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite model scores")
        preds.extend(pred.tolist())
    return dict(reference="Historical validation labels", count=len(idx),
                confusion=confusion_matrix(labels[idx],preds).tolist(),
                metrics=classification_report(labels[idx],preds,output_dict=True,zero_division=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("patches", type=Path)
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--checkpoint", type=Path, default=Path("models/firesight_pinn_best.pt"))
    args = parser.parse_args()
    torch.set_num_threads(min(4,torch.get_num_threads()))
    print(json.dumps(replay(args.root,args.patches,args.checkpoint),indent=2))
