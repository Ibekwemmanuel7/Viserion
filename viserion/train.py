"""Train on a fresh Viserion cache. The test partition stays sealed."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from . import Viserion, ViserionDataset, PINNLoss


def train(root, epochs=10, batch_size=128, seed=42):
    target = root / "best.pt"
    if target.exists():
        raise FileExistsError(target)
    if epochs < 1 or batch_size < 2:
        raise ValueError("Use positive epochs and a batch size of at least two")
    torch.manual_seed(seed)
    np.random.seed(seed)
    manifest = pd.read_csv(root/"manifest.csv", dtype=str, keep_default_na=False)
    if manifest.observation_id.duplicated().any() or manifest.groupby("group_id").split.nunique().max() > 1:
        raise ValueError("Overlapping observations or groups")
    paths = {k:root/"cache"/f"{k}.npy" for k in ("patches","atm","srf","derived","labels","aux")}
    loaders = {}
    for name in ("train", "val"):
        idx = np.load(root/"splits"/f"{name}_index.npy")
        if not len(idx) or not np.array_equal(idx, np.flatnonzero(manifest.split == name)):
            raise ValueError("Split mismatch")
        ds = ViserionDataset(paths, idx, augment=name=="train")
        if name == "train":
            counts = np.bincount(ds.labels[idx], minlength=3)
            if not counts.all():
                raise ValueError("Training requires all three classes")
        loaders[name] = DataLoader(ds, batch_size=batch_size, shuffle=name=="train",
                                   drop_last=name=="train" and len(ds)%batch_size==1)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Viserion().to(device)
    loss_fn = PINNLoss(weights=len(loaders["train"].dataset)/(3*counts), device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    digest = hashlib.sha256((root/"scalers/features.json").read_bytes()).hexdigest()
    best = -1
    for epoch in range(1, epochs+1):
        for name, loader in loaders.items():
            training = name == "train"
            model.train(training)
            cm = torch.zeros((3,3), dtype=torch.long)
            with torch.set_grad_enabled(training):
                for batch in loader:
                    x, atm, srf, der, y, aux = (v.to(device) for v in batch)
                    logits, trans = model(x, atm, srf, der)
                    loss, _ = loss_fn(logits, trans, y, aux)
                    if not torch.isfinite(loss):
                        raise ValueError("Nonfinite loss")
                    if training:
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        opt.step()
                    else:
                        cm += torch.bincount((3*y+logits.argmax(1)).cpu(), minlength=9).view(3,3)
        if not cm.sum(1).all():
            raise ValueError("Validation requires all three classes for macro recall")
        score = (cm.diag()/cm.sum(1)).mean().item()
        print(f"Epoch {epoch} validation macro recall {score:.4f}")
        if score > best:
            best = score
            torch.save(dict(model_state_dict=model.state_dict(), epoch=epoch, seed=seed,
                            validation_confusion=cm, scaler_sha256=digest), target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    train(args.root, args.epochs, args.batch_size)
