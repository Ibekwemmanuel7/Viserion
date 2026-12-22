"""Audit an existing cache and compare weak-label baselines."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix


def split_indices(root, size):
    splits = [np.load(root / "splits" / f"{name}_index.npy")
              for name in ("train", "test", "val")]
    if any(x.ndim != 1 or x.dtype.kind not in "iu" or not len(x) for x in splits):
        raise ValueError("Expected three nonempty integer index vectors")
    if not np.array_equal(np.sort(np.concatenate(splits)), np.arange(size)):
        raise ValueError("Split overlap, gaps or invalid indices")
    return splits


def score(y, pred):
    return dict(confusion=confusion_matrix(y, pred, labels=[0, 1, 2]).tolist(),
                metrics=classification_report(y, pred, labels=[0, 1, 2],
                    output_dict=True, zero_division=0))


def main(root):
    def load(name):
        return np.load(root / "cache" / (name + ".npy"), mmap_mode="r")

    y, aux, surface = map(load, ["labels", "aux", "srf"])
    train, test, val = split_indices(root, len(y))
    if (aux.shape != (len(y), 3) or surface.shape != (len(y), 20)
            or not np.isin(y, [0, 1, 2]).all() or not np.isfinite(aux).all()
            or not np.isfinite(surface).all()):
        raise ValueError("Unexpected cache schema or missing values")
    report = dict(reference="historical weak labels", sizes=list(map(len, (train,test,val))),
                  constants=np.flatnonzero(np.ptp(surface, axis=0)==0).tolist(),
                  invalid_transmittance=int(((aux[:,2]<0)|(aux[:,2]>1)).sum()))
    btd = aux[:,1]
    rule = np.where(btd > 20, 1, np.where((btd < 20) & (surface[:,14]==1), 2, 0))
    report["rule"] = score(y[val], rule[val])
    for name, x in [("thermal", aux[:,:2]), ("thermal_surface", np.c_[aux[:,:2], surface])]:
        clf = HistGradientBoostingClassifier(max_iter=60, random_state=42, early_stopping=False)
        clf.fit(x[train], y[train])
        report[name] = score(y[val], clf.predict(x[val]))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data"))
    main(parser.parse_args().root)
