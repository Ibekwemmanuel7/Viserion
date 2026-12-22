"""Build a fresh cache from preassigned, independently grouped partitions."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .features import aligned_rows, fit_scalers, normalize, transform


def build(frame, ids, patches, out):
    rows = aligned_rows(ids, frame)
    if patches.shape != (len(rows), 4, 32, 32):
        raise ValueError("Patch shape mismatch")
    if rows[["group_id","split","label"]].isna().any().any():
        raise ValueError("Missing group, split or label")
    if set(rows.split) != {"train", "val", "test"} or not rows.label.isin([0,1,2]).all():
        raise ValueError("Invalid split or label")
    if rows.groupby("group_id").split.nunique().max() > 1:
        raise ValueError("Incident or site crosses splits")
    scalers = fit_scalers(rows[rows.split == "train"])
    atm, srf, derived = transform(rows, scalers)
    aux = np.column_stack([patches[:,0,16,16], patches[:,2,16,16],
                           rows.beer_lambert_proxy]).astype("float32")
    if any(not np.isfinite(patches[i:i+512]).all() for i in range(0, len(rows), 512)):
        raise ValueError("Nonfinite patch")
    out.mkdir(parents=True, exist_ok=False)
    for folder in ["cache","splits","scalers"]:
        (out / folder).mkdir()
    (out/"scalers/features.json").write_text(json.dumps(scalers, indent=2))
    rows[["observation_id","group_id","split"]].to_csv(out/"manifest.csv",index=False)
    for split in ("train","val","test"):
        np.save(out/"splits"/f"{split}_index.npy", np.flatnonzero(rows.split == split))
    for name, data in dict(atm=atm, srf=srf, derived=derived, aux=aux,
                           labels=rows.label.to_numpy(dtype="uint8")).items():
        np.save(out/"cache"/name, data)
    target = np.lib.format.open_memmap(out/"cache/patches.npy", "w+", "float32", patches.shape)
    for start in range(0, len(rows), 512):
        sl = slice(start, start+512)
        target[sl] = normalize(patches[sl])
    target.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("features","ids","patches","out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    build(pd.read_parquet(args.features), np.load(args.ids),
          np.load(args.patches, mmap_mode="r"), args.out)
