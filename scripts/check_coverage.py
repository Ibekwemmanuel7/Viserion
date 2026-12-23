"""Audit guarded diversions against independent WFIGS discovery locations."""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd
from scripts.check_spring import lookup

if __name__=="__main__":
    for product in sys.argv[1:] or ("VNP14IMG","VJ114IMG"):
        if product not in ("VNP14IMG","VJ114IMG"):
            raise ValueError(product)
        frames = []
        for window in ("paired","annual"):
            root = Path("data/raw/coverage")/window/product/"2025"
            d = pd.read_csv(root/"audit.csv")
            frames.append(d)
        unique = pd.concat(frames,ignore_index=True).drop_duplicates()
        with ThreadPoolExecutor(4) as pool:
            results = list(pool.map(lookup,unique.itertuples()))
        print(product,len(results),[r for r in results if r["reports"]],flush=True)
        for result,(_,row) in zip(results,unique.iterrows(),strict=True):
            for window,frame in zip(("paired","annual"),frames):
                result[window] = bool(frame.eq(row).all(axis=1).any())
        Path(f"docs/coverage/{product}_checks.json").write_text(json.dumps(results,indent=2)+"\n")
