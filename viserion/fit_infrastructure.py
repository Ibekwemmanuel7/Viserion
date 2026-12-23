"""Package aggregated class-50 counts and select a threshold on 2023 only."""
import hashlib
import json
import re
import zlib
from pathlib import Path
import numpy as np
import pandas as pd
from .infrastructure import MODEL, HEIGHT, WIDTH, evidence
from .wfigs import ROOT


def package():
    folder = Path("data/raw/worldcover")
    files = json.loads((folder/"manifest.json").read_text())
    cells = np.full((HEIGHT,WIDTH),255,dtype="uint8")
    for name,digest in files.items():
        if digest is None:
            continue
        lat,west = map(int,re.search(r"N(\d+)W(\d+)",name).groups())
        row,col = (49-lat-3)*1000+10,(125-west)*1000+10
        y,x = max(0,row),max(0,col)
        target = cells[y:row+3000,x:col+3000]
        a = np.load((folder/name).with_suffix(".npy"),mmap_mode="r")
        target[:] = a[y-row:y-row+target.shape[0],x-col:x-col+target.shape[1]]
    MODEL.mkdir(exist_ok=True,parents=True)
    payload = zlib.compress(cells,level=5)
    (MODEL/"density.zlib").write_bytes(payload)
    (MODEL/"tiles.json").write_text(json.dumps(files,indent=2)+"\n")
    return hashlib.sha256(payload).hexdigest()


def fit():
    digest = package()
    d = pd.read_parquet(ROOT/"2023.parquet")
    land = pd.read_parquet(ROOT.parent/"dated"/"igbp2023.parquet")
    d["igbp"] = land.set_index("patch").igbp2019.loc[d.patch].values
    e = evidence(d)
    fire = (d.reference==1)&e.review_eligible
    if not fire.any():
        raise ValueError("No eligible calibration fires")
    cutoff = max(.15,float(np.nextafter(e.built_index[fire].max(),np.inf)))
    review = e.review_eligible&(e.built_index>=cutoff)
    policy = dict(cutoff=cutoff,sha256=digest,selection_year=2023,
                  selection_fire_rows=int(fire.sum()),review_counts=d[review].reference.value_counts().to_dict())
    (MODEL/"policy.json").write_text(json.dumps(policy,indent=2)+"\n")
    print(policy)


if __name__=="__main__":
    fit()
