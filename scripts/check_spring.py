"""Audit the union of diversions from the two spring queues."""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
import pandas as pd
import requests
from scripts.check_emissions import check


def lookup(row):
    for attempt in range(4):
        try:
            return check(row)
        except (requests.RequestException, ValueError):
            if attempt==3:
                raise
            time.sleep(2**attempt)


if __name__=="__main__":
    season = "winter" if "--winter" in sys.argv else "spring"
    out = {}
    for sensor in ("VNP14IMG","VJ114IMG"):
        rows = pd.read_csv(Path("data/raw")/season/sensor/"2026/audit.csv")
        with ThreadPoolExecutor(4) as pool:
            out[sensor] = list(pool.map(lookup,rows.itertuples()))
        print(sensor,len(rows),[x for x in out[sensor] if x["reports"]],flush=True)
    Path(f"docs/{season}_checks.json").write_text(json.dumps(out,indent=2)+"\n")
