"""Check every weather-trial diversion against WFIGS without using labels to score."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import pandas as pd
from scripts.check_spring import lookup

if __name__=="__main__":
    records = pd.read_csv("data/raw/bbpop_checks.csv")
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lookup,records.itertuples()))
    for result,ref in zip(results,records.reference,strict=True):
        result["reference"] = int(ref)
    print(len(results),[r for r in results if r["reports"]])
    Path("docs/brightband_checks.json").write_text(json.dumps(results,indent=2)+"\n")
