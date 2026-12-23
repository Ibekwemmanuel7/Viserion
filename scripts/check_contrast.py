"""Check all newly routed observations against the public WFIGS point feed."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from scripts.check_emissions import check

if __name__=="__main__":
    folders = ["viirs_test/2024","viirs_test/2025","early_sample/2026","july_sample/2026","late_sample/2026","noaa20/2026"]
    frames = [pd.read_csv(Path("data/raw")/name/"contrast_checks.csv") for name in folders]
    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(check,pd.concat([f for f in frames if len(f)]).itertuples()))
    print(len(rows),[r for r in rows if r["reports"]])
    Path("docs/contrast_checks.json").write_text(json.dumps(rows,indent=2)+"\n")
