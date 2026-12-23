"""Replay complete granules for the nine local checks. The files contain no street addresses."""
from pathlib import Path
import json
import pandas as pd
from viserion.infrastructure import triage


def run():
    rows = json.loads(Path("docs/local_calls.json").read_text())
    for year in (2024,2025):
        selected = [r for r in rows if r["utc"].startswith(str(year))]
        d = pd.read_parquet(f"data/raw/viirs_test/{year}/reference.parquet")
        # All granules are needed for the history-aware path.
        for single in (True,False):
            sample = d[d.granule_id.isin([r["granule"] for r in selected])] if single else d
            flags = triage(sample,single=single)
            for r in selected:
                mask = ((sample.granule_id==r["granule"]) &
                        (sample.latitude.astype(float)-r["latitude"]).abs().lt(.00001) &
                        (sample.longitude.astype(float)-r["longitude"]).abs().lt(.00001))
                i, = sample.index[mask]
                flag = flags.loc[i]
                r["single" if single else "priority"] = {k:bool(flag[k]) for k in
                    ("candidate","solar_advisory","small_source_review","night_restored")}
                if r["report"]:
                    print(year,single,r["utc"],flag.candidate,flag.night_restored,flush=True)
    Path("docs/local_replay.json").write_text(json.dumps(rows,indent=2)+"\n")


if __name__=="__main__":
    run()
