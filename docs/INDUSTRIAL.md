# Repeat review and independent industrial-site audit

## Decision

Use two queues for research review. Keep all original flags. The evidence supports reducing repeat traffic in the priority queue. It does not support silently dropping thermal observations or claiming fewer false positives on a site's first observation.

No trees were retrained. A score below 0.95 can move from priority to repeat review if there are at most three other detections within 5 km in the same acquisition and either condition holds.

- At least three earlier distinct UTC dates within 750 m, oldest at least 30 days earlier, and at most one other detection within 1.5 km in the acquisition.
- Within 500 m of the center of a historical 500 m cell observed on at least six dates across at least two years in 2018–20. There are 557 such cells.

This supplements the original 2021–22 index. Same-day and future observations never contribute to prior-day counts. Missing season history reduces coverage. The 2023 development comparison retained 397 eligible incidents and 396 first-day hits. An urban first-visit rule lost an incident and was discarded. Earlier variants were also examined on 2024–25 during this work, so these are retrospective comparisons, not new blind tests.

## Paired replay

| Season | Recurring proxy flags in cells absent in 2021–23 | Strict subset | Incident hits before and after | First-day hits before and after | Wildfire row recall before → after |
|---|---:|---:|---:|---:|---:|
| 2024 | 980 → 928 | 879 → 843 | 661/679 | 658/679 | 99.69% → 99.51% |
| 2025 | 2,082 → 1,930 | 2,041 → 1,899 | 494/505 | 494/505 | 99.93% → 99.88% |

The strict subset excludes cells observed in 2018–23 and locations near the older index. A new grid cell can be near a known site and can accumulate history during the test season. First day means the first eligible observation in the dated WFIGS evaluation. The 2025 comparison uses the same fixed pre-2024 history as 2024. The seasonal counter resets each year.

Of 1,078 rows moved to review, 655 were recurring proxies, 301 were wildfire-associated and 122 were unresolved. Recurrence is also part of the retrospective proxy definition. These counts are not independently established false alarms. In both years, the priority set is a subset of the original flags. Equal incident counts therefore preserve the same incident hits. Fewer wildfire rows remain in priority, which could affect monitoring.

## Independent site check

The [EPA GHGRP 2023 summary](https://www.epa.gov/ghgreporting/data-sets) is used only for evaluation. Select the Direct Point Emitters sheet of ghgp_data_2023.xlsx. Keep positive reported direct emissions in the study bounds and NAICS prefixes 21, 22, 31, 32 and 33. This gives 497 facilities. Coordinates confirm facility locations, not operation on a given day or the cause of a satellite detection.

Require exactly one facility within the match radius in EPSG:5070 and exclude points inside any study-year WFIGS wildfire polygon buffered by 750 m, regardless of date. Include single detections and unresolved rows. No recurrence filter is applied to create this sample. Larger radii can exclude additional ambiguous sites.

| Season | Radius | Facilities matched | Nearby rows | Original flags | Priority flags | Facilities with changes |
|---|---:|---:|---:|---:|---:|---:|
| 2024 | 375 m | 53 | 1,917 | 14 | 5 | 1 |
| 2024 | 500 m | 63 | 2,328 | 18 | 9 | 1 |
| 2024 | 750 m | 69 | 2,983 | 18 | 18 | 0 |
| 2025 | 375 m | 62 | 2,253 | 15 | 7 | 3 |
| 2025 | 500 m | 75 | 2,857 | 20 | 12 | 3 |
| 2025 | 750 m | 73 | 3,690 | 17 | 15 | 2 |

At 500 m the change concentrates in one facility in 2024 and three in 2025. In cells absent in 2021–23, only 30 rows matched and all six flags remained. The strict subset had 20 rows and the same six flags. The independent sample does not demonstrate improvement at previously unseen industrial sites. Review the [aggregate results](industrial.json) and [original evaluation](PORTABLE.md) together.

## Reproduce

Use the original annual VIIRS tables and the dated 2021–25 caches and perimeter files from the previous studies. The published historical index can be used directly. To rebuild and evaluate from the root in PowerShell:

```powershell
Invoke-WebRequest -UseBasicParsing -Uri https://www.epa.gov/system/files/other-files/2024-10/2023_data_summary_spreadsheets.zip -OutFile data/raw/epa2023.zip
python -m viserion.prior_sites path/to/v2_parquets
python -m viserion.industrial path/to/v2_parquets
python -m pytest tests -q
```

The evaluation checks that baseline predictions reproduce the published metrics. The EPA archive digest is recorded in industrial.json. Only the derived prior index and aggregate comparisons are distributed.
