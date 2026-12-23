# First visits away from mapped industrial sources

## Decision

Keep all five residual cases unresolved. Use the weak-contrast check as a separate review queue. It moved one S-NPP flag near an unseen facility into review. The other satellite showed no change in this cohort. The evidence does not establish a reduction in confirmed false alarms.

## Complete dispatch records

We expanded the [local fire search](LOCAL.md) to the [USFA NFIRS all-incident releases](https://www.fema.gov/about/openfema/data-sets/fema-usfa-nfirs-annual-data) for 2024 and 2025. We screened nonmedical incident codes in the same state and local date from three hours before to one hour after each granule start. We reviewed nearby department, ZIP and street leads, including calls canceled en route. The [case evidence](dispatch.json) records one manually selected lead per observation. Distances are approximate distances to the nearest segment of a named road in the county, using [2024 Census TIGER/Line](https://www2.census.gov/geo/tiger/TIGER2024/EDGES/). They are not precise incident locations.

| Area and date | Lead | Alarm offset | Road distance |
|---|---|---:|---:|
| Lehi, May 11 2024, two detections | Same authorized burn | +59 min | 15.42 and 15.26 km |
| South San Francisco, September 7 2024 | Police assistance | −12 min | 1.60 km |
| Kalama, June 3 2025 | Canceled response | +25 min | 0.67 km |
| Woodburn, June 9 2025 | Construction or demolition landfill fire | −126 min | 3.24 km |

No lead confirmed the source of the heat. NFIRS reporting varies by agency. We also found S-NPP detections on other dates within 500 m of all five locations. The two Utah pixels share an earlier observation. The South San Francisco, Kalama and Woodburn sites have two, five and four other dates respectively. This supports repeated signals. It cannot distinguish industrial activity, unrelated fires or recurring instrument effects. No raw dispatch files or incident addresses are distributed.

## What qualifies as unseen

We retained the 4,500-site inventory and previous unique facility match, 500 m search and buffered perimeter exclusions. We counted the first qualifying granule for each facility separately for each satellite. First remove facilities with a nearby detection in the available S-NPP 2018–25 archive. Then exclude sites within 1 km of the point inventories used by screening (2020 NEI and 2023 GHGRP) or inside the mapped solar arrays. The stricter sensitivity check also increases the historical exclusion to 1 km. This is a spatial and thermal history definition. The archive is incomplete, nearby regions can appear in training, and the evaluation registry does not certify the source of a detection.

| May–October 2026 cohort | S-NPP sites | S-NPP flags | NOAA-20 sites | NOAA-20 flags |
|---|---:|---:|---:|---:|
| 500 m history exclusion alone | 27 | 12 → 11 | 35 | 20 → 20 |
| Also exclude screening maps | 7 | 4 → 3 | 8 | 7 → 7 |
| Map exclusion and 1 km history exclusion | 5 | 3 → 2 | 5 | 1 → 1 |

Both workflows yielded the same counts here. The middle row covers nine S-NPP observations and twelve NOAA-20 observations. The S-NPP change affected one June 21 observation near a Los Angeles County sanitation facility. Its cause remains unresolved. We inspected these S-NPP cases during development. The separate NOAA-20 replay uses overlapping geography, dates and WFIGS references. No thresholds were adjusted using NOAA-20 outcomes.

## Review rule and wildfire checks

An initial rule based on low power, built density, weak longwave contrast and an industrial advisory included a June 2025 wildfire match. The shipped rule additionally requires positive I4 excess of at most 15 K. It requires valid positive background temperatures, absolute I5 excess at most 1 K, power above zero and at most 5 MW, solar zenith below 70 degrees, built index at least 0.10, the cross-fitted industrial advisory and the existing isolation checks. Compute these on complete overpasses. No registry ID, historical observation or outcome label enters the new rule. Existing weights are unchanged. The exported contrast_review flag is a subset of infrastructure_review. Review each flagged observation. A single industrial advisory cannot remove a candidate.

| Window | Incident hits before and after | Added history-free reviews | Added standard reviews |
|---|---:|---:|---:|
| S-NPP 2024 | 661 / 679 | 1 | 1 |
| S-NPP 2025 | 494 / 505 | 1 | 0 |
| S-NPP May–June 2026 | 154 / 161 | 2 | 2 |
| S-NPP July 2026 | 188 / 191 | 0 | 0 |
| S-NPP August–October 2026 | 270 / 279 | 2 | 1 |
| NOAA-20 May–October 2026 | 584 / 609 | 3 | 3 |

No wildfire reference candidate moved to review. First observed day hits stayed unchanged. The [NOAA-20 replay](noaa20.json) includes 179,334 observations over 184 dates from 1,575 distinct acquisition starts. We applied the frozen S-NPP ensemble to VJ114IMG Collection 002 for this transfer check. Uploads remain intended for S-NPP. Compare with [S-NPP results](cold.json). The incident denominator requires a satellite association. Windows and sensors can share incidents.

Of the nine incremental history-free diversions, four were recurring proxies and five unresolved. None had a [WFIGS discovery point](contrast_checks.json) within one hour and 1 km. Gaps in coverage, including locations outside the US, prevent treating an absent report as a negative label.

## Reproduction

Use the [previous inputs](LOCAL.md) plus the two NFIRS All Incidents ZIPs saved as data/raw/all2024.zip and data/raw/all2025.zip. The compressed releases total about 2.9 GB. Save the 2024 TIGER edges for counties 49049, 06081, 53015 and 41047 under data/raw using the same naming pattern as before. Keep the intermediate dispatch extracts private. The additional dependency is only required for reproducing the NFIRS extraction. The NASA step uses Earthdata netrc credentials.

~~~powershell
python -m pip install zipfile-deflate64==0.2.0
python -m scripts.dispatch
python -m scripts.noaa20_sample
python -m scripts.followup_cases path/to/v2_tables
python -m viserion.cold_eval path/to/v2_tables
python -m viserion.cold_eval path/to/v2_tables --noaa
python -m scripts.check_contrast
python -m pytest tests -q
~~~
