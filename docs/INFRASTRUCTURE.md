# Infrastructure review on the first overpass

This page describes the previous rule. See the [current audit and rule](HEAT_AUDIT.md). The evaluation command now writes both versions to revised.json.

The history-free path uses the existing MODIS ensemble at 0.27 with a complete VIIRS granule. The standard path also applies persistent-cell and repeat checks. Both preserve the input rows. Inspect both candidate and review queues. The older industrial advisory remains a separate annotation.

## Evidence and decision

[ESA WorldCover 2020 v100](https://doi.org/10.5281/zenodo.5571936) supplies 10 m built-up pixels. The [regional layer](../models/infrastructure/README.md) stores class 50 counts per 12 × 12 block (0.001 degree). We take the geometric mean of built fractions in 3 × 3 and 9 × 9 cells. Missing coverage leaves priority unchanged. Built-up areas include residential neighborhoods and the map can miss newer construction.

Only detections with power above zero and at most 10 MW, at most one other detection within 1.5 km and at most three within 5 km qualify. The threshold is the greater of 0.15 and the next floating-point value above the maximum among 1,949 qualifying 2023 wildfire reference rows (about 0.4322). Neither registry proximity nor past heat observations enter this rule. The ensemble weights remain fixed.

## Independent registry comparison

We retained 497 [GHGRP facilities](INDUSTRIAL.md) and added 940 [EPA TRI](https://www.epa.gov/toxics-release-inventory-tri-program/tri-basic-data-files-calendar-years-1987-present) and 175 [EIA-860](https://www.eia.gov/electricity/data/eia860/) sites from 2023. The [builder](../viserion/registry.py) filters industry and generator types, excludes overlaps, and requires new sites to be over 1.5 km from existing facilities and over 1 km from other additions. This favors isolated facilities. The new registries were reserved for evaluation. Their locations could still appear in older satellite data.

We selected the earliest qualifying granule per site across May–October 2024 and 2025, requiring a unique facility match and excluding nearby same-year wildfire perimeters. Multiple detections can share a granule. Results below cover the 1,115 additions.

| Match radius | Sites matched | Rows | History-free flags | Standard priority flags |
|---|---:|---:|---:|---:|
| 375 m | 48 | 56 | 26 → 21 | 11 → 7 |
| 500 m | 56 | 72 | 35 → 30 | 18 → 14 |
| 750 m | 73 | 94 | 47 → 42 | 28 → 24 |

At 500 m the count of flagged sites fell from 25 to 22 without history and 14 to 12 with standard screening. Only 18 matched sites lacked any 2018–23 archive match within 500 m. Both paths went from 9 to 7 flags across 22 rows at those sites (7 to 6 sites flagged). Registry records establish facility locations. They cannot verify the cause of individual thermal detections.

## Wildfire checks

Both paths retained 661 of 679 associated WFIGS incidents in 2024 and 494 of 505 in 2025. First observed day hits stayed at 658 and 494 respectively. These denominators require a satellite association and exclude unobserved fires. No wildfire reference rows changed priority. Of 37 standard priority rows routed to review, 36 had unresolved labels. The seasons were used in previous model evaluations. This retrospective comparison cannot establish prospective safety or a confirmed false-alarm rate. See [paired results and source hashes](infrastructure.json).

## Reproduction

Prepare the [industrial evaluation inputs](INDUSTRIAL.md), including 2023 reference and MODIS tables, 2024–25 reference tables and perimeters, and the historical v2 tables. Replace the last argument with your v2 table directory. The dashboard uses the packaged layer and needs no raw downloads.

~~~powershell
Invoke-WebRequest -UseBasicParsing -Uri https://data.epa.gov/efservice/downloads/tri/mv_tri_basic_download/2023_US/csv -OutFile data/raw/tri2023.csv
Invoke-WebRequest -UseBasicParsing -Uri https://www.eia.gov/electricity/data/eia860/archive/xls/eia8602023.zip -OutFile data/raw/eia8602023.zip
python -m viserion.registry
python scripts/worldcover.py
python -m viserion.fit_infrastructure
python -m viserion.infrastructure_eval path/to/v2_tables
~~~
