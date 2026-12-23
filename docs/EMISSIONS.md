# Industrial records and 2026 validation

## What the records establish

We revisited the 21 [original cases](heat_audit.json) without a close wildfire report or a corroborating NOAA-20/21 pixel. Twelve had industrial context and nine had no match under the rules below. Nine of the twelve had positive net generation at a linked plant during the month of the detection. None has a verified cause at the instant of observation. All labels remain unchanged.

| Detections | Evidence |
|---:|---|
| 8 | Inside mapped solar arrays with same-month generation. These include two Algonquin detections, Centinela, Vacaville, Agua Caliente, two Copper Mountain detections and Farmersville. |
| 1 | Georgia-Pacific Wauna Mill matched EPA and EIA records. The plant reported 17,013 MWh for July 2025. |
| 2 | Two August 2025 detections were within 112 m of the same Roseburg Forest Products NEI point. TRI also matched. |
| 1 | Several DENUE manufacturing entries near a Mexicali detection. No unique attribution. |
| 9 | No qualifying industrial record. |

The [case file](records.json) includes identifiers, source URLs, archive hashes and individual distances. A detection may match multiple records, including different sites. Do not sum generation across rows. A nearby solar panel does not establish a fire, a reflection or an equipment fault.

We used WGS84 distances up to 500 m for 2023 EIA-860 plant locations, 2023 EPA NEI CO or NOx emitters, 2024 EPA TRI reporters and the November 2026 Baja California DENUE directory. The last three use industry prefixes 21, 22, 31–33 and 562. Mexican entries must have been listed by the event month. A listing date cannot establish continuous operation. For [USPVDB v4](https://energy.usgs.gov/uspvdb/data/) we required point intersection with the array footprint and an installation year no later than the event year. Zero denotes containment. We joined [EIA-923](https://www.eia.gov/electricity/data/eia923/) by plant ID and summed numeric monthly net generation across generation and fuel rows. Later records are retrospective evidence only. Some feeds share reporting entities or identifiers with earlier inventories.

## Screening change

The detector weights and earlier review rules are unchanged. The added check uses 2,115 regional 2020 National Emissions Inventory sites with at least one ton of CO or NOx reported for either pollutant in the selected sectors. The location file comes from the [EPA facility summary](https://gaftp.epa.gov/Air/nei/2020/data_summaries/Facility%20Level%20by%20Pollutant.zip). Sites can close or change after 2020.

An existing candidate enters additional review only within 375 m in EPSG:5070, with a score below 0.50, positive power up to 5 MW, a WorldCover built index of at least 0.03, at most one other detection within 1.5 km and three within 5 km. The score is a ranking value. The rule needs complete granules and no earlier heat observations. The CLI and dashboard preserve the original rows and add nei_distance_m and emissions_review. The latter is a subset of infrastructure_review. Inspect all review queues.

We used 2023–25 observations to develop the rule and froze it before scoring the 2026 samples. The [prior evaluation](HEAT_AUDIT.md) had already used July. August–October is the separate test. The evaluation registry can overlap NEI geographically. A fall in facility flags measures routing near facilities. It cannot establish a confirmed false-alarm rate.

## Paired results

| Window | Observed dates | Rows | History-free flags on first qualifying facility visits | Standard first-visit flags | Wildfire hits in both versions |
|---|---:|---:|---:|---:|---:|
| July 2026 | 25 | 61,224 | 20 → 14 | 6 → 6 | 188 / 191 |
| August–October 2026 | 89 | 80,927 | 23 → 16 | 6 → 6 | 270 / 279 |

August–October included 82 first-overpass rows across 77 matched sites. History-free flagged sites fell from 22 to 15. On first observed granules in 533 recurring 500 m cells, flags fell from 385 to 371. Across all visits to recurring sources, history-free alerts fell from 2,346 to 2,180. Recurrence is determined retrospectively. It is a proxy that can include fires.

We matched the first qualifying granule within 500 m of a unique registered facility outside buffered fire perimeters. Taking the earliest across both windows gives 95 rows at 84 sites. History-free flags fell from 26 to 20. Standard flags held at 11. Among seven sites with no match in the available 2018–25 archives, both paths stayed at two flags. There is no demonstrated gain for that small subset.

The two windows reset within-season history separately and may include the same incidents. Never add their incident counts. All 742 distinct August–October acquisition starts in the retrieved catalog had cached granules. Missing observation dates can still limit coverage. Denominators require satellite associations. Neither workflow diverted an additional perimeter-associated candidate in either sample or the 2024–25 replay. First observed day hits stayed at 188 in July and 268 in August–October. Of the additional history-free August–October reviews, 166 were recurring proxies and six were unresolved. No new unresolved row in the four windows matched a WFIGS wildfire discovery within 1 km and one hour. See [paired metrics](emissions.json) and [point checks](emissions_checks.json). Absence of a report cannot establish safety.

## Reproduction

Prepare the [earlier study inputs](HEAT_AUDIT.md) including the July snapshot. Download the archives listed in records.json to data/raw under the listed keys. Check the hashes because upstream files can change. The dashboard uses packaged data.

~~~powershell
python -m viserion.records
python -m scripts.late_sample
python -m viserion.emissions_eval path/to/v2_tables
python -m scripts.check_emissions
python -m pytest tests -q
~~~
