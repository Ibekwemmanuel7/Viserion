# First-visit evidence audit

## What changed

The previous built-density threshold diverted 37 standard priority rows in May–October 2024 and 2025. Of these, 36 lacked a reference label. Four were close to reported wildfires and should have remained in priority. The revised rule restores all four. Every diversion stays visible with a review_reason. Neither incident reports nor additional satellites are required at prediction time.

## External checks

We queried [WFIGS incident points](https://services3.arcgis.com/T4QMspbfLg3qTGWY/arcgis/rest/services/WFIGS_Incident_Locations/FeatureServer/0) separately from perimeter matching. We searched within 3 km from seven days before to one day after the S-NPP granule start, then retained WF discoveries within 1 km and one hour using WGS84 geodesic distance. The point feed and perimeters share a reporting system. Discovery times can differ from ignition.

| UTC date | Incident identifier | Report | Distance | Discovery relative to granule start |
|---|---|---|---:|---:|
| 2024-07-21 | 2024-CARRU-110467 | Rider | 451 m | −777 s |
| 2024-10-07 | 2024-CAMMU-023490 | Hwy 99 north of Shanks Rd | 482 m | +79 s |
| 2025-06-09 | 2025-CASQF-000584 | Bella | 620 m | −947 s |
| 2025-08-20 | 2025-UTSWS-000419 | 1400 W | 129 m | +486 s |

We retrieved NASA Collection 002 active-fire granules for NOAA-20 (VJ114IMG) and NOAA-21 (VJ214IMG) independently of S-NPP. We kept fire pixels within 750 m and three hours of the S-NPP start, recording the source granule, distance, time offset and confidence code. We used all reported confidence levels. A single pixel can match multiple rows. The spacecraft share a sensor family and related algorithms. Catalog overlap does not guarantee clear skies or usable coverage.

Among the original 36, NOAA-20 matched six and NOAA-21 matched nine, with three in common. Of the 12 cases with corroborating heat, one also had a close wildfire report. In total 15 had external evidence and 21 had neither match. The sources did not confirm an industrial cause for any of the 36.

There were 57 distinct rows in the [case file](heat_audit.json), covering the original 36 and the 39 unresolved diversions under either revised workflow with overlap. None of the revised diversions matched the close wildfire criterion. A missing report, especially outside US coverage, cannot establish an industrial origin. We retained the original labels. No row was promoted to a confirmed negative.

## Current screening rule

Use complete granules. Positive power, valid [WorldCover context](INFRASTRUCTURE.md) and at most three other detections within 5 km are required. Route an existing candidate to review for any of these reasons.

- **Broad built-up area** requires at most 5 MW and at least 35% built fraction in the 9 × 9 window.
- **Compact built-up core** requires the 3 × 3 fraction to be at least double the surrounding 9 × 9 fraction. Require either up to 5 MW with at least 80% core coverage, or up to 0.5 MW with at least 20% core and a geometric mean of at least 0.15.
- **Dense low-power group** requires at most 2 MW and at least 50% coverage in both windows.

The first two paths require at most one other detection within 1.5 km. The rule uses the current overpass and a static map. Model weights are unchanged. We used 2023 reference rows and inspected 2024–25 outcomes to revise the thresholds. Report-linked cases informed development, so restoring them is a regression check.

## Paired outcomes

The [retrospective replay](revised.json) counts detections on the first qualifying overpass at a facility across both seasons. At a unique 500 m radius, 56 of 1,115 additional facilities qualified. Registry proximity is a proxy. These counts cannot measure the true false-alarm rate.

| Endpoint | Previous | Revised |
|---|---:|---:|
| History-free flags among 72 rows at additional sites | 30 | 28 |
| Additional sites flagged without history | 22 | 21 |
| Standard priority flags among those rows | 14 | 15 |
| History-free flags at 18 sites without 2018–23 matches | 7 | 7 |
| History-free flags at all 140 matched sites | 51 | 50 |
| Standard priority flags at all 140 sites | 26 | 28 |
| Standard unresolved diversions across both seasons | 36 | 26 |
| WFIGS incident hits | 1,155 / 1,184 | 1,155 / 1,184 |
| First observed day hits | 1,152 | 1,152 |

At 375 and 750 m, history-free flags at the additional sites changed from 21 to 19 and 42 to 40. No wildfire-associated candidate moved to infrastructure review in either workflow. The incident denominator only includes events with matched satellite detections.

## Separate July 2026 sample

After freezing the rule, we evaluated [61,224 rows](july_sample.json) from 218 catalog entries. July 11–16 had no input rows. The sample covers 25 dates. Both workflows retained 188 of 191 associated incidents, all on their first observed day. Neither diverted a wildfire reference candidate. History-free alerts on recurring-source proxies fell from 417 to 413. Standard priority alerts stayed at 60. Among 68 first-in-month rows at 60 registered sites, flags stayed at 20 without history and six with standard screening. History within the season starts in July here. First in month does not imply first ever.

This sample shows no improvement in first-visit facility flags. Further testing requires independent event-level cause labels and more seasons. Inspect every review queue before making any operational decision.

## Reproduce

Follow the [input preparation](INFRASTRUCTURE.md) and configure NASA Earthdata netrc access. Run from the repository root. The live incident and perimeter feeds can change.

~~~powershell
python -m viserion.infrastructure_eval path/to/v2_tables
python scripts/audit_heat.py
python -m viserion.heat_audit
python -m scripts.july_sample
python -m viserion.july_eval
python -m pytest tests -q
~~~
