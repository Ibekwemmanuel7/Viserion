# Nighttime review at facilities without earlier thermal matches

## Nine remaining cases

We revisited all nine rows with no industrial match in the [prior audit](records.json). No independent active-fire pixel passed either test. All nine remain unresolved. An intermittent or subpixel heat source can escape these checks, and the catalog alone cannot establish clear-sky coverage. A missing signal cannot identify a cause.

- [GOES-18 evidence](goes.json) records six NOAA ABI-L2-FDCF scans per case, using scan midpoints within 30 minutes of the VIIRS granule start. We transformed locations using each file's geostationary projection and checked fire-mask values 10–15 and 30–35 within 4 km by WGS84 distance between pixel centers. All nearest pixels had code 100, processed without a fire classification. The [NOAA archive](https://noaa-goes18.s3.amazonaws.com/) contains the listed files.
- [Terra and Aqua evidence](modis_checks.json) records NASA MOD14 and MYD14 Collection 061 granules returned for the point and a window of four hours either side of acquisition. We checked all reported fire pixels within 1.5 km. The two May 11 observations share a VIIRS granule and can share corroboration files. No labels changed.

## Change to screening

For a candidate still in priority after [previous screening](EMISSIONS.md), require all the following before moving it to review.

- Within 250 m of one of 497 [EPA GHGRP](INDUSTRIAL.md) industrial direct emitters from 2023 and no second such emitter within 500 m, in EPSG:5070.
- Solar zenith at least 100 degrees, power above zero and at most 2 MW, and ensemble score below 0.50.
- Valid WorldCover context, at most one other detection within 1.5 km and at most three within 5 km in the same granule.

The rule uses static records and the current overpass. It preserves every row and exports ghgrp_distance_m, facility_review and review_reason. Facility review is included in infrastructure_review. Inspect the review queues. The underlying model weights are unchanged.

## Validation

Unseen means no archived thermal detection within 500 m during available 2018–25 coverage. Sites can be known to the registry. We took all pixels in the earliest qualifying granule per unique facility within 500 m outside buffered WFIGS perimeters. The GHGRP subset also supplies the new proximity feature. These are routing counts with overlapping registries. They cannot measure verified false alarms or generalization to unregistered facilities.

| 2026 period | Unseen sites | Rows | Flags before | Flags now |
|---|---:|---:|---:|---:|
| May–June, separate check | 2 | 2 | 0 | 0 |
| July–October, development | 7 | 8 | 2 | 1 |
| May–October combined | 9 | 10 | 2 | 1 |

Both workflows gave these counts. We inspected the two July–October flags before designing the rule. A 1.59 MW nighttime detection near a refinery moved to review. A 34 MW observation near a compressor station remained in priority. The five unseen sites in the combined non-GHGRP subset had zero initial flags. The fresh May–June check also had zero initial unseen-site flags. Neither demonstrates an independent reduction. The archived record has coverage gaps.

| Window | Input rows | WFIGS hits before and after | First observed day hits | Additional history-free reviews |
|---|---:|---:|---:|---:|
| 2024 | 163,673 | 661 / 679 | 658 | 14 |
| 2025 | 109,842 | 494 / 505 | 494 | 15 |
| May–June 2026 | 19,870 | 154 / 161 | 154 | 2 |
| July 2026 | 61,224 | 188 / 191 | 188 | 4 |
| August–October 2026 | 80,927 | 270 / 279 | 268 | 6 |

No additional wildfire reference row moved to review in either path. In the standard workflow only one additional row moved, in July. The denominator requires a satellite association. Windows reset history and may share incidents. Do not sum incident counts. Two added history-free diversions lacked reference labels. Neither matched a WFIGS discovery within one hour and 1 km. See [point checks](facility_checks.json) and [full results](unseen.json).

## Reproduction

Start from the [2026 inputs](EMISSIONS.md), including the frozen annual perimeter snapshot and NASA Earthdata netrc credentials. The dashboard uses packaged files.

~~~powershell
python -m scripts.goes_check
python -m scripts.read_goes
python -m scripts.modis_checks
python -m scripts.early_sample
python -m viserion.unseen_eval path/to/v2_tables
python -m scripts.check_emissions --facility
python -m pytest tests -q
~~~
