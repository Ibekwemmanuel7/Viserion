# Fixed 803-site coverage audit

We kept the [803 originally eligible entries](../spring_sites.csv) and [screening policy](https://github.com/Ibekwemmanuel7/Viserion/tree/68484c8) fixed. This tests whether additional dates produce qualifying observations at locations selected using the previous archive. The region remains 32 to 49 degrees north and 125 to 109 degrees west. We expanded spatial analysis around each site to 500 m, 1 km, 2 km and 5 km. Only 500 m is eligible for attribution.

## What we learned

Every facility fell inside a nominal granule footprint on 362 S-NPP dates and 365 NOAA-20 dates during 2025. The count uses a daily union of granule corner polygons, including granules with no fires. Clouds, invalid pixels and approximate footprint edges limit interpretation. Neither a missing detection nor an obscured site is a negative example.

Across the two sensors, 284 facilities had detections within 5 km and six within 500 m. Two adjacent Arizona facilities shared ambiguous detections. Four sites had a qualifying match, one on S-NPP and three on NOAA-20. None was a recurring-source proxy. Only one initial candidate was present, on NOAA-20 on October 29, 459 m from the registry point. It remained a candidate. The source remains unknown. **This sample cannot establish false-alarm rejection at unseen facilities.**

## Frozen comparisons

The paired test uses January through April and November through December 2025, all 181 days outside the original S-NPP selection season. Only one of the 803 sites qualified in that comparison and it had no initial alert. The full calendar replay includes these months and the May through October S-NPP archive used to select facilities. The full NOAA-20 year is newly acquired. Do not pool overlapping comparisons. The table uses single-overpass inference across the full 9,179-location registry and regional WFIGS incident counts.

| Window and product | Matched sites | First-visit flags | First visits with recurring heat, flags | Regional wildfire hits before and after |
|---|---:|---:|---:|---:|
| [Paired S-NPP](paired_VNP14IMG.json) | 157 | 45 to 41 | 4 to 3 | 33 of 38 |
| [Paired NOAA-20](paired_VJ114IMG.json) | 168 | 53 to 48 | 8 to 7 | 27 of 30 |
| [Annual S-NPP](annual_VNP14IMG.json) | 270 | 116 to 107 | 20 to 15 | 526 of 541 |
| [Annual NOAA-20](annual_VJ114IMG.json) | 281 | 92 to 80 | 22 to 18 | 547 of 560 |

The comparison holds the upstream detector constant and applies infrastructure screening. The annual sample contains 270,450 observations. No WFIGS perimeter-associated rows moved to review. First-day incident hits were unchanged. Separate [S-NPP](VNP14IMG_checks.json) and [NOAA-20](VJ114IMG_checks.json) discovery-point checks found no wildfire within 1 km and one hour of any of the 344 and 391 annual infrastructure diversions across both queues. Missing reports cannot certify an industrial cause.

## Method and reproduction

Use the [prior environment and input caches](../HOLDOUT.md) with NASA Earthdata access and the original 2025 S-NPP May through October files. The following rebuilds both comparisons.

~~~powershell
python -m viserion.spring_sites path/to/v2_tables
python -m scripts.coverage_sample VNP14IMG
python -m scripts.coverage_sample VJ114IMG
python -m viserion.coverage_eval
python -m scripts.check_coverage
python -m pytest tests -q
~~~

Files ending in _sites.csv contain the fixed cohort, nominal footprint days, nearest detection distance and cumulative observation counts. Distances use EPSG 5070. A detection can be near more than one site. Files ending in _first.csv retain the first qualifying granule per facility across each comparison, including all its matching pixels. We require exactly one registry entry within 500 m and exclude all mapped wildfire perimeters buffered by 750 m. The target field identifies the fixed cohort. Reference 0 indicates recurring heat on at least three dates in a 500 m cell outside buffered fires within the comparison. Reference -1 indicates uncertainty. The incident analysis uses all dated regional WFIGS matches, independently of facility eligibility. Counts can differ across windows because references and first visits are recomputed within each comparison.
