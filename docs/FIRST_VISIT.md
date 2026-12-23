# First-visit industrial advisory

## Decision

Keep the wildfire priority and repeat queues unchanged. Use the advisory to investigate industrial context on the current overpass. It is **not a veto**. On 2024–25 replay, suppressing every advisory would lose 24 incident hits in 2024 and 12 in 2025. With the advisory displayed separately, the existing queues retain 1,155 of 1,184 eligible incidents and 1,152 first-day hits. This is preservation by construction.

## Inputs and spatial validation

The five XGBoost classifiers use thermal measurements, viewing geometry, FRP, same-granule neighborhood counts, IGBP codes and distances in native MODIS pixels to the nearest 1st, 5th and 25th urban cells. The published mask derives from LC_Type1 code 13 in six [2019 MCD12Q1.061 tiles](https://doi.org/10.5067/MODIS/MCD12Q1.061). Urban context can miss rural industry. Tile edges and 2019 land-cover changes introduce uncertainty. Coordinates provide spatial lookup and model routing only. No thermal history, recurrence label, facility location, prior score, timestamp or site ID is used as a predictor. Complete granules are necessary for neighborhood counts.

The [EPA direct point emitter inventory](INDUSTRIAL.md) supplies training labels in **other regions**. This differs from the earlier repeat audit where the entire inventory was reserved. Use 2021–22 WFIGS-associated wildfire rows as negatives and non-associated rows uniquely within 500 m of a facility as industrial positives. The latter can include real fires. Inverse square-root weighting by facility or incident reduces the impact of large groups. Classes receive equal total weight.

Each model excludes one group of 100 km blocks, a 2 km halo and all labeled facility and incident groups crossing those boundaries during fitting and 2023 threshold selection. An observation is routed only to the model excluding its block. The halo exceeds twice the largest match radius. These are out-of-region predictions for the new classifier. A site may appear in another model that never scores it. The older wildfire baseline was trained under a different split and is not a second cross-fitted estimator.

A strict advisory exceeds every sparse 2023 wildfire score in the applicable training region and is at least 0.90. The more sensitive advisory uses a minimum 0.50 threshold and caps annotations at 0.5% of selection wildfire rows per model. Both require at most three other detections within 5 km. The sensitive option was added after inspecting the strict replay. These seasons were previously examined. This is a retrospective evaluation, not an untouched prospective test.

## Facility-level results

Find unique EPA matches outside all buffered study-year WFIGS perimeters. Count the earliest qualifying S-NPP granule per facility across the available May–October 2024–25 seasons. A site counts once when at least one matching row receives an advisory. This need not be the facility's first detection ever. The narrower subset also requires no VIIRS row within the match radius in the available 2018–23 tables. Gaps, multiple facilities and ambiguous sources limit interpretation. EPA confirms location, not the source of the observed heat.

| Radius | First-visit facilities advised | Baseline | No earlier match advised | Baseline |
|---|---:|---:|---:|---:|
| 375 m | 62/70 | 60 | 7/10 | 8 |
| 500 m | 72/84 | 68 | 7/11 | 8 |
| 750 m | 72/89 | 69 | 8/15 | 10 |

Baseline ranks by one minus the portable wildfire score before historical cutoffs. For a descriptive comparison, its cutoff was matched retrospectively to the same 624 wildfire-associated annotations out of 218,675 rows. That cutoff is not deployed. First-overpass row AUC against all wildfire rows at 500 m was 0.99364 versus 0.99359. Differences are small. The subset with no previous match does not show improvement.

At 500 m the advisory marked 76 of 91 first-overpass rows and 4 of 13 first-overpass priority flags. Only 1 of 6 priority flags without an earlier facility match was annotated. The 72-site result is not the number of false alarms removed. The strict alternative marked 19 facilities. The [complete report](first_visit.json) includes the counterfactual veto, radius sensitivity and artifact digests.

## Run

Use the [portable input schema](../dashboard/README.md) with complete granules. Dates are unnecessary. The first command uses published weights and does not require EPA data.

```sh
python -m viserion.first_visit observations.parquet annotated.csv
python -m streamlit run dashboard/app.py
```

To reproduce from the earlier [industrial](INDUSTRIAL.md) and [MODIS](WFIGS.md) workflows, retain the six original tiles, EPA ZIP, dated development tables, per-patch IGBP tables, 2024–25 references and buffered geometry, plus 2018–23 coordinates. Rebuilding overwrites the research model and evaluation files.

```sh
python -m viserion.urban
python -m viserion.fit_visit
python -m viserion.visit_eval path/to/v2_parquets
python -m pytest -q tests
```
