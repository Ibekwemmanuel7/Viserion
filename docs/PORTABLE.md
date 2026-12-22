# Portable MODIS ensemble

## Design

The primary model uses S-NPP VNP14IMG Collection 2 detections and 2019 MCD12Q1.061 IGBP land cover. The earlier ERA5 and infrastructure model is retained for historical comparison. This version needs neither ERA5 nor OSM. It uses brightness temperatures, local backgrounds and deviations, fire radiative power, view and solar angles, one-hot IGBP classes, and other detections within 1.5 and 5 km in the same acquisition. Neighborhoods require complete granules clipped to the study extent. No confidence, location identifier, date or reference label enters the trees.

We trained three XGBoost ensembles on 277,682 resolved observations from 2021–22. Weights within each class vary with incident or recurring-cell size raised to 0, −0.35 and −0.65, reducing the influence of very large events. Normalizing weights within class preserves the original class totals. The control uses the first member at 0.50. It is a matched baseline for the new feature set, not the earlier ERA5 model.

Reserve one of five deterministic 100 km EPSG:5070 block groups from tree fitting. If any positive row of an incident falls in a reserved block, remove that incident from fitting. There is no guard band between blocks. Report results separately for cells absent in 2021–23, for the reserved blocks and for reserved areas away from persistent sites. Counts in each subset include only eligible rows and incidents there. An incident crossing boundaries may have other rows outside the subset.

## Decision policy

The 2023 selection experiment explored strict and incident-priority thresholds. We relaxed a 79% recurring-recall floor to 75% to prioritize incident detection, while requiring at least 97.5% wildfire-row recall. The final grid maximizes first-day incidents, then total incidents, then recurring recall. Flag mean scores at or above 0.27, except within 500 m of a historically persistent cell center where the threshold is 0.995. A qualifying 500 m cell had detections on at least four distinct dates spanning at least 90 days in 2021–22. This separate geographic lookup includes historical detections in reserved blocks, without labels. New fires near known sites may be missed.

On **selection data**, this found 397 of 404 incidents (396 on the first eligible day). The previous MODIS model found 383 (377 first day). Recurring proxy recall fell from 79.19% to 75.60%. We froze the decisions before evaluating 2024–25. Scores are ranking values, not calibrated probabilities.

## Independent seasons

Use the [dated reference protocol](WFIGS.md), with distinct same-year WFIGS polygons, three-day recurrence proxies and unresolved observations excluded from reference metrics. We used May through October, 32–49° N and 125–109° W. The source is [NASA VNP14IMG.002](https://doi.org/10.5067/VIIRS/VNP14IMG.002). Reprocessed versions of a single acquisition count once. No granules appear on some dates. A missed observation window is not evidence of no fires. These results cannot establish recall across every wildfire, true ignition latency or operational false-alarm rates.

## Reproduction

Use Python 3.12 with requirements.txt. Training needs the earlier dated tables and the six 2019 land-cover tiles described in the dated study. The published model can score complete granules without fitting. Use Earthdata authentication for NASA downloads. The WFIGS and NASA downloads are version-sensitive. Snapshot and catalog hashes and exact gaps are in [holdout.json](holdout.json).

```sh
python -m viserion.fit_portable
python scripts/fetch_wfigs.py 2024 2025
python scripts/viirs_seasons.py
python -m viserion.seasons
python -m viserion.holdout
python -m pytest -q tests
python -m streamlit run dashboard/app.py
```

The first command overwrites model files. Skip it to reproduce evaluation with the published policy. CMR manifests are stored in data/raw/viirs_test. The acquisition script can resume transfers. Use --offline to repeat extraction without downloading. Keep both year manifests for audit. The 2023 benchmark is in [selection.json](selection.json).

## Held-out results

| Year and region | Incident hits / eligible | Control hits | First eligible day hits | Recurring recall | Control recurring recall |
|---|---:|---:|---:|---:|---:|
| 2024 all | 661 / 679 | 609 | 658 | 84.58% | 79.59% |
| 2025 all | 494 / 505 | 460 | 494 | 77.04% | 74.12% |
| 2024 reserved blocks | 127 / 131 | 117 | 126 | 82.92% | 66.07% |
| 2025 reserved blocks | 97 / 98 | 87 | 97 | 97.91% | 80.68% |
| 2024 new cells | 657 / 674 | 605 | 654 | 28.21% | 43.74% |
| 2025 new cells | 491 / 501 | 456 | 491 | 16.82% | 27.25% |

Dates refer to eligible detections rather than ignition. The first eligible day control identified 599 incidents in 2024 and 458 in 2025. The ensemble identified more incidents in both unseen subsets. Screening recurring sources at new cells was substantially worse. In reserved areas outside persistent-site buffers, recurrence recall was 17.29% versus 21.93% in 2024 and 46.09% versus 52.17% in 2025. Historical site coverage explains part of the favorable overall picture. Do not generalize those overall rates to unfamiliar infrastructure.

The two seasons contain 1,411 and 1,573 unique acquisitions across 167 and 181 days. One superseded 2024 product returned HTTP 404 and its newer production version was available. There were 163,673 and 109,842 detections, including 16,146 and 19,115 unresolved observations. The ensemble flagged 12,464 and 15,953 unresolved rows. Error rates there are unknown. The number of positive flags on recurring proxies fell from 1,784 to 1,348 and from 2,805 to 2,489. These are rows, not operational false alerts. The primary model does not output calibrated probabilities.
