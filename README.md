# Viserion

## BB-POP weather experiment

The [four-member Brightband replay](docs/BRIGHTBAND.md) compares 11,508 observations on August 7, 2026. The experimental weather rule reduced recurring flags on both sensors without losing a matched wildfire incident that day. Weather stays advisory. The **BB-POP weather** tab includes an overpass audit and a local forecast viewer. Checkpoint use is subject to separate noncommercial terms.

## 803-site geographic and temporal audit

The [2025 coverage study](docs/coverage/README.md) follows 803 facilities across two VIIRS sensors. Only four sites had a unique qualifying detection. The one initial candidate remained flagged. Regional wildfire incident detection held steady while the full registry saw fewer flags. The **Unseen sites** tab separates the paired six-month test from the annual replay.

## Early 2026 independent validation

The [two-satellite study](docs/HOLDOUT.md) expands the registry to 9,179 locations. The **Unseen sites** tab separates new registry entries from locations without archived detections. On the January and February holdout the guarded screen reduced first-visit flags from 10 to 9 on S-NPP and 17 to 15 on NOAA-20. Wildfire hits held at 5 of 5 and 7 of 7. Strict unseen-site evidence remains insufficient. A March and April discovery-point match prompted the new viewing-angle safeguard.

## Earlier first visits away from mapped emitters

The **Unseen sites** tab shows [aerial evidence and paired validation](docs/AERIAL.md). All five causes remain unresolved. Against the previous release, first-visit flags held at three across seven S-NPP sites and fell from seven to six across eight NOAA-20 sites. These are retrospective review counts. Neither sample establishes a confirmed false-alarm rate.

## Earlier local fire reports and 4,500 industrial sites

The **Local fire reports** tab shows [the earlier study](docs/LOCAL.md). Four of nine unresolved detections matched nearby department reports. All four now stay in priority. Five remain unresolved.

The unseen evaluation cohort grew from 9 to 27 observed facilities. Both workflows retained 12 first-visit flags in this expanded cohort. History-free recurring-source flags fell by 25 in 2026 with unchanged wildfire incident hits. Solar overlap is advisory only.

## Earlier nighttime review at previously unseen facilities

The **Industrial records** tab includes [the current validation and satellite checks](docs/UNSEEN.md). Across nine facilities with no 2018–25 archive match, one of two flags moved to review. The separate May–June sample had no initial flags in this cohort. All nine residual cases from the earlier industrial audit remain unresolved. No additional wildfire reference rows moved out of priority.

## Earlier industrial records and 2026 validation

The **Industrial records** tab shows [evidence and validation](docs/EMISSIONS.md) for the emissions screening rule. Twelve of 21 unresolved cases had nearby industrial records. Nine had same-month generation. Individual causes remain uncertain.

In August–October 2026, history-free flags on first facility visits fell from 23 to 16. Standard priority flags stayed at six. Both paths retained 270 of 279 wildfire incidents with satellite matches. Check the exported emissions_review subset of infrastructure_review. All rows remain available.

## Earlier first-visit infrastructure review

The [evidence audit](docs/HEAT_AUDIT.md) found four close wildfire reports among 36 unresolved diversions. All four now stay in priority. On the 2024–25 replay, first-visit flags at 56 additional facilities fell from 30 to 28 without history and rose from 14 to 15 with history. Facility proximity alone cannot confirm false alarms.

Incident hits held at 1,155 of 1,184 in the replay and 188 of 191 in a separate July 2026 sample. First July facility flags were unchanged. Use the **Infrastructure** tab to inspect the case evidence and both versions.

Both dashboard uploads and the first_visit and portable CLIs now split `previous_candidate` into `candidate` and `infrastructure_review`. Check both queues and any `repeat_review` rows. Use `viserion.infrastructure.triage(frame, single=True)` for history-free screening.

## First-visit industrial advisory

Use the **First visit** dashboard tab or `python -m viserion.first_visit observations.parquet annotated.csv` with complete overpasses and MODIS context. The single-overpass classifier requires no thermal history. The advisory contributes to contrast_review only when the other weak-contrast conditions also hold.

At 500 m it annotated 72 of 84 geographically held-out facilities on their first qualifying 2024–25 overpass versus 68 for the older ranking. Among 11 with no earlier archive match, it annotated 7 versus 8. Suppressing all advisories would lose 36 wildfire incident hits. See [methods and limitations](docs/FIRST_VISIT.md) and [results](docs/first_visit.json).

## Repeat review

The MODIS upload tab and portable CLI now preserve the original `baseline` flag and split it into `previous_candidate` and `repeat_review` before infrastructure screening. Inspect both queues. Add UTC `date` values and complete earlier granules from one season to enable prior-day checks. Without dates only the fixed historical checks run. The existing `portable.score` API and original validation tab retain the baseline. Use `viserion.repeat.screen` for both queues.

The [industrial audit](docs/INDUSTRIAL.md) found fewer priority flags on recurring proxies in previously unseen cells. Incident and first-day hits were unchanged, but 301 wildfire-associated rows moved to review. The small unseen EPA facility subset showed no reduction. Do not discard repeat detections.


Viserion studies whether satellite infrared measurements and geographic context can distinguish wildfire candidates from recurring thermal sources. It screens existing VIIRS observations. It has not been validated for emergency response, full-scene ignition detection or FireSat imagery.

## Primary model · MODIS ensemble

[Study protocol](docs/PORTABLE.md) · [Held-out results](docs/holdout.json) · [Published ensemble](models/portable/) · [Dashboard](dashboard/README.md)

Viserion now uses three gradient-boosted tree models with MODIS context, nearby detections and a frozen history of persistent sites. The models fit 2021–22 observations. We chose thresholds on 2023 and evaluated them unchanged in 2024 and 2025.

| May–October | Eligible incidents identified | Control | First eligible day | Recurring proxy recall |
|---|---:|---:|---:|---:|
| 2024 | 661 / 679 | 609 / 679 | 658 / 679 | 84.58% |
| 2025 | 494 / 505 | 460 / 505 | 494 / 505 | 77.04% |

These are incidents with at least one eligible VIIRS observation linked to a dated WFIGS perimeter. Across both years 35,261 rows lacked a reference. The control uses one row-weighted tree ensemble and the same inputs. On previously unseen cells, incident detection improved but recurring-source recall fell to 28.21% and 16.82% respectively. Review unfamiliar locations manually. No operational alerting use is recommended.

Run the dashboard with `python -m streamlit run dashboard/app.py`. For a complete overpass table, use `python -m viserion.portable observations.parquet scored.csv`.

## Earlier neural model · Dated WFIGS validation

[Read the study](docs/WFIGS.md) · [Download binary model](models/viserion_binary.safetensors) · [Inspect metrics](docs/wfigs_results.json)

The retrained neural model identified **97.54% of wildfire-associated rows** and **69.64% of recurring-source proxies** on the resolved 2023 subset. It identified 366 of 404 eligible incidents, below the original model's 380. A tree ensemble with recovered MODIS land cover identified 383. Around 31% of rows lacked an adequate reference. Unseen-site recurrence recall remains weak.

Run the earlier neural model locally with raw VIIRS patches and a Parquet table. See [model inputs](models/README.md).

```sh
python -m viserion.binary observations.parquet raw_patches.npz scores.csv
```

## Historical weak-label experiments

**The key result is a gap in the labels.** A retrospective perimeter and recurrence audit found that the historical labeling rule identified just **38.6%** of reference static-source observations. It missed 7,020 of 11,441. That audit covered 57,502 observations and left about 24% unresolved. The dated comparison above now includes the original checkpoint.

### What we measured

The original catalogue contains 1,149,722 observations. Training used 858,910, a random test split used 214,728 and 2023 validation used 76,084. The random split may contain related events across partitions. The validation year informed checkpoint selection.

| Method | 2023 accuracy against heuristic labels | Static-source recall against those labels |
|---|---:|---:|
| BTD and industrial rule | 76.96% | 100.00% |
| Thermal gradient boosting | 89.71% | 0.34% |
| Thermal and surface gradient boosting | 97.29% | 99.71% |
| [Original neural checkpoint replay](docs/checkpoint_replay.json) | 95.84% | 99.93% |

The first three rows come from [the cache audit](docs/cache_audit.json). This experiment uses two thermal and up to 20 surface columns and differs from the historical 19-feature experiment. Surface context overlaps with the labeling rule. All eight land-cover columns were constant in the available cache. These scores cannot establish a benefit from land cover or independent fire detection.

## Source verification

The [annual audit](docs/provenance.json) matched all 1,149,722 archive records uniquely on date, granule and coordinates. Center I4 and BTD agreed within 0.001 K. Three historical labels differed from source labels. All 55,460 class-zero source observations had confidence code 7. They cannot establish performance on true background pixels.

The [checkpoint replay](docs/checkpoint_replay.json) uses the recovered normalized neighborhoods for all 76,084 validation rows. It verifies historical label agreement only. The original data and weights are excluded from Git.

## Does history help at new locations?

A [chronological experiment](docs/temporal.json) trained on 2018–2022 and evaluated on 2023. Adding the number of prior detection days to I4 and BTD raised static-source recall from 0.56% to 73.71% overall. Among 63,632 observations in grid cells unseen during training, recall reached only 1.84%. A grid cell is a geographic approximation and can contain several sources. This comparison uses source labels, which depend on industrial context.

## Run locally

Use Python 3.12 from the repository root.

```sh
python -m pip install -r requirements.txt pytest
python -m pytest -q tests
python -m streamlit run dashboard/app.py
```

The evidence tab works without private data. [Classification](dashboard/README.md) requires a matching local checkpoint, scalers and genuine image neighborhoods. The public Python entry point is `from viserion import Viserion, predict`. The original `firesight_ir` imports and artifact filenames remain available for compatibility.

## Reproduce and extend

- [Model card](docs/MODEL_CARD.md) covers label provenance, domain limits and invalid historical auxiliary targets.
- [Data contract and commands](scripts/README.md) cover cache construction, validation and baselines.
- [Historical technical report](docs/technical_report.md) preserves the original experiments and August audit.
- [Notebooks](notebooks/) preserve the original research workflow. Their coordinate-only joins and cached targets should not be reused for new training.

## Author

Emmanuel Ibekwe
M.Sc. Atmospheric Science, Texas A&M University
[github.com/Ibekwemmanuel7](https://github.com/Ibekwemmanuel7)

## License

MIT. See [LICENSE](LICENSE).
