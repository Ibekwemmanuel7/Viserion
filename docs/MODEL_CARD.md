# Primary model · MODIS ensemble

## BB-POP weather experiment

The [four-member Brightband replay](BRIGHTBAND.md) compares 11,508 observations on August 7, 2026. The experimental weather rule reduced recurring flags on both sensors without losing a matched wildfire incident that day. Weather stays advisory. The **BB-POP weather** tab includes an overpass audit and a local forecast viewer. Checkpoint use is subject to separate noncommercial terms.

## 803-site geographic and temporal audit

The [2025 coverage study](coverage/README.md) follows 803 facilities across two VIIRS sensors. Only four sites had a unique qualifying detection. The one initial candidate remained flagged. Regional wildfire incident detection held steady while the full registry saw fewer flags. The **Unseen sites** tab separates the paired six-month test from the annual replay.

## Early 2026 independent validation

The [two-satellite study](HOLDOUT.md) expands the registry to 9,179 locations. The **Unseen sites** tab separates new registry entries from locations without archived detections. On the January and February holdout the guarded screen reduced first-visit flags from 10 to 9 on S-NPP and 17 to 15 on NOAA-20. Wildfire hits held at 5 of 5 and 7 of 7. Strict unseen-site evidence remains insufficient. A March and April discovery-point match prompted the new viewing-angle safeguard.

## Earlier first visits away from mapped emitters

The **Unseen sites** tab shows [aerial evidence and paired validation](AERIAL.md). All five causes remain unresolved. Against the previous release, first-visit flags held at three across seven S-NPP sites and fell from seven to six across eight NOAA-20 sites. These are retrospective review counts. Neither sample establishes a confirmed false-alarm rate.

## Earlier local fire reports and 4,500 industrial sites

The **Local fire reports** tab shows [the earlier study](LOCAL.md). Four of nine unresolved detections matched nearby department reports. All four now stay in priority. Five remain unresolved.

The unseen evaluation cohort grew from 9 to 27 observed facilities. Both workflows retained 12 first-visit flags in this expanded cohort. History-free recurring-source flags fell by 25 in 2026 with unchanged wildfire incident hits. Solar overlap is advisory only.

## Earlier nighttime review at previously unseen facilities

The **Industrial records** tab includes [the current validation and satellite checks](UNSEEN.md). Across nine facilities with no 2018–25 archive match, one of two flags moved to review. The separate May–June sample had no initial flags in this cohort. All nine residual cases from the earlier industrial audit remain unresolved. No additional wildfire reference rows moved out of priority.

## Earlier industrial records and 2026 validation

The **Industrial records** tab shows [evidence and validation](EMISSIONS.md) for the emissions screening rule. Twelve of 21 unresolved cases had nearby industrial records. Nine had same-month generation. Individual causes remain uncertain.

In August–October 2026, history-free flags on first facility visits fell from 23 to 16. Standard priority flags stayed at six. Both paths retained 270 of 279 wildfire incidents with satellite matches. Check the exported emissions_review subset of infrastructure_review. All rows remain available.

## Earlier first-visit infrastructure review

The [evidence audit](HEAT_AUDIT.md) found four close wildfire reports among 36 unresolved diversions. All four now stay in priority. On the 2024–25 replay, first-visit flags at 56 additional facilities fell from 30 to 28 without history and rose from 14 to 15 with history. Facility proximity alone cannot confirm false alarms.

Incident hits held at 1,155 of 1,184 in the replay and 188 of 191 in a separate July 2026 sample. First July facility flags were unchanged. Use the **Infrastructure** tab to inspect the case evidence and both versions.

Both dashboard uploads and the first_visit and portable CLIs now split `previous_candidate` into `candidate` and `infrastructure_review`. Check both queues and any `repeat_review` rows. Use `viserion.infrastructure.triage(frame, single=True)` for history-free screening.

## First-visit industrial advisory

Use the **First visit** dashboard tab or `python -m viserion.first_visit observations.parquet annotated.csv` with complete overpasses and MODIS context. The single-overpass classifier requires no thermal history. The advisory contributes to contrast_review only when the other weak-contrast conditions also hold.

At 500 m it annotated 72 of 84 geographically held-out facilities on their first qualifying 2024–25 overpass versus 68 for the older ranking. Among 11 with no earlier archive match, it annotated 7 versus 8. Suppressing all advisories would lose 36 wildfire incident hits. See [methods and limitations](../docs/FIRST_VISIT.md) and [results](../docs/first_visit.json).

## Repeat review

The MODIS upload tab and portable CLI now preserve the original `baseline` flag and split it into `previous_candidate` and `repeat_review` before infrastructure screening. Inspect both queues. Add UTC `date` values and complete earlier granules from one season to enable prior-day checks. Without dates only the fixed historical checks run. The existing `portable.score` API and original validation tab retain the baseline. Use `viserion.repeat.screen` for both queues.

The [industrial audit](../docs/INDUSTRIAL.md) found fewer priority flags on recurring proxies in previously unseen cells. Incident and first-day hits were unchanged, but 301 wildfire-associated rows moved to review. The small unseen EPA facility subset showed no reduction. Do not discard repeat detections.


The [portable ensemble](../models/portable/) includes three XGBoost members and a versioned decision policy. Use [the evaluation protocol](../docs/PORTABLE.md) for geographic scope, temporal partitions, limitations and reproduction. [Held-out results](../docs/holdout.json) show stronger incident coverage but lower recurrence recall in unfamiliar cells. For research only. The earlier binary model below remains available.

# Viserion binary research release

See the [dated evaluation](../docs/WFIGS.md) for the reference definition, event-level trade-offs and calibration limits. The binary research model is separate from the legacy three-class interface. The dashboard displays dated results and retains legacy uploads. Use the CLI for binary inference.

Run `python -m viserion.binary observations.parquet raw_patches.npz scores.csv`. Supply unique string observation_id values and raw features in the units used by the VIIRS tables (see [FEATURES](../viserion/wfigs.py)). Use era5_t2m, era5_pbl, era5_sp, era5_t_850hPa, era5_q_850hPa, dist_powerplant_km, dist_industrial_km, sol_zen, is_day, BT_I4, BT_I5, BTD and view_zen. Supply an NPZ with matching observation_id strings and patches shaped (N,4,32,32) in I4 K, I5 K, BTD K and mask order. The mask is ignored. The packaged safetensors file contains the weights, training scales and logistic calibration. Scores describe the resolved reference task only. Do not use them to suppress emergency alerts.

## Historical materials

# Viserion model card

Viserion is a research classifier for existing VIIRS thermal detections in the western United States. Its 202,228-parameter network fuses four-channel neighborhoods with 16 atmospheric, 20 surface and six derived variables. It outputs three class scores and an auxiliary sigmoid value. Use the scores for research only. Do not suppress alerts based on them.

## Labels and evidence

All 55,460 class-zero source rows have confidence code 7. Its historical name, Non-fire, does not establish verified background. Class 1 is a wildfire candidate. Class 2 is a potential static source. Confidence, context and a 20 K BTD gate contribute to the weak labels. Some of these variables also enter the classifier. Exact date, granule and position matching found three label differences across the full cache. This check does not verify every contextual feature.

The [historical report](technical_report.md) records a separate 2023 audit using 1,552 WFIGS incidents, a 750 m buffer and recurrence on at least three days at approximately 500 m. The rule had 90.7% precision and 38.6% recall for reference static sources. The distilled classifier had 90.6% and 38.7%. Neither result measures the neural checkpoint. Perimeters can include unburned sites and recurrence may include long-duration fires. About 24% of observations were excluded. The separate dated study above uses a newly downloaded reference snapshot.

## Cache findings

The local cache has 15 constant surface inputs, including every land-cover field. The five varying variables are power-plant distance, industrial distance, industrial flag, solar zenith and day flag. Surface ablation cannot isolate the effect of land cover.

The legacy auxiliary target exactly matches atmospheric column 14 after scaling. Of 1,149,722 rows, 639,999 lie outside [0, 1]. The sigmoid cannot represent those targets. Disregard historical transmittance outputs. The new builder preserves the raw proxy before scaling and the package loss rejects invalid ranges. This does not repair existing weights. The atmospheric branch still includes the proxy, so auxiliary reconstruction alone cannot validate the physics.

## Historical evaluation plan

Rebuild from acquisition-specific identifiers, verify class provenance, and retain a blind later year. Compare the neural checkpoint, trees and rule on identical independent observations. Match incident dates as well as geography. Compute persistence features using previous observations only. Include unknown coverage, event and first-observation recall, false alerts per day, calibration and uncertainty grouped by incident or facility. Report missing-context and fire-mask ablations separately.

Author Emmanuel Ibekwe. The historical release used the name FireSight-IR.
