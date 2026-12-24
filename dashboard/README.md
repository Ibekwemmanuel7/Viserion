# Viserion dashboard

## BB-POP weather experiment

The [four-member Brightband replay](../docs/BRIGHTBAND.md) compares 11,508 observations on August 7, 2026. The experimental weather rule reduced recurring flags on both sensors without losing a matched wildfire incident that day. Weather stays advisory. The **BB-POP weather** tab includes an overpass audit and a local forecast viewer. Checkpoint use is subject to separate noncommercial terms.

## 803-site geographic and temporal audit

The [2025 coverage study](../docs/coverage/README.md) follows 803 facilities across two VIIRS sensors. Only four sites had a unique qualifying detection. The one initial candidate remained flagged. Regional wildfire incident detection held steady while the full registry saw fewer flags. The **Unseen sites** tab separates the paired six-month test from the annual replay.

## Early 2026 independent validation

The [two-satellite study](../docs/HOLDOUT.md) expands the registry to 9,179 locations. The **Unseen sites** tab separates new registry entries from locations without archived detections. On the January and February holdout the guarded screen reduced first-visit flags from 10 to 9 on S-NPP and 17 to 15 on NOAA-20. Wildfire hits held at 5 of 5 and 7 of 7. Strict unseen-site evidence remains insufficient. A March and April discovery-point match prompted the new viewing-angle safeguard.

## Earlier first visits away from mapped emitters

The **Unseen sites** tab shows [aerial evidence and paired validation](../docs/AERIAL.md). All five causes remain unresolved. Against the previous release, first-visit flags held at three across seven S-NPP sites and fell from seven to six across eight NOAA-20 sites. These are retrospective review counts. Neither sample establishes a confirmed false-alarm rate.

## Earlier local fire reports and 4,500 industrial sites

The **Local fire reports** tab shows [the earlier study](../docs/LOCAL.md). Four of nine unresolved detections matched nearby department reports. All four now stay in priority. Five remain unresolved.

The unseen evaluation cohort grew from 9 to 27 observed facilities. Both workflows retained 12 first-visit flags in this expanded cohort. History-free recurring-source flags fell by 25 in 2026 with unchanged wildfire incident hits. Solar overlap is advisory only.

## Earlier nighttime review at previously unseen facilities

The **Industrial records** tab includes [the current validation and satellite checks](../docs/UNSEEN.md). Across nine facilities with no 2018–25 archive match, one of two flags moved to review. The separate May–June sample had no initial flags in this cohort. All nine residual cases from the earlier industrial audit remain unresolved. No additional wildfire reference rows moved out of priority.

## Earlier industrial records and 2026 validation

The **Industrial records** tab shows [evidence and validation](../docs/EMISSIONS.md) for the emissions screening rule. Twelve of 21 unresolved cases had nearby industrial records. Nine had same-month generation. Individual causes remain uncertain.

In August–October 2026, history-free flags on first facility visits fell from 23 to 16. Standard priority flags stayed at six. Both paths retained 270 of 279 wildfire incidents with satellite matches. Check the exported emissions_review subset of infrastructure_review. All rows remain available.

## Earlier first-visit infrastructure review

The [evidence audit](../docs/HEAT_AUDIT.md) found four close wildfire reports among 36 unresolved diversions. All four now stay in priority. On the 2024–25 replay, first-visit flags at 56 additional facilities fell from 30 to 28 without history and rose from 14 to 15 with history. Facility proximity alone cannot confirm false alarms.

Incident hits held at 1,155 of 1,184 in the replay and 188 of 191 in a separate July 2026 sample. First July facility flags were unchanged. Use the **Infrastructure** tab to inspect the case evidence and both versions.

Both dashboard uploads and the first_visit and portable CLIs now split `previous_candidate` into `candidate` and `infrastructure_review`. Check both queues and any `repeat_review` rows. Use `viserion.infrastructure.triage(frame, single=True)` for history-free screening.

## First-visit industrial advisory

Use the **First visit** dashboard tab or `python -m viserion.first_visit observations.parquet annotated.csv` with complete overpasses and MODIS context. The single-overpass classifier requires no thermal history. The advisory contributes to contrast_review only when the other weak-contrast conditions also hold.

At 500 m it annotated 72 of 84 geographically held-out facilities on their first qualifying 2024–25 overpass versus 68 for the older ranking. Among 11 with no earlier archive match, it annotated 7 versus 8. Suppressing all advisories would lose 36 wildfire incident hits. See [methods and limitations](../docs/FIRST_VISIT.md) and [results](../docs/first_visit.json).

## Repeat review

The MODIS upload tab and portable CLI now preserve the original `baseline` flag and split it into `previous_candidate` and `repeat_review` before infrastructure screening. Inspect both queues. Add UTC `date` values and complete earlier granules from one season to enable prior-day checks. Without dates only the fixed historical checks run. The existing `portable.score` API and original validation tab retain the baseline. Use `viserion.repeat.screen` for both queues.

The [industrial audit](../docs/INDUSTRIAL.md) found fewer priority flags on recurring proxies in previously unseen cells. Incident and first-day hits were unchanged, but 301 wildfire-associated rows moved to review. The small unseen EPA facility subset showed no reduction. Do not discard repeat detections.


Run `python -m streamlit run dashboard/app.py` at the repository root. The dashboard opens with the 2024–25 comparison. Select either season and compare all observations, reserved blocks, new cells, or reserved areas away from historical sites.

Use **MODIS screening** for CSV or Parquet uploads. Download the template first. Supply complete S-NPP granules clipped to the study extent. Each granule_id must identify exactly one acquisition. Provide latitude, longitude, igbp (2019 MODIS LC_Type1 codes 1–17), BT_I4, BT_I5, BT_I4_bg, BT_I5_bg, MAD_I4, MAD_I5, frp_mw, sol_zen and view_zen. Temperatures and deviations are in K, angles in degrees and power in MW. Missing granule neighbors will change scores. The dashboard cannot confirm that uploaded granules are complete.

Scores and the historical-site cutoff are exported per observation. Scores are uncalibrated. Do not automate suppression near facilities or at unseen locations. See [methods and results](../docs/PORTABLE.md).

# Viserion binary research release

See the [dated evaluation](../docs/WFIGS.md) for the reference definition, event-level trade-offs and calibration limits. The binary research model is separate from the legacy three-class interface. The dashboard retains historical results and legacy uploads. Use the CLI for binary inference.

Run `python -m viserion.binary observations.parquet raw_patches.npz scores.csv`. Supply unique string observation_id values and raw features in the units used by the VIIRS tables (see [FEATURES](../viserion/wfigs.py)). Use era5_t2m, era5_pbl, era5_sp, era5_t_850hPa, era5_q_850hPa, dist_powerplant_km, dist_industrial_km, sol_zen, is_day, BT_I4, BT_I5, BTD and view_zen. Supply an NPZ with matching observation_id strings and patches shaped (N,4,32,32) in I4 K, I5 K, BTD K and mask order. The mask is ignored. The packaged safetensors file contains the weights, training scales and logistic calibration. Scores describe the resolved reference task only. Do not use them to suppress emergency alerts.

## Historical materials

# Viserion dashboard

Run `python -m streamlit run dashboard/app.py` from the repository root. Review the evidence tab without a model. Classification needs trusted local artifacts. MODEL_PATH defaults to models/firesight_pinn_best.pt and SCALERS_PATH defaults to data/scalers/feature_scalers_v2.json. Set both for another compatible release.

Upload raw CSV or Parquet features using the downloadable template and a NumPy NPZ archive with Unicode observation_id and raw patches arrays. Follow the [data contract](../scripts/README.md). Training labels, groups and split are unnecessary for inference. Files must describe the same unique observations. Use batches below 256 MiB uncompressed.

The sliders route low-scoring wildfire or static-source winners to Unresolved. They do not calibrate scores. The legacy checkpoint accepts the local scaler schema, but full historical prediction parity remains unverified without the original patches. No checkpoint uploads or simulated predictions are supported.
