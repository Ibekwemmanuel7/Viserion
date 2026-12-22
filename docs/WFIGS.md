# Viserion dated wildfire evaluation

## What changed

This experiment trains a binary Viserion model from scratch. It asks whether a catalogued VIIRS detection resembles a dated wildfire association or a recurring source outside mapped wildfire perimeters. Other observations remain unresolved during evaluation. The original low-confidence label is never used as background. The new model has no abstention mechanism and will still return a score on ambiguous input.

## Reference construction

The [NIFC WFIGS interagency perimeter service](https://services3.arcgis.com/T4QMspbfLg3qTGWY/arcgis/rest/services/WFIGS_Interagency_Perimeters/FeatureServer/0) supplied 2,352, 1,793 and 1,662 wildfire polygons for 2021, 2022 and 2023, respectively, within the expanded study envelope. These counts are polygons, not unique incidents. The JSON report includes snapshot hashes. The service can revise historical features.

Match date, granule and float32 coordinates one-to-one to the original HDF5 archive. Verify thermal centers against the normalized patch cache. Project to EPSG:5070. Accept detections within a 750 m buffer on UTC dates between discovery and fire-out, inclusive. If missing, substitute control, containment, then polygon update date in that order. Exclude conflicting incident assignments. A recurring proxy needs at least three distinct observation days in one 500 m cell during the study season and no observed point in that cell near any mapped wildfire perimeter from that discovery year. Recurrence uses the full season for retrospective labeling only. The model receives no history, date, coordinates, confidence, class label or fire-mask signal.

This is a reference comparison. A final perimeter can include unburned locations and areas that burned later. Same-year filtering can miss carryover incidents. Discovery times exclude some early observations. Unmapped or persistent fires can enter the proxy class. A recurrent location is not a confirmed industrial source. Among 76,084 observations in 2023, 40,960 were associated with wildfires, 11,311 were recurrent proxies, and 23,813 (31.3%) were unresolved. The model assigned positive scores at or above 0.5 to 18,180 unresolved observations. Performance on those is unknown.

## Training and evaluation

Select 8,706 rows per class from 2021 with seed 42, retaining all available recurring proxies. Fit medians and IQRs on that sample. Zero the mask channel and average-pool normalized 32×32 patches to 16×16. Use five atmospheric, four surface and four thermal/view features in the existing fusion architecture with two output logits. Minimize cross-entropy plus 0.1 times MSE against the original unscaled transmission proxy. Exclude that proxy and total column water vapor from model inputs. Omit hand-coded temperature penalties to avoid imposing a weak-fire cutoff. Train five epochs with AdamW at 0.001, batch size 128. The auxiliary target is a modeled proxy, not measured transmission.

Fit logistic calibration on the 86,160 resolved 2022 observations and use a 0.5 cutoff. On resolved 2023 observations Brier score changed from 0.1022 to 0.0712. ROC AUC was 0.9019. Bootstrap 2,000 times by incident for wildfire rows and by cell for recurring rows. Percentile 95% intervals are 95.99–98.57% and 65.34–73.38%, respectively. They do not account for systematic reference errors or retraining variability.

2023 is separated by year for the new fit but was used in earlier project development and original checkpoint selection. There is no overlap in assigned incident identifiers across evaluation and prior years. Sites may recur. On cells absent in both earlier years, recall was 97.54% for 40,507 wildfire rows and only 36.32% for 3,034 recurring rows.

| Method | Wildfire recall | Recurring recall | Incidents hit / 404 | First observed day / 404 |
|---|---:|---:|---:|---:|
| Historical neural model | 92.15% | 39.43% | 380 | 369 |
| Retrained binary neural model | 97.54% | 69.64% | 366 | 363 |
| Tree ensemble | 94.50% | 77.50% | 380 | 372 |
| Tree ensemble + MODIS | 98.01% | 79.19% | 383 | 377 |

Historical class zero counts as an abstention and receives no credit (3,451 rows). The binary model flagged 3,434 recurring rows over 183 observation days, about 18.8 per day. These are individual observations, not deduplicated operational false alerts. An incident hit requires at least one positive row. First day means first eligible observation date. Neither metric covers incidents without eligible VIIRS detections or measures time since ignition.

Both tree variants train on all resolved 2021 rows, without class balancing. Only the second adds one-hot [MODIS MCD12Q1.061](https://doi.org/10.5067/MODIS/MCD12Q1.061) LC_Type1 from a fixed 2019 map on its native sinusoidal grid. All 532,107 observations across three years received valid codes. This recovers geographic context separately from the neural experiment. Sample sizes and training procedures differ between neural and tree models. No operational deployment is recommended.

A 4,096-row random resolved subset reproduced exported neural scores exactly. Adding -2 or +2 K to I4 and BTD together flipped 171 or 117 decisions, respectively. This is a sensitivity check, not validation against FireSat instrument data.

## Reproduction

Use Python 3.12 and requirements.txt. Supply the original annual tables, normalized patches and HDF5 archive. Historical comparison additionally requires local legacy cache, validation indices and weights. Earthdata access uses an authenticated netrc. Replace paths with your local equivalents.

```sh
python scripts/fetch_wfigs.py
python -m viserion.wfigs archive.h5 v2_parquets
python -m viserion.retrain patches.npy
python -m viserion.legacy_eval patches.npy
python -m viserion.evaluate
python -m viserion.sensitivity patches.npy
python -m viserion.landcover
python -m viserion.context
```

These commands regenerate experimental outputs. Keep copies before rerunning. Source data and intermediate predictions are excluded from Git. See [evaluation](wfigs_results.json), [context](landcover.json) and [sensitivity](sensitivity.json). For a blind follow-up, retain a new season with matched imagery, atmospheric fields, incident times and independently confirmed source identities.
