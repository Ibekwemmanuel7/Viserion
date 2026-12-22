# Primary model · MODIS ensemble

The [portable ensemble](../models/portable/) includes three XGBoost members and a versioned decision policy. Use [the evaluation protocol](../docs/PORTABLE.md) for geographic scope, temporal partitions, limitations and reproduction. [Held-out results](../docs/holdout.json) show stronger incident coverage but lower recurrence recall in unfamiliar cells. For research only. The earlier binary model below remains available.

# Viserion binary research release

See the [dated evaluation](../docs/WFIGS.md) for the reference definition, event-level trade-offs and calibration limits. The binary research model is separate from the legacy three-class interface. The dashboard displays dated results and retains legacy uploads. Use the CLI for binary inference.

Run `python -m viserion.binary observations.parquet raw_patches.npz scores.csv`. Supply unique string observation_id values and raw features in the units used by the VIIRS tables (see [FEATURES](../viserion/wfigs.py)). Use era5_t2m, era5_pbl, era5_sp, era5_t_850hPa, era5_q_850hPa, dist_powerplant_km, dist_industrial_km, sol_zen, is_day, BT_I4, BT_I5, BTD and view_zen. Supply an NPZ with matching observation_id strings and patches shaped (N,4,32,32) in I4 K, I5 K, BTD K and mask order. The mask is ignored. The packaged safetensors file contains the weights, training scales and logistic calibration. Scores describe the resolved reference task only. Do not use them to suppress emergency alerts.

## Historical materials

# Viserion checkpoints

The historical files firesight_pinn_best.pt and firesight_pinn_final.pt retain their original names. Load trusted local weights using Viserion.from_checkpoint. The historical artifacts have no scaler fingerprint and the transmittance head is unreliable. See the [model card](../docs/MODEL_CARD.md).

New [training runs](../scripts/README.md) save best.pt and a scaler fingerprint. Training logs and ablation directories in this folder describe historical experiments only.
