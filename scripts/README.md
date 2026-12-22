# Viserion data contract

Run commands from the repository root.

## Audit an existing cache

```sh
python scripts/audit_cache.py --root data
```

Needs cache/{labels,aux,srf}.npy and splits/{train,test,val}_index.npy. The script verifies partition coverage, reports constant surface columns and out-of-range auxiliary targets, and scores a threshold rule and two histogram gradient boosting models against validation labels. The legacy indices establish row separation only. This cannot reproduce the perimeter study.

## Build a new cache

```sh
python -m viserion.build features.parquet ids.npy patches.npy data/cache/run01
```

Supply a new output directory. Inputs are aligned by exact unique observation_id strings. Construct them upstream from sensor, acquisition timestamp, granule and sample position. Never infer acquisition identity from location alone. The Unicode ID vector follows the patch order. Patches are raw float arrays shaped (N,4,32,32) in I4 K, I5 K, BTD K and fire-mask order.

Supply all raw [feature columns](../viserion/features.py), a physical beer_lambert_proxy between zero and one, integer label (0, 1, 2), split (train, val, test) and group_id. Preassign complete incidents or facilities to one partition each. Choose dates upstream to retain an untouched test year. Verify your source labels independently. The builder checks identifiers and group separation but cannot verify the underlying event attribution.

The output includes a manifest, training-only median/IQR scalers, normalized features and patches, split indices and physical auxiliary targets. Use newly trained weights with their matching scalers. Do not mix versions.

The legacy Hugging Face export script is separate from these local workflows.

## Train on a rebuilt cache

```sh
python -m viserion.train data/cache/run01 --epochs 10 --batch-size 128
```

This new reference recipe uses AdamW, inverse training frequencies, the composite loss and validation macro recall for checkpoint selection. It requires all classes in train and validation. It leaves the test partition untouched. Keep best.pt with scalers/features.json. The dashboard verifies the scaler digest for these new checkpoints. This recipe does not reproduce the legacy training run.

## Verify historical observations

Run from the repository root with local files. Substitute your paths.

```sh
python -m viserion.provenance archive.h5 v2_parquets
python -m viserion.replay patches.npy
python -m viserion.temporal v2_parquets
```

The first command compares acquisition date, granule ID, float32 coordinates, labels and center thermal values with the legacy cache. Replay requires the normalized four-channel NPY array in original archive order and checks I4 and BTD centers before scoring. Both commands default to the local data directory.

The temporal experiment reads viirs_fp_v2_YEAR.parquet for 2018–2023. It uses 0.005-degree grid cells, counts earlier distinct UTC dates only, and permits history from earlier validation days. Observations from the same day cannot count each other. The unseen subset excludes cells present in 2018–2022. Coverage gaps and adjacent cells can distort recurrence. All results use heuristic labels.
