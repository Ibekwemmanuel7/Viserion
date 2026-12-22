# Viserion dashboard

Run `python -m streamlit run dashboard/app.py` from the repository root. Review the evidence tab without a model. Classification needs trusted local artifacts. MODEL_PATH defaults to models/firesight_pinn_best.pt and SCALERS_PATH defaults to data/scalers/feature_scalers_v2.json. Set both for another compatible release.

Upload raw CSV or Parquet features using the downloadable template and a NumPy NPZ archive with Unicode observation_id and raw patches arrays. Follow the [data contract](../scripts/README.md). Training labels, groups and split are unnecessary for inference. Files must describe the same unique observations. Use batches below 256 MiB uncompressed.

The sliders route low-scoring wildfire or static-source winners to Unresolved. They do not calibrate scores. The legacy checkpoint accepts the local scaler schema, but full historical prediction parity remains unverified without the original patches. No checkpoint uploads or simulated predictions are supported.
