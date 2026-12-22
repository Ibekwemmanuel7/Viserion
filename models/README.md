# Viserion checkpoints

The historical files firesight_pinn_best.pt and firesight_pinn_final.pt retain their original names. Load trusted local weights using Viserion.from_checkpoint. The historical artifacts have no scaler fingerprint and the transmittance head is unreliable. See the [model card](../docs/MODEL_CARD.md).

New [training runs](../scripts/README.md) save best.pt and a scaler fingerprint. Training logs and ablation directories in this folder describe historical experiments only.
