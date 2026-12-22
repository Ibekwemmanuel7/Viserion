"""Viserion public API. The historical module remains importable."""
from firesight_ir import CLASS_NAMES, FireSightDataset, FireSightPINN, PINNLoss, predict

Viserion = FireSightPINN
ViserionDataset = FireSightDataset
__all__ = ["Viserion", "ViserionDataset", "CLASS_NAMES", "PINNLoss", "predict"]
