# Viserion

Viserion studies whether satellite infrared measurements and geographic context can distinguish wildfire candidates from recurring thermal sources. It screens existing VIIRS observations. It has not been validated for emergency response, full-scene ignition detection or FireSat imagery.

**The key result is a gap in the labels.** A retrospective perimeter and recurrence audit found that the historical labeling rule identified just **38.6%** of reference static-source observations. It missed 7,020 of 11,441. That audit covered 57,502 observations and left about 24% unresolved. Independent performance of the original neural checkpoint is still unknown.

## What we measured

The original catalogue contains 1,149,722 observations. Training used 858,910, a random test split used 214,728 and 2023 validation used 76,084. The random split may contain related events across partitions. The validation year informed checkpoint selection.

| Method | 2023 accuracy against heuristic labels | Static-source recall against those labels |
|---|---:|---:|
| BTD and industrial rule | 76.96% | 100.00% |
| Thermal gradient boosting | 89.71% | 0.34% |
| Thermal and surface gradient boosting | 97.29% | 99.71% |
| Historical neural model, reported | 95.84% | ~99.9% |

The first three rows come from [the cache audit](docs/cache_audit.json). This experiment uses two thermal and up to 20 surface columns and differs from the historical 19-feature experiment. Surface context overlaps with the labeling rule. All eight land-cover columns were constant in the available cache. These scores cannot establish a benefit from land cover or independent fire detection.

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
