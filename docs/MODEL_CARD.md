# Viserion model card

Viserion is a research classifier for existing VIIRS thermal detections in the western United States. Its 202,228-parameter network fuses four-channel neighborhoods with 16 atmospheric, 20 surface and six derived variables. It outputs three class scores and an auxiliary sigmoid value. Use the scores for research only. Do not suppress alerts based on them.

## Labels and evidence

All 55,460 class-zero source rows have confidence code 7. Its historical name, Non-fire, does not establish verified background. Class 1 is a wildfire candidate. Class 2 is a potential static source. Confidence, context and a 20 K BTD gate contribute to the weak labels. Some of these variables also enter the classifier. Exact date, granule and position matching found three label differences across the full cache. This check does not verify every contextual feature.

The [historical report](technical_report.md) records a separate 2023 audit using 1,552 WFIGS incidents, a 750 m buffer and recurrence on at least three days at approximately 500 m. The rule had 90.7% precision and 38.6% recall for reference static sources. The distilled classifier had 90.6% and 38.7%. Neither result measures the neural checkpoint. Perimeters can include unburned sites and recurrence may include long-duration fires. About 24% of observations were excluded. The reference records and time matching needed to reproduce this audit are absent.

## Cache findings

The local cache has 15 constant surface inputs, including every land-cover field. The five varying variables are power-plant distance, industrial distance, industrial flag, solar zenith and day flag. Surface ablation cannot isolate the effect of land cover.

The legacy auxiliary target exactly matches atmospheric column 14 after scaling. Of 1,149,722 rows, 639,999 lie outside [0, 1]. The sigmoid cannot represent those targets. Disregard historical transmittance outputs. The new builder preserves the raw proxy before scaling and the package loss rejects invalid ranges. This does not repair existing weights. The atmospheric branch still includes the proxy, so auxiliary reconstruction alone cannot validate the physics.

## Next evaluation

Rebuild from acquisition-specific identifiers, verify class provenance, and retain a blind later year. Compare the neural checkpoint, trees and rule on identical independent observations. Match incident dates as well as geography. Compute persistence features using previous observations only. Include unknown coverage, event and first-observation recall, false alerts per day, calibration and uncertainty grouped by incident or facility. Report missing-context and fire-mask ablations separately.

Author Emmanuel Ibekwe. The historical release used the name FireSight-IR.
