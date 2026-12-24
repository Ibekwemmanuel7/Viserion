# BB-POP research integration

[Brightband's BB-POP](https://github.com/brightbandtech/bb-pop) forecasts weather observations. Viserion decodes surface temperature, dew point and horizontal wind components at each VIIRS location and granule start in UTC. It reports mean member wind speed, sample standard deviation, mean temperatures in Celsius and fractions meeting two weather conditions. The production candidate flag is unchanged. A weather forecast cannot identify a heat source.

## Experiment

The [public example](https://huggingface.co/brightband/bb-pop) provides four historical input frames for one initialization, 2026-08-07 00 UTC. We use the probabilistic checkpoint with independent member noise, four members, seed 42 and four six-hour steps. We only accept forecast leads from three hours through the last step. The satellite acquisitions begin after 08 UTC. The published observation windows are centered on six-hour frames. This retrospective experiment does not establish when the data could have been accessed in real time.

The baseline uses the frozen [single-overpass policy](https://github.com/Ibekwemmanuel7/Viserion/tree/1b617e4). The experimental rule asks what would happen if a candidate went to review when at least three members predict temperature minus dew point at most 5 K AND wind speed at most 3 m/s. We chose these research thresholds before decoding any weather predictions. The separate dry and windy indicator uses at least 10 K and 5 m/s. Neither indicator estimates fire probability. No thermal decision threshold was fitted or changed.

We replay complete S-NPP and NOAA-20 granules from the same UTC day. Reference labels never enter forecasting or scoring. We recompute recurring heat for both products over the same August to October 2026 window, requiring at least three dates in a 500 m cell outside mapped fire buffers. Future dates are used only to assign retrospective reference labels. The separate facility measure requires exactly one of 9,179 registry locations within 500 m outside the buffered perimeters. Both are proxies. The incident denominator is WFIGS fires associated with at least one pixel that day. Multiple observations of a fire are correlated and the satellites share meteorology. A one-day replay is insufficient to establish generalization, false-alarm rates at unseen facilities or operational safety. Earlier work used this season to evaluate Viserion.

## Results for August 7

| Sensor | Observations | Recurring flags | Facility flags | Wildfire rows retained before and after | Incidents detected before and after |
|---|---:|---:|---:|---:|---:|
| S-NPP | 5,461 | 26 to 12 | 19 to 6 | 5,375 of 5,375 | 47 of 47 |
| NOAA-20 | 6,047 | 19 to 16 | 11 to 9 | 5,960 of 5,962 | 51 of 52 |

The [paired replay](brightband.json) compares each row with itself. The weather rule would route 19 candidates to review. Seventeen were recurring-source proxies, including ten S-NPP pixels within 47.56 to 47.58 degrees north and 122.38 to 122.34 degrees west. Two NOAA-20 detections remained unresolved. Facility flags overlap with recurring flags. The apparent improvement is sensitive to repeated observations of the same area.

The [WFIGS point audit](brightband_checks.json) found no reported wildfire discovery within 1 km and one hour of the 19 diversions. Missing records cannot establish that any particular signal was industrial. Retain alerts in the main workflow. The existing NOAA-20 missed incident remained missed. The first_day_detected field in this single-day export refers only to the replay date.

### Interpreting terrain

Mountains, ridges, narrow valleys and canyon systems can redirect wind and affect local temperatures. A high, flat plateau can have less local relief than a low river gorge. See the [American Meteorological Society definition](https://glossary.ametsoc.org/wiki/complex-terrain/). BB-POP accepts location queries, but a point query on a model with 1.5-degree input cells does not resolve every slope. This test uses the default neutral instrument metadata without a site elevation adjustment. No terrain-specific skill has been established.

## Local reproduction

Use Python 3.12 in a separate environment with the Viserion evaluation dependencies. Install the pinned Brightband release. Its code is Apache 2.0. Its [checkpoints](https://github.com/brightbandtech/bb-pop#license) have separate CC BY-NC-SA 4.0 terms. No weights, input stores or latent grids ship in this repository. The public example needs no Earthmover login.

~~~powershell
python -m pip install "https://github.com/brightbandtech/bb-pop/archive/1a173c35fbf1cdda8f50e2fa020ab1d71e6da58e.zip"
python -c "from huggingface_hub import snapshot_download; snapshot_download('brightband/bb-pop',revision='4c0ec3eca9180c0057661723be4a5b47ea8a87a4',allow_patterns=['bb-pop.pt','demo/*'],local_dir='data/raw/bb')"
python -m scripts.bbpop_cpu data/raw/bb/bb-pop.pt data/raw/bb/demo data/raw/bb/ensemble
python -m viserion.brightband_eval --weights data/raw/bb/bb-pop.pt --obs-root data/raw/bb/demo --cache data/raw/bb/ensemble
python -m scripts.check_brightband
~~~

The evaluation also requires the archived S-NPP and NOAA-20 2026 VIIRS reference files and matching WFIGS snapshot from [the earlier comparison](COLD.md), plus the registry cache from [the expansion](HOLDOUT.md). On a larger machine omit the CPU step and cache argument to generate the ensemble in one call. The CPU helper limits attention batch memory and saves one member per file. Start with a new empty directory for different inputs. Keep forecast caches private.

For local use, supply a parquet with granule_id, latitude and longitude. Upload the enriched output on the BB-POP weather tab. Example for the public day only:

~~~powershell
python -m viserion.brightband overpasses.parquet enriched.parquet --init 2026-08-07T00 --obs-root data/raw/bb/demo --weights data/raw/bb/bb-pop.pt --cache data/raw/bb/ensemble
~~~

For other dates use matching observation stores and initialization times. Brightband's historical stores require authorized Earthmover access. The Streamlit deployment reads the aggregate study and user-provided features without installing the weather model.
