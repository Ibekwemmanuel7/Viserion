# Local fire reports and expanded facility evaluation

## Four plausible fire associations

We checked the nine unresolved observations in the [previous satellite study](UNSEEN.md) against local department records in the [USFA NFIRS annual Fire Hazmat public releases](https://www.fema.gov/about/openfema/data-sets/fema-usfa-nfirs-annual-data). The annual extracts cover 2024 and 2025. We screened same-state fire reports on the local date from three hours before through one hour after the VIIRS granule start, then reviewed agency, locality, street and timing. Four candidate records were selected manually. The time column shows alarm minus granule start.

| Date | Local department | NFIRS type | Minutes | Approx. distance | Current priority |
|---|---|---|---:|---:|---|
| 2024-05-13 | Phoenix | 111 building | −17 | 190 m | Restored |
| 2024-07-20 | Sacramento Metropolitan | 143 grass | −14 | 194 m | Retained |
| 2024-10-22 | Kern County | 143 grass | +4 | 157 m | Retained |
| 2025-06-02 | Kern County | 143 grass | −9 | 180 m | Restored |

The [replay](local_replay.json) uses WGS84 geodesic distances to three intersections from [2024 Census TIGER/Line edges](https://www2.census.gov/geo/tiger/TIGER2024/EDGES/). Phoenix uses a nearby street segment endpoint because the reported number fell outside the available range. Its distance is less precise. None of these associations proves the cause of a specific pixel. They are separate from WFIGS wildfire labels. Five cases remain unresolved, including two observations from one Utah overpass. Missing or incomplete department reports, inaccurate locations and fires outside the search window can all prevent matches. No local street addresses are included in the published results.

## Industrial sites

The evaluation inventory grew from 1,612 to 4,500. We added [2,888 sites](site_cohort.csv) from the [2023 EPA NEI](https://www.epa.gov/air-emissions-inventories/2023-national-emissions-inventory-nei) with positive reported CO or NOx, using the sector filters in the [previous audit](EMISSIONS.md). Each added point is over 1 km from existing sites and other 2023 candidates in EPSG:5070. This favors isolated facilities. The new inventory is for evaluation only. A site can also appear in the 2020 emissions map used by the rule.

Of the additions, 2,599 lacked a detection within 500 m in the available 2018–25 archive. Only 18 of those had a qualifying 2026 overpass. Combined with the nine original sites, the unseen cohort now contains 27 facilities and 30 first-overpass rows. A unique 500 m facility match outside the annual buffered perimeters is required. First visits across May–October are counted once per facility, keeping all rows from its first qualifying granule.

## Screening and safety

The new rule routes a prior candidate to review if its ensemble score is below 0.50, its power is positive and at most 2 MW and the point is within 250 m of a mapped CO or NOx emitter. Existing coverage and isolation checks apply. This adds 7,306 lower-emitting 2020 locations and permits weak signals near existing emitters even at low built density. For solar zenith of at least 100 degrees and scores of 0.60 or more, restore an infrastructure diversion when all mapped 2020 emissions and 2023 GHGRP points are more than 1 km away. The two local nighttime cases informed this change. The checks do not override earlier repeat screening.

The [solar trial](solar_trial.json) included a nearby WFIGS fire discovery, 2025-CASLU-007508. The released rule only annotates isolated daytime detections within [USPVDB v4](https://energy.usgs.gov/uspvdb/data/) footprints for arrays installed by 2023. The map is retrospective. Solar overlap never removes a candidate. The export fields solar_advisory, small_source_review and night_restored distinguish these decisions. Keep every review queue visible.

## Results

| Window | History-free recurring flags before | After | Wildfire incident hits in both versions |
|---|---:|---:|---:|
| 2024 | 3,139 | 3,108 | 661 / 679 |
| 2025 | 4,265 | 4,229 | 494 / 505 |
| May–June 2026 | 883 | 871 | 154 / 161 |
| July 2026 | 344 | 339 | 188 / 191 |
| August–October 2026 | 2,174 | 2,166 | 270 / 279 |

Across the 2026 windows, history-free recurring flags fell from 3,401 to 3,376. The standard workflow had unchanged recurring counts. Both workflows retained 12 flags across the 27 unseen sites, including 11 at the 18 additions. There is no demonstrated reduction at previously unseen sites. Recurrence and facility proximity cannot establish the true false-alarm rate.

No additional wildfire reference rows entered review in either workflow. [Ten newly diverted history-free rows](solar_checks.json) had unresolved labels and no wildfire discovery point within 1 km and one hour. The [paired results](solar.json) include workflow-specific counts. Windows reset history and can share incidents. The denominator requires satellite association. These retrospective checks informed development and cannot guarantee future detection.

## Reproduction

Prepare the [previous inputs](UNSEEN.md) including the NEI and solar archives. Save the 2024 and 2025 NFIRS Fire Hazmat ZIPs as data/raw/fire2024.zip and data/raw/fire2025.zip. Save the 2024 TIGER edge archives for counties 04013, 06067 and 06029 as data/raw/04013edges.zip and similarly for the others. The extraction writes local address data under data/raw. Keep those files private. The street matching script reproduces the four manually selected candidate checks. The trial file preserves the rejected experiment.

~~~powershell
python -m scripts.local_calls
python -m scripts.locate_calls
python -m viserion.build_sites
python -m viserion.unseen_eval path/to/v2_tables --solar
python -m scripts.check_emissions --solar
python -m scripts.replay_local
python -m pytest tests -q
~~~
