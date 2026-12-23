# Aerial review and first visits

## What changed

The daytime review queue retains the [original rule](COLD.md) and adds a second route. Both use the spatially cross-fitted industrial advisory, sparse neighbors and valid positive thermal backgrounds. The additional route requires industrial score at least 0.95, built index at least 0.20, power up to 3 MW, solar zenith below 70 degrees, viewing zenith 0 to 40 degrees, I4 excess above zero through 25 K and absolute I5 departure up to 2 K. It uses no previous thermal observations. All diverted rows stay available for inspection. Model weights are unchanged.

A version without the new angle limit routed a detection near WFIGS wildfire 2025-CANEU-014424 to review at 55.61 degrees. The perimeter label was unresolved. We [rejected that version](rejected_checks.json) and limited the extension to nearer-nadir views to reduce spatial ambiguity. Both satellites and this counterexample informed development. An independent future sample is needed.

## May through October 2026

The [cohort definitions](COLD.md) count the first qualifying granule per facility per sensor. The archive exclusion uses available S-NPP observations. Missing archive coverage or a previously visited area can make a facility appear new.

| Sensor | Sites after 500 m history and map exclusions | Before daytime checks | Previous release | Current | Current flagged sites |
|---|---:|---:|---:|---:|---:|
| [S-NPP](compact-snpp.json) | 7 | 4 | 3 | 3 | 2 |
| [NOAA-20](compact-noaa20.json) | 8 | 7 | 7 | 6 | 2 |

The NOAA-20 change disappears with a 1 km history exclusion. The nearest archived observation was 741 m from the facility. Under that stricter definition the previous and current releases both flagged two S-NPP observations and one NOAA-20 observation. Facility proximity cannot establish a false alarm.

Across S-NPP 2024, 2025 and the three 2026 windows plus NOAA-20 May through October 2026, both queues preserved wildfire row recall, detected incidents and first-day hits relative to the [previous S-NPP](cold.json) and [NOAA-20](noaa20.json) reports. Windows and satellites can share incidents. Of 12 history-free daytime reviews, four were recurring-source proxies and eight lacked labels. None matched [WFIGS discovery points](compact_checks.json) within 1 km and one hour. Missing records remain possible.

## Visual evidence

[USDA NAIP via Microsoft Planetary Computer](https://planetarycomputer.microsoft.com/dataset/naip) supplied RGB imagery. Each 800 m square is centered on the reported coordinate and sampled at 1 m per pixel in local UTM. The center is a location estimate. No image establishes heat at overpass time. See [dates, scene identifiers and hashes](aerial/index.json).

| Location | Image relative to detection | Visible context |
|---|---|---|
| [Lehi east](aerial/0.png) | 57 days later | Road, housing and large roofs |
| [Lehi west](aerial/1.png) | 57 days later | Junction and parking beside dry ground |
| [South San Francisco](aerial/2.png) | 110 days earlier | Baseball diamond and buildings |
| [Kalama](aerial/3.png) | 322 days earlier | Highway, rail and marina |
| [Woodburn](aerial/4.png) | 328 days earlier | Warehouse roof and truck bays |

Keep all five unresolved. The [S-NPP](aerial/5.png) and [NOAA-20](aerial/6.png) examples are separate 2026 reviews. Both feature dry vegetation near infrastructure in imagery over two years older. Reviewers should consider actual fires at these locations.

Run the [existing sample preparation](COLD.md), both cold_eval commands and scripts.check_contrast for current compact reports. Run python -m scripts.aerial with requests, Pillow, shapely and pyproj for imagery. Check scene IDs and repeat visual review if the catalog changes.
