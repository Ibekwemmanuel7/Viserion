# Independent VIIRS screening tests

## Design

We froze the [previous policy](https://github.com/Ibekwemmanuel7/Viserion/tree/1f6130a) before retrieving March and April 2026 data. Its infrastructure rules moved one observation near WFIGS wildfire **2026-CARRU-054956** to review. The observation at 19:54 UTC on April 4 had viewing zenith 66.78 degrees and lacked a matching perimeter label. A point match is a safety concern even when attribution remains uncertain.

The revised policy keeps candidates with viewing zenith above 40 degrees in the candidate queue when infrastructure screening would divert them. This extends the existing angle limit to all infrastructure rules. It cannot restore detections rejected upstream by the classifier or historical repeat screen. No model weights or cutoffs changed. Spring results for this safeguard are retrospective. We froze the safeguard before acquiring January and February observations for a second test. This is a temporal holdout, with earlier calendar dates and overlapping geography. The satellites can observe the same incidents.

## No-history results

Counts compare the initial classifier with the guarded infrastructure screen. Recurring flags include every observation in the period, while first-visit flags are limited to unique facility matches. Windows and satellites can overlap in sites and incidents.

| 2026 window | Sensor | Matched facilities | First-visit flags | Recurring flags | Wildfire hits before and after |
|---|---|---:|---:|---:|---:|
| [January and February](winter.json) | S-NPP | 86 | 10 to 9 | 442 to 439 | 5 of 5 |
| January and February | NOAA-20 | 88 | 17 to 15 | 392 to 385 | 7 of 7 |
| [March and April](spring.json) | S-NPP | 117 | 30 to 25 | 582 to 545 | 27 of 28 |
| March and April | NOAA-20 | 128 | 34 to 29 | 804 to 758 | 24 of 26 |

The winter holdout included 5,704 S-NPP and 5,680 NOAA-20 observations. Of 19 and 23 newly registered locations with unique matches, respectively, initial flags remained at three and two. Among all first visits with recurring heat, flags stayed at two on S-NPP and fell from three to one on NOAA-20. The winter [point audit](winter_checks.json) found no match among 40 previous diversions, including 19 retained diversions. The spring [point audit](spring_checks.json) found one match among 165 previous diversions and none among 101 retained diversions.

Spring included 6,850 S-NPP observations on 55 dates and 8,069 NOAA-20 observations on 61 dates. The previous policy yielded 24 and 26 first-visit flags. The angle safeguard retained more candidates by design. Among 30 and 19 newly registered locations with unique matches, S-NPP flags stayed at six and NOAA-20 flags fell from two to one.

**Strict unseen-site performance remains unproven.** The 803 new entries meeting strict exclusions had zero qualifying first visits across both windows. Among the original entries, one strictly unseen S-NPP site and zero NOAA-20 sites qualified in winter. Spring yielded four and six, respectively. Screening changed no flags in these strict subsets. No site without an observation counts as a successful rejection.

## Registry and eligibility

The [4,679 additions](spring_sites.csv) contain 4,054 records from the [EPA 2023 NEI](https://gaftp.epa.gov/Air/nei/2023/data_summaries/) with positive CO or NOx and 625 industrial [EPA TRI 2024 records](https://data.epa.gov/efservice/downloads/tri/mv_tri_basic_download/2024_US/csv). We used western regional coordinates, collapsed repeated IDs, required over 500 m from the original 4,500 locations and over 250 m from every other candidate. The extension is evaluation-only. Coordinates can represent reporting locations and individual plants can have multiple records.

Match each detection to exactly one of the 9,179 locations within 500 m, outside every 750 m buffered WFIGS perimeter. Count all qualifying pixels in the first qualifying granule per site, sensor and test period. See the spring [S-NPP](spring_VNP14IMG.csv) and [NOAA-20](spring_VJ114IMG.csv) and winter [S-NPP](winter_VNP14IMG.csv) and [NOAA-20](winter_VJ114IMG.csv) tables. The facility index is zero-based in the combined registry. Added records start at 4500.

The strict subset excludes mapped emitters within 1 km and mapped solar arrays, available S-NPP observations in 2018 through 2025 within 500 m and May through October 2026 development detections from either satellite within 500 m. The winter test additionally excludes nearby spring observations. The registry CSV strict column uses the spring definition. The wide sensitivity check increases observation separation to 1 km. These checks cannot guarantee a site has never been observed. A newly added entry can be close to a known source.

Reference 0 means recurring heat in a 500 m cell on at least three dates within the same test window away from mapped perimeters. It is a proxy. Reference -1 is unresolved. Neither repeated heat nor proximity certifies industrial causation. Reference 1 uses dated WFIGS perimeter associations across the full satellite sample. Incident denominators include only incidents with a matched detection. First-day hits use the first matched date. No labels or registry extension records enter scoring.

## Reproduction

Use the [existing baseline inputs and WFIGS snapshot](COLD.md), EPA archives named in viserion/records.py, the 2019 MODIS land-cover cache, pyhdf, earthaccess and configured Earthdata access. Run the following from the repository root. The prepare step writes audit inputs. The online point queries can change with subsequent WFIGS updates.

~~~powershell
python -m viserion.spring_sites path/to/v2_tables
python -m scripts.spring
python -m viserion.spring_eval --prepare
python -m scripts.check_spring
python -m viserion.spring_eval
python -m scripts.spring --winter
python -m viserion.spring_eval --winter --prepare
python -m scripts.check_spring --winter
python -m viserion.spring_eval --winter
python -m pytest tests -q
~~~

The before column is the initial candidate decision, pre_daytime precedes both daytime checks, after uses the frozen previous policy and guarded uses the new angle protection. Standard priority includes upstream repeat screening. Each point audit covers the union of both queues' infrastructure diversions under the frozen policy within 1 km and one hour of granule start. The guarded queue is a subset. Absent reports cannot exclude a fire.
