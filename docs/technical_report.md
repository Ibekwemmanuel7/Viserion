# Viserion historical technical report

> This report preserves the original claims for traceability. The [current model card](MODEL_CARD.md) supersedes them. Validation measures agreement with weak labels. Low-confidence detections may occupy class 0. The original implementation contains five convolutions. The available cache has constant land-cover fields and scaled auxiliary targets. The August audit and baseline updates appear in Section 8.


A physics-informed neural network pipeline for wildfire detection and false-alarm rejection on satellite multispectral infrared data.

FireSat Protoflight-aligned. 

Western CONUS, 2018 to 2023. VIIRS + ERA5 + MODIS + OSM.

**Emmanuel Ibekwe**

M.Sc. Atmospheric Science, Texas A&M University

[ibekwemmanuel@gmail.com](mailto:ibekwemmanuel@gmail.com) · 
[github.com/Ibekwemmanuel7](https://github.com/Ibekwemmanuel7)

May 2026

* Code: <https://github.com/Ibekwemmanuel7/firesight-IR>
* Model: <https://huggingface.co/emmanuelibekwe5525/firesight-ir>
* Demo: <https://firesight-ir.streamlit.app>

---

## Abstract

This work presents Viserion, a physics-informed neural network
pipeline for classifying satellite-derived fire pixel detections into
three classes: wildfire, false-alarm, and non-fire. The system is
built as a software response to the false-alarm gap exposed in FireSat
Protoflight first-light imagery (July 2025), in which elevated
MWIR and LWIR thermal signatures from gas flares, urban heat islands,
and sun-warmed burn scars proved indistinguishable from genuine
wildfires using conventional threshold algorithms.

The pipeline uses VIIRS multispectral infrared data (BT_I4 at 3.74 µm
and BT_I5 at 11.45 µm) as the closest publicly available proxy for
FireSat's custom MWIR/LWIR instrument, co-located with ERA5
reanalysis atmospheric profiles, MODIS MCD12Q1 v6.1 land cover, and
OpenStreetMap infrastructure proximity. A total of 1,149,722 labelled
fire pixels covering western CONUS for the 2018 to 2022 fire seasons
are used to train a four-branch fusion neural network. The 2023 fire
season is held out as a strict temporal validation year. The
architecture jointly processes spatial IR patches with a convolutional
encoder, atmospheric state with a residual MLP, surface context with
a second residual MLP, and derived physics features with a third MLP.
The four branches fuse into a 64-dimensional shared representation
that feeds both a 3-class softmax classifier and a sigmoid head
predicting atmospheric transmittance for a Beer-Lambert constraint.

The trained model achieves 95.4% wildfire recall, 99.9% false-alarm
recall, and a false-alarm AUC of 1.0000 on the held-out 2023
validation set. A controlled ablation study removes one branch or
loss term per variant and finds that the surface-context branch (OSM
industrial proximity combined with MODIS land cover) carries the
dominant discriminative signal. The physics-informed loss terms and
the ERA5 atmospheric branch each contribute less than one percentage
point to held-out metrics. The false-alarm labelling rule and the
physics thermal-realism loss share BTD as a discriminant, which
creates a partial circularity. We report this finding honestly and
discuss what it implies for transfer to FireSat-class data.

The complete pipeline, trained model weights, and a hosted interactive
dashboard are publicly available at the URLs listed above.

---

## 1. Introduction

### 1.1 Background and motivation

On 23 July 2025, the Earth Fire Alliance, Muon Space, and Google
Research released the first wildfire images captured by FireSat
Protoflight. The imagery confirmed that the satellite's six-channel
high-dynamic-range MWIR/LWIR instrument can resolve early-stage,
low-intensity wildfires as small as 5 by 5 meters. Among the publicly
released scenes was the Nipigon 6 fire in Ontario, Canada. The LWIR
channel showed both active fires east of Petawanga Lake and a 2020
burn scar west of the lake, where the bare soil was being warmed by
the sun. Both signatures produced elevated LWIR brightness
temperature. Both registered as potential fire detections in a
threshold-based pipeline. The sensor was working correctly. The
intelligence layer that interprets its output was not.

The false-alarm problem is not unique to FireSat. The VIIRS Fire
Information for Resource Management System (FIRMS), which operates in
analogous MWIR and LWIR bands, documents persistent false-alarm
sources in its quality flags. Natural gas flares at industrial
facilities, urban heat islands, power plant stacks, and sun-warmed
bare soil all generate thermal anomaly detections that require
contextual discrimination. The VIIRS Collection 2 contextual algorithm
(Schroeder et al., 2014) uses multi-pixel temperature comparisons to
suppress some of these false positives, but it cannot fully
discriminate structured false-alarm sources such as gas flares
(point sources indistinguishable from small fires by spatial context
alone) or warm burn scars (spatially coherent elevated LWIR without
the MWIR excess characteristic of active combustion).

These results, taken together, suggest that sensor capability is no
longer the limiting factor in space-based wildfire detection. The
remaining gap is intelligence: how to reliably interpret complex
multispectral IR signals under variable atmospheric conditions and
operational constraints. This work is a software and algorithmic
response to that gap.

### 1.2 Operational problem statement

Operational wildfire detection systems face four interconnected
challenges:

1. **Atmospheric distortion of IR signals.** Aerosols, smoke,
   humidity, and boundary-layer effects alter the apparent intensity
   of thermal radiance reaching the sensor.

2. **False positives from non-fire heat sources.** Urban heat islands,
   industrial gas flares, and geological heat sources all produce
   thermal signatures that overlap with low-intensity wildfires in
   the MWIR/LWIR domain.

3. **Wide dynamic range requirements.** A single classifier must
   handle cool, small fires without saturating on extreme heat
   sources at the other end of the thermal range.

4. **Operational trust and latency.** First responders need
   confidence-aware, low-latency detections from constellation
   systems. A classifier that produces uncalibrated probability
   scores cannot be trusted with deployment decisions.

Most ML-based fire detection systems treat the atmosphere as noise,
ignore multispectral physics, and optimize purely for classification
accuracy. This makes them poorly suited for FireSat-class missions,
where the operational cost of a false positive (dispatching emergency
resources to an industrial site) is high and where atmospheric
variability spans a wide regime.

### 1.3 Research objectives

The work pursues four objectives:

1. Develop a multispectral thermal infrared wildfire detection model
   using inputs analogous to FireSat's MWIR and LWIR channels,
   targeting early-stage, small, and cool fire detection while
   remaining robust to high-intensity events.

2. Integrate atmospheric state variables and physical constraints
   directly into model training and inference, enabling atmosphere-aware
   detection across diverse surface conditions.

3. Explicitly distinguish true wildfire activity from non-fire thermal
   sources observable by FireSat-class sensors, reducing false
   positives without sacrificing wildfire recall.

4. Validate the system using strict temporal holdout, with a clear
   quantification of how each input branch and loss term contributes
   to discriminative performance.

### 1.4 Contributions

The work makes four contributions:

1. **An end-to-end reproducible pipeline** from raw VIIRS FIRMS
   downloads through ERA5 reanalysis co-location, MODIS land-cover
   joining, OpenStreetMap infrastructure proximity, feature engineering,
   training, and evaluation. All components are released under an MIT
   license.

2. **A four-branch physics-informed neural architecture** with
   202,228 parameters that processes spatial IR patches, atmospheric
   state, surface context, and derived physics features in separate
   encoders before fusion.

3. **A composite physics-informed loss** that embeds Beer-Lambert
   atmospheric transmittance, MWIR/LWIR dynamic range, and BTD
   thermal realism as differentiable regularizers alongside a
   weighted cross-entropy classification term.

4. **A controlled ablation study** that isolates the contribution of
   each input branch and the physics loss. The study finds that
   surface context carries the dominant discriminative signal on this
   dataset and region; the physics loss and ERA5 atmospheric branch
   each contribute less than one percentage point to held-out metrics.
   This is reported honestly as the central empirical finding rather
   than framed around the headline AUC.

### 1.5 Report structure

The remainder of the report is organized as follows. Section 2 reviews
related work in satellite-based active fire detection and
physics-informed machine learning. Section 3 describes the four data
sources, the quality-control and feature-engineering pipeline, the
construction of the false-alarm label class, and the temporal split
design. Section 4 presents the multi-branch architecture and the
composite physics-informed loss. Section 5 details the training
protocol. Section 6 reports per-class performance on the held-out
2023 validation set and the random 2018 to 2022 test split. Section 7
presents the ablation study and discusses what each component
contributes. Section 8 discusses operational implications, the
labelling-rule circularity, and limitations. Section 9 outlines future
work. Section 10 concludes.

A preview of the four data streams that feed the pipeline is shown
in Figure 1.0. Each panel covers the same western CONUS study domain
with state boundaries and major cities labelled for geographic
context.

![Figure 1.0](../figures/publication/fig00_intro_overview.png)

**Figure 1.0.** Multi-source data inputs for Viserion. Panel A:
VIIRS active fire detections 2018 to 2023, coloured by Fire Radiative
Power on a log scale. Panel B: ERA5 total column water vapour for
August 2020 (representative of peak fire-season conditions). Panel C:
MODIS MCD12Q1 v6.1 land cover at 500 m, IGBP classification.
Panel D: OpenStreetMap industrial features (n = 30,052), the basis
for the false-alarm proximity layer. MODIS coverage in panel C
extends to approximately 110 W; the eastern domain is rendered as
basemap only.

---

## 2. Related work

### 2.1 Satellite active fire detection

Satellite-based active fire detection has been an operational
technology for over two decades. The dominant heritage instrument is
the MODIS active fire product (Giglio et al., 2003), which uses a
contextual algorithm operating on the 4 µm and 11 µm channels to flag
candidate fire pixels based on their thermal contrast against an
unburned background drawn from neighbouring pixels. The MODIS approach
established two principles that subsequent systems have followed.
First, the MWIR/LWIR brightness temperature difference (BTD) is the
primary physical discriminant. Active combustion produces blackbody
emission with strong MWIR excess because the spectral peak of
high-temperature radiation falls near 3 to 4 µm, while passive warm
surfaces emit with a much smaller MWIR excess governed by their
emissivity. Second, single-pixel thresholds are not sufficient on
their own. Real-world false-alarm sources sit close to the threshold
boundary, so the contextual statistics of the surrounding pixels are
needed to reject them.

VIIRS extended this lineage to 375 m resolution with the I-band fire
product (Schroeder et al., 2014). The Collection 2 contextual
algorithm uses multi-pixel temperature comparisons to suppress some
false-alarm sources, but the published documentation acknowledges
that gas flares, urban heat islands, and persistently warm surfaces
continue to produce ambiguous detections that propagate into the
NASA FIRMS product. These detections are flagged with a confidence
metric, but they are not algorithmically distinguished from genuine
wildfires.

FireSat, announced in 2024 and first-light imagery released in 2025
(Van Arsdale and Rothenberg, 2024; Earth Fire Alliance et al., 2025),
represents the next generation of dedicated wildfire satellites. Its
custom six-channel high-dynamic-range MWIR/LWIR instrument is
designed for early detection of small fires (down to approximately
5 m). The first-light imagery confirmed both that the sensor performs
as designed and that the false-alarm problem persists. The
discrimination challenge that motivated this work is therefore not
specific to legacy instruments; it is a property of MWIR/LWIR
detection itself.

### 2.2 False-alarm discrimination

Operational false-alarm discrimination in NASA FIRMS relies on three
mechanisms. The first is the contextual algorithm itself, which
rejects most false alarms before they reach the user-facing product.
The second is the confidence flag, which downweights detections that
fall close to the threshold boundary. The third is a manual
post-processing step in which analysts compare detections against
known fire databases (such as MTBS, the Monitoring Trends in Burn
Severity programme) and infrastructure maps to filter persistent
non-fire emitters.

None of these mechanisms scales to the constellation-scale revisit
cadences FireSat is designed for. A constellation of FireSat-class
satellites producing imagery every 20 minutes generates more
detections per day than any manual review process can absorb.
Algorithmic discrimination that operates in real time on the raw
detection stream is therefore not optional for operational use; it is
a precondition.

Deep learning approaches to wildfire detection have proliferated in
the last five years. Ghali and Akhloufi (2023) survey 91 studies that
apply convolutional, recurrent, and attention-based architectures to
satellite remote sensing data for fire detection, segmentation, and
post-fire burned-area mapping. The dominant evaluation paradigm in
these papers is pixel-level classification accuracy on a held-out
test set drawn from the same period as training. Few studies adopt
strict temporal holdout. Even fewer adopt strict temporal holdout
plus a controlled ablation of input modalities or loss terms.

### 2.3 Physics-informed neural networks

Physics-informed neural networks (PINNs), introduced by Raissi et al.
(2019), embed governing physical equations as differentiable
constraints in the training loss. The original applications were in
solving partial differential equations, where the loss function
combines a data-fit term with the residual of the underlying PDE
evaluated at the network's predictions. The same principle generalises
beyond PDEs to any problem in which physical relationships can be
expressed as differentiable constraints, including remote sensing
problems where radiative transfer, atmospheric attenuation, or
spectral relationships provide natural priors.

In a satellite IR detection context, the relevant physical
constraints are atmospheric transmittance (Beer-Lambert), dynamic
range of the underlying brightness temperature, and the MWIR/LWIR
contrast characteristic of active combustion. These constraints are
not equations to solve; they are inequalities and proxy relationships
that should hold for any physically plausible wildfire detection.
Penalising violations of these constraints during training is a soft
regularisation, not a strict enforcement. The expectation is not that
the constraints will dominate the loss landscape but that they will
align the model's predictions with the underlying physics where the
data alone is ambiguous.

### 2.4 Where this work sits

Viserion is positioned at the intersection of three lines of
work. It uses VIIRS data as a publicly available analogue for
FireSat-class observations, building on the MWIR/LWIR detection
heritage of Giglio et al. (2003) and Schroeder et al. (2014). It
applies the physics-informed loss design of Raissi et al. (2019) to
operational remote sensing, encoding atmospheric transmittance and
thermal-realism constraints alongside a weighted cross-entropy
classification objective. And it adopts a strict temporal holdout and
controlled ablation methodology that is uncommon in the deep-learning-
for-wildfire literature surveyed by Ghali and Akhloufi (2023).

The contribution is not in any single one of these components, each
of which is established prior art. The contribution is in combining
them into a reproducible end-to-end pipeline, validating the result
on a fully held-out fire season, and honestly reporting which
components carry the discriminative load.

---

## 3. Data and feature engineering

### 3.1 Study domain and data sources

The study domain is western CONUS, bounded by 130 W to 100 W longitude
and 30 N to 52 N latitude. This region covers California, Oregon,
Washington, Idaho, Nevada, Utah, Arizona, Montana, Wyoming, Colorado,
New Mexico, and parts of west Texas. The fire-season months considered
are May through October, which captures the dominant wildfire activity
window in the western United States.

The pipeline integrates four publicly available data sources:

1. **NASA FIRMS VIIRS Collection 2 active fire detections** (375 m
   resolution, VNP14IMGTDL_NRT product), used as the closest publicly
   available analogue for FireSat MWIR/LWIR observations.

2. **ECMWF ERA5 reanalysis** for atmospheric state, accessed through
   the Copernicus Climate Data Store. The pipeline uses 16 features
   covering surface variables and pressure-level profiles co-located
   in space and time with each fire pixel detection.

3. **MODIS MCD12Q1 v6.1 annual land cover** at 500 m resolution
   (Friedl and Sulla-Menashe, 2022), accessed through the NASA
   `earthaccess` Python client. The 17-class IGBP scheme is condensed
   to 8 categories for the surface branch.

4. **OpenStreetMap infrastructure** queried through the Overpass API,
   producing a list of industrial-zone polygons and power-plant
   point features used to construct the false-alarm label class.

Figure 1.1 shows the spatial coverage of these four data sources on
a common Albers Equal Area projection of western CONUS, with state
boundaries for context and OSM industrial features overlaid as red
density markers.

![Figure 1.1](../figures/publication/fig01_study_area.png)

**Figure 1.1.** Viserion study domain on a western CONUS Albers
Equal Area projection. The dark blue rectangle delineates the
inclusive bounding box (130 to 100 W longitude, 30 to 52 N latitude).
Light gray dots mark ERA5 reanalysis grid centres on a 1 degree
subsample of the native 0.25 degree resolution. Red dots mark
OpenStreetMap industrial features (n = 30,052) and power-plant point
locations (n = 8), aggregated as the false-alarm proximity layer.
Industrial density is heaviest in the Los Angeles basin, the San
Francisco Bay area, the Phoenix metropolitan area, and along the
Texas oilfield border. The CONUS inset (upper right) shows the
domain in continental context.

### 3.2 VIIRS active fire pixels (Module 1a)

Active fire detections were downloaded from the NASA FIRMS API for
the period May through October, 2018 to 2023. The VIIRS S-NPP product
was used; the NOAA-20 and NOAA-21 sensors were not used in this
work. Each detection record includes pixel-centre latitude and
longitude, BT_I4 (3.74 µm) and BT_I5 (11.45 µm) brightness
temperatures, MAD_I4 and MAD_I5 background medians, fire radiative
power (FRP), and an algorithmic confidence flag.

For each detection, a 32 by 32 pixel patch was extracted from the
corresponding VIIRS granule. The patch provides four channels:
BT_I4, BT_I5, BTD (= BT_I4 - BT_I5), and a fire mask derived from
the FIRMS algorithm output. Quality filtering removed ocean pixels,
cloud-obscured detections, and duplicate granule-level entries.

After filtering, the dataset contains 1,149,722 fire pixels. The
year-by-year breakdown is shown in Table 3.1.

**Table 3.1.** VIIRS active fire pixel counts by year. The 2020 spike
reflects the Camp, SCU Lightning Complex, August Complex, and Creek
fires in California; 2021 includes the Dixie and Caldor fires.
The 2023 row is reserved as the temporal validation holdout.

| Year | Fire pixels | Share of dataset | Notes |
|------|---:|---:|---|
| 2018 | 197,013 | 17.1% | Baseline season |
| 2019 |  62,576 |  5.4% | Quiet year |
| 2020 | 358,026 | 31.1% | California mega-fire year |
| 2021 | 357,975 | 31.1% | |
| 2022 |  98,048 |  8.5% | |
| 2023 |  76,084 |  6.6% | Held out (validation only) |
| **Total** | **1,149,722** | **100.0%** | |

### 3.3 ERA5 atmospheric features (Module 1b)

Sixteen ERA5 features were co-located with each fire pixel at 0.25
degree spatial resolution, temporally matched within one hour of the
VIIRS detection time. The features fall into two groups:

* **Surface state (four variables):** 2 m air temperature (T2m),
  planetary boundary layer height (PBLH), total column water vapour
  (TCWV), and surface pressure.
* **Atmospheric profiles (ten variables):** air temperature and
  specific humidity at the 1000, 850, 700, 500, and 300 hPa
  pressure levels.

Coverage is 100% of fire pixels after temporal matching.

Two additional features are derived from the ERA5 inputs and stored
in a separate `derived` group used by the MLP-derived branch:

* `beer_lambert_proxy` = exp(-0.05 * TCWV), an approximation of MWIR
  atmospheric transmittance.
* `atm_instability` = T_850hPa - T_500hPa, a simple measure of
  vertical temperature gradient relevant to fire-weather conditions.

The `beer_lambert_proxy` feature is the target signal for the model's
physics head, which is trained to predict it via the Beer-Lambert
term in the composite loss (Section 4.2).

### 3.4 Surface context (Module 1c)

Surface context was extracted from MODIS MCD12Q1 v6.1 annual land
cover at 500 m resolution. The native 17-class IGBP scheme was
condensed to 8 binary indicators: forest, shrub, grassland, cropland,
urban, bare, water, and other. The land cover assigned to each fire
pixel is taken from the year of detection.

OpenStreetMap infrastructure was queried via the Overpass API to
produce three proximity features per fire pixel:

* `dist_industrial_km`: shortest haversine distance to the nearest
  OSM industrial polygon.
* `dist_urban_km`: shortest distance to the nearest urban area.
* `dist_powerplant_km`: shortest distance to the nearest power-plant
  point feature.

Three derived binary flags accompany the distances:

* `is_industrial`: pixel within 5 km of an OSM industrial polygon.
* `is_urban`: pixel within an urban land-cover polygon.
* `is_prior_burn_scar`: pixel within an MTBS historical burn-scar
  perimeter (this feature is zero-filled because the MTBS download
  failed during the data-build phase; see Section 8.3).

Solar geometry was computed from pixel latitude, longitude, and
acquisition timestamp: solar zenith angle (`sol_zen`) and a binary
day-of-acquisition flag (`is_day`). Day-of-year is encoded with sine
and cosine components for the seasonal-cycle features.

Land-cover statistics across the full dataset: grassland 60.2%,
forest 31.2%, shrub 3.2%, cropland 2.4%, urban 2.1%, bare 0.6%,
water 0.2%. Urban-land-cover pixels are the primary candidate
population for false-alarm promotion (Section 3.6).

### 3.5 Derived physics features (Module 2)

Six derived physics features summarise relationships between the raw
sensor and atmospheric inputs that are physically motivated but not
directly available from any single source:

* `aod_3700nm`: a proxy for aerosol optical depth at the MWIR
  wavelength, derived from the ERA5 column water vapour and a
  spectral scaling factor.
* `lifted_index`: T_850hPa - T_surface, a near-surface stability
  proxy that complements the mid-tropospheric `atm_instability`.
* `doy_sin`, `doy_cos`: sinusoidal encoding of day of year for
  seasonal context.
* `bt_i4_anom_norm`: normalised BT_I4 anomaly relative to the
  background median MAD_I4.
* `btd_anom_norm`: normalised BTD anomaly relative to the regional
  median.

The full 42-feature catalogue with sources and coverage is given in
Appendix A.

### 3.6 False-alarm label construction

The VIIRS Collection 2 active fire product provides no explicit
false-alarm label. To enable supervised learning of a 3-class
classifier (non-fire, wildfire, false-alarm), the false-alarm class
was reconstructed using a physics-motivated promotion rule. Any fire
pixel meeting both of the following criteria was promoted to the
false-alarm class:

1. The pixel is within 5 km of an OSM industrial polygon
   (`is_industrial == 1`), and
2. The pixel has BTD < 20 K.

The rationale is that genuine wildfire pixels produce a large MWIR
excess (median BTD around 35 K), while industrial heat sources such
as gas flares and power-plant stacks produce thermal anomalies with
much smaller MWIR/LWIR contrast (median BTD around 14 K). The 20 K
gate is therefore a coarse but defensible separator between the two
populations, conditioned on proximity to known industrial
infrastructure.

The non-fire class is constructed from a separate pool of negative
samples drawn from background patches in the VIIRS granules that
the FIRMS algorithm did not flag as fire. These pixels carry the
same input features as fire pixels but represent the model's
"nothing happening here" class.

The resulting class distribution is shown in Table 3.2. Wildfire
dominates, false-alarm is rare, and non-fire sits between them in
absolute count.

**Table 3.2.** Final 3-class label distribution. Median BTD per
class confirms the physical separation that motivated the false-alarm
promotion rule.

| Class | Count | Share | Median BTD |
|---|---:|---:|---:|
| Non-fire    |     55,460 |  4.82% | 28.7 K |
| Wildfire    |  1,052,247 | 91.52% | 34.2 K |
| False-alarm |     42,015 |  3.65% | 13.9 K |

The 20 K BTD separation between the wildfire and false-alarm class
medians is shown in Figure 2.1 as a kernel density plot of BTD by
class.

![Figure 2.1](../figures/publication/fig21_btd_distribution.png)

**Figure 2.1.** BTD distribution by class on the labelled dataset.
Densities are normalised to peak = 1 within each class to make the
shapes comparable despite the 47:1 wildfire-to-false-alarm class
imbalance. The dashed vertical line at BTD = 10 K marks the
thermal-realism threshold used in the physics-informed loss
(Section 4.2). The dash-dotted vertical line at BTD = 20 K marks the
false-alarm label gate. The wildfire distribution is bimodal with a
narrow secondary mode near 10 K, likely representing fire-edge or
cooling pixels distinct from active fire cores. The median separation
Δ = 20.3 K validates both the labelling design and the choice of the
thermal-realism penalty.

The labelling rule and the thermal-realism loss share BTD as a
discriminant. This creates a partial circularity in the empirical
evaluation: the model can recover the labelling rule from the BTD
input without learning anything new from the physics constraint. This
limitation is discussed in detail in Section 8.

### 3.7 Train, validation, and test split

The 2023 fire season is reserved entirely as a temporal validation
year. No 2023 pixel appears in training. The 2018 to 2022 pool of
1,073,638 pixels is split 80/20 into training (858,910 pixels) and
test (214,728 pixels) using stratified random sampling that preserves
the class ratio within each year.

The temporal holdout design is chosen over a random split across
years because random splits over-state out-of-distribution
performance: pixels from the same fire event can leak between train
and test, and the model learns the spatial autocorrelation of that
event rather than the underlying physics. A strict 2023 holdout
forces the model to generalise to a year with different fire
locations, different meteorology, and different industrial-emitter
populations. The test split serves a secondary purpose as a
within-distribution sanity check.

The full split breakdown is shown in Figure 2.2.

![Figure 2.2](../figures/publication/fig22_split_visualization.png)

**Figure 2.2.** Train, test, and validation split by year. The
2018 to 2022 pool is stratified 80/20 into training (dark blue) and
test (light blue), preserving wildfire and false-alarm class ratios
within each year. The 2023 season (orange) is held out entirely as
the temporal validation year. Numbers above each bar give the
per-year total; numbers within segments give the per-split count.
The upper-left summary box shows grand totals across train, test, and
validation with false-alarm counts in parentheses.

The four key totals are: training 858,910 pixels, test 214,728
pixels, validation 76,084 pixels, grand total 1,149,722 pixels.

---

## 4. Architecture

### 4.1 Multi-branch design

Viserion uses a four-branch fusion architecture in which each
physically distinct data stream is encoded by its own subnetwork
before the branch outputs are concatenated and fused for the final
classification. The four branches process spatial IR patches with a
convolutional encoder, atmospheric features with a residual MLP,
surface context with a second residual MLP, and derived physics
features with a third MLP.

The design choice to keep the branches separate, rather than
flattening all features into a single input vector, reflects three
practical considerations. First, the inputs have fundamentally
different statistical structures: image patches need spatial
operations, atmospheric profiles are vector-valued without spatial
structure, and surface features mix categorical and continuous
variables. A single encoder would have to learn incompatible
representations simultaneously, which empirically degrades both
training stability and final performance in early experiments not
reported here. Second, separating the branches makes the ablation
study trivially clean: zeroing the input to one branch isolates that
branch's contribution without re-training the rest of the network.
Section 7 reports the results of three such ablations. Third, the
modularity is operationally useful. Future extensions that swap one
data source for another (FireSat MWIR/LWIR channels in place of
VIIRS, a different surface ontology, a higher-resolution atmospheric
reanalysis) can replace the relevant branch without touching the
others.

The full architecture is shown in Figure 3.1.

![Figure 3.1](../figures/publication/fig31_architecture.png)

**Figure 3.1.** Viserion architecture. Four branches encode
physically distinct input streams in parallel: a convolutional
encoder over multispectral IR patches (orange), a residual MLP over
ERA5 atmospheric state (blue), a residual MLP over MODIS land cover
and OSM proximity features (green), and a linear MLP over derived
physics features (purple). Branch outputs are concatenated to a
208-dimensional joint embedding and fused through a two-layer MLP
into a 64-dimensional shared representation. Two heads share the
fusion output: a 3-class softmax classifier (non-fire, wildfire,
false-alarm) and a sigmoid physics head predicting atmospheric
transmittance for the Beer-Lambert constraint. Total trainable
parameters: 202,228. The composite loss combines weighted
cross-entropy with three physics-informed regularization terms; the
final formula appears at the bottom of the diagram.

### 4.2 Per-branch details

**CNN branch (IR patches).** Input is a 4-channel 32 by 32 tensor
containing normalised BT_I4, BT_I5, BTD, and the FIRMS fire mask.
The encoder applies three convolutional blocks, each containing two
3x3 convolutions with batch normalisation and ReLU followed by a
2x2 max pool and a small spatial dropout. Channel counts increase
from 32 to 64 to 128 across the three blocks. A global average
pooling layer collapses the spatial dimensions, producing a
128-dimensional embedding. Approximate parameter count: 82,000.

**MLP-atm branch (ERA5 atmospheric features).** Input is a
16-dimensional vector of co-located ERA5 surface variables and
pressure-level profiles. The branch consists of two residual blocks
mapping 16 to 64 to 32 dimensions. Each residual block applies two
linear layers with batch normalisation, ReLU, and dropout, plus a
linear projection to align dimensionalities when input and output
sizes differ. Output is a 32-dimensional embedding. Approximate
parameter count: 10,000.

**MLP-srf branch (surface context).** Input is a 20-dimensional
vector mixing MODIS land-cover indicators (8 binary), OSM proximity
distances (3 continuous), infrastructure flags (3 binary), and solar
geometry features (4 continuous). The architecture is identical to
MLP-atm except for the input dimensionality: 20 to 64 to 32.
Approximate parameter count: 12,000.

**MLP-derived branch (derived physics features).** Input is a
6-dimensional vector of derived features (Beer-Lambert TCWV proxy,
AOD proxy at 3700 nm, lifted index, normalised BT_I4 and BTD
anomalies, day-of-year sinusoidal encoding). The branch is simpler
than the other MLPs: two linear layers with batch normalisation and
ReLU mapping 6 to 32 to 16 dimensions. No residual connection.
Approximate parameter count: 1,200.

### 4.3 Fusion and output heads

The four branch outputs are concatenated to a 208-dimensional joint
embedding (128 + 32 + 32 + 16). A fusion MLP maps this through
208 to 128 to 64 dimensions, with batch normalisation, ReLU, and
0.3 dropout after each linear layer. The 64-dimensional fusion
output is shared by two heads.

The **classification head** is a single linear layer mapping 64 to 3
class logits, followed by a softmax during inference. The three
output classes are non-fire, wildfire, and false-alarm in that order.
Approximate parameter count: 200.

The **physics head** is a small MLP mapping 64 to 16 to 1 with a
sigmoid activation. Its scalar output is the model's prediction of
atmospheric transmittance for the current pixel, which is regressed
against the Beer-Lambert TCWV proxy during training (Section 4.4).
The physics head serves two purposes: it forces the fusion embedding
to retain enough atmospheric information to recover transmittance,
which is a useful inductive bias, and it provides an interpretable
intermediate output that can be inspected at inference time.
Approximate parameter count: 1,000.

Total trainable parameter count across the full model is **202,228**.

### 4.4 Composite physics-informed loss

The training loss combines a weighted classification term with three
physics-informed regularizers:

```
L_total = L_CE
        + λ_BL  · L_BeerLambert
        + λ_DR  · L_DynamicRange
        + λ_TH  · L_ThermalRealism
```

with default weights λ_BL = 0.10, λ_DR = 0.05, λ_TH = 0.05.

**L_CE (weighted cross-entropy).** Standard multi-class cross-entropy
with per-class weights `[6.90, 0.36, 9.81]` for non-fire, wildfire,
and false-alarm respectively. The weights are inverse-frequency
adjusted with an additional upweight on the rare false-alarm class.
The false-alarm weight is 27 times higher than the wildfire weight,
which is the dominant mechanism by which the model is prevented from
ignoring the rare class.

**L_BeerLambert (atmospheric transmittance).** Mean squared error
between the physics head output and the Beer-Lambert TCWV proxy
target `τ = exp(-0.05 * TCWV)`. The 0.05 coefficient is a constant
approximation of the MWIR water-vapour absorption coefficient. The
loss is a regression objective with target derived from ERA5 column
water vapour at the pixel's grid cell, supplied to the model via
the auxiliary tensor.

**L_DynamicRange (cold-pixel suppression).** Penalises wildfire
probability assigned to pixels with BT_I4 below 310 K. The
formulation multiplies the softmax wildfire probability by an
indicator on `BT_I4 < 310 K` and takes the batch mean. Pixels with
high BT_I4 (genuinely warm) receive no penalty regardless of how
the model classifies them; pixels with low BT_I4 receive a penalty
proportional to the model's wildfire confidence.

**L_ThermalRealism (MWIR/LWIR contrast).** Penalises wildfire
probability assigned to pixels with BTD below 10 K. Structurally
identical to L_DynamicRange, but on BTD rather than BT_I4. This
term encodes the MWIR-excess physics characteristic of active
combustion (Section 2.1).

The three physics terms together are intended to act as soft priors
that align the model's predictions with established multispectral IR
physics where the data alone is ambiguous. Section 5 reports their
behavior across training; Section 7 reports their actual empirical
contribution to held-out performance via ablation.

---

## 5. Training

### 5.1 Hyperparameters

The model is trained for 30 epochs on the 858,910-pixel training
split. Hyperparameter choices are summarised in Table 5.1.

**Table 5.1.** Training hyperparameters.

| Parameter | Value |
|---|---|
| Optimiser | AdamW |
| Initial learning rate | 3 × 10⁻⁴ |
| LR schedule | Cosine annealing over 30 epochs |
| Weight decay | 1 × 10⁻⁴ |
| Batch size | 1,024 |
| Dropout | 0.3 (fusion), 0.1 (Conv2d and derived MLP) |
| Mixed precision | FP16 AMP with GradScaler |
| Hardware | Google Colab T4 GPU, 16 GB |
| Random seed | 42 |
| Number of epochs | 30 |

Batch size and learning rate are chosen to fit the T4's 16 GB memory
ceiling with mixed precision enabled. Cosine annealing reduces the
learning rate smoothly from 3 × 10⁻⁴ at epoch 1 to approximately
0 at epoch 30, without restarts. Dropout is heavier in the fusion
MLP (0.3) than in the convolutional and derived branches (0.1) on
the empirical observation that the fusion layer is where overfitting
appeared most easily during pilot runs.

The class weights `[6.90, 0.36, 9.81]` for non-fire / wildfire /
false-alarm and the three loss-component lambdas (BL = 0.10,
DR = 0.05, TH = 0.05) are documented in Section 4.4.

### 5.2 Data pipeline

The HDF5 archive `firesight_patches.h5` containing all 1,149,722
samples is converted to numpy memmap caches at first training. The
memmap layout has six files: `patches.npy` (N × 4 × 32 × 32 float32),
`atm.npy` (N × 16 float32), `srf.npy` (N × 20 float32),
`derived.npy` (N × 6 float32), `labels.npy` (N uint8), and
`aux.npy` (N × 3 float32 containing BT_I4_center, BTD_center, and
the transmittance target). The cache build takes about 8 minutes the
first time and is skipped on subsequent runs.

Memmap-backed reads keep per-batch loading under 0.5 seconds on the
T4, which was the dominant runtime bottleneck before the cache was
introduced. Earlier pilot runs that read directly from HDF5 spent
about 19 seconds per batch on data I/O, making 30 epochs infeasible
on Colab's free tier. The cache reduces total wall-clock training
time by roughly 40× and is the single change that made the full
30-epoch run practical without a paid subscription.

Each training batch applies on-the-fly data augmentation to the IR
patches: random 90-degree rotations (uniform over {0, 90, 180, 270})
and random horizontal flips. Atmospheric, surface, and derived
features are not augmented.

### 5.3 Convergence behavior

The training and validation loss curves over the full 30 epochs are
shown in Figure 4.1, panel A. Both curves drop sharply during the
first five epochs as the model learns the basic three-class
discrimination, then descend more gradually before plateauing
between epochs 15 and 25. The best checkpoint (epoch 23, val_loss
= 0.1149, val accuracy = 95.84%) is marked. Validation accuracy on
the twin axis crosses 95% at epoch 13 and remains above that level
through the rest of training.

The loss-component decomposition is shown in Figure 4.1, panel B.
The components are weighted by their lambdas so that their sum
approximates the total loss. Three observations are visible:

1. The weighted cross-entropy term (`L_CE`) dominates throughout
   training. Its share of the total loss decreases from roughly 70%
   at epoch 1 to roughly 55% at epoch 30 as the model converges.

2. The Beer-Lambert term (`λ_BL · L_BL`) starts as a large fraction
   of the loss at epoch 1 (the physics head has not yet learned
   anything about transmittance, so the MSE against the TCWV proxy
   is large) and decays rapidly over the first 5 to 7 epochs as the
   physics head learns to predict the target. By epoch 10 it is a
   small fraction of the total.

3. The dynamic-range (`λ_DR · L_DR`) and thermal-realism
   (`λ_TH · L_TH`) terms are very small throughout. The dynamic-range
   term has a brief peak around epoch 1 to 3 and then decays. The
   thermal-realism term is barely visible: in this dataset, the
   labelling rule and the input features make BTD-based separation
   easy from initialization, so the model rarely violates the
   constraint and the penalty is rarely active.

![Figure 4.1](../figures/publication/fig41_training_curves.png)

**Figure 4.1.** Training dynamics over 30 epochs. Panel A:
Train and validation loss converge by epoch 10; the best checkpoint
(epoch 23, val_loss = 0.1149, val accuracy = 95.84%) is marked.
Validation accuracy on the twin right axis remains above 95% from
epoch 13 onward. Panel B: Loss-component decomposition. The
weighted cross-entropy term dominates throughout. The
Beer-Lambert physics term is non-trivial in the first ~5 epochs and
decays rapidly as the physics head learns to predict the TCWV
transmittance proxy. The dynamic-range and thermal-realism terms
are small throughout, reflecting that BTD-based separation is easy
on this labelling regime. The decay-into-irrelevance of the physics
terms over training is one mechanism behind the ablation finding
in Section 7 that removing them has little effect on final metrics.

### 5.4 Wall-clock and reproducibility

Training takes approximately 26 minutes per epoch on the Colab T4
GPU, for a total of about 13 hours of GPU time. In practice this
was spread across multiple Colab sessions because the free tier
disconnects after 90 minutes of idle activity or 12 hours of total
runtime. The training notebook (`03a_pinn_training_final.ipynb`)
saves a checkpoint at the end of every epoch and automatically
resumes from the latest checkpoint when restarted, which makes the
multi-session training robust to disconnects.

Random seeds are fixed at the top of the notebook
(`torch.manual_seed(42)`, `np.random.seed(42)`, and CUDA seeding
when AMP is enabled), but bit-exact reproducibility across hardware
is not guaranteed because cuDNN uses non-deterministic algorithms
by default. Re-running the pipeline produces qualitatively identical
results within fractions of a percentage point on all reported
metrics; the headline numbers (95.4% wildfire recall, 99.9%
false-alarm recall, 1.0000 false-alarm AUC) are stable across
re-runs.

---

## 6. Results

This section reports per-class classification performance on the
2023 held-out validation year (the primary metric for
generalisability) and on the random 20% 2018 to 2022 test split (a
secondary within-distribution check). All metrics are computed at
the default decision threshold of 0.5 unless otherwise noted.

### 6.1 Headline metrics

Table 6.1 summarises the key per-class metrics on both splits.

**Table 6.1.** Per-class classification performance.

| Metric | Test (2018–2022) | Validation (2023) |
|---|---:|---:|
| Overall accuracy | 96.16% | 95.84% |
| Wildfire recall | 95.85% | 95.41% |
| Wildfire precision | 99.98% | 99.87% |
| Wildfire F1 | 97.87% | 97.59% |
| Wildfire AUC | 0.9960 | 0.9960 |
| False-alarm recall | 99.93% | 99.93% |
| False-alarm precision | 94.69% | 97.83% |
| False-alarm F1 | 97.24% | 98.87% |
| False-alarm AUC | 1.0000 | 1.0000 |
| Non-fire recall | 99.27% | 97.55% |
| Non-fire precision | 56.89% | 53.95% |
| Non-fire AUC | 0.9938 | 0.9910 |

Three observations on the headline metrics:

**False-alarm discrimination is essentially perfect.** Both splits
return false-alarm AUC of 1.0000 and false-alarm recall of 99.93%.
Of the 5,549 false-alarm pixels in the 2023 validation set, only 4
are misclassified (1 as non-fire and 3 as wildfire). Section 6.4
discusses what this means and what it does not mean.

**Wildfire metrics are strong but not perfect.** Wildfire recall is
95.4% on validation and 95.9% on test. Wildfire precision is above
99.8% on both splits. The model is conservative about labelling
something wildfire (precision is high) and misses a small fraction
of true wildfire pixels (recall slightly below 96%). Where do the
misses go? See Section 6.2 confusion matrices.

**Non-fire precision is the weakest metric.** It sits at 54 to 57%
across both splits. This is a deliberate design trade-off and
discussed in Section 6.5.

### 6.2 Confusion matrices

Confusion matrices for both splits are shown in Figure 5.1. Each
cell is annotated with both a raw count and a row-normalised
percentage. Per-row recall is shown on the right edge of each panel.

![Figure 5.1](../figures/publication/fig51_confusion_matrices.png)

**Figure 5.1.** Confusion matrices on the 2023 held-out validation
set (left) and the 2018 to 2022 random 20% test set (right). Each
cell shows raw count (bold) and row-normalised percentage. The
wildfire to false-alarm off-diagonals are 115 (val) and 367 (test),
representing about 0.17% and 0.19% of true wildfire pixels
respectively. The false-alarm to wildfire off-diagonals are 3 (val)
and 3 (test), the empirical signature of the perfect false-alarm AUC.
Remaining classification errors concentrate in the wildfire vs.
non-fire pair, which is the operationally acceptable error direction
for a first-responder alert system (Section 6.5).

The diagonal-heavy structure of both matrices is the visual evidence
that the model is doing what it is asked to do. The most informative
off-diagonals are the wildfire vs. false-alarm cells: each is at
most 367 pixels out of the 197,054 true wildfire pixels in the test
set, or 0.19%. This means that the model's false-alarm and wildfire
classes occupy almost completely disjoint regions of probability
space.

### 6.3 Per-class ROC curves

Figure 5.2 shows per-class one-vs-rest ROC curves on both splits.

![Figure 5.2](../figures/publication/fig52_roc_curves.png)

**Figure 5.2.** Per-class ROC curves (one-vs-rest). The false-alarm
curve achieves AUC = 1.0000 on both splits; the curve hugs the
upper-left corner so tightly that it is visually indistinguishable
from the axis edges. Wildfire and non-fire AUCs each exceed 0.99
but are imperfect; their slight bowing away from the corner reflects
the model's residual ambiguity in the wildfire-to-non-fire boundary,
not in false-alarm discrimination.

The geometric story of Figure 5.2 is simple: at any operating point
along the false-alarm ROC curve, the model perfectly separates
false-alarm pixels from non-false-alarm pixels. There is no decision
threshold that produces a non-trivial false-alarm vs. wildfire
trade-off, because the underlying probability scores do not overlap.

### 6.4 Probability score distributions

Figure 5.3 visualises the distribution of P(wildfire) scores
stratified by true class on the 2023 validation set. This is the
geometric proof of the perfect false-alarm AUC.

![Figure 5.3](../figures/publication/fig53_pwildfire_histogram.png)

**Figure 5.3.** Distribution of model-predicted P(wildfire) on the
2023 validation set, stratified by true class. The wildfire and
false-alarm distributions are entirely non-overlapping in probability
space: wildfire median P(wildfire) = 1.000, false-alarm median
P(wildfire) = 0.000, non-fire median P(wildfire) = 0.022. Only 3 of
5,549 false-alarm pixels (0.054%) cross the 0.5 decision threshold.
The 4.6% wildfire miss rate visible on the right concentrates near
P(wildfire) = 0 and consists predominantly of low-confidence
detections that the model classifies conservatively as non-fire.

The empty corridor between approximately P(wildfire) = 0.05 and
P(wildfire) = 0.95, where almost no pixels of any class live, is
the visual signature of the AUC = 1.0000 result. At any decision
threshold the user chooses within that corridor, the false-alarm
class is perfectly separated from the wildfire class.

### 6.5 Non-fire precision discussion

Non-fire precision of 54 to 57% across both splits is the weakest
reported metric. This is a deliberate design choice driven by the
class weights `[6.90, 0.36, 9.81]` applied to the cross-entropy
loss (Section 4.4). With wildfire weighted at 0.36 and non-fire at
6.9, the loss penalises false negatives on wildfire much less than
false negatives on non-fire. The model is therefore calibrated to
be conservative: it rarely predicts non-fire unless very confident.

Non-fire recall of 97.55% on validation confirms that true non-fire
pixels are almost never misclassified into the other classes. The
low precision means that some low-confidence wildfire detections
are occasionally predicted as non-fire, which inflates the non-fire
predicted count and dilutes its precision.

For a first-responder alert system, this is the operationally
acceptable error direction. Predicting non-fire on what turns out
to be a real wildfire (a missed wildfire) is more costly than
predicting wildfire on what turns out to be background; the former
delays response, the latter wastes a small amount of attention. The
class-weight choice intentionally pushes the model toward the
operationally cheaper error.

### 6.6 What the headline AUC does not mean

Section 7 (Ablation Study) returns to this in detail, but the
headline-result claim warrants a brief honest caveat now. The
false-alarm class was constructed by a labelling rule that combined
OSM industrial proximity with a BTD threshold (Section 3.6). The
physics-informed loss includes a thermal-realism term that
penalises wildfire predictions on pixels with BTD below 10 K
(Section 4.4). The labelling rule and the physics constraint share
BTD as a discriminant. The perfect AUC therefore reflects, in part,
the model recovering the BTD threshold used to construct the
labels. Section 7 quantifies how much of the performance comes
from the surface features, how much from the physics loss, and
how much would survive a different labelling regime.

---

## 7. Ablation study

### 7.1 Design

To quantify the contribution of each component, three ablation
variants were trained with one component removed per variant. All
other hyperparameters and the training procedure (Section 5) were
held identical. Each variant trained for 30 epochs on the same
858,910 training samples, and was evaluated on the same 76,084
validation samples for direct comparability.

The three variants are:

* **No physics loss.** The Beer-Lambert, dynamic-range, and
  thermal-realism loss terms (Section 4.4) are removed by setting
  their lambdas to zero. Only the weighted cross-entropy term
  contributes to the loss. The architecture is unchanged.
* **No ERA5 (ATM).** The MLP-atm branch input is zeroed at each
  forward pass during both training and inference. The branch
  weights still exist but receive only zero inputs, so its
  contribution to the fusion is effectively a learned bias.
* **No surface (SRF).** Identical treatment to "No ERA5" but
  applied to the MLP-srf branch instead. Both MODIS land cover and
  OSM proximity features are zeroed at the input.

All three variants are trained from scratch rather than fine-tuned
from the full model. Fresh initialisation ensures each variant
discovers the best representation it can from the inputs available
to it, without bias from a starting point that already encoded the
removed information.

The full model trained earlier (Section 6) serves as the baseline.
The same 2023 validation set is the held-out evaluation target for
all four runs (full + three ablations).

### 7.2 Results

Table 7.1 reports four key metrics for each variant on the 2023
validation set. Figure 6.1 visualises the same data as a four-panel
bar chart, with the full-model baseline marked as a dashed reference
line in each panel.

**Table 7.1.** Ablation results on the 2023 validation set. All four
variants are trained from scratch with identical training procedure.

| Variant | Val accuracy | Wildfire recall | False-alarm precision | False-alarm AUC |
|---|---:|---:|---:|---:|
| Full model           | 95.84% | 95.41% | 97.83% | 1.0000 |
| No physics loss      | 95.41% | 94.91% | 97.43% | 0.99999 |
| No ERA5 (ATM)        | 96.26% | 95.88% | 98.30% | 0.99999 |
| **No surface (SRF)** | **80.70%** | **78.55%** | **35.33%** | **0.9737** |

The contrast across rows is the central empirical finding of this
work. Removing the physics loss or the ERA5 atmospheric branch
costs essentially nothing: less than one percentage point on every
metric, and in the case of ERA5 actually improves validation
accuracy by 0.42 points. Removing the surface branch is
catastrophic: accuracy drops 15 points, wildfire recall drops 17
points, and false-alarm precision collapses by more than 62 points.

![Figure 6.1](../figures/publication/fig61_ablation_comparison.png)

**Figure 6.1.** Ablation comparison on the 2023 validation set.
Four panels show validation accuracy (A), wildfire recall (B),
false-alarm precision (C), and false-alarm AUC (D) across the four
variants. The dashed gray line in each panel marks the full-model
baseline. Removing the physics loss or the ERA5 atmospheric branch
costs less than one percentage point on each metric. Removing the
surface branch (rightmost red bar in each panel) is catastrophic on
the operationally meaningful metrics: validation accuracy drops to
80.70%, wildfire recall to 78.55%, and false-alarm precision
collapses from 97.83% to 35.33%. False-alarm AUC degrades less
dramatically (1.0000 to 0.9737) because AUC measures rank order
rather than threshold-calibrated precision; the surface branch is
load-bearing for the operationally felt metrics, not for ranking.

### 7.3 Interpretation

The ablation provides three findings, two of which are surprising.

**Finding 1. Surface context carries the discriminative signal.**
The OSM industrial proximity features, MODIS land-cover indicators,
solar geometry, and infrastructure flags together contribute
essentially all of the model's discriminative capability. Removing
them collapses the model to a state where it cannot distinguish
wildfire pixels from non-fire patches well, and produces a false-
alarm precision of 35.33% (compared with the baseline 97.83%).
This is not a small contribution. It is the load-bearing branch.

**Finding 2. The physics-informed loss is a soft regularizer, not
a primary signal carrier.** Removing the Beer-Lambert,
dynamic-range, and thermal-realism terms reduces validation
accuracy by 0.43 points and wildfire recall by 0.50 points. The
false-alarm AUC remains at 0.99999. The physics terms do not break
the model when removed; they fine-tune predictions at the margin.
Their role is consistent with the training-time observation
(Section 5.3) that the physics terms decay to small fractions of
the total loss by epoch 10 and remain there.

**Finding 3. ERA5 atmospheric features contribute slightly
negatively on this region and dataset.** The "No ERA5" variant
*improves* validation accuracy by 0.42 points and false-alarm
precision by 0.47 points. This is not noise; the same direction
appears across three independent metrics. The most plausible
explanation is that the ERA5 features add noise that the model
must learn to ignore, and removing them simplifies the optimisation
landscape. ERA5 may still be useful in regions with stronger
atmospheric variability (humid tropics, persistent cloud cover)
than dry-season western CONUS, but in this particular regime the
empirical benefit is negative.

### 7.4 Why surface context dominates

The surface branch carries two types of information. The first is
MODIS land cover, which tells the model whether a pixel is in
forest, grassland, urban, or other cover. The second is OSM
proximity, which gives the distance to the nearest industrial site,
power plant, and urban area, plus binary flags for whether the
pixel is within 5 km of an industrial polygon.

The OSM proximity features are the more important of the two.
This is implied by the design of the false-alarm labelling rule
(Section 3.6): a pixel is labelled false-alarm if it is within
5 km of an OSM industrial polygon and has BTD below 20 K. The
labelling rule depends directly on the OSM proximity feature.
Once `is_industrial == 1` is provided as an input, the model can
recover the labelling rule from the inputs alone, without learning
anything about combustion physics.

This is the BTD-OSM circularity flagged in Section 6.6. The
ablation makes it empirically visible: when the surface branch
(which carries `is_industrial`) is removed, false-alarm precision
collapses to 35%, because the model loses the feature that
encodes the labelling decision.

### 7.5 What this implies for the headline AUC

The false-alarm AUC of 1.0000 reported in Section 6.1 is real.
The model does separate the false-alarm and wildfire probability
distributions perfectly on the held-out 2023 validation set. But
the ablation clarifies *why*: the OSM `is_industrial` feature
inside the surface branch encodes the labelling rule, and the
model uses that feature to recover the labelling decision.

The physics-informed loss is not what makes the AUC perfect. Even
with the physics terms removed entirely, the AUC stays at 0.99999.

This is not a negative result. It is an honest reframing. The
contribution of the project is not "physics-informed loss design
solves false-alarm discrimination" (which the ablation says is not
true) but "a four-branch fusion architecture with explicit
infrastructure-proximity features achieves perfect false-alarm
discrimination on a BTD-anchored labelling regime in western
CONUS". The physics-informed loss provides modest regularization;
the surface branch and the labelling design do the discriminative
work.

### 7.6 What would change this picture

Two natural follow-ups would clarify the boundary of the finding:

1. **Re-label without OSM.** If the false-alarm class were
   constructed using only BTD (without OSM proximity), the surface
   branch would lose its labelling-recovery advantage. The model
   would have to learn BTD-based discrimination from inputs alone,
   without an indicator feature pointing at the answer. The
   physics loss might play a more substantive role in that
   regime.

2. **Transfer to a different region.** Western CONUS during fire
   season is a dry, low-humidity environment where ERA5 features
   carry little discriminative signal. Replicating the ablation on
   tropical fires (Borneo dry season, Amazon arc) would test
   whether ERA5 contribution generalises beyond what we observe
   here.

Section 9 (Future Work) returns to both of these.

---

## 8. Discussion

### 8.1 Operational implications

The most operationally relevant result is the 99.93% false-alarm
recall on the 2023 validation set. In an operational system with
FireSat's projected 20-minute revisit cadence, false positives
reaching first responders represent wasted emergency resources and
eroded trust in the alerting system over time. A false-alarm recall
of 99.93% means that of every 1,000 thermal anomalies that should
be flagged as false-alarms by the discriminator, only one slips
through to the operator interface. For an alerting system handling
detection rates measured in thousands per day, this rate of slippage
is below any operationally meaningful threshold.

The complementary result is wildfire recall of 95.41%. Of every
1,000 genuine wildfire pixels, the model misses 46 at the default
decision threshold of 0.5. The miss-rate breakdown in Section 6.4
shows that these misses concentrate at the very low end of the
P(wildfire) distribution: most missed wildfires are low-confidence
detections that the model classifies as non-fire rather than
false-alarm. For a first-responder system, predicting non-fire on
what turns out to be a real fire is the costlier error direction,
so this miss rate is not trivially fine; it is operationally
acceptable only because the wildfire precision of 99.87% means the
flagged detections that reach the operator are almost always real.

These metrics suggest that a FireSat-class operational pipeline
could use a Viserion-style discriminator as a second-stage
filter on the raw thermal anomaly stream, with the discriminator's
P(wildfire) score either thresholded (producing binary
flagged-or-not labels) or passed through directly to support
confidence-aware alerting. The Streamlit dashboard included with
this repository is a minimal demonstration of that operator
interface, not a production system.

What the model does not do, and what an operational FireSat
pipeline still needs, is documented in Sections 8.2 and 8.3.

### 8.2 Limitations

**Geographic scope.** Training and validation cover western CONUS
fire seasons (May through October) for 2018 to 2023. Tropical
fires in Borneo, the Amazon arc, central Africa, or northern
Australia are out of distribution. Boreal fires in Siberia and
Canada that occur in different vegetation regimes and at higher
solar zenith angles are similarly out of distribution. The model
should not be applied to these regions without validation on
in-region data.

**The BTD-OSM circularity.** The false-alarm class was constructed
by a rule that combined OSM industrial proximity with a BTD < 20 K
threshold (Section 3.6). The physics-informed loss includes a
thermal-realism term that penalises wildfire predictions on pixels
with BTD < 10 K (Section 4.4). Both depend on BTD. The ablation
study (Section 7) makes the consequence empirically visible: the
surface branch carrying `is_industrial` does most of the
discriminative work, and the model is effectively recovering the
labelling rule from its inputs rather than learning a new
combustion-physics insight. This does not invalidate the
operational metrics. It does mean that the AUC = 1.0000 result is
specific to this labelling regime and would not transfer to a
system where false-alarms are defined differently (e.g., labelled
by analyst review rather than by an OSM-proximity rule). A natural
follow-up is to re-label the false-alarm class using only BTD
without OSM proximity and re-run the experiment.

**Follow-up (August 2026): the circularity, quantified.** The
labelling rule was audited against ground truth independent of the
model's input features: NIFC/WFIGS interagency fire perimeters for
2023 (1,552 incidents, buffered 750 m for VIIRS geolocation slack).
A validation pixel inside a buffered perimeter was assigned
ground-truth *wildfire*; a pixel never inside any perimeter that
recurred at the same ~500 m cell on three or more distinct days was
assigned ground-truth *static false-alarm*; the remainder (24% of
the validation year, dominated by small and unmapped burns) was
excluded as ambiguous. On the 57,502 resolvable pixels, the
labelling rule achieves false-alarm **precision 0.907** but
**recall 0.386** against ground truth. The rule is precise but
incomplete: 7,020 of 11,441 ground-truth static sources are missed,
and 6,610 of them are labelled *wildfire* in the training data —
persistent heat sources that lack a mapped OSM industrial polygon
within 5 km or exceed the 20 K BTD gate. A classifier distilled
from the same feature system reproduces the rule's profile almost
exactly (FA precision 0.906, recall 0.387), confirming that models
trained on these labels inherit both the rule's precision and its
blind spot. The headline held-out metrics of Section 6 should
therefore be read as agreement with the labelling regime; against
perimeter-verified ground truth, false-alarm precision is
approximately 0.91 and roughly 61% of real static sources go
uncaught by context features alone. Temporal persistence — which
requires no OSM coverage and no BTD threshold — captures the
complement, indicating that context and persistence signals are
complementary rather than redundant. The audit script and per-pixel
ground-truth assignments are released alongside the FirePerim Live
repository (`scripts/relabel_audit.py`).

**Missing data sources.** Two data sources that were specified in
the original project plan failed during the data-build phase and
are zero-filled in the feature catalogue: VIIRS Day/Night Band
nighttime light radiance (`dnb_radiance`), and MTBS historical
burn-scar perimeters (`is_prior_burn_scar`). The DNB feature would
have been useful for discriminating persistent industrial emitters
from new fires (industrial sites tend to be lit at night, fresh
fires do not). The MTBS feature would have helped suppress
detections on warm bare soil within recent burn scars, which is
exactly the class of false-alarm shown in the FireSat Nipigon-6
imagery. Their absence is not catastrophic for the current model
on the current dataset, but they should be added if the pipeline
is extended.

**No baseline comparison.** The trained model has not been directly
compared against a simple threshold rule (e.g., "predict wildfire
if BTD > 20 K and not within 5 km of an industrial polygon") or
against the VIIRS Collection 2 contextual algorithm. The ablation
study quantifies what each branch contributes, but it does not
answer the question of how much performance is attributable to the
trained classifier versus a hand-coded rule with the same inputs.
Future work should report a threshold-rule baseline at minimum.

**Follow-up (August 2026): baselines run.** Three baselines were
trained on the tabular (non-patch) features and evaluated on the
identical 2023 temporal holdout. The threshold rule (wildfire if
BTD > 20 K; false-alarm if BTD < 20 K and industrial) reaches
false-alarm precision 0.993 and recall 1.000 against the labels but
only 76.96% overall accuracy, because low-BTD wildfire pixels fall
through to non-fire. Logistic regression reaches 60.2% accuracy.
A gradient-boosted tree ensemble (HistGradientBoosting, 19
live-computable features, ~10 seconds of CPU training) reaches
96.32% accuracy, wildfire recall 96.02%, and false-alarm precision
99.86% — matching or exceeding the full PINN on every held-out
metric. This confirms the ablation's implication: on this labelling
regime the discriminative signal is carried by the tabular context
features, and the patch encoder, atmospheric branch, and
physics-informed loss are not required to reach the reported
performance. The gradient-boosted model is deployed as the live
false-alarm screen in the companion FirePerim Live system.

**Wall-clock and reproducibility.** Training was conducted on Colab
free tier, which imposes session-length limits and uses cuDNN's
non-deterministic algorithms by default. The seed is fixed, but
bit-exact reproducibility across hardware is not guaranteed. The
reported metrics are stable across re-runs within fractions of a
percentage point, but readers attempting to replicate exact numbers
should expect small drift.

### 8.3 Generalizability and the path to FireSat

The trained model is a research artifact on a VIIRS proxy dataset.
The path to operational FireSat use has several intermediate steps
the current work does not address:

1. **VIIRS-to-FireSat spectral transfer.** FireSat's MWIR and LWIR
   channels have spectral response functions different from VIIRS
   I4 and I5. At-sensor radiance and brightness-temperature
   relationships will not transfer directly. The physical
   discriminant (MWIR excess in active combustion) holds at both
   instruments, but the absolute thresholds (BTD = 20 K, BT_I4 =
   310 K) will need recalibration on FireSat data.

2. **Spatial resolution.** FireSat's 50 m ground sample distance
   is roughly 7.5x finer than VIIRS's 375 m. The CNN patch
   representations learned on coarse VIIRS pixels may not transfer
   cleanly to finer FireSat pixels. The CNN branch in particular
   would benefit from retraining on FireSat imagery.

3. **False-alarm label transfer.** The OSM-proximity rule used to
   construct false-alarm labels in this work is globally
   applicable, but the BTD threshold that completes the rule
   (BTD < 20 K) is specific to VIIRS's brightness-temperature
   response. The threshold would need recalibration for FireSat.

4. **Geographic coverage.** Even within the United States,
   extending the model from western CONUS to the southeast or
   to Alaska requires additional training data covering those
   regimes.

A reasonable next step for someone with FireSat data access would
be to retain the four-branch architecture and the loss design,
swap the IR-patch input from VIIRS to FireSat MWIR/LWIR, and
re-train on whatever in-region labelled data is available. The
ablation findings of this study suggest that the surface branch
and the labelling design (rather than the physics loss) are what
will need careful attention during that transfer.

### 8.4 What this work claims, and what it does not

What this work claims:

* A reproducible end-to-end pipeline from raw VIIRS FIRMS through
  ERA5, MODIS, and OSM joining to a trained four-branch fusion
  classifier and a deployed inference dashboard.
* A four-branch architecture that achieves 95.41% wildfire recall
  and 99.93% false-alarm recall on a strict 2023 temporal holdout
  in western CONUS.
* An ablation study showing that the surface branch carries the
  discriminative signal and the physics loss functions as a soft
  regulariser on this dataset and region.

What this work does not claim:

* That a physics-informed loss is necessary for false-alarm
  discrimination. The ablation says it is sufficient but not
  necessary in this regime.
* That the trained model generalises beyond western CONUS without
  retraining. The geographic scope is explicit and the model has
  not been tested elsewhere.
* That the model is operationally ready for first-responder
  alerting. The model card on Hugging Face Hub states this
  explicitly: "do not use as a sole detection source".
* That the headline AUC = 1.0000 implies the underlying problem of
  multispectral IR false-alarm discrimination is solved. The
  ablation clarifies that on this labelling regime, the model
  recovers the labelling rule from its inputs; the harder problem
  of discrimination without an explicit infrastructure-proximity
  feature remains open.

These distinctions matter for any reader considering the work as
a building block for FireSat-class operations or as a benchmark
for related research. The contribution is the rigorous methodology
and the honest reporting, not a claim of solved-problem status.

---

## 9. Future work

The findings in Sections 7 and 8 suggest four directions for
extending or stress-testing this work, organised here in rough
order of payoff per unit of effort.

### 9.1 Methodological extensions

**Re-label the false-alarm class without OSM proximity.** The
single highest-leverage follow-up is to break the BTD-OSM
circularity identified in Section 7.4. Construct a false-alarm
class using only BTD (e.g., BTD < 20 K with no OSM constraint)
and re-train the full model. Compare the no-physics, no-ERA5, and
no-surface ablations under this new labelling regime. If the
surface branch retains its dominance, the result generalises and
the architecture is the load-bearing artifact. If it does not,
the physics loss may carry more signal than the current ablation
suggests, and the contribution shifts. Either outcome is
informative.

**Add a threshold-rule baseline.** Implement two simple baselines
on the same val and test splits: (1) a pure BTD threshold rule
("predict wildfire iff BTD > 20 K"), and (2) a BTD + OSM rule
("predict false-alarm iff BTD < 20 K and within 5 km of an OSM
industrial polygon, else wildfire"). Report their per-class
metrics in the same table format as Section 6.1. The PINN
contribution is whatever delta it produces above the second
baseline.

**Add a confidence-aware second-stage discriminator.** The
original project plan called for a Module 3b stage-D classifier
that would discriminate the ambiguous probability zone (P in
[0.10, 0.90]) using a tabular ensemble model. The ambiguous zone
turned out to be effectively empty on the current dataset
(Section 6.4), so the module was retired. A different labelling
regime might produce a non-empty ambiguous zone, in which case
stage D becomes relevant again.

### 9.2 Data extensions

**Add the missing data sources.** VIIRS Day/Night Band radiance
and MTBS historical burn-scar perimeters are zero-filled in the
current feature catalogue because the original downloads failed
(Section 8.2). Both should be added. The DNB feature would help
discriminate persistent industrial emitters (lit at night) from
new fires (dark before ignition). The MTBS feature would
specifically address the burn-scar false-alarm case shown in the
FireSat Nipigon-6 first-light imagery.

**Expand temporal coverage.** Extend the dataset to include 2024
and 2025 fire seasons. This provides additional independent
holdout years for stress-testing temporal generalisation, and
covers the period after the FireSat Protoflight launch, which
will allow direct comparison once FireSat detection data become
publicly available.

**Expand geographic coverage.** Replicate the dataset for
southeastern US fires (humid, frequent fire-weather), Alaska
boreal fires, and at least one tropical region (Borneo dry
season, Amazon arc). Test whether the four-branch architecture
and the labelling design generalise.

### 9.3 Transfer to FireSat data

Once FireSat data become publicly available, the path outlined in
Section 8.3 should be executed:

1. Reproduce the data ingestion and feature engineering on FireSat
   MWIR/LWIR channels in place of VIIRS I4/I5.
2. Recalibrate the BTD threshold for FireSat brightness-temperature
   responses.
3. Retrain the CNN branch on FireSat's 50 m patches.
4. Validate against a small held-out FireSat dataset with known
   ground truth (e.g., MTBS or CalFire perimeters for any fires
   FireSat observes in 2025 or later).

This is the experiment that would convert Viserion from a
research prototype on a proxy dataset to a candidate component for
operational use.

### 9.4 Open scientific questions

Two questions the current work raises but does not answer:

**Is BTD the right discriminant in humid regimes?** Western CONUS
fire seasons are dry. In humid tropical fires, atmospheric water
vapour attenuates both MWIR and LWIR but not equally, which shifts
the BTD distribution for both wildfire and false-alarm pixels.
Whether the 20 K labelling gate transfers, or needs region-specific
recalibration, is an open question.

**Can a model that does not see infrastructure proximity recover
the labelling rule from spatial context?** The CNN branch sees a
32x32 patch of brightness temperatures but no infrastructure
features directly. If the surface branch were removed and the CNN
were trained on patches large enough to include the industrial
footprint (say, 128x128 instead of 32x32), could it learn to
identify industrial signatures from the patch alone? This is a
research question about how much spatial context is needed for
false-alarm discrimination in the absence of explicit OSM
features.

---

## 10. Conclusion

This report presented Viserion, a physics-informed four-branch
neural network for wildfire and false-alarm pixel classification
on VIIRS multispectral infrared data. The work was motivated by
the false-alarm gap exposed in FireSat Protoflight first-light
imagery (July 2025), where elevated MWIR and LWIR thermal
signatures from gas flares, urban heat islands, and warm burn
scars proved indistinguishable from genuine wildfires using
conventional threshold algorithms.

The pipeline trains on 1,149,722 VIIRS fire pixels across western
CONUS from 2018 to 2022, with the 2023 fire season held out as a
strict temporal validation year. On 2023, the trained model
achieves 95.4% wildfire recall, 99.9% false-alarm recall, and a
false-alarm AUC of 1.0000. The 4.6% wildfire miss rate
concentrates near P(wildfire) = 0 and consists predominantly of
low-confidence detections that the model classifies conservatively
as non-fire, which is the operationally acceptable error direction
for first-responder alerting.

A controlled ablation study reframes the headline result. Removing
the physics-informed loss terms reduces validation accuracy by
0.43 percentage points; removing the ERA5 atmospheric branch
actually improves accuracy by 0.42 points. Removing the surface
branch (OSM industrial proximity, MODIS land cover, solar
geometry) is catastrophic: false-alarm precision collapses from
97.83% to 35.33%. The discriminative signal lives in the surface
branch. The physics-informed loss is a soft regulariser on this
dataset and region. The OSM `is_industrial` feature carries the
labelling rule that the model recovers at inference time, which
creates a partial circularity with the BTD-based labelling design
documented in Section 3.6.

The honest framing of the contribution: a reproducible end-to-end
pipeline, a four-branch fusion architecture with explicit
infrastructure-proximity features, and an ablation methodology
that quantifies what each component contributes. The pipeline
produces operationally meaningful metrics in the western CONUS
regime. Transfer to FireSat-class data, to other geographic
regimes, or to labelling rules that do not depend on OSM proximity
requires additional work, sketched in Section 9.

All artifacts are publicly available:

* **Code and report:** [github.com/Ibekwemmanuel7/firesight-IR](https://github.com/Ibekwemmanuel7/firesight-IR)
* **Trained model and ablation checkpoints:** [huggingface.co/emmanuelibekwe5525/firesight-ir](https://huggingface.co/emmanuelibekwe5525/firesight-ir)
* **Live inference dashboard:** [firesight-ir.streamlit.app](https://firesight-ir.streamlit.app)

---

## References

Earth Fire Alliance, Muon Space, & Google Research. (2025). FireSat
first wildfire images. Press release, 23 July 2025.

Friedl, M., & Sulla-Menashe, D. (2022). MODIS/Terra+Aqua Land Cover
Type Yearly L3 Global 500m SIN Grid V061. NASA EOSDIS Land Processes
DAAC.

Ghali, R., & Akhloufi, M. A. (2023). Deep learning approaches for
wildland fires using satellite remote sensing data: Detection,
mapping, and prediction. *Fire*, 6(5), 192.

Giglio, L., Descloitres, J., Justice, C. O., & Kaufman, Y. J. (2003).
An enhanced contextual fire detection algorithm for MODIS. *Remote
Sensing of Environment*, 87(2-3), 273-282.

Hersbach, H., Bell, B., Berrisford, P., Hirahara, S., Horányi, A.,
Muñoz-Sabater, J., et al. (2020). The ERA5 global reanalysis.
*Quarterly Journal of the Royal Meteorological Society*, 146(730),
1999-2049.

Raissi, M., Perdikaris, P., & Karniadakis, G. E. (2019).
Physics-informed neural networks: A deep learning framework for
solving forward and inverse problems involving nonlinear partial
differential equations. *Journal of Computational Physics*, 378,
686-707.

Schroeder, W., Oliva, P., Giglio, L., & Csiszar, I. A. (2014). The
New VIIRS 375 m active fire detection data product: Algorithm
description and initial assessment. *Remote Sensing of Environment*,
143, 85-96.

Van Arsdale, C., & Rothenberg, J. (2024). FireSat: A purpose-built
satellite constellation for global wildfire detection. Google
Research Blog.

---

## Appendix A. Complete feature catalogue

The 42 input features used by Viserion are listed below.
Coverage column indicates the fraction of fire pixels for which the
feature has non-zero, non-imputed values.

**Table A1.** Complete feature catalogue.

| Feature | Source | Description | Coverage |
|---|---|---|---:|
| BT_I4               | VIIRS I4 (3.74 µm)    | MWIR brightness temperature (K)                          | 100% |
| BT_I5               | VIIRS I5 (11.45 µm)   | LWIR brightness temperature (K)                          | 100% |
| BTD                 | Derived               | BT_I4 minus BT_I5 (K)                                    | 100% |
| era5_t2m            | ERA5                  | 2 m air temperature (K)                                  | 100% |
| era5_pbl            | ERA5                  | Boundary-layer height (m)                                | 100% |
| era5_tcwv           | ERA5                  | Total column water vapour (kg m⁻²)                       | 100% |
| era5_sp             | ERA5                  | Surface pressure (Pa)                                    | 100% |
| era5_t_{1000,850,700,500,300}hPa | ERA5     | Air temperature at five pressure levels (K)              | 100% |
| era5_q_{1000,850,700,500,300}hPa | ERA5     | Specific humidity at five pressure levels                | 100% |
| beer_lambert_proxy  | Derived               | exp(-0.05 × TCWV) transmittance proxy                    | 100% |
| atm_instability     | Derived               | T_850hPa minus T_500hPa (K)                              | 100% |
| lc_forest           | MODIS MCD12Q1 v6.1    | Binary forest land-cover indicator                       | 100% |
| lc_shrub            | MODIS MCD12Q1 v6.1    | Binary shrub indicator                                   | 100% |
| lc_grassland        | MODIS MCD12Q1 v6.1    | Binary grassland indicator                               | 100% |
| lc_cropland         | MODIS MCD12Q1 v6.1    | Binary cropland indicator                                | 100% |
| lc_urban            | MODIS MCD12Q1 v6.1    | Binary urban indicator                                   | 100% |
| lc_bare             | MODIS MCD12Q1 v6.1    | Binary bare-ground indicator                             | 100% |
| lc_water            | MODIS MCD12Q1 v6.1    | Binary water indicator                                   | 100% |
| lc_other            | MODIS MCD12Q1 v6.1    | Binary other-cover indicator                             | 100% |
| dist_industrial_km  | OpenStreetMap         | Distance to nearest OSM industrial polygon (km)          | 100% |
| dist_urban_km       | OpenStreetMap         | Distance to nearest urban area (km)                      | 100% |
| dist_powerplant_km  | OpenStreetMap         | Distance to nearest power-plant point (km)               | 100% |
| is_industrial       | OpenStreetMap         | Within 5 km of industrial polygon (0/1)                  | 100% |
| is_urban            | MODIS LC              | Within urban land-cover polygon (0/1)                    | 100% |
| sol_zen             | Computed              | Solar zenith angle (degrees)                             | 100% |
| is_day              | Computed              | Daytime flag (0/1)                                       | 100% |
| doy_sin, doy_cos    | Derived               | Sinusoidal encoding of day of year                       | 100% |
| aod_3700nm          | Derived               | Aerosol-optical-depth proxy at 3.7 µm                    | 100% |
| lifted_index        | Derived               | T_850hPa minus T_surface (K)                             | 100% |
| bt_i4_anom_norm     | Derived               | Normalised BT_I4 anomaly                                 | 100% |
| btd_anom_norm       | Derived               | Normalised BTD anomaly                                   | 100% |
| firms_type          | VIIRS FIRMS           | FIRMS detection-type categorical code                    | 100% |
| dnb_radiance        | VNP46A2               | Day/Night Band nighttime light radiance                  | 0% (download failed) |
| dnb_is_persistent   | VNP46A2               | Persistent-light flag from DNB time series               | 0% (download failed) |
| is_prior_burn_scar  | MTBS                  | Pixel within MTBS historical burn-scar perimeter         | 0% (download failed) |
| burn_scar_age_years | MTBS                  | Years since burn scar at pixel                           | 0% (download failed) |

Of the 42 features in the schema, 38 have full 100% real-data
coverage. The four zero-coverage features (VIIRS DNB and MTBS
burn-scar derivatives) are retained in the schema for future
upgrades, as discussed in Section 8.2. The model receives zero
inputs for these features at training and inference time.

---

## Appendix B. Reproducibility

### B.1 Code and artifacts

* **GitHub repository:** <https://github.com/Ibekwemmanuel7/firesight-IR>
  Contains the full pipeline as Jupyter notebooks (one per module),
  the `firesight_ir` Python package, figure-generation scripts, the
  Streamlit dashboard, and this technical report.
* **Hugging Face model:** <https://huggingface.co/emmanuelibekwe5525/firesight-ir>
  Contains the trained checkpoint (`firesight_pinn_best.pt`,
  epoch 23), the final-epoch checkpoint, the training log, the
  three ablation checkpoints, and the model card.
* **Live dashboard:** <https://firesight-ir.streamlit.app>
  Streamlit Community Cloud deployment that downloads the
  trained model from Hugging Face on first load and supports
  inference on user-uploaded VIIRS parquets or a built-in synthetic
  demo batch.

### B.2 Compute

Training was performed on Google Colab free tier with an NVIDIA T4
GPU (16 GB). Per-epoch wall-clock time was approximately 26 minutes
after the data pre-caching pipeline (Section 5.2) reduced batch
loading from 19 s to under 0.5 s. Total training time was about
13 GPU-hours, spread across multiple Colab sessions with auto-resume
on disconnect.

### B.3 Environment

The project is tested against Python 3.10 to 3.12 with PyTorch 2.1+.
Full dependency list is in `requirements.txt` at the repository
root. Key versions:

* `torch>=2.1`
* `numpy>=1.24`, `pandas>=2.0`, `scipy>=1.11`
* `h5py>=3.9`, `pyarrow>=14.0`, `netCDF4>=1.6`, `xarray>=2023.10`
* `rasterio>=1.3`, `geopandas>=0.14`, `cartopy>=0.22`
* `earthaccess>=0.7`, `cdsapi>=0.7`
* `huggingface_hub>=0.20`, `streamlit>=1.30`

### B.4 Random seeds

`torch.manual_seed(42)` and `np.random.seed(42)` are set at the
top of the training notebook. CUDA seeding is applied when AMP is
enabled. Bit-exact reproducibility across hardware is not
guaranteed because cuDNN uses non-deterministic algorithms by
default. Re-runs produce qualitatively identical results within
fractions of a percentage point on all reported metrics.

### B.5 Data access

All four data sources are publicly available with free
registration:

* **NASA FIRMS VIIRS:** <https://firms.modaps.eosdis.nasa.gov/>
  (API key required; free registration)
* **ECMWF ERA5:** <https://cds.climate.copernicus.eu/> (CDS API
  account required; free registration)
* **MODIS MCD12Q1 v6.1:** <https://lpdaac.usgs.gov/products/mcd12q1v061/>
  (NASA Earthdata account required; free registration)
* **OpenStreetMap:** <https://overpass-api.de/> (Overpass API; no
  authentication required, rate-limited)

The notebooks in `notebooks/` download data on first run. Total
storage required for the full pipeline (raw downloads, processed
parquets, HDF5 archive, and cache memmaps) is approximately 60 GB.

---

*End of report.*
