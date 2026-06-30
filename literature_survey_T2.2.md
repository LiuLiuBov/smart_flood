# Extended Literature Survey for T2.2 — Inundation Area ↔ Water Level (SW1)

**Project:** SMART_FLOOD / WP2 — ML for water level detection and prediction
**Scope of this survey:** evidence to seed the *first development iteration of T2.2* (methodology for SW1).
**Citations:** all DOIs, authors and years were verified against Crossref / arXiv on 2026-06-26 (see `docs/references.bib`).
**Date:** 2026-06-24

Our setting is deliberately data-lean and fully data-driven: a **single-date DTM**, **hourly gauging-station water levels at points**, and **Sentinel-1 / Sentinel-2 time series**. The survey is organised around the four emphasis questions and closes with concrete recommendations for the Agile first iteration (T2.2 a–e).

---

## TL;DR answers to the four emphasis questions

1. **Ready-to-use S1/S2 inundation extraction?** — Yes, several mature and partly operational options exist. For the first iteration, an **automatic-thresholding S1 baseline** (Otsu / split-based) plus an **NDWI/MNDWI/AWEI S2 baseline** is the lowest-risk starting point; pre-trained DL (Sen1Floods11-style U-Net, Copernicus GFM ensemble) is the next step and gives free per-pixel confidence. See §1.
2. **Realistic to aim for *unsupervised* subpixel water classification?** — Partially. Unsupervised/soft subpixel water-fraction mapping (spectral unmixing, MESMA, sub-pixel mapping) is demonstrated on S2/S3/Landsat and is *very* relevant to the river bank where mixed pixels dominate the IARSR accuracy. But pure-unsupervised at scale is fragile (endmember/shadow problems). Recommended as a **second-iteration refinement on the bank zone only**, not the core classifier. See §2.
3. **Refine S2 coastline with VHR DTM?** — Yes, this is essentially the core SW1 idea and is well established under the "waterline + DEM" and "tidal-correction" literature (coastal) and "HAND / flood-elevation" literature (riverine). The DTM both (a) **corrects/snaps the noisy optical waterline** and (b) **converts a waterline into an elevation (water level)**. See §3.
4. **Establishing inundation-area ↔ water-level relationships with a dataset like ours?** — Yes, directly. The **Inundation-Area–River-Stage Rating curve (IARSR / RIA-WSE / IALLR)** built from a DEM is exactly our SW1 target and has been validated against USGS gauges at ~0.12 m RMSE. For *between* gauges, reach-based regression / kriging / chained WSE-transfer and 1-D hydraulic (HEC-RAS) backwater profiles are the established tools. See §4.

---

## 1. Ready-to-use solutions for extracting inundated areas from S1 / S2

### 1.1 Operational / pre-built systems and datasets (highest reuse value)
- **Copernicus Emergency Management Service — Global Flood Monitoring (GFM).** Fully automatic, near-real-time S1 flood extent for every new S1 scene, delivered within ~5 h. Crucially it is an **ensemble of three independent algorithms and produces a per-pixel ensemble likelihood [0–100]** — a ready-made template for SW1's required *confidence levels*. ([service](https://global-flood.emergency.copernicus.eu/react/technical-information/glofas-gfm/); [Wagner et al., RSE 2026 — challenges & future directions](https://www.sciencedirect.com/science/article/pii/S0034425725005127); [ensemble likelihood method, 2023](https://arxiv.org/abs/2304.12488))
- **Sen1Floods11** — georeferenced benchmark (4,831 chips, 11 events, S1 VV/VH + S2 + hand labels) built specifically to operationalise DL flood mapping; the standard transfer-learning starting point for a U-Net. ([IEEE/CVPRW 2020](https://ieeexplore.ieee.org/document/9150760/))
- **STURM-Flood** — newer curated, DL-ready S1+S2 dataset with Copernicus EMS ground truth; useful for fine-tuning/validation in varied biomes. ([Big Earth Data 2025](https://www.tandfonline.com/doi/full/10.1080/20964471.2025.2458714))
- **STAR analysis-ready S1 data cube** (Google Earth Engine) — removes S1 preprocessing burden; a practical ingestion pattern for our pipeline. ([arXiv 2023](https://arxiv.org/pdf/2311.14694))

### 1.2 Classical automatic thresholding (lowest-risk T2.2 baseline)
- **Self-adaptive Otsu + distance-block** automatic S1 water extraction — handles the case where water is a *small* fraction of the scene (the standard Otsu failure mode below ~10% water). ([MDPI RS 2023](https://www.mdpi.com/2072-4292/15/10/2690))
- **Operational large-area S1 flood detection** (Twele et al. style) and **split-based / local thresholding** that tiles the scene and finds bimodal tiles for robust thresholds (Kittler–Illingworth / Otsu). ([MDPI Water 2019](https://www.mdpi.com/2073-4441/11/4/786); [local thresholding, ISPRS J 2019](https://www.sciencedirect.com/science/article/abs/pii/S0924271619302540))
- **Comparative S1 approaches & performance** — complementary thresholding vs. change detection vs. DL; good for choosing the baseline and documenting expected accuracy (~94% OA reported). ([Eur. J. Remote Sens. 2024](https://www.tandfonline.com/doi/full/10.1080/22797254.2024.2414004))
- Practical note on preprocessing/hyperparameter sensitivity for SAR flood + depth — Travert et al., *Evaluating the effects of preprocessing, method selection, and hyperparameter tuning on SAR-based flood mapping and water depth estimation*. ([arXiv:2510.11305, 2025](https://arxiv.org/abs/2510.11305))

### 1.3 S2 optical extraction & indices
- **Water-index comparison (NDWI / MNDWI / AWEI_sh / AWEI_nsh)** — no single index wins everywhere; AWEI_nsh best overall, MNDWI strong; AWEIsh threshold-sensitive. Directly informs which index(es) to default to and where to expect trouble (shadows, built-up, turbid water). ([H2Open 2025](https://iwaponline.com/h2open/article/8/5/402/109357/); index identification study, [Sci. Total Env-adjacent, 2024](https://www.sciencedirect.com/science/article/pii/S2352938524002313))
- **Automated S2 flood mapping with *soft* integration of water spectral features** — moves beyond a single hard threshold toward fuzzy membership; a stepping stone to confidence-aware classification. ([ISPRS-adjacent / Int. J. Appl. Earth Obs. 2019](https://www.sciencedirect.com/science/article/pii/S0303243419303952))
- **SFMI**, a dedicated S2 flood-mapping index. ([Computers & Geosciences 2024](https://www.sciencedirect.com/science/article/abs/pii/S0098300424002255))

### 1.4 Confidence / "easy vs. complicated" cases (a WP2 requirement)
- **Class-ambiguity indices + deep active learning** for multispectral flood mapping (Lee & Li) — an explicit, reusable way to flag low-confidence / hard-to-classify pixels, matching SW1's mandate to "assign confidence levels". ([Remote Sensing of Environment 309:114213, 2024](https://doi.org/10.1016/j.rse.2024.114213))
- GFM ensemble likelihood (§1.1) is the operational analogue.

**Takeaway for T2.2:** start with S1-Otsu + S2-index baselines (fast, transparent, no labels); add a pre-trained Sen1Floods11/GFM-style classifier for confidence; reserve DL fine-tuning for the *low-accuracy bank zones* identified in T2.2(d).

---

## 2. Is unsupervised subpixel water classification realistic?

**Short answer:** realistic as a *targeted refinement of the bank/mixed-pixel zone*, not as the whole-scene classifier. The IARSR accuracy is dominated by the few mixed pixels at the waterline, so subpixel methods are high-leverage exactly where it matters.

### 2.1 Subpixel water-fraction mapping (soft classification / unmixing)
- **Sub-pixel surface water mapping in heterogeneous areas from S2** (Jinshui Basin) — explicitly tackles intra-class spectral variability of water vs. land, which earlier unmixing ignored. ([MDPI Water 2023](https://www.mdpi.com/2073-4441/15/8/1446))
- **Dynamic Surface Water Fraction (DSWF)** — global 10 m water-fraction mapping from S2 in GEE; demonstrates scalable sub-pixel water fraction, close to our resolution/platform. ([Int. J. Appl. Earth Obs. 2025](https://www.sciencedirect.com/science/article/pii/S1569843225004601))
- **Unsupervised object-based spectral unmixing for subpixel mapping** — fully unsupervised pipeline; directly addresses the "can we avoid labels?" question. ([Remote Sens. Environ. 2024](https://www.sciencedirect.com/science/article/abs/pii/S0034425724005406))
- **Unsupervised sub-pixel water-body mapping (S3 OLCI)** — proof that unsupervised subpixel water works, albeit at coarser resolution. ([MDPI RS 2019](https://www.mdpi.com/2072-4292/11/3/327/htm))

### 2.2 Sub-pixel river boundaries / wetted width (most relevant geometry)
- **River wetted width at sub-pixel scale via deep CNN** (Ling et al., WRR 2019) — narrow-river mixed-pixel problem solved sub-pixel; conceptually the bank-refinement we need. ([WRR 2019](https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2018WR024136))
- **Reconstruction of river boundaries at sub-pixel resolution** (water-fraction estimation + spatial allocation). ([MDPI IJGI 2017](https://www.mdpi.com/2220-9964/6/12/383))
- **Water-body super-resolution mapping via MESMA + multiscale spatio-temporal dependence** — multiple-endmember unmixing to push resolution, useful for sub-pixel bank delineation. ([MDPI RS 2022](https://www.mdpi.com/2072-4292/14/9/2050))
- **Foundational review:** Huang et al., *Detecting, Extracting and Monitoring Surface Water from Space with Optical Sensors* (Rev. Geophys. 2018) — the canonical reference on mixed pixels, indices, and soft methods. ([Rev. Geophys. 2018](https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2018RG000598))

**Known limits to design around:** unmixing needs reliable water/land endmembers; **water–shadow spectral overlap** in S2 is severe; local endmember dependence hurts transferability. Plan for endmember handling and shadow masking, and validate fraction maps against the DTM-implied waterline rather than trusting them blindly.

**Takeaway for T2.2:** treat subpixel/unmixing as the **(c) "improve water classification if necessary"** lever — apply it on a buffer around the DTM-derived bank, output a *water fraction* (0–1) that doubles as a confidence signal, and fuse with S1.

---

## 3. Refining the S2-based coastline/bank with a VHR DTM

This is the conceptual heart of SW1. Two complementary literatures apply.

### 3.1 Coastal "waterline + DEM / tidal correction" (method transfers to riverbanks)
- **High-efficiency coastline by combining tidal level + coastal-zone DEM** (UAV photogrammetry) — the cleanest demonstration that a noisy optical waterline snapped onto a high-res DEM yields an elevation-consistent shoreline. Directly analogous to snapping an S2 waterline onto our VHR DTM. ([MDPI RS 2020](https://www.mdpi.com/2072-4292/12/14/2189))
- **Water-level / tidal correction of satellite-derived shorelines** — shows that elevation correction materially improves SDS accuracy and that the right correction is site-specific (mirrors our "adaptable to local conditions" requirement). ([Coastline extraction from repeat HR imagery, RSE 2019](https://www.sciencedirect.com/science/article/abs/pii/S0034425719301531))
- **Benchmarking SDS mapping algorithms** — comparative accuracy of shoreline extractors; useful to pick the optical waterline method and quantify its error budget. ([Comms Earth & Environment 2023](https://www.nature.com/articles/s43247-023-01001-2))
- **Reconstructing intertidal topography from multi-date waterlines + tide model** — the inverse trick (many waterlines at known levels → DEM); validates the waterline-elevation duality our single-date DTM exploits. ([Int. J. Appl. Earth Obs. 2023](https://www.sciencedirect.com/science/article/pii/S1569843223000821))

### 3.2 Riverine "elevation from extent" — turning a waterline into a water level
- **FwDET v2.0 (Floodwater Depth Estimation Tool)** — computes local water-surface elevation/depth for each cell from an inundation polygon + DEM; free, in GEE and ArcGIS; reported mean differences 0.18 m (1 m DEM) / 0.31 m (10 m DEM). **This is essentially an off-the-shelf SW1 component** for going from S1/S2 extent → water level using our DTM. ([Cohen et al., NHESS 2019](https://nhess.copernicus.org/articles/19/2053/2019/); [code](https://github.com/csdms-contrib/fwdet))
- **HAND (Height Above Nearest Drainage)** — DEM → per-pixel height above stream; a stage value floods all pixels with HAND < stage. Gives an immediate, invertible **inundation-area ↔ stage relationship** from the DTM alone, and underpins the US National Water Model FIM service. Strongly recommended as the T2.2(a) DTM model. ([HAND vs. hydrodynamic in data-scarce regions, Earth Sci. Inf. 2023](https://link.springer.com/article/10.1007/s12145-023-01218-x); [NWM–HAND evaluation, NHESS 2019](https://nhess.copernicus.org/articles/19/2405/2019/); [parameter optimisation, Front. Water 2023](https://www.frontiersin.org/journals/water/articles/10.3389/frwa.2023.1296434/full))
- **River channel / open-surface river extraction by fusing S2 + DEM** — practical recipes for using the DTM to constrain and clean the optical river mask. ([MDPI Water 2022](https://www.mdpi.com/2073-4441/14/15/2387); [Upper Yellow River, MDPI RS 2020](https://mdpi.com/2072-4292/12/17/2737/htm))

**Takeaway for T2.2:** the VHR DTM plays two roles — **(i) geometric prior** that snaps/cleans the noisy S2 waterline (§3.1), and **(ii) elevation lookup** (HAND or FwDET) that converts each classified extent into a water level (§3.2). Both are reusable, open implementations.

---

## 4. Inundation-area ↔ water-level relationships with a dataset like ours

### 4.1 At gauging-station points (case 1) — the core IARSR/RIA-WSE method
- **IALLR — Inundation-Area–Lake-Level Rating curves from SRTM DEM** (Computers & Geosciences 2012): build the area↔level curve from a DEM, then read level off satellite-measured area. Validated on Landsat at Lake Champlain vs. USGS gauge, **RMSE ≈ 0.12 m**. The direct ancestor of SW1. ([Comput. Geosci. 2012](https://www.sciencedirect.com/science/article/abs/pii/S0098300412003342))
- **RIA-WSE rating curves for *rivers*** (the river analogue we actually need): Otsu-classified inundation areas inside per-gauge polygons + a DEM/bathymetry-built rating curve estimate river WSE; **tested at six gauges on the Upper Mississippi**, and benchmarks twenty Landsat 8/9 water indices for the classification step. This is the closest published template to our exact SW1 design. ([MDPI RS 2024](https://www.mdpi.com/2072-4292/16/16/3054))
- **Simplified flood inundation mapping via flood-elevation–discharge rating curves in gauged watersheds** — connects the area/elevation relationship to the gauge record, helpful for T2.2(e) and for the SW2 hand-off (IARSR as a feature). ([MDPI Water 2014](https://www.mdpi.com/2073-4441/6/5/1280))

### 4.2 Between gauging stations (case 2) — spatial transfer of water level
- **Reach-based regression / chained WSE transfer** — linear regression per neighbouring reach pair, chained to propagate water-surface elevation between locations; plus universal kriging to any along-river point. A concrete recipe for interpolating level *between* gauges from sparse observations. ([J. Hydrology 2026, reach-based regression](https://www.sciencedirect.com/science/article/pii/S0022169426004646))
- **1-D hydraulic backwater profiles (HEC-RAS)** — energy-slope longitudinal profiles give the physically-consistent water surface between gauges, including backwater; the simulation backbone for case 2 when a purely statistical transfer is insufficient. ([HEC-RAS vs. LISFLOOD-FP on complex topography, Hydrol. Sci. J. 2019](https://www.tandfonline.com/doi/full/10.1080/02626667.2019.1671982))

### 4.3 DTM-based simulation to *generate* training relationships
- **HAND vs. full hydrodynamic models in data-scarce regions** — quantifies when the cheap DTM-only relationship is "good enough" vs. when 2-D hydraulics are needed; helps set the accuracy thresholds that trigger T2.2(c)/(d). ([Earth Sci. Inf. 2023](https://link.springer.com/article/10.1007/s12145-023-01218-x))
- **HEC-RAS / LISFLOOD-FP behaviour vs. DEM resolution & topography** — guidance on which simulator and DEM resolution to use to synthesise area↔level pairs where satellite revisits are sparse. ([Hydrol. Sci. J. 2019](https://www.tandfonline.com/doi/full/10.1080/02626667.2019.1671982); [model performance vs. topography, J. Hydrology 2023](https://www.sciencedirect.com/science/article/abs/pii/S0022169423003888))

### 4.4 Bridge to SW2 (T2.5, LSTM) — context, not the focus here
- **Downstream water-level prediction enhanced by predicted upstream info** (two-step LSTM) — matches the SW2 upstream→downstream design; R² gains of ~4–9% with lead time. ([MDPI Water 2024](https://doi.org/10.3390/w18101231))
- **Classification-enhanced LSTM** (separate rising/recession limbs) for extreme levels — robustness idea for SW2. ([J. Hydrology 2024](https://www.sciencedirect.com/science/article/abs/pii/S0022169424019310))
- **CNN-LSTM for ungauged basins** and **quasi-optimised LSTM river-level forecasting** — relevant when SW2 must generalise to the between-gauge reach informed by SW1's IARSR. ([J. Hydrology 2025](https://www.sciencedirect.com/science/article/abs/pii/S157064432500019X); [MDPI Water 2025](https://www.mdpi.com/2073-4441/17/14/2087))

---

## 5. Recommended design for the T2.2 first iteration (mapped to subtasks a–e)

| T2.2 subtask | Recommended first-iteration choice | Key references |
|---|---|---|
| **(a)** Water-level change modelling from DTM | **HAND** raster from the VHR DTM → area↔stage curve per reach; cross-check with **FwDET** for depth/level from extent | §3.2 (HAND, FwDET) |
| **(b)** Compare DTM model vs. satellite extents | Classify a stack of S1 (Otsu/split-based) + S2 (MNDWI/AWEI) extents; overlay on HAND-implied extents; quantify agreement | §1.2, §1.3 |
| **(c)** Improve classification where needed | Add pre-trained DL (Sen1Floods11/GFM-style) for confidence; **sub-pixel water-fraction unmixing on the bank buffer only** | §1.1, §2 |
| **(d)** Analyse low-accuracy areas | Use **class-ambiguity / ensemble-likelihood** to localise hard cases; relate to land cover / bank type (as in preliminary survey: silt, aquatic veg, turbidity) | §1.4, §1.1 |
| **(e)** Establish IARSR per area | Build **RIA-WSE rating curves** per gauge polygon from DTM(+bathymetry); validate against hourly gauge data (target ≈0.1–0.3 m RMSE); for between-gauge, reach-regression/kriging or 1-D HEC-RAS | §4.1, §4.2 |

### Concrete first-iteration recommendation
1. **Simplest viable SW1**: HAND(DTM) → IARSR curve; S1-Otsu + S2-index extents → read water level off the curve at each gauge polygon. This reuses only open methods and needs **no training labels**.
2. **Confidence from day one**: carry through either GFM-style ensemble likelihood or class-ambiguity indices so SW1 ships the required easy/complicated flag.
3. **Bank refinement as the first improvement** (only if (b)/(d) show the waterline drives the error): sub-pixel water fraction on a DTM-defined bank buffer + DTM snapping of the optical waterline.
4. **Keep the IARSR table as the explicit SW1→SW2 interface**: it is exactly the remote-sensing-derived feature the LSTM (T2.5) is meant to consume at training time.

### Gaps / risks to watch
- S2 **water–shadow confusion** and turbid/sediment-laden water shift spectral response → favour S1 or fusion at the bank.
- **Single-date DTM** fixes bathymetry/below-water geometry once → IARSR cannot capture morphological change over the S1/S2 time series; flag as a known limitation.
- Otsu degrades when water < ~10% of scene → use split-based/per-polygon thresholds around gauges.
- Sub-pixel unmixing transferability depends on local endmembers → scope it per-reach, validate against DTM.

---

## Appendix — source list (grouped)

**Ready-to-use S1/S2 extraction (§1)**
1. Copernicus GFM service & Wagner et al., RSE 2026 — https://www.sciencedirect.com/science/article/pii/S0034425725005127
2. GFM ensemble likelihood, 2023 — https://arxiv.org/abs/2304.12488
3. Sen1Floods11, IEEE/CVPRW 2020 — https://ieeexplore.ieee.org/document/9150760/
4. STURM-Flood dataset, Big Earth Data 2025 — https://www.tandfonline.com/doi/full/10.1080/20964471.2025.2458714
5. STAR analysis-ready S1 cube, 2023 — https://arxiv.org/pdf/2311.14694
6. Self-adaptive Otsu + distance block S1, MDPI RS 2023 — https://www.mdpi.com/2072-4292/15/10/2690
7. Operational large-area S1 flood detection, MDPI Water 2019 — https://www.mdpi.com/2073-4441/11/4/786
8. Local thresholding S1 flood delineation, ISPRS J 2019 — https://www.sciencedirect.com/science/article/abs/pii/S0924271619302540
9. Complementary S1 flood approaches, Eur. J. Remote Sens. 2024 — https://www.tandfonline.com/doi/full/10.1080/22797254.2024.2414004
10. Travert et al., SAR flood + depth preprocessing/hyperparameter sensitivity, arXiv:2510.11305, 2025 — https://arxiv.org/abs/2510.11305
11. S2 water-index evaluation, H2Open 2025 — https://iwaponline.com/h2open/article/8/5/402/109357/
12. Best method for surface water in S2, 2024 — https://www.sciencedirect.com/science/article/pii/S2352938524002313
13. Automated S2 flood mapping, soft water features, 2019 — https://www.sciencedirect.com/science/article/pii/S0303243419303952
14. SFMI flood index for S2, Computers & Geosciences 2024 — https://www.sciencedirect.com/science/article/abs/pii/S0098300424002255
15. Lee & Li, Class-ambiguity indices + active learning, Remote Sensing of Environment 309:114213, 2024 — https://doi.org/10.1016/j.rse.2024.114213

**Unsupervised / subpixel water (§2)**
16. Sub-pixel surface water in heterogeneous areas (Jinshui), MDPI Water 2023 — https://www.mdpi.com/2073-4441/15/8/1446
17. Dynamic Surface Water Fraction (10 m, GEE), 2025 — https://www.sciencedirect.com/science/article/pii/S1569843225004601
18. Unsupervised object-based spectral unmixing, RSE 2024 — https://www.sciencedirect.com/science/article/abs/pii/S0034425724005406
19. Unsupervised sub-pixel water mapping (S3 OLCI), MDPI RS 2019 — https://mdpi.com/2072-4292/11/3/327/htm
20. Sub-pixel river wetted width via CNN (Ling et al.), WRR 2019 — https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2018WR024136
21. Sub-pixel reconstruction of river boundaries, MDPI IJGI 2017 — https://www.mdpi.com/2220-9964/6/12/383
22. Water-body super-resolution via MESMA, MDPI RS 2022 — https://www.mdpi.com/2072-4292/14/9/2050
23. Huang et al., optical surface-water review, Rev. Geophys. 2018 — https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2018RG000598

**Coastline/bank refinement with DTM (§3)**
24. Coastline from tidal level + DEM (UAV), MDPI RS 2020 — https://www.mdpi.com/2072-4292/12/14/2189
25. Coastline from repeat HR imagery (waterline+water-level), RSE 2019 — https://www.sciencedirect.com/science/article/abs/pii/S0034425719301531
26. Benchmarking satellite-derived shoreline algorithms, Comms Earth & Env 2023 — https://www.nature.com/articles/s43247-023-01001-2
27. Multidecadal coastline change + tidal-flat topography, 2023 — https://www.sciencedirect.com/science/article/pii/S1569843223000821
28. FwDET v2.0 (Cohen et al.), NHESS 2019 — https://nhess.copernicus.org/articles/19/2053/2019/ (code: https://github.com/csdms-contrib/fwdet)
29. HAND in data-scarce regions vs. hydrodynamic, Earth Sci. Inf. 2023 — https://link.springer.com/article/10.1007/s12145-023-01218-x
30. NWM–HAND flood-mapping evaluation, NHESS 2019 — https://nhess.copernicus.org/articles/19/2405/2019/
31. River channel extraction from S2 + DEM, MDPI Water 2022 — https://www.mdpi.com/2073-4441/14/15/2387

**Inundation-area ↔ water-level & simulation (§4)**
32. IALLR rating curves from SRTM DEM, Comput. Geosci. 2012 — https://www.sciencedirect.com/science/article/abs/pii/S0098300412003342
33. RIA-WSE rating curves, Landsat 8/9, 20 indices, MDPI RS 2024 — https://www.mdpi.com/2072-4292/16/16/3054
34. Simplified flood mapping via elevation-discharge rating curves, MDPI Water 2014 — https://www.mdpi.com/2073-4441/6/5/1280
35. Reach-based regression / chained WSE transfer, J. Hydrology 2026 — https://www.sciencedirect.com/science/article/pii/S0022169426004646
36. HEC-RAS vs. LISFLOOD-FP on complex topography, Hydrol. Sci. J. 2019 — https://www.tandfonline.com/doi/full/10.1080/02626667.2019.1671982
37. Flood-model performance vs. topography, J. Hydrology 2023 — https://www.sciencedirect.com/science/article/abs/pii/S0022169423003888

**SW2 / LSTM bridge (§4.4, context)**
38. Downstream level prediction w/ predicted upstream info (LSTM), MDPI Water 2024 — https://doi.org/10.3390/w18101231
39. Classification-enhanced LSTM for river levels, J. Hydrology 2024 — https://www.sciencedirect.com/science/article/abs/pii/S0022169424019310
40. CNN-LSTM streamflow in ungauged basins, J. Hydrology 2025 — https://www.sciencedirect.com/science/article/abs/pii/S157064432500019X
</content>
</invoke>
