# Cooling at risk: the permanence risk of carbon dioxide removal in units of avoided warming

This repository holds the analysis code and the derived results of the article *Cooling at risk: the permanence risk of carbon dioxide removal in units of avoided warming*. The scripts measure the reversal risk of carbon dioxide removal (CDR) in units of the avoided warming that a contract delivers (cooling at risk, CoaR, and cooling expected shortfall, CoES) instead of units of stored carbon; reproduce the forest benchmark of Lee et al.; estimate the response of the observed fire loss of forests in the western United States, south-east Australia and the Mediterranean to fire-season temperature; simulate the century loss of afforestation, soil carbon, geological storage, biochar, wood products and BECCS with that response, with fuel ceilings from the historical fire regime, and with a coupled reversal-climate simulator; test the buffers retrospectively; build least-cost portfolios under a CoES budget with their marginal (Euler) buffer rates; and draw the figures and tables of the article.

The analysis of the pilot region (1,803 forest cells of California, Oregon and Washington) builds on the hazard model, the dependence model and the derived arrays of the companion repository https://github.com/yuan-yajing/CDR (the article on spatially correlated reversal risk, ref. Yuan et al. 2026 in the article).

## Repository layout

```
.
├── analysis/                    analysis code (Python 3.12 and R 4.6.1)
│   ├── NN_*.py, NNx_*.py          numbered analysis scripts (00-45); *_lag.py repeat an analysis under the
│   │                              booking-weighted fire-temperature convention ("lag") used in the article
│   ├── *.R, *.ps1                 INLA fits of the hazard models and their PowerShell drivers
│   ├── coar_core.py               shared functions: cooling kernel, lost shares, CoaR and CoES
│   ├── fig*.py, fig_coar_*.py     figures of the article and the shared figure style and map modules
│   ├── si_tab_*.py, tools_make_*  generators of the Supplementary Tables and Extended Data Table 1
│   ├── tests_*_smoke.py           smoke tests of the coupled simulator (03) and the portfolio programme (07)
│   └── tools_*.py, tools_*.sh     download helpers, data probes and checks
├── out/                         derived results: the summaries (*.txt) and arrays (*.npz, *.npy, *.json) that
│                                the figure and table scripts read, the fixed effects of the INLA fits
│                                (*_fixed.csv), m1_cells.csv and out/fig_cache/portfolio_cells.npz
├── requirements.txt, R_packages.txt
└── LICENSE
```

The scripts load each other by file path (`importlib.util.spec_from_file_location`), and the `_lag`, `_e19` and many later scripts run earlier scripts unchanged with other inputs. Comments that cite "RP(7)" (sections, equations, items M1-M5 and D4) refer to the research plan of the project; the published Methods describe the same quantities. "cur" denotes the fire-temperature convention of the booking year and "lag" the booking-weighted convention of the article.

## Paths

The scripts use the absolute paths of the computer on which the analyses were run:

- `D:/download/CoaR` (also written `D:\download\CoaR`) is the root of this repository: `analysis/` and `out/` as here, plus `data/` and `data_ext/` (downloaded inputs, not included), `refs/` (the replication package of Lee et al.) and `paper/` (the manuscript, into which the figure and table scripts write; figures go to `paper/figures_draft/` unless the environment variable `COAR_FIG_DIR` names another folder).
- `C:/Users/DELL/Desktop/MSD-data` (also `C:\Users\DELL\Desktop\MSD-data`) is the working folder of the companion repository: its `analysis/` scripts and derived arrays (`analysis/out/wu/`), the base-paper package (`base_repo/cipo_min`) and its raw data folders.

To run the code elsewhere, replace both prefixes in both spellings, for example with
`grep -rlE 'D:[/\\]download[/\\]CoaR|MSD-data' analysis | xargs sed -i -e 's#D:/download/CoaR#/path/to/cdr-coar#g' ...`.

## Inputs from the companion repository

Read from `C:/Users/DELL/Desktop/MSD-data` (scripts and outputs of https://github.com/yuan-yajing/CDR; its README describes how they are made):

| Input | Made by (companion repository) | Read by (here) |
|---|---|---|
| `analysis/88_real_portfolio_west.py`, `90_plan_portfolio_west.py`, `130_tail_dependence.py`, `131_annual_engine.py`, `62_gfc_by_driver.py` | scripts loaded by file path | 00, 20, 29, 30b, 31, 43a and coar_core |
| `analysis/out/wu/inla_pacific_cells.csv` (the 1,803 pilot cells), `cox_pacific.csv`, `cox_hazard.npz`, `cox_<response>_<last>_60_clim_{fixed,u,year}.csv`, `landfire_hazard.npy` | 91_inla_prepare, 105_cox_prepare, 105_cox_fit.R, 105_cox_pilot and 105b_cox_floor, 106 | the pilot hazard: 04b, 05, 05c, 08a, 09, 10, 11, 28a, 28c, 30b, 34_common and others |
| `analysis/out/wu/tail_dependence_pilot.npz` | 130 | t copula of the pilot: 29, 39 |
| `analysis/out/wu/isimip_fire_multiplier.npz`, `drought_disturbance_multiplier.npz`, `cmip6_deltas.nc`, `cmip6_cache/`, `cmip6_spei/`, `fwi_annual_025.npz` | 86, 87, 53, 53, 78, 73 | process-model multipliers (20, 30b), CMIP6 warming (03, 09, 14, 22, 30b, 45, coar_core) and drought (34c, 44b), fire weather (28a) |
| `analysis/out/wu/gee_global_8km.nc`, `gfc_fire_other_global.nc`, `pacific_fire_other_16km.npz`, `analysis/out/holdout/obs/pacific_fire_other_16km_holdout.npz` | 58, 113, 89, 141a | loss records: global map 20, regions 25 and 26b, holdout 43a, pilot 08a, 29, 40c |
| `base_repo/cipo_min/` | copies of `cipo/climate.py`, `expsum.py`, `profiles.py` of https://github.com/rostamimasoud/CDR_v1 (with an empty `__init__.py`) | 00, 01, coar_core (AR6 cooling kernel) |
| `spei/spei12.nc`, `dem/etopo2022_*.nc`, `effis/`, `effis_request_2026/`, `extracted/australia_gdb/`, `mtbs_raw/`, `protocols/inputs/census/` | raw data folders of the companion repository | SPEI 34c, 35a, 44b; ETOPO 40a and the maps; fire perimeters 25 and 27; Census boundaries fig_coar_map |

## Raw datasets used directly

| Dataset | Scripts | Source |
|---|---|---|
| ERA5 monthly 2-m temperature | 04a, 26a | Copernicus CDS `reanalysis-era5-single-levels-monthly-means` (key from `~/.cdsapirc`) |
| IPCC WGI Interactive Atlas, CMIP6 monthly tas (v2.0-final) | 14_fetch_atlas.sh, 15_fetch_atlas_grid.py, 15_fetch_parallel.sh | https://doi.org/10.24381/cds.5292a2b0; https://github.com/IPCC-WG1/Atlas |
| Global Forest Change v1.13 (2025) lossyear tiles | tools_43_fetch.sh, 43a | https://storage.googleapis.com/earthenginepartners-hansen/GFC-2025-v1.13 |
| GLAD global land cover and land use 2000 (v2) | tools_44_fetch_glclu.sh, 44c | https://storage.googleapis.com/earthenginepartners-hansen/GLCLU2000-2020 |
| MODIS burned area MCD64A1 C6.1 (monthly shapefiles) | tools_fetch_mcd64.sh, 41 | sftp://fuoco.geog.umd.edu/data/MODIS/C61/MCD64A1/SHP (public account documented by the product) |
| USDA Forest Service Insect and Disease Survey | tools_fetch_ids.py, 40c | https://apps.fs.usda.gov/arcx/rest/services/EDW/EDW_InsectandDiseaseSurvey_01/MapServer |
| Global Forest Age Dataset v1.1 | 40a | https://doi.org/10.1594/PANGAEA.897392 |
| LANDFIRE 2016 Remap fire return intervals | through `landfire_hazard.npy` of the companion repository (05, 08a, 10 and others) | https://landfire.gov |
| Lee et al. replication package (burn fractions, Storage Security Calculator) | 01 and coar_core | https://doi.org/10.5281/zenodo.22877463 (in `refs/lee2026_zenodo/x`) |
| EFFIS burnt areas 2016-2025 (public) and 2000-2015 (provided by the JRC on request; not redistributed) | 25, 27 | https://forest-fire.emergency.copernicus.eu |
| Natural Earth 1:50m coastline | tools_ne_install.py, fig_coar_map_global, fig_ed_global_e19 | https://www.naturalearthdata.com |
| Cost data of Busch et al. (2024) and Austin et al. (2020) (probes of regional cost curves; not used in the article) | tools_cost_*.py | the supplementary data of the two articles |

## Derived results in `out/`

`out/` holds the summaries and arrays written by the analysis scripts and read by the figure and table scripts, so that the figures and tables can be redrawn without rerunning the fits and simulations. Most file names start with the number of the script that writes them; `_lag` marks the convention of the article. Of the INLA fit tables (`*.csv`) only the fixed-effect summaries (`*_fixed.csv`, read by the summaries, figures and Supplementary Tables) and the cell table `m1_cells.csv` (Extended Data Fig. 4) are included.

Not included:

- the other INLA tables (random effects, hyperparameters, data files; about 2,500 files, rewritten by the R scripts and their drivers) and the posterior samples of `out/post/` (34a);
- run logs and smoke-test outputs;
- the map caches of `out/fig_cache/` other than `portfolio_cells.npz` (rebuilt from ETOPO 2022, GISCO and the Census boundaries the first time a map is drawn);
- `27_perimeter_rates.npz`, whose Mediterranean rates come from the EFFIS perimeters of 2000-2015 that the JRC provides on request.

## Running

Each script states its inputs, outputs and command line in its docstring or header. Python scripts were run as `python -E -P <script>`, or `python -I <script>` where the docstring says so; R scripts as `Rscript <script> <arguments>`. The PowerShell drivers (`*.ps1`) start the R fits, and the longer simulator runs, several in parallel.

The scripts run in numeric order, with two exceptions added with the lag convention: 08c needs the history fits of 36 (`36_estimators_lag.py prepare`, then `08c_fits_lag.ps1`), and 24b needs the pilot fits of 30a (`30a_fits.ps1`). The groups below list the scripts by topic:

| Topic | Scripts |
|---|---|
| Units, stores and the benchmark of Lee et al. | 01, 02, 21, tools_make_edtable |
| Coupled reversal-climate simulator | 00, 03 (tests_03_smoke), 04e_m1_coupling.ps1, 33_lag_coupling.ps1 |
| Temperature response of the pilot hazard (M1) | 04a, 04b, 04c_m1_fit.R, 04d, 25, 25b, 41, 33_lag_chain (33_lag_run.ps1), 33_lag_compare |
| Fire-season warming | 14_fetch_atlas.sh, 14, 14b, 14c, 15_fetch_atlas_grid (15_fetch_parallel.sh), 15b, run_fire_season.ps1 |
| Hazard estimators | 05, 05b_hist_prepare, 05b_cox_hist_fit.R (05b_run.ps1), 05c, 36_estimators_lag with 36_cox_hist_fit_lag.R, 40a, 40b, 40c |
| Century responses, fuel ceilings and uncertainty | 09 (09_fit.R, 09_fits.ps1), 10, 22, 37, 23, 24, 24b, 34_common, 34a_posterior_samples.R, 34b, 34b2, 34c_prepare, 34c_m1_eq11.R, 34c, 34d, 35a (35a_m1_eq11_lag.R), 35b, 45 |
| Retrospective buffer test | 08a (08a_fits.ps1), 08c (08c_fits_lag.ps1), 33b |
| Other fire regions | 26a, 26b, 26c_m1_fit_region.R (26c_fits.ps1), 26d, 26e_loyo_fits.ps1, 26f, 26g, 27, 28a, 28b_cox_fit_region.R (28b_fits.ps1), 28c, 29, 30a_m1_mediated_region.R (30a_fits.ps1), 30b, 31, 32a_rolling_fits.ps1, 32b, 38, 39, 42, 43a, 43b, 44a, 44b (44b_m1_eq11_region.R), 44c, 44d |
| Portfolio programme | 07 (tests_07_smoke), 07b, 11, 12, 13 |
| Global map | 20 |
| Supplementary Tables | tools_make_si_tables_lag.py with si_tab_a.py to si_tab_k.py and si_tab_common.py |

`34b_diag_b0.R` and most `tools_*.py` are diagnostics and data probes that the results do not depend on.

## Figures of the article

| Figure | Script | Uses |
|---|---|---|
| Fig. 1 | fig1_units_e19.py | fig1_units.py |
| Fig. 2 | fig2_response_e19.py | fig2_temperature_lag.py |
| Fig. 3 | fig3_regions_e19.py | si_tab_f.py, si_tab_g.py |
| Fig. 4 | fig4_coupling_e19.py | fig4_coupling_lag.py |
| Fig. 5 | fig5_portfolio_e19.py | fig5_portfolio_lag.py, fig_coar_map.py, tools_fig_cache.py |
| Extended Data Fig. 1 | fig_ed_global_e19.py | fig_ed5_global.py, fig_coar_map_global.py |
| Extended Data Fig. 2 | fig_ed_estimators_e19.py | fig3_estimators_lag.py |
| Extended Data Fig. 3 | fig_ed_history_e19.py | fig_ed2_history_lag.py |
| Extended Data Fig. 4 | fig_ed_saturation_e19.py | fig_ed3_saturation_lag.py |
| Extended Data Fig. 5 | fig_ed1_retro_lag.py | |
| Extended Data Fig. 6 | fig_ed_soilgeo_e19.py | fig_ed4_soilgeo.py |

Most `_e19` scripts draw the figure with the script of the last column and then remove the value labels that the axes already show (`fig_axisnum_e19.py`). `fig3_regions_e19.py` draws the fire response and century risk of the three fire regions from the tables of `si_tab_f.py` and `si_tab_g.py`; `fig_ed_global_e19.py` draws the global map in the Robinson projection from the output of 20. `fig_coar_style.py` holds the shared style (Arial, 183 mm width, vector PDF, PNG at 1,200 dpi or 600 dpi for maps). `tools_fig_audit.py` checks print size, resolution, font sizes, panel labels, overlapping text and text on colour.

## Licence

The code is released under the MIT licence (`LICENSE`). The derived results in `out/` remain subject to the terms of the datasets they are computed from (see the data availability statement of the article).
