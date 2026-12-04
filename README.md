# Regional PyPSA-Earth model: Thailand, Lao PDR, Cambodia and Peninsular Malaysia

Model setup, input data, scripts and result summaries for the papers listed below (all by M. Ilyas, N. Suyaroj and C. Kuensaen).
The main reference for the model is the first one:

> Ilyas, M., Suyaroj, N., Kuensaen, C. *Cross-border trade, batteries and demand flexibility in Thailand's power
> transition to 2050: a regional, multi-weather-year assessment* (manuscript in preparation for *Energy Strategy Reviews*).

The model is an hourly, 13-node representation of the power systems of Thailand (6 nodes, calibrated as in the
companion repository [pypsa-earth-thailand](https://github.com/milyas009/pypsa-earth-thailand)), Lao PDR (3),
Cambodia (2) and Peninsular Malaysia (2), built with [PyPSA-Earth](https://github.com/pypsa-meets-earth/pypsa-earth)
v0.10.0. It compares contract-based imports (ISO), existing grid-to-grid ties (BIL) and expanded corridors (REG) in
2037 and 2050, under national-plan (PLAN) and least-cost (CAP) capacity limits, price-based and must-take Lao
contracts, weather years 2020, 2022 and 2025, and within-day demand flexibility in Thailand (26 runs).

## Contents

| Path | Content |
|---|---|
| `config_REG2037_M0.yaml` | regional overlay on top of the Thai `config.yaml` (countries, GADM subregions for Malaysia, 15 clusters before removing Borneo, plant filter) |
| `config_REG2037_w2020.yaml`, `config_REG2037_w2025.yaml` | weather-year overlays; reuse the base busmap (`data/custom_busmap_elec_s_15.csv`) so that all years have the same nodes |
| `data/thailand/custom_powerplants_TH_regional.csv` | Thai plant list (Hongsa removed; it is in the Lao database entry) |
| `data/thailand/agg_p_nom_minmax_REG_{PLAN,CAP}_{2037,2050}.csv` | capacity limits by country and technology (sources in the paper, Table A.1) |
| `data/ssp2-2.6/2037/era5_YYYY/Asia.csv` | hourly demand profiles for Thailand, Cambodia and Malaysia (annual totals are set in the solve script) |
| `thailand/solve_regional.py` | scenario definitions (blocks A-D, calibration) and solving |
| `thailand/analyze_regional.py` | indicators per country and region |
| `thailand/calibrate_regional_2022.py` | comparison of the 2022 run with observed generation |
| `thailand/build_regional_demand.py`, `thailand/build_regional_demand_weather.py` | demand files for the region and the weather years |
| `thailand/build_subregion_shapes.py` | subregion shapes for Peninsular Malaysia and Borneo with PyPSA-Earth's own functions |
| `thailand/build_cutouts.py` | ERA5 cutouts month by month (`REG` extent covers the region) |
| `thailand/make_tables_regional.py`, `thailand/make_figures_regional.py` | tables and figures of the paper |
| `results/REG2037_M0/scenarios/` | result summaries (CSV) for all 26 runs and the 2022 calibration; `sensitivity_lao_price.csv`: contract price of the Lao hydropower imports at 45, 55 and 65 EUR/MWh (runs `S_LAOP*`) |

Solved networks and ERA5 cutouts (about 1.25 GB per year) are not included; they can be regenerated with the
steps below.

## Reproducing the results

```bash
# 1. PyPSA-Earth v0.10.0 and its environment
git clone https://github.com/pypsa-meets-earth/pypsa-earth.git
cd pypsa-earth && git checkout v0.10.0
conda env create -f envs/environment.yaml && conda activate pypsa-earth

# 2. copy the Thai repository first, then this one (same relative paths; this one overrides the demand files)
cp -r /path/to/pypsa-earth-thailand/{config*.yaml,data,thailand} .
cp -r /path/to/pypsa-earth-thailand-regional/{config_REG*.yaml,data,thailand} .

# 3. Thai 2022 calibration run of the companion repository (its fuel prices are reused for the regional 2022 run)
snakemake networks/TH2022_calib/elec_s_6_ec_lcopt_CCL.nc --configfile config_TH2022_calib.yaml --cores 4
python thailand/solve_thailand.py CALIB2022

# 4. weather data (Copernicus CDS account required, ~/.cdsapirc)
python thailand/build_cutouts.py REG 2020 2025    # -> cutouts/cutout-20XX-era5-REG.nc
# base year 2022: the South-East Asia cutout of the companion repository (cutouts/cutout-2022-era5-SEA.nc)

# 5. regional networks
snakemake networks/REG2037_M0/elec_s_15_ec_lcopt_CCL.nc --configfile config_REG2037_M0.yaml --cores 4
#    (if the subregion shapes are empty: python thailand/build_subregion_shapes.py REG2037_M0 config_REG2037_M0.yaml)
cp resources/REG2037_M0/bus_regions/busmap_elec_s_15.csv data/custom_busmap_elec_s_15.csv   # included already
snakemake networks/REG2037_w2020/elec_s_15_ec_lcopt_CCL.nc --configfile config_REG2037_M0.yaml config_REG2037_w2020.yaml --cores 4
snakemake networks/REG2037_w2025/elec_s_15_ec_lcopt_CCL.nc --configfile config_REG2037_M0.yaml config_REG2037_w2025.yaml --cores 4
snakemake resources/REG2037_M0/costs_2050_elec.csv --configfile config_REG2037_M0.yaml --cores 1   # 2050 technology data

# 6. solve (Gurobi was used; other LP solvers supported by linopy work as well)
python thailand/solve_regional.py CAL2022
python thailand/solve_regional.py A_ISO_PLAN_2037 A_ISO_CAP_2037 A_BIL_PLAN_2037 A_BIL_CAP_2037 A_REG_PLAN_2037 A_REG_CAP_2037 \
       A_ISO_PLAN_2050 A_ISO_CAP_2050 A_BIL_PLAN_2050 A_BIL_CAP_2050 A_REG_PLAN_2050 A_REG_CAP_2050
python thailand/solve_regional.py B_ISO_CAP_2037 B_BIL_CAP_2037 B_REG_CAP_2037 B_ISO_CAP_2050 B_BIL_CAP_2050 B_REG_CAP_2050
python thailand/solve_regional.py C_ISO_CAP_2037_w2020 C_REG_CAP_2037_w2020 C_ISO_CAP_2037_w2025 C_REG_CAP_2037_w2025
python thailand/solve_regional.py D_REG_CAP_2037_DSM5 D_REG_CAP_2037_DSM10 D_REG_CAP_2050_DSM5 D_REG_CAP_2050_DSM10

# 7. indicators, tables and figures
python thailand/calibrate_regional_2022.py
python thailand/analyze_regional.py <all 26 scenario names above>
PAPER_DIR=paper_outputs_P2 python thailand/make_tables_regional.py
PAPER_DIR=paper_outputs_P2 python thailand/make_figures_regional.py
```

## Scenario names

| Name | Meaning |
|---|---|
| `A_{ISO,BIL,REG}_{PLAN,CAP}_{2037,2050}` | core runs: trade case x capacity limits x year (weather 2022) |
| `B_{ISO,BIL,REG}_CAP_{2037,2050}` | contracted Lao hydropower must-take (at least 60 % of capacity over the year) |
| `C_{ISO,REG}_CAP_2037_w{2020,2025}` | weather years 2020 (dry) and 2025 (wet) |
| `D_REG_CAP_{2037,2050}_DSM{5,10}` | 5 % or 10 % of Thai demand shiftable within the day |
| `CAL2022` | regional 2022 calibration run (observed fleet and demand) |

## Data sources

Interconnections: ASEAN Centre for Energy (2024). Demand: Ember yearly electricity data and ERIA Energy Outlook and
Energy Saving Potential in East Asia 2025. Capacity limits: draft PDP2024 and PDP2026 (Thailand), national plans and
published potentials for the neighbours, ERIA EAS Outlook 2023 Cambodia chapter (2050), Malaysia's National Energy
Transition Roadmap and Renewable Energy Roadmap. Calibration: Ember; Peninsular Malaysia from UNCTAD (Salleh, 2025)
and the Energy Commission. Costs: PyPSA technology-data v0.15.0 (2035, 2050). Weather: ERA5 (Copernicus Climate
Change Service). Full references are given in the paper.

## Licence

Code (`thailand/`): AGPL-3.0-or-later, as PyPSA-Earth. Data, configuration and results: CC BY 4.0. See `LICENSES/`.

## Citation

Please cite the paper (see `CITATION.cff`) and PyPSA-Earth (Parzen et al., 2023, *Applied Energy* 341, 121096).

## Further studies with the same model

| Study | Scripts | Result summaries |
|---|---|---|
| Renewable energy droughts in a monsoon climate: frequency, regional complementarity and flexibility needs for Thailand and its neighbours (manuscript in preparation for *Energy Reports*) | `thailand/p3_build_profiles.py`, `p3_extract.py`, `p3_analyze.py`, `p3_watch.py` (ten weather years 2016–2025), `p3_robustness.py` (alternative index, event definition and common threshold; `R_*.csv`), `make_p3_outputs.py`, `text_numbers_p3.py`; weather-year overlays `config_REG2037_wYYYY.yaml` | `results/P3/` (daily and hourly series per year, analysis tables) |
| Adequacy of a regional power system designed for an average year in compound energy droughts (prepared for iEECON 2027) | blocks C and E of `thailand/solve_regional.py` (drought years 2016 and 2024; fixed-capacity stress test), `c1_numbers.py`, `make_c1_outputs.py`; demand files `data/ssp2-2.6/2037/era5_2016`, `era5_2024` | `results/C1/` |
| The cost of operational security in a solar-led power system: inertia, non-synchronous penetration and reserves (manuscript for *Electric Power Systems Research*) | security constraints `thailand/p4_security.py` (relaxed unit commitment, minimum inertia, reserve, SNSP limit, grid-forming batteries), scenarios `P4_*` in `solve_regional.py`, `p4_metrics.py`, `p4_numbers.py`, `make_p4_outputs.py` | `results/P4/` (hourly SNSP and inertia of the base runs, summary of all constrained runs) |
| Who gains from regional power trade? Prices, rents and the sharing of gains between Thailand, Lao PDR, Cambodia and Peninsular Malaysia (manuscript for *Energy for Sustainable Development*) | `thailand/p5_distribution.py` (country accounts of 34 solved runs: consumer payments at nodal prices, net cost of supply, rents, Thai CO2-cap rent; checks), `make_p5_outputs.py` (tables, figures, text numbers, diagnostics) | `results/P5/` (country accounts, changes between cases, flows by country pair, checks, diagnostics) |

The solved networks are not included; each run is reproduced with `python thailand/solve_regional.py <scenario>` after building the networks as described above (weather-year networks with the overlay of that year).
