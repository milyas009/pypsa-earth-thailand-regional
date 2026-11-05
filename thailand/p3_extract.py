"""
P3: hourly resource and demand series per country for every weather year (no optimisation).

Per year and country (TH, LA, KH, MY = Peninsular Malaysia):
- solar and onshore-wind capacity factors: PyPSA-Earth renewable profiles (land eligibility, module and turbine as in
  P1/P2), averaged over the bus regions of each country and of each of the 15 nodes of the regional model (same busmap
  as P2) with the weights that PyPSA-Earth uses when it clusters the network (profile variable 'weight'), so that the
  node values equal the availability of the solved P2 networks and fixed fleets can be placed at their nodes;
- hydropower inflow (MW): hourly shape from the PyPSA-Earth inflow of the country's plants (peninsular plants only for
  Malaysia); annual amount = inflow of the P2 base run (A_REG_CAP_2037, after the P2 yield calibration) x the observed
  hydropower ratio of the year relative to 2022 (Ember), because PyPSA-Earth normalises every year to the same
  statistics (IRENA 2023). Ratio = yield per GW (generation / year-end capacity), Thailand generation (constant
  capacity), as in P1/P2; 2020 and 2025 take the P2 values (solve_regional.WEATHER_HYDRO);
- demand (MW): the 2037 demand of the P2 base run (2022 shape), re-dated to the weather year (29 Feb copied from
  28 Feb and rescaled to the same annual total, as in P2).
Times are UTC.

Usage (from the model root, pypsa-earth environment):
    python thailand/p3_extract.py [years]        (default: all years with profiles, 2016-2025)
Writes results/P3/series_YYYY.nc and results/P3/hydro_ratios.csv.
"""

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pypsa
import xarray as xr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "thailand"))
import solve_regional as sr  # noqa: E402

logging.disable(logging.WARNING)
OUT = ROOT / "results/P3"
COUNTRIES = ["TH", "LA", "KH", "MY"]
EMBER = ROOT.parent / "_external/ember/yearly_full_release_long_format.csv"
ISO3 = {"TH": "THA", "LA": "LAO", "KH": "KHM", "MY": "MYS"}
BASE_RUN = ROOT / "results/REG2037_M0/scenarios/A_REG_CAP_2037.nc"


def run_name(year):
    return "REG2037_M0" if year == 2022 else f"REG2037_w{year}"


def peninsular(df, lon="x"):
    """Rows outside Malaysian Borneo (the regional model keeps only Peninsular Malaysia)."""
    return ~((df["country"] == "MY") & (df[lon] > 105))


def hydro_ratios(years):
    e = pd.read_csv(EMBER, usecols=["ISO 3 code", "Year", "Subcategory", "Variable", "Unit", "Value"])
    e = e[(e.Subcategory == "Fuel") & (e.Variable == "Hydro")].pivot_table(index=["ISO 3 code", "Year"], columns="Unit", values="Value")
    out = {}
    for y in years:
        r = {}
        for c in COUNTRIES:
            if y in sr.WEATHER_HYDRO:
                r[c] = sr.WEATHER_HYDRO[y][c]
            elif y == 2022:
                r[c] = 1.0
            elif c == "TH":
                r[c] = e.loc[(ISO3[c], y), "TWh"] / e.loc[(ISO3[c], 2022), "TWh"]
            else:
                yld = e.loc[(ISO3[c], y), "TWh"] / e.loc[(ISO3[c], y), "GW"]
                r[c] = yld / (e.loc[(ISO3[c], 2022), "TWh"] / e.loc[(ISO3[c], 2022), "GW"])
        out[y] = r
    return pd.DataFrame(out).T


def base_hydro_twh():
    """Annual hydropower inflow per country in the P2 base run (after the P2 calibration), TWh."""
    n = pypsa.Network(BASE_RUN)
    w = n.snapshot_weightings.generators
    cty = n.buses.country
    su = n.storage_units[n.storage_units.carrier == "hydro"]
    ror = n.generators[n.generators.carrier == "ror"]
    pmax = n.get_switchable_as_dense("Generator", "p_max_pu")
    e_su = n.storage_units_t.inflow[su.index].mul(w, axis=0).sum().groupby(cty.reindex(su.bus).values).sum()
    e_ror = (pmax[ror.index] * ror.p_nom).mul(w, axis=0).sum().groupby(cty.reindex(ror.bus).values).sum()
    return e_su.add(e_ror, fill_value=0).reindex(COUNTRIES).fillna(0) / 1e6, n


def base_demand(n):
    """Hourly 2037 demand per country (MW) of the P2 base run, indexed by hour of year."""
    d = n.loads_t.p_set.T.groupby(n.buses.country.reindex(n.loads.bus).values).sum().T[COUNTRIES]
    return d.reset_index(drop=True)


def redate(d, year):
    idx = pd.date_range(f"{year}-01-01", f"{year + 1}-01-01", freq="h", inclusive="left")
    if len(idx) == len(d):
        return d.set_axis(idx)
    feb28 = d.iloc[58 * 24:59 * 24]
    x = pd.concat([d.iloc[:59 * 24], feb28, d.iloc[59 * 24:]], ignore_index=True)
    x = x * d.sum() / x.sum()
    return x.set_axis(idx)


def nodemap(run, buses):
    """Node of the regional model (15 clusters) for each base bus: base -> simplified -> clustered bus."""
    s = pd.read_csv(ROOT / f"resources/{run}/bus_regions/busmap_elec_s.csv", index_col=0).iloc[:, 0]
    c = pd.read_csv(ROOT / f"resources/{run}/bus_regions/busmap_elec_s_15.csv", index_col=0).iloc[:, 0]
    return s.reindex(buses.astype(int)).map(lambda x: c.get(int(x)) if pd.notna(x) else None).values


def extract(year, ratios, base_twh, demand):
    run = run_name(year)
    buses = pypsa.Network(ROOT / f"networks/{run}/base.nc").buses
    ds = {}
    for tech in ["solar", "onwind"]:
        p = xr.open_dataset(ROOT / f"resources/{run}/renewable_profiles/profile_{tech}.nc")
        b = buses.reindex(p.bus.values)
        keep = peninsular(b).values
        prof = p.profile.to_pandas().loc[:, keep]
        pot = p.p_nom_max.to_pandas()[keep]
        cty = b.country[keep].values
        wgt = p.weight.to_pandas()[keep]
        cf = prof.clip(upper=1.0).mul(wgt).T.groupby(cty).sum().T / wgt.groupby(cty).sum()  # availability <= 1
        ds[f"cf_{tech}"] = cf.reindex(columns=COUNTRIES)
        ds[f"potential_{tech}_GW"] = pot.groupby(cty).sum().reindex(COUNTRIES) / 1e3
        node = nodemap(run, p.bus.values)
        ok = pd.notna(node) & ~pd.Series(node).astype(str).str.startswith("MY_Borneo").values
        w_all = p.weight.to_pandas()[ok]
        ds[f"cfnode_{tech}"] = (p.profile.to_pandas().loc[:, ok].mul(w_all).T.groupby(node[ok]).sum().T
                                / w_all.groupby(node[ok]).sum()).clip(upper=1.0)  # capped after clustering, as in the solve
    h = xr.open_dataset(ROOT / f"resources/{run}/renewable_profiles/profile_hydro.nc")
    pp = pd.read_csv(ROOT / f"resources/{run}/powerplants.csv", index_col=0).loc[h.plant.values]
    pp = pp.rename(columns={"Country": "country", "lon": "x"})
    keep = peninsular(pp).values
    inflow = h.inflow.to_pandas().T.loc[:, keep]
    shape = inflow.T.groupby(pp.country.values[keep]).sum().T.reindex(columns=COUNTRIES)
    hours = len(shape)
    target = base_twh * ratios.loc[year] * (hours / 8760)  # a leap year has one more day of inflow
    ds["hydro_MW"] = shape * (target * 1e6 / shape.sum())
    ds["demand_MW"] = redate(demand, year)
    times = ds["cf_solar"].index
    assert (ds["hydro_MW"].index == times).all() and len(ds["demand_MW"]) == len(times)
    ds["demand_MW"].index = times
    nodes = ds["cfnode_solar"].columns
    out = xr.Dataset({k: (("time", "country"), v.values) for k, v in ds.items() if v.ndim == 2 and not k.startswith("cfnode")},
                     coords={"time": times, "country": COUNTRIES, "node": nodes})
    for tech in ["solar", "onwind"]:
        out[f"cfnode_{tech}"] = (("time", "node"), ds[f"cfnode_{tech}"][nodes].values)
    out["node_country"] = ("node", [n[:2] for n in nodes])
    for k, v in ds.items():
        if v.ndim == 1:
            out[k] = ("country", v.values)
    out["hydro_ratio"] = ("country", ratios.loc[year, COUNTRIES].values)
    out.attrs["description"] = "P3 hourly series per country (UTC); see thailand/p3_extract.py"
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_netcdf(OUT / f"series_{year}.nc")
    print(year, "solar CF", out.cf_solar.mean("time").round(3).values, "wind CF", out.cf_onwind.mean("time").round(3).values,
          "hydro TWh", (out.hydro_MW.sum("time") / 1e6).round(2).values)


if __name__ == "__main__":
    years = [int(y) for y in sys.argv[1:]] or [y for y in range(2016, 2026)
                                               if (ROOT / f"resources/{run_name(y)}/renewable_profiles/profile_hydro.nc").exists()]
    ratios = hydro_ratios(years)
    base_twh, n = base_hydro_twh()
    demand = base_demand(n)
    for y in years:
        extract(y, ratios, base_twh, demand)
    old = pd.read_csv(OUT / "hydro_ratios.csv", index_col=0) if (OUT / "hydro_ratios.csv").exists() else pd.DataFrame()
    allr = pd.concat([old[~old.index.isin(ratios.index)], ratios]).sort_index()  # keep the years of earlier calls
    allr.round(4).to_csv(OUT / "hydro_ratios.csv")
