"""
P3 analyses A-D from the hourly series of thailand/p3_extract.py (no optimisation).

A variability: diurnal (local time) and monthly means per country and resource; autocorrelation of daily values.
B droughts: days are local (UTC+7). The VRE index of a country is the daily ratio of available solar and wind power of
  a fixed fleet to demand; for single resources the daily capacity factor. Hydropower is not part of the daily index,
  because reservoirs store the inflow; its droughts are assessed by month (inflow relative to the mean of that calendar
  month over all years). A drought of duration d is a run of d or more days whose d-day running mean stays below a threshold,
  the q-th percentile of all daily values of the ten years (variable-duration mean below threshold, after Kittel and
  Schill 2024). Pooled: the four countries together (sum of available energy over sum of demand).
C complementarity: correlation of deseasonalised daily anomalies between countries; coincidence of drought days.
D flexibility needs: residual load (demand minus available solar and wind power and hydropower, the latter at its
  monthly inflow spread evenly over the month, i.e. reservoirs regulate within the month) of fixed 2037 fleets for
  each country alone and for the region pooled: peak, largest deficit energy over 1-14 days above the annual mean and
  the storage energy needed to flatten residual load over the year; the largest 1-h and 3-h ramps and the storage
  energy needed to flatten it within each day are computed from demand net of solar and wind, because hydropower at a
  constant monthly rate does not change them (it would only add steps at month boundaries).

Fleets: solar and wind capacity per node of the P2 runs REG-PLAN 2037 ("PDP": Thai capacities of the draft PDP2024,
neighbours from their plans) and REG-CAP 2037 ("LC-CAP": least cost within published potentials); the Thai solar
capacities equal those of P1 (30.3 and 62.3 GW). Availability per node from p3_extract (same as the P2 networks).

Usage (from the model root, pypsa-earth environment):
    python thailand/p3_analyze.py
Writes results/P3/{A_diurnal,A_monthly,A_acf,B_events,B_duration_frequency,C_correlation,C_coincidence,D_flexibility}.csv
"""

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pypsa
import xarray as xr

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/P3"
logging.disable(logging.WARNING)
COUNTRIES = ["TH", "LA", "KH", "MY"]
LOCAL = pd.Timedelta(hours=7)
QUANTILES = [0.10, 0.20]
DURATIONS = list(range(1, 15))
FLEETS = {"PDP": "results/REG2037_M0/scenarios/A_REG_PLAN_2037.nc", "LC-CAP": "results/REG2037_M0/scenarios/A_REG_CAP_2037.nc"}


def load_series():
    files = sorted(OUT.glob("series_*.nc"))
    ds = [xr.open_dataset(f) for f in files]
    series = {v: pd.concat([d[v].to_pandas() for d in ds]) for v in ["cf_solar", "cf_onwind", "hydro_MW", "demand_MW",
                                                                      "cfnode_solar", "cfnode_onwind"]}
    print("years:", [f.stem[-4:] for f in files])
    return series


def fleet(name):
    """Solar and wind capacity (MW) per node of the P2 run."""
    n = pypsa.Network(ROOT / FLEETS[name])
    g = n.generators[n.generators.carrier.isin(["solar", "onwind"])]
    return g.groupby(["carrier", "bus"]).p_nom_opt.sum().unstack(0).fillna(0)


def daily(x):
    """Daily means over local days; the incomplete first and last local days of the UTC series are dropped."""
    g = x.groupby((x.index + LOCAL).normalize())
    return g.mean()[g.size() == 24]


# ---------------------------------------------------------------- A
def block_a(s):
    loc = {k: v.set_axis(v.index + LOCAL) for k, v in s.items()}
    di = pd.concat({k: loc[k].groupby(loc[k].index.hour).mean() for k in ["cf_solar", "cf_onwind"]}, names=["resource", "hour"])
    hyd = loc["hydro_MW"] / loc["hydro_MW"].mean()
    mo = pd.concat({"cf_solar": loc["cf_solar"].groupby(loc["cf_solar"].index.month).mean(),
                    "cf_onwind": loc["cf_onwind"].groupby(loc["cf_onwind"].index.month).mean(),
                    "hydro_rel": hyd.groupby(hyd.index.month).mean()}, names=["resource", "month"])
    acf = {}
    for k in ["cf_solar", "cf_onwind", "hydro_MW"]:
        d = daily(s[k])
        a = d - d.groupby(d.index.dayofyear).transform("mean")  # deseasonalised
        acf[k] = pd.DataFrame({lag: a.apply(lambda col: col.autocorr(lag)) for lag in [1, 2, 3, 5, 7, 14, 30]}).T
    di.to_csv(OUT / "A_diurnal.csv"), mo.to_csv(OUT / "A_monthly.csv")
    pd.concat(acf, names=["resource", "lag_days"]).to_csv(OUT / "A_acf.csv")


# ---------------------------------------------------------------- B
def vre(s, fl):
    """Available solar and wind power of the fleet per country (MW)."""
    nodes = fl.index
    p = s["cfnode_solar"][nodes] * fl.solar + s["cfnode_onwind"][nodes] * fl.onwind
    return p.T.groupby(nodes.str[:2]).sum().T.reindex(columns=COUNTRIES)


def hydro_monthly_flat(s):
    """Hydropower at its monthly inflow, spread evenly over the hours of the month (MW)."""
    h = s["hydro_MW"]
    return h.groupby(h.index.to_period("M")).transform("mean")


def indices(s, fl):
    """Daily indices per country and pooled: single resources and the VRE index of the fleet."""
    avail = vre(s, fl)
    idx = {"solar": daily(s["cf_solar"]), "onwind": daily(s["cf_onwind"]), "vre": daily(avail) / daily(s["demand_MW"])}
    idx["vre"]["Region"] = daily(avail.sum(axis=1)) / daily(s["demand_MW"].sum(axis=1))
    return idx


def hydro_months(s):
    """Monthly hydropower inflow relative to the mean of the same calendar month over all years."""
    m = s["hydro_MW"].groupby(s["hydro_MW"].index.to_period("M")).mean()
    m["Region"] = m.sum(axis=1)
    return m / m.groupby(m.index.month).transform("mean")


def events(x, thr):
    """Drought events of a daily series: maximal runs of days covered by some window whose running mean < thr."""
    below = np.zeros(len(x), dtype=bool)
    v = x.values
    for d in DURATIONS:
        m = pd.Series(v).rolling(d).mean().values
        for end in np.where(m < thr)[0]:
            below[end - d + 1:end + 1] = True
    out, start = [], None
    for i, b in enumerate(np.append(below, False)):
        if b and start is None:
            start = i
        elif not b and start is not None:
            seg = v[start:i]
            out.append({"start": x.index[start], "days": i - start, "mean": seg.mean(), "deficit": (thr - seg).clip(0).sum()})
            start = None
    return pd.DataFrame(out)


def block_b(idx, fleet_name):
    ev, df = [], []
    years = sorted(set(idx["solar"].index.year))
    for res, data in idx.items():
        for c in data.columns:
            for q in QUANTILES:
                thr = data[c].quantile(q)
                e = events(data[c], thr)
                if e.empty:
                    continue
                e = e.assign(resource=res, country=c, quantile=q, threshold=thr, fleet=fleet_name)
                ev.append(e)
                for d in DURATIONS:
                    df.append({"fleet": fleet_name, "resource": res, "country": c, "quantile": q, "duration_days": d,
                               "events_per_year": (e.days >= d).sum() / len(years)})
    ev = pd.concat(ev, ignore_index=True)
    return ev, pd.DataFrame(df)


# ---------------------------------------------------------------- C
def block_c(idx, ev):
    corr = {}
    for res, data in idx.items():
        a = data[COUNTRIES] - data[COUNTRIES].groupby(data.index.dayofyear).transform("mean")
        corr[res] = a.corr()
    corr = pd.concat(corr, names=["resource", "country"])
    rows = []
    e = ev[(ev.resource == "vre") & (ev["quantile"] == 0.10)]
    days = {c: set(d for _, r in e[e.country == c].iterrows() for d in pd.date_range(r.start, periods=r.days, freq="D"))
            for c in COUNTRIES + ["Region"]}
    for c in COUNTRIES + ["Region"]:
        rows.append({"country": c, "drought_days": len(days[c]),
                     **{f"share_also_{o}": (len(days[c] & days[o]) / len(days[c]) if days[c] else np.nan) for o in COUNTRIES + ["Region"]}})
    return corr, pd.DataFrame(rows)


# ---------------------------------------------------------------- D
def block_d(s, fl, fleet_name):
    rows = []
    for scope, cs in [(c, [c]) for c in COUNTRIES] + [("Region", COUNTRIES)]:
        avail = (vre(s, fl)[cs] + hydro_monthly_flat(s)[cs]).sum(axis=1)
        dem = s["demand_MW"][cs].sum(axis=1)
        rl = dem - avail
        # hydropower is constant within each month, so it cannot change ramps or within-day storage; including it would only add
        # artificial steps at month boundaries (fix 2026-12-04, found in the pre-submission review). Ramps and within-day storage
        # therefore use demand net of solar and wind.
        rl_vre = dem - vre(s, fl)[cs].sum(axis=1)
        for y, r in rl.groupby(rl.index.year):
            rv = rl_vre[r.index]
            dev = r - r.mean()
            dd = daily(r) * 24 - r.mean() * 24  # daily energy above the annual mean (MWh)
            row = {"fleet": fleet_name, "scope": scope, "year": y, "residual_TWh": r.sum() / 1e6, "peak_GW": r.max() / 1e3,
                   "ramp1h_GW": rv.diff().abs().max() / 1e3, "ramp3h_GW": rv.diff(3).abs().max() / 1e3,
                   "surplus_TWh": -r.clip(upper=0).sum() / 1e6}
            for d in [1, 3, 7, 14]:
                row[f"deficit_{d}d_TWh"] = dd.rolling(d).sum().max() / 1e6
            loc = rv.set_axis(rv.index + LOCAL)
            within = loc.groupby(loc.index.normalize()).apply(lambda x: (x - x.mean()).cumsum().pipe(lambda c: c.max() - c.min()))
            row["storage_daily_GWh"] = within.max() / 1e3
            dl = dem[r.index].set_axis(r.index + LOCAL)
            row["storage_daily_demand_only_GWh"] = dl.groupby(dl.index.normalize()).apply(
                lambda x: (x - x.mean()).cumsum().pipe(lambda c: c.max() - c.min())).max() / 1e3
            c = dev.cumsum()
            row["storage_annual_TWh"] = (c.max() - c.min()) / 1e6
            rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    s = load_series()
    block_a(s)
    allev, alldf, allcorr, allco, alld = [], [], [], [], []
    for name in FLEETS:
        fl = fleet(name)
        print(name, "fleet (GW):", (fl.groupby(fl.index.str[:2]).sum() / 1e3).round(1).to_dict())
        idx = indices(s, fl)
        ev, df = block_b(idx, name)
        corr, co = block_c(idx, ev)
        allev.append(ev), alldf.append(df), allcorr.append(corr.assign(fleet=name)), allco.append(co.assign(fleet=name))
        alld.append(block_d(s, fl, name))
    pd.concat(allev).to_csv(OUT / "B_events.csv", index=False)
    pd.concat(alldf).to_csv(OUT / "B_duration_frequency.csv", index=False)
    pd.concat(allcorr).to_csv(OUT / "C_correlation.csv")
    pd.concat(allco).to_csv(OUT / "C_coincidence.csv", index=False)
    pd.concat(alld).round(4).to_csv(OUT / "D_flexibility.csv", index=False)
    hydro_months(s).round(4).to_csv(OUT / "B_hydro_months.csv")
    print("wrote results/P3/*.csv")
