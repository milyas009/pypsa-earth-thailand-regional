"""
Numbers cited in the results of P3 and Chapter 6 of the thesis, from results/P3 (p3_extract.py, p3_analyze.py).
Prints them grouped by results section, so that the text can be checked after every rerun.

Usage (from the model root, pypsa-earth environment):
    python thailand/text_numbers_p3.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results/P3"
C = ["TH", "LA", "KH", "MY"]
LOCAL = pd.Timedelta(hours=7)
FLEET, Q = "LC-CAP", 0.10
MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()


def years():
    return sorted(int(f.stem[-4:]) for f in RES.glob("series_*.nc"))


def series(var):
    return pd.concat([xr.open_dataset(RES / f"series_{y}.nc")[var].to_pandas() for y in years()])


def p(label, value, fmt=".2f"):
    print(f"  {label}: {value:{fmt}}" if not isinstance(value, str) else f"  {label}: {value}")


if __name__ == "__main__":
    ys = years()
    print("years:", ys, f"({len(ys)})")

    print("A. Variability")
    di = pd.read_csv(RES / "A_diurnal.csv", index_col=[0, 1])
    mo = pd.read_csv(RES / "A_monthly.csv", index_col=[0, 1])
    for c in C:
        s, w, h = mo.loc["cf_solar"][c], mo.loc["cf_onwind"][c], mo.loc["hydro_rel"][c]
        print(f"  {c}: solar CF mean {series('cf_solar')[c].mean():.3f}, monthly {s.min():.3f} ({MONTHS[s.idxmin() - 1]})"
              f" to {s.max():.3f} ({MONTHS[s.idxmax() - 1]}); wind CF mean {series('cf_onwind')[c].mean():.3f}, monthly"
              f" {w.min():.3f} ({MONTHS[w.idxmin() - 1]}) to {w.max():.3f} ({MONTHS[w.idxmax() - 1]}); hydro monthly"
              f" {h.min():.2f} ({MONTHS[h.idxmin() - 1]}) to {h.max():.2f} ({MONTHS[h.idxmax() - 1]})")
        dw = di.loc["cf_onwind"][c]
        print(f"      wind diurnal max {dw.max():.3f} at {dw.idxmax()}:00, min {dw.min():.3f} at {dw.idxmin()}:00;"
              f" solar diurnal peak {di.loc['cf_solar'][c].max():.2f} at {di.loc['cf_solar'][c].idxmax()}:00")
    for var in ["cf_solar", "cf_onwind", "hydro_MW"]:
        x = series(var)
        ann = x.groupby(x.index.year).mean()
        cv = ann.std() / ann.mean()
        print(f"  interannual {var}: annual mean range " + ", ".join(f"{c} {ann[c].min():.3g}-{ann[c].max():.3g} (CV {100 * cv[c]:.1f}%)" for c in C))
    acf = pd.read_csv(RES / "A_acf.csv", index_col=[0, 1])
    for r in ["cf_solar", "cf_onwind", "hydro_MW"]:
        print(f"  ACF {r} lag 1 / 7 days: " + ", ".join(f"{c} {acf.loc[(r, 1), c]:.2f}/{acf.loc[(r, 7), c]:.2f}" for c in C))
    hr = pd.read_csv(RES / "hydro_ratios.csv", index_col=0)
    print("  hydro ratios by year:"), print(hr.round(2).to_string())
    hm = pd.read_csv(RES / "B_hydro_months.csv", index_col=0)
    low = hm.stack().sort_values().head(6)
    print("  driest months (inflow / same-month mean):", {f"{k[0]} {k[1]}": round(v, 2) for k, v in low.items()})

    print("B. Droughts (VRE index, LC-CAP and PDP fleets)")
    df = pd.read_csv(RES / "B_duration_frequency.csv")
    ev = pd.read_csv(RES / "B_events.csv", parse_dates=["start"])
    for fleet in ["PDP", "LC-CAP"]:
        for q in [0.10, 0.20]:
            x = df[(df.fleet == fleet) & (df.resource == "vre") & (df["quantile"] == q)]
            tab = x.pivot(index="duration_days", columns="country", values="events_per_year")
            print(f"  {fleet} q={q}: events/yr >= 1/3/7/10/14 d: " + "; ".join(
                f"{c} {tab.at[1, c]:.1f}/{tab.at[3, c]:.1f}/{tab.at[7, c]:.1f}/{tab.at[10, c]:.1f}/{tab.at[14, c]:.1f}" for c in C + ["Region"]))
    e = ev[(ev.fleet == FLEET) & (ev.resource == "vre") & (ev["quantile"] == Q)].copy()
    for c in C + ["Region"]:
        x = e[e.country == c]
        days = pd.DatetimeIndex([d for _, r in x.iterrows() for d in pd.date_range(r.start, periods=r.days, freq="D")])
        mshare = days.month.value_counts(normalize=True).sort_index()
        top = x.sort_values("days", ascending=False).head(2)
        print(f"  {c}: drought days/yr {len(days) / len(ys):.0f}; share in May-Jul {100 * mshare.reindex([5, 6, 7]).sum():.0f}%,"
              f" Apr-Sep {100 * mshare.reindex(range(4, 10)).sum():.0f}%, Nov-Feb {100 * mshare.reindex([11, 12, 1, 2]).sum():.0f}%;"
              f" longest {[(str(r.start.date()), int(r.days), round(r['mean'], 3)) for _, r in top.iterrows()]}; threshold {x.threshold.iloc[0]:.3f}")
        if len(days):
            per = days.year.value_counts().reindex(ys, fill_value=0)
            print(f"      drought days by year: {per.to_dict()}")
    for c in ["TH", "Region"]:
        x = ev[(ev.fleet == FLEET) & (ev.resource == "vre") & (ev["quantile"] == 0.20) & (ev.country == c)]
        days = pd.DatetimeIndex([d for _, r in x.iterrows() for d in pd.date_range(r.start, periods=r.days, freq="D")])
        top = x.sort_values("days").iloc[-1]
        print(f"  {c} q=0.2: threshold {x.threshold.iloc[0]:.3f}; drought days/yr {len(days) / len(ys):.0f}; share in May-Jul"
              f" {100 * days.month.isin([5, 6, 7]).mean():.0f}%, Apr-Sep {100 * days.month.isin(range(4, 10)).mean():.0f}%;"
              f" longest {int(top.days)} d from {top.start.date()}")
    for res in ["solar", "onwind"]:
        x = ev[(ev.fleet == FLEET) & (ev.resource == res) & (ev["quantile"] == Q)]
        print(f"  {res}-only longest: " + ", ".join(f"{c} {int(x[x.country == c].days.max()) if (x.country == c).any() else 0} d" for c in C))

    print("C. Complementarity (daily anomalies)")
    corr = pd.read_csv(RES / "C_correlation.csv", index_col=[0, 1])
    corr = corr[corr.fleet == FLEET].drop(columns="fleet")
    for r in ["solar", "onwind", "vre"]:
        m = corr.loc[r]
        print(f"  {r}: TH-LA {m.at['TH', 'LA']:.2f}, TH-KH {m.at['TH', 'KH']:.2f}, TH-MY {m.at['TH', 'MY']:.2f}, LA-KH {m.at['LA', 'KH']:.2f},"
              f" LA-MY {m.at['LA', 'MY']:.2f}, KH-MY {m.at['KH', 'MY']:.2f}")
    co = pd.read_csv(RES / "C_coincidence.csv").query("fleet == @FLEET").set_index("country")
    print("  coincidence (share of row's drought days):"), print(co.drop(columns="fleet").round(2).to_string())
    # Thai drought days that are not regional drought days
    print(f"  TH drought days also regional: {co.at['TH', 'share_also_Region']:.2f}")

    print("D. Flexibility needs")
    d = pd.read_csv(RES / "D_flexibility.csv")
    keys = ["peak_GW", "ramp1h_GW", "ramp3h_GW", "deficit_1d_TWh", "deficit_7d_TWh", "deficit_14d_TWh", "storage_daily_GWh",
            "storage_daily_demand_only_GWh", "storage_annual_TWh", "residual_TWh", "surplus_TWh"]
    for fleet in ["PDP", "LC-CAP"]:
        x = d[d.fleet == fleet].groupby("scope")[keys].mean()
        print(f"  {fleet} (mean over years):"), print(x.round(2).to_string())
        nat = x.loc[C].sum()
        print("    sum of national vs pooled: " + ", ".join(f"{k} {nat[k]:.2f}/{x.at['Region', k]:.2f} ({100 * (1 - x.at['Region', k] / nat[k]):.0f}% less)"
                                                         for k in ["peak_GW", "ramp1h_GW", "deficit_7d_TWh", "deficit_14d_TWh", "storage_daily_GWh", "storage_annual_TWh"]))
        r = d[(d.fleet == fleet) & (d.scope.isin(["TH", "Region"]))]
        print("    TH range over years: " + ", ".join(f"{k} {r[r.scope == 'TH'][k].min():.2f}-{r[r.scope == 'TH'][k].max():.2f}" for k in ["deficit_7d_TWh", "storage_daily_GWh", "storage_annual_TWh"]))
        worst = r[r.scope == "TH"].sort_values("deficit_7d_TWh").iloc[-1]
        print(f"    worst year TH 7-day deficit: {int(worst.year)}")
    dem = series("demand_MW")
    print(f"  mean daily Thai demand (GWh): {dem['TH'].mean() * 24 / 1e3:.0f}; regional {dem.sum(axis=1).mean() * 24 / 1e3:.0f}")
