"""
P3 robustness checks (a)-(f), computed from the series of thailand/p3_extract.py with the functions of
thailand/p3_analyze.py (imported, not changed). Both fleets ("PDP", "LC-CAP") and both thresholds (10th and 20th
percentile) unless stated; the main case of the paper is LC-CAP at the 10th percentile. Days are local days (UTC+7).

(a) Timing. Share of drought days (events() of p3_analyze) by calendar month for
    (i)  the VRE index of the paper: daily available solar + wind power of the fleet / daily demand, and
    (ii) a supply-only index: daily available solar + wind power of the fleet / its own ten-year mean,
    with the same percentile thresholds and the same event definition, per country and for the pooled region.
    Also the monthly means (GW, local months) of available solar, available wind and demand in Thailand.
(b) Durations and severity. events() (windows of 1-14 days with a running mean below the threshold, merged) against
    simple runs of consecutive days below the threshold: events per year lasting >= 1, 7, 14 days, longest event,
    drought days per year, threshold and mean index. The five longest events of Thailand (and of the pooled region)
    under each definition with start, days, days below the threshold, mean index, threshold and energy deficit
    = sum over the days below the threshold of (threshold - index) x daily demand, in TWh.
(c) Pooling on a common threshold. For each country, the threshold of the country's own index is also applied to the
    pooled index: share of days below it, and events() of the pooled index against it (events per year >= 1, 7, 14
    days, longest, days per year), next to the country's own events.
(d) Fleets. Installed solar and onshore wind (GW) per country from p3_analyze.fleet(); reservoir hydropower, pumped
    storage and run-of-river capacity per country from the networks of p3_analyze.FLEETS; mean annual hydropower inflow
    (series hydro_MW, reservoirs and run-of-river) and mean annual demand (TWh, mean of the ten years).
(e) Peak residual load of Thailand as in p3_analyze.block_d (demand - available solar and wind - monthly-flat reservoir
    inflow), per fleet and year (UTC years as in block_d): value, local time, hour and month of the annual peak, and
    demand, solar and wind at that hour.
(f) Thai battery capacity in the P2 networks. Batteries are PyPSA Stores (carrier "battery") on "<node> battery" buses
    with "battery charger"/"battery discharger" links; storage_units with carrier "battery" are also checked. Energy
    (GWh, Store e_nom_opt) and discharge power (GW, discharger p_nom_opt) at Thai nodes, compared with the 7- and
    14-day deficits of Thai residual load in results/P3/D_flexibility.csv (mean and range over the years).
(g) Pooling benefit by group of countries (all four, TH+LA, TH+KH+MY, TH+MY), with and without hydropower: annual storage
    to flatten residual load and largest 7-day deficit above the mean, pooled vs sum of the members (mean over years).

Usage (from the model root, pypsa-earth environment):
    python thailand/p3_robustness.py
Writes results/P3/R_a_timing_months.csv, R_a_timing_summary.csv, R_a_TH_monthly_GW.csv, R_b_durations.csv,
R_b_longest_events.csv, R_c_common_threshold.csv, R_d_fleets.csv, R_e_TH_peak_residual.csv, R_f_battery.csv, R_g_pooling_hydro.csv
"""

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pypsa

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p3_analyze as a  # noqa: E402

OUT = a.OUT
SCOPES = a.COUNTRIES + ["Region"]
MAIN = ("LC-CAP", 0.10)
SEASONS = {"May-Jul": [5, 6, 7], "Jul-Sep": [7, 8, 9], "Apr-Sep": list(range(4, 10)), "Nov-Feb": [11, 12, 1, 2]}
pd.set_option("display.width", 200)


# ---------------------------------------------------------------- helpers
@lru_cache(maxsize=None)
def network(name):
    return pypsa.Network(a.ROOT / a.FLEETS[name])


def avail(s, fl, carrier):
    """Available power of one carrier of the fleet per country (MW); solar + onwind equals p3_analyze.vre()."""
    nodes = fl.index
    p = s[f"cfnode_{carrier}"][nodes] * fl[carrier]
    return p.T.groupby(nodes.str[:2]).sum().T.reindex(columns=a.COUNTRIES)


def supply_index(s, fl):
    """Daily available solar + wind power of the fleet relative to its own ten-year mean, per country and pooled."""
    av = a.vre(s, fl)
    d = a.daily(av)
    d["Region"] = a.daily(av.sum(axis=1))
    return d / d.mean()


def daily_demand_mwh(s):
    """Daily demand (MWh) per country and pooled, local days."""
    d = a.daily(s["demand_MW"]) * 24
    d["Region"] = d.sum(axis=1)
    return d


def runs(x, thr):
    """Strict definition: maximal runs of consecutive days whose index is below thr (same columns as events())."""
    v = x.values
    out, start = [], None
    for i, b in enumerate(np.append(v < thr, False)):
        if b and start is None:
            start = i
        elif not b and start is not None:
            seg = v[start:i]
            out.append({"start": x.index[start], "days": i - start, "mean": seg.mean(), "deficit": (thr - seg).clip(0).sum()})
            start = None
    return pd.DataFrame(out, columns=["start", "days", "mean", "deficit"])


DEFINITIONS = {"windows (paper)": a.events, "consecutive days": runs}


def event_days(e):
    if e.empty:
        return pd.DatetimeIndex([])
    return pd.DatetimeIndex([d for _, r in e.iterrows() for d in pd.date_range(r.start, periods=r.days, freq="D")])


def stats(e, nyears):
    days = e.days if not e.empty else pd.Series(dtype=int)
    return {"events_ge1_per_yr": (days >= 1).sum() / nyears, "events_ge7_per_yr": (days >= 7).sum() / nyears,
            "events_ge14_per_yr": (days >= 14).sum() / nyears, "longest_days": int(days.max()) if len(days) else 0,
            "drought_days_per_yr": days.sum() / nyears}


def energy_deficit_twh(x, dem, thr, start, days):
    """Sum over the event of (thr - index) x daily demand on days below thr (TWh)."""
    seg = x.loc[start:start + pd.Timedelta(days=days - 1)]
    return float(((thr - seg).clip(lower=0) * dem.loc[seg.index]).sum() / 1e6)


# ---------------------------------------------------------------- (a) timing
def check_a(s, fl, name, idx, nyears):
    rows, summ = [], []
    for kind, data in [("supply/demand", idx["vre"]), ("supply only", supply_index(s, fl))]:
        for c in SCOPES:
            for q in a.QUANTILES:
                thr = data[c].quantile(q)
                days = event_days(a.events(data[c], thr))
                share = days.month.value_counts(normalize=True).reindex(range(1, 13), fill_value=0)
                rows += [{"fleet": name, "quantile": q, "index": kind, "country": c, "month": m, "share": share[m],
                          "drought_days_per_yr": (days.month == m).sum() / nyears} for m in range(1, 13)]
                summ.append({"fleet": name, "quantile": q, "index": kind, "country": c, "threshold": thr,
                             "drought_days_per_yr": len(days) / nyears,
                             **{f"share_{k}": share.reindex(v).sum() for k, v in SEASONS.items()}})
    sol, win = avail(s, fl, "solar")["TH"], avail(s, fl, "onwind")["TH"]
    pd.testing.assert_series_equal(sol + win, a.vre(s, fl)["TH"], check_names=False)
    m = pd.DataFrame({"solar_GW": sol, "wind_GW": win, "demand_GW": s["demand_MW"]["TH"]}) / 1e3
    m = m.set_axis(m.index + a.LOCAL)
    mon = m.groupby(m.index.month).mean()
    mon["vre_over_demand"] = (mon.solar_GW + mon.wind_GW) / mon.demand_GW
    mon = mon.rename_axis("month").reset_index().assign(fleet=name)
    return pd.DataFrame(rows), pd.DataFrame(summ), mon


# ---------------------------------------------------------------- (b) durations and severity
def check_b(idx, dem, name, nyears):
    rows, top = [], []
    x_all = idx["vre"]
    for c in SCOPES:
        x = x_all[c]
        for q in a.QUANTILES:
            thr = x.quantile(q)
            for dname, f in DEFINITIONS.items():
                e = f(x, thr)
                rows.append({"fleet": name, "quantile": q, "country": c, "definition": dname, "threshold": thr,
                             "mean_index": x.mean(), "share_days_below": (x < thr).mean(), **stats(e, nyears)})
                if c not in ("TH", "Region") or e.empty:
                    continue
                for rank, (_, r) in enumerate(e.sort_values(["days", "start"], ascending=[False, True]).head(5).iterrows(), 1):
                    seg = x.loc[r.start:r.start + pd.Timedelta(days=r.days - 1)]
                    top.append({"fleet": name, "quantile": q, "country": c, "definition": dname, "rank": rank,
                                "start": r.start.date(), "end": seg.index[-1].date(), "days": int(r.days),
                                "days_below_threshold": int((seg < thr).sum()), "mean_index": r["mean"], "threshold": thr,
                                "deficit_TWh": energy_deficit_twh(x, dem[c], thr, r.start, r.days)})
    return pd.DataFrame(rows), pd.DataFrame(top)


# ---------------------------------------------------------------- (c) pooling on a common threshold
def check_c(idx, name, nyears):
    rows = []
    x = idx["vre"]
    for c in a.COUNTRIES:
        for q in a.QUANTILES:
            thr = x[c].quantile(q)
            for series_name, ser in [(c, x[c]), ("Region", x["Region"])]:
                e = a.events(ser, thr)
                rows.append({"fleet": name, "quantile": q, "threshold_of": c, "threshold": thr, "series": series_name,
                             "mean_index": ser.mean(), "share_days_below": (ser < thr).mean(), **stats(e, nyears)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- (d) fleets
def check_d(s, fl, name):
    n = network(name)
    cap = pd.DataFrame({"solar_GW": fl.solar.groupby(fl.index.str[:2]).sum() / 1e3,
                        "onwind_GW": fl.onwind.groupby(fl.index.str[:2]).sum() / 1e3})
    su = n.storage_units
    for col, carrier in [("hydro_reservoir_GW", "hydro"), ("PHS_GW", "PHS")]:
        x = su[su.carrier == carrier]
        cap[col] = x.p_nom.groupby(x.bus.str[:2]).sum() / 1e3
    g = n.generators[n.generators.carrier == "ror"]
    cap["ror_GW"] = g.p_nom.groupby(g.bus.str[:2]).sum() / 1e3
    yr = lambda v: (v.groupby(v.index.year).sum() / 1e6).mean()  # noqa: E731  mean annual TWh of hourly MW
    cap["hydro_inflow_TWh"] = yr(s["hydro_MW"])  # reservoir inflow + run-of-river (p3_extract)
    cap["demand_TWh"] = yr(s["demand_MW"])
    cap = cap.reindex(a.COUNTRIES).fillna(0)
    cap.loc["Region"] = cap.sum()
    return cap.rename_axis("country").reset_index().assign(fleet=name)


# ---------------------------------------------------------------- (e) peak residual load of Thailand
def check_e(s, fl, name):
    sol, win = avail(s, fl, "solar")["TH"], avail(s, fl, "onwind")["TH"]
    hyd = a.hydro_monthly_flat(s)["TH"]
    dem = s["demand_MW"]["TH"]
    rl = dem - (a.vre(s, fl)["TH"] + hyd)  # as block_d for scope TH
    rows = []
    for y, r in rl.groupby(rl.index.year):
        t = r.idxmax()
        loc = t + a.LOCAL
        rows.append({"fleet": name, "year": y, "peak_GW": r.max() / 1e3, "local_time": loc, "local_hour": loc.hour,
                     "local_month": loc.month, "demand_GW": dem[t] / 1e3, "solar_GW": sol[t] / 1e3, "wind_GW": win[t] / 1e3,
                     "hydro_flat_GW": hyd[t] / 1e3})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- (f) Thai batteries
def check_f():
    d = pd.read_csv(OUT / "D_flexibility.csv").query("scope == 'TH'")
    rows = []
    for name in a.FLEETS:
        n = network(name)
        st = n.stores[(n.stores.carrier == "battery") & n.stores.bus.str.startswith("TH")]
        dis = n.links[(n.links.carrier == "battery discharger") & n.links.bus1.str.startswith("TH")]
        chg = n.links[(n.links.carrier == "battery charger") & n.links.bus0.str.startswith("TH")]
        su = n.storage_units[(n.storage_units.carrier == "battery") & n.storage_units.bus.str.startswith("TH")]
        e_gwh = st.e_nom_opt.sum() / 1e3 + (su.p_nom_opt * su.max_hours).sum() / 1e3
        p_gw = dis.p_nom_opt.sum() / 1e3 + su.p_nom_opt.sum() / 1e3
        x = d[d.fleet == name]
        row = {"network": a.FLEETS[name], "fleet": name, "battery_GWh": e_gwh, "discharge_GW": p_gw,
               "charge_GW": chg.p_nom_opt.sum() / 1e3, "storage_units_battery_count": len(su), "duration_h": e_gwh / p_gw}
        for k in ["deficit_7d_TWh", "deficit_14d_TWh"]:
            row[f"{k}_mean"], row[f"{k}_min"], row[f"{k}_max"] = x[k].mean(), x[k].min(), x[k].max()
            r = f"ratio_{k.split('_')[1]}"  # deficit (GWh) / battery energy (GWh)
            row[f"{r}_mean"], row[f"{r}_min"], row[f"{r}_max"] = (x[k].mean() * 1e3 / e_gwh, x[k].min() * 1e3 / e_gwh,
                                                                   x[k].max() * 1e3 / e_gwh)
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- main
def check_g(s, fl, name):
    """(g) Where the pooling benefit for multi-day deficits and annual storage comes from: pooled vs sum of the members for
    groups of countries, with and without the monthly-flat hydropower inflow (as block_d of p3_analyze)."""
    v, h, d = a.vre(s, fl), a.hydro_monthly_flat(s), s["demand_MW"]

    def measures(cs, hydro):
        r = d[cs].sum(axis=1) - v[cs].sum(axis=1) - (h[cs].sum(axis=1) if hydro else 0.0)
        st, d7 = [], []
        for _, ry in r.groupby(r.index.year):
            c = (ry - ry.mean()).cumsum()
            st.append((c.max() - c.min()) / 1e6)
            dd = a.daily(ry) * 24 - ry.mean() * 24
            d7.append(dd.rolling(7).sum().max() / 1e6)
        return np.mean(st), np.mean(d7)

    rows = []
    for group in [a.COUNTRIES, ["TH", "LA"], ["TH", "KH", "MY"], ["TH", "MY"]]:
        for hydro in [True, False]:
            pooled = measures(group, hydro)
            members = np.sum([measures([c], hydro) for c in group], axis=0)
            rows.append({"fleet": name, "group": "+".join(group), "hydropower": hydro,
                         "storage_annual_sum_TWh": members[0], "storage_annual_pooled_TWh": pooled[0],
                         "storage_annual_reduction": 1 - pooled[0] / members[0],
                         "deficit_7d_sum_TWh": members[1], "deficit_7d_pooled_TWh": pooled[1], "deficit_7d_reduction": 1 - pooled[1] / members[1]})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    s = a.load_series()
    dem = daily_demand_mwh(s)
    A, AS, AM, B, BT, C, D, E, G = ([] for _ in range(9))
    for name in a.FLEETS:
        fl = a.fleet(name)
        idx = a.indices(s, fl)
        nyears = len(set(idx["vre"].index.year))
        r = check_a(s, fl, name, idx, nyears)
        A.append(r[0]), AS.append(r[1]), AM.append(r[2])
        r = check_b(idx, dem, name, nyears)
        B.append(r[0]), BT.append(r[1])
        C.append(check_c(idx, name, nyears))
        D.append(check_d(s, fl, name))
        E.append(check_e(s, fl, name))
        G.append(check_g(s, fl, name))
    F = check_f()
    out = {"R_a_timing_months": pd.concat(A), "R_a_timing_summary": pd.concat(AS), "R_a_TH_monthly_GW": pd.concat(AM),
           "R_b_durations": pd.concat(B), "R_b_longest_events": pd.concat(BT), "R_c_common_threshold": pd.concat(C),
           "R_d_fleets": pd.concat(D), "R_e_TH_peak_residual": pd.concat(E), "R_f_battery": F,
           "R_g_pooling_hydro": pd.concat(G)}
    for k, v in out.items():
        v.round(4).to_csv(OUT / f"{k}.csv", index=False)

    # ------------------------------------------------------------ compact summary
    fm, qm = MAIN
    sel = lambda df: df[(df.fleet == fm) & (df["quantile"] == qm)]  # noqa: E731
    print(f"\n(a) Timing, share of drought days ({fm}, q={qm}; other cases in R_a_timing_summary.csv)")
    t = sel(out["R_a_timing_summary"]).set_index(["index", "country"])
    print((t[["threshold", "drought_days_per_yr"] + [f"share_{k}" for k in SEASONS]]).round(3).to_string())
    print("  all cases, Thailand:")
    t = out["R_a_timing_summary"].query("country == 'TH'").set_index(["fleet", "quantile", "index"])
    print(t[[f"share_{k}" for k in SEASONS]].round(2).to_string())
    print(f"  Thailand monthly means (GW), {fm}:")
    print(out["R_a_TH_monthly_GW"].query("fleet == @fm").set_index("month").drop(columns="fleet").round(2).T.to_string())

    print(f"\n(b) Durations, windows (paper) vs consecutive days ({fm}, q={qm})")
    t = sel(out["R_b_durations"]).set_index(["country", "definition"])
    print(t.drop(columns=["fleet", "quantile"]).round(3).to_string())
    print("  all cases, Thailand and Region:")
    t = out["R_b_durations"].query("country in ['TH', 'Region']").set_index(["fleet", "quantile", "country", "definition"])
    print(t[["events_ge1_per_yr", "events_ge7_per_yr", "events_ge14_per_yr", "longest_days", "drought_days_per_yr"]].round(2).to_string())
    print(f"  five longest events ({fm}, q={qm}):")
    t = sel(out["R_b_longest_events"]).set_index(["country", "definition", "rank"])
    print(t.drop(columns=["fleet", "quantile"]).round(3).to_string())

    print("\n(c) Pooled index against each country's own threshold")
    t = out["R_c_common_threshold"].set_index(["fleet", "quantile", "threshold_of", "series"])
    print(t[["threshold", "mean_index", "share_days_below", "events_ge1_per_yr", "events_ge7_per_yr", "events_ge14_per_yr",
             "longest_days", "drought_days_per_yr"]].round(3).to_string())

    print("\n(d) Fleets and demand")
    print(out["R_d_fleets"].set_index(["fleet", "country"]).round(2).to_string())

    print("\n(e) Peak residual load of Thailand")
    print(out["R_e_TH_peak_residual"].set_index(["fleet", "year"]).round(2).to_string())

    print("\n(f) Thai batteries vs Thai multi-day deficits (D_flexibility.csv)")
    print(F.set_index("fleet").drop(columns="network").round(2).T.to_string())
    print("\nwrote", ", ".join(f"results/P3/{k}.csv" for k in out))
