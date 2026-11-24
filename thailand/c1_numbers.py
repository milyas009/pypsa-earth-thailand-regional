"""
C1 (drought-year adequacy): indicators of the drought-year runs (block C, re-optimised) and the stress test (block E,
capacities of A_{ISO,REG}_CAP_2037 fixed) of thailand/solve_regional.py. Writes results/C1/c1_summary.csv and prints
the numbers cited in the paper.

Costs are compared as annualised investment of all assets plus operating cost (PyPSA statistics), because the
objective of block E (no extendable assets) and of blocks A/C (objective constant of existing assets subtracted) differ;
the value of lost load (100,000 EUR/MWh) is reported separately from the cost of the system.

Usage (from the model root, pypsa-earth environment):
    python thailand/c1_numbers.py
"""

import logging
import sys
from pathlib import Path

import pandas as pd
import pypsa

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "thailand"))
logging.disable(logging.WARNING)
from analyze_regional import LAO_EXPORT_PRICE, country_metrics  # noqa: E402

OUT = ROOT / "results/C1"
YEARS = [2022, 2020, 2025, 2016, 2024]
TRADE = ["ISO", "REG"]
LOCAL = pd.Timedelta(hours=7)


def net(name):
    f = list(ROOT.glob(f"results/*/scenarios/{name}.nc"))
    return pypsa.Network(f[0]) if f else None


def investment(n):
    """Annualised investment and fixed O&M of all extendable assets at their optimum (EUR/yr)."""
    total = 0.0
    for c, attr in [("Generator", "p_nom"), ("Link", "p_nom"), ("Line", "s_nom"), ("StorageUnit", "p_nom"), ("Store", "e_nom")]:
        df = n.df(c)
        ext = df[df[f"{attr}_extendable"]]
        total += (ext.capital_cost * ext[f"{attr}_opt"]).sum()
    return total


def shedding(n):
    w = n.snapshot_weightings.generators
    p = n.generators_t.p.filter(like="load shedding")
    cty = p.columns.str[:2]
    per = p.T.groupby(cty).sum().T
    return {"shed_TWh": float(per.mul(w, axis=0).sum().sum() / 1e6), "shed_peak_GW": float(p.sum(axis=1).max() / 1e3),
            "shed_hours": int((p.sum(axis=1) > 1).sum()), "shed_TH_TWh": float(per.get("TH", pd.Series(0.0)).mul(w).sum() / 1e6),
            "shed_by_country_GWh": {c: round(float(per[c].mul(w).sum() / 1e3), 2) for c in per.columns if per[c].sum() > 0}}


def lao_payment(n):
    w = n.snapshot_weightings.generators
    i = n.links.index[(n.links.carrier == "Lao IPP export") & ~n.links.index.str.contains("Hongsa")]
    return n.links_t.p0[i].mul(w, axis=0).sum().sum() * LAO_EXPORT_PRICE


def diagnostics(name):
    """Timing of Thai unserved demand and state of the system in those hours (block E)."""
    n = net(name)
    g = n.generators
    p = n.generators_t.p.filter(like="load shedding")
    th = p.loc[:, p.columns.str.startswith("TH")]
    s = th.sum(axis=1)
    hrs = s[s > 1].index
    if hrs.empty:
        print(f"  {name}: no Thai unserved demand")
        return
    loc = hrs + LOCAL
    by_node = th.sum()[th.sum() > 1e3] / 1e3
    thg = g.index[g.bus.str.startswith("TH") & g.carrier.isin(["CCGT", "OCGT", "coal", "lignite", "biomass"])]
    cap = (g.p_nom_opt[thg] * n.get_switchable_as_dense("Generator", "p_max_pu")[thg]).sum(axis=1)
    thermal = (n.generators_t.p[thg].sum(axis=1)[hrs] / cap[hrs]).mean()
    dis = n.links.index[(n.links.carrier == "battery discharger") & n.links.bus1.str.startswith("TH")]
    bat = (n.links_t.p0[dis].sum(axis=1)[hrs] / n.links.p_nom_opt[dis].sum()).mean()
    ipp = n.links.index[n.links.carrier == "Lao IPP export"]
    su = n.storage_units[n.storage_units.bus.isin(n.links.bus0[ipp])]
    soc = n.storage_units_t.state_of_charge[su.index].sum(axis=1) / (su.p_nom * su.max_hours).sum()
    wind_i = g.index[g.bus.str.startswith("TH") & (g.carrier == "onwind")]
    wind = (n.get_switchable_as_dense("Generator", "p_max_pu")[wind_i] * g.p_nom_opt[wind_i]).sum(axis=1)
    wd = (wind.groupby((wind.index + LOCAL).normalize()).sum() / 1e3)
    days = sorted(set(loc.normalize()))
    lines = n.lines[n.lines.bus0.str.startswith("TH") & n.lines.bus1.str.startswith("TH")]
    lmax = (n.lines_t.p0[lines.index].abs().loc[hrs] / (lines.s_nom_opt * lines.s_max_pu)).max()
    ev = pd.read_csv(ROOT / "results/P3/B_events.csv", parse_dates=["start"])
    ev = ev[(ev.resource == "vre") & (ev["quantile"] == 0.10) & (ev.country == "TH") & (ev.fleet == "LC-CAP")]
    dd = set(d for _, r in ev.iterrows() for d in pd.date_range(r.start, periods=r.days, freq="D"))
    on = s[hrs][[d in dd for d in loc.normalize()]].sum()
    big = ev[(ev.days >= 7) & ev.start.between(hrs.min() - pd.Timedelta(days=60), hrs.max())]
    print(f"  {name}: Thai peak {s.max() / 1e3:.2f} GW; on Thai drought days {on / 1e3:.1f} GWh ({100 * on / s.sum():.0f}%);"
          f" Thai events >= 7 d nearby {[(str(r.start.date()), int(r.days)) for _, r in big.iterrows()]}")
    print(f"  {name}: Thai unserved {s.sum() / 1e3:.1f} GWh in {len(hrs)} h; months {sorted(set(loc.month))}; local hours {sorted(set(loc.hour))};"
          f" by node (GWh) {by_node.round(1).to_dict()}; Thai thermal output/available {100 * thermal:.0f}%;"
          f" Thai battery discharge/power {100 * bat:.0f}%; Lao IPP reservoirs {100 * soc[hrs].mean():.0f}% full (year {100 * soc.min():.0f}-{100 * soc.max():.0f}%);"
          f" Thai wind on those days {wd.reindex(days).mean():.0f} GWh/day vs Apr-May mean {wd[wd.index.month.isin([4, 5])].mean():.0f};"
          f" most loaded Thai lines {lmax[lmax > 0.9].round(2).to_dict()}")


def months(name):
    """Unserved demand by country and month (GWh, local time) and monthly mean filling of the contracted Lao reservoirs."""
    n = net(name)
    w = n.snapshot_weightings.generators
    p = n.generators_t.p.filter(like="load shedding").mul(w, axis=0)
    m = p.T.groupby(p.columns.str[:2]).sum().T
    m = m.groupby((m.index + LOCAL).month).sum() / 1e3
    m = m.loc[:, m.sum() > 0.5].round(1)
    ipp = n.links.index[n.links.carrier == "Lao IPP export"]
    su = n.storage_units[n.storage_units.bus.isin(n.links.bus0[ipp])]
    soc = n.storage_units_t.state_of_charge[su.index].sum(axis=1) / (su.p_nom * su.max_hours).sum()
    sm = soc.groupby((soc.index + LOCAL).month).mean() * 100
    print(f"  {name}: unserved by month (GWh) {m.to_dict()}; Lao reservoir monthly mean max {sm.max():.0f}% (month {sm.idxmax()}),"
          f" min {sm.min():.0f}% (month {sm.idxmin()})")


def capacity_change(t, y):
    a, c = net(f"A_{t}_CAP_2037"), net(f"C_{t}_CAP_2037_w{y}")
    out = {}
    for k, n in [("A", a), ("C", c)]:
        g = n.generators
        out[k] = g.p_nom_opt.groupby([g.bus.str[:2], g.carrier]).sum() / 1e3
    d = (out["C"] - out["A"]).round(2)
    st = {k: n.stores[n.stores.carrier == "battery"] for k, n in [("A", a), ("C", c)]}
    bat = (st["C"].e_nom_opt.groupby(st["C"].bus.str[:2]).sum() - st["A"].e_nom_opt.groupby(st["A"].bus.str[:2]).sum()) / 1e3
    ex = {k: n.links.p_nom_opt[n.links.index.str.endswith("expansion")] for k, n in [("A", a), ("C", c)]}
    cor = {f"{a.links.at[i, 'bus0'][:2]}-{a.links.at[i, 'bus1'][:2]}": (round(ex['A'][i]), round(ex['C'][i])) for i in ex["A"].index
           if abs(ex["C"][i] - ex["A"][i]) > 20}
    print(f"  {t} {y}: generation GW {d[d.abs() > 0.2].to_dict()}; battery GWh {bat[bat.abs() > 0.5].round(1).to_dict()}; corridors MW (2022 design, redesign) {cor}")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    rows, events = {}, {}
    design = {t: net(f"A_{t}_CAP_2037") for t in TRADE}
    inv = {t: investment(design[t]) for t in TRADE}
    for t in TRADE:
        for y in YEARS:
            for block in ["E", "C"]:
                name = f"A_{t}_CAP_2037" if (block == "C" and y == 2022) else f"{block}_{t}_CAP_2037_w{y}"
                n = net(name)
                if n is None:
                    print("missing", name)
                    continue
                df, flows, _ = country_metrics(n)
                total = n.statistics.capex().sum() + n.statistics.opex().sum()
                ls = n.generators.index[n.generators.carrier == "load shedding"]
                shed_cost = (n.generators_t.p[ls].mul(n.snapshot_weightings.generators, axis=0) * n.generators.marginal_cost[ls]).sum().sum()
                r = {"block": block, "trade": t, "year": y, "cost_bnEUR": (total - shed_cost - lao_payment(n)) / 1e9,
                     "shed_cost_bnEUR": shed_cost / 1e9, "investment_bnEUR": (inv[t] if block == "E" else investment(n)) / 1e9}
                r.update({k: v for k, v in shedding(n).items() if k != "shed_by_country_GWh"})
                for c in df.columns:
                    for k in ["gas_TWh", "CO2_Mt", "net_imports_TWh", "VRE_curtailment_pct", "solar_GW", "battery_GWh", "OCGT_GW", "CCGT_GW"]:
                        r[f"{c}_{k}"] = df.at[k, c]
                rows[name] = r
                events[name] = shedding(n)["shed_by_country_GWh"]
                if block == "E" and r["shed_TWh"] > 0:
                    p = n.generators_t.p.filter(like="load shedding").sum(axis=1)
                    hrs = p[p > 1].index + LOCAL
                    print(f"  {name}: shedding hours (local) {hrs.min()} .. {hrs.max()}; months {sorted(set(hrs.month))}")
    res = pd.DataFrame(rows).T
    res.to_csv(OUT / "c1_summary.csv")
    pd.set_option("display.width", 250)
    cols = ["cost_bnEUR", "shed_cost_bnEUR", "investment_bnEUR", "shed_TWh", "shed_peak_GW", "shed_hours", "TH_gas_TWh", "TH_CO2_Mt", "TH_net_imports_TWh",
            "TH_VRE_curtailment_pct", "TH_solar_GW", "TH_battery_GWh", "TH_OCGT_GW"]
    print(res[["block", "trade", "year"] + cols].to_string())
    print("shedding by country (GWh):", {k: v for k, v in events.items() if v})
    print("Extra cost of operating the 2022 design in each year (bn EUR, E minus E 2022) and of designing for it (C minus A):")
    for t in TRADE:
        e0 = rows.get(f"E_{t}_CAP_2037_w2022", {}).get("cost_bnEUR")
        a0 = rows[f"A_{t}_CAP_2037"]["cost_bnEUR"]
        print(f"  {t}: check E2022 - A = {e0 - a0:.4f} (must be about 0)" if e0 is not None else f"  {t}: E2022 missing")
        for y in YEARS[1:]:
            e, c = rows.get(f"E_{t}_CAP_2037_w{y}"), rows.get(f"C_{t}_CAP_2037_w{y}")
            if e and c:
                print(f"  {t} {y}: stress {e['cost_bnEUR'] - a0:+.3f} excl. lost load (shed {e['shed_TWh'] * 1e3:.1f} GWh, peak {e['shed_peak_GW']:.2f} GW,"
                      f" {e['shed_hours']} h), redesign {c['cost_bnEUR'] - a0:+.3f}")
    print("Diagnostics of Thai unserved demand (block E):")
    for name in [f"E_{t}_CAP_2037_w{y}" for t in TRADE for y in YEARS[1:]]:
        diagnostics(name)
    print("Unserved demand by month and Lao reservoir filling (block E):")
    for name in [f"E_{t}_CAP_2037_w{y}" for t in TRADE for y in YEARS[1:]]:
        months(name)
    for t in TRADE:
        g = design[t].generators
        print(f"  A_{t}_CAP_2037: Thai onshore wind {g.p_nom_opt[g.bus.str.startswith('TH') & (g.carrier == 'onwind')].sum() / 1e3:.2f} GW")
    print("Capacity change when designed for the year (C minus A):")
    for t in TRADE:
        for y in YEARS[1:]:
            capacity_change(t, y)
    tot = net("A_REG_CAP_2037")
    print(f"  regional demand {tot.loads_t.p_set.mul(tot.snapshot_weightings.generators, axis=0).sum().sum() / 1e6:.1f} TWh")
