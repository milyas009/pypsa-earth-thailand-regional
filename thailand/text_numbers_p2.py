"""
Numbers cited in the text of P2 (and Chapters 5 and 6 of the thesis) that are not in a table, from the solved networks
and results/REG2037_M0/scenarios/regional_summary.csv. Prints them grouped by manuscript section.

Usage (from the model root, pypsa-earth environment):
    python thailand/text_numbers_p2.py
"""

import logging
import sys
from pathlib import Path

import pandas as pd
import pypsa

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "thailand"))
logging.disable(logging.WARNING)
import make_figures_regional as mfr  # noqa: E402

R = pd.read_csv(ROOT / "results/REG2037_M0/scenarios/regional_summary.csv", header=[0, 1], index_col=0)
LOCAL = pd.Timedelta(hours=7)


def v(run, c, k):
    return R[(run, c)][k]


def cost(run):
    return v(run, "REGION", "system_cost_excl_Lao_payment_bnEUR")


def net(name):
    return pypsa.Network(next(ROOT.glob(f"results/*/scenarios/{name}.nc")))


def p(label, value, fmt=".2f"):
    print(f"  {label}: {value:{fmt}}")


def rng(vals, fmt=".2f"):
    return f"{min(vals):{fmt}}--{max(vals):{fmt}}"


def regional_co2(run):
    return sum(v(run, c, "CO2_Mt") for c in ["TH", "LA", "KH", "MY"])


def flows(n):
    """Annual net flows between country pairs (TWh), positive in the direction of the key."""
    cty = n.buses.country.copy()
    cty[cty.isna() | (cty == "")] = cty.index[cty.isna() | (cty == "")].str[:2]
    lk = n.links[n.links.carrier.isin(mfr.FLOW_CARRIERS)]
    f = n.links_t.p0[lk.index].mul(n.snapshot_weightings.generators, axis=0).sum() / 1e6
    out = {}
    for i, l in lk.iterrows():
        a, b = cty[l.bus0], cty[l.bus1]
        if a == b:
            continue
        key, s = (f"{a}->{b}", 1) if a < b else (f"{b}->{a}", -1)
        out[key] = out.get(key, 0) + s * f[i]
    return {k: round(x, 2) for k, x in out.items()}


if __name__ == "__main__":
    print("Value of trade (bn EUR/yr; ISO minus case)")
    bil, reg, pct = [], [], []
    for w in ["PLAN", "CAP"]:
        for y in ["2037", "2050"]:
            b, r = cost(f"A_ISO_{w}_{y}") - cost(f"A_BIL_{w}_{y}"), cost(f"A_ISO_{w}_{y}") - cost(f"A_REG_{w}_{y}")
            bil.append(b), reg.append(r), pct.append(100 * r / cost(f"A_ISO_{w}_{y}"))
            print(f"  {w} {y}: BIL {b:.3f}, REG {r:.3f} ({100 * r / cost(f'A_ISO_{w}_{y}'):.1f}%), share from BIL {100 * b / r:.0f}%")
    print(f"  ranges: BIL {rng(bil)}, REG {rng(reg)}, % {rng(pct, '.1f')}")

    print("Corridors and flows")
    for name in ["A_REG_CAP_2037", "A_REG_CAP_2050", "A_REG_PLAN_2037", "A_REG_PLAN_2050"]:
        n = net(name)
        e = n.links[n.links.index.str.endswith("expansion")]
        print(f"  {name} new capacity (MW):", {i.replace(" expansion", ""): round(e.p_nom_opt[i]) for i in e.index},
              "| max:", {i.replace(" expansion", ""): round(e.p_nom_max[i]) for i in e.index})
        print("    flows (TWh):", flows(n))
    kh = [-v(r, "KH", "net_imports_TWh") * -1 for r in R.columns.get_level_values(0).unique() if "_REG_" in r]
    p("KH net imports in REG runs (TWh) range", 0), print("   ", rng([v(r, "KH", "net_imports_TWh") for r in R.columns.get_level_values(0).unique() if "_REG_" in r], ".1f"))
    for name in ["A_REG_CAP_2037", "A_REG_CAP_2050"]:
        m = mfr.monthly_corridor_flows(net(name))
        print(f"  {name} monthly flows (TWh):"), print(m.round(2).to_string())

    print("Thai mix across trade cases")
    for w in ["PLAN", "CAP"]:
        for y in ["2037", "2050"]:
            print(f"  {w} {y}: RE " + ", ".join(f"{t} {v(f'A_{t}_{w}_{y}', 'TH', 'domestic_RE_share_pct'):.1f}" for t in ["ISO", "BIL", "REG"]),
                  "| imports " + ", ".join(f"{t} {v(f'A_{t}_{w}_{y}', 'TH', 'net_imports_TWh'):.1f}" for t in ["ISO", "BIL", "REG"]),
                  "| OCGT " + ", ".join(f"{t} {v(f'A_{t}_{w}_{y}', 'TH', 'OCGT_GW'):.1f}" for t in ["ISO", "BIL", "REG"]),
                  "| gas TWh " + ", ".join(f"{t} {v(f'A_{t}_{w}_{y}', 'TH', 'gas_TWh'):.1f}" for t in ["ISO", "BIL", "REG"]),
                  "| wind " + ", ".join(f"{t} {v(f'A_{t}_{w}_{y}', 'TH', 'wind_GW'):.1f}" for t in ["ISO", "BIL", "REG"]),
                  "| bat " + ", ".join(f"{t} {v(f'A_{t}_{w}_{y}', 'TH', 'battery_GWh'):.0f}" for t in ["ISO", "BIL", "REG"]),
                  "| curt " + ", ".join(f"{t} {v(f'A_{t}_{w}_{y}', 'TH', 'VRE_curtailment_pct'):.1f}" for t in ["ISO", "BIL", "REG"]),
                  "| regional CO2 ISO-REG", f"{regional_co2(f'A_ISO_{w}_{y}') - regional_co2(f'A_REG_{w}_{y}'):.1f}",
                  "| TH CO2 " + ", ".join(f"{t} {v(f'A_{t}_{w}_{y}', 'TH', 'CO2_Mt'):.1f}" for t in ["ISO", "BIL", "REG"]))

    print("Demand flexibility")
    for y in ["2037", "2050"]:
        base = cost(f"A_REG_CAP_{y}")
        for k in [5, 10]:
            p(f"{y} DSM{k} saving vs REG", base - cost(f"D_REG_CAP_{y}_DSM{k}"))
        p(f"{y} trade expansion (ISO-REG, CAP)", cost(f"A_ISO_CAP_{y}") - base)
        p(f"{y} combined DSM10 + trade vs ISO", cost(f"A_ISO_CAP_{y}") - cost(f"D_REG_CAP_{y}_DSM10"))
        p(f"{y} Thai battery REG -> DSM10 (GWh)", v(f"A_REG_CAP_{y}", "TH", "battery_GWh"), ".0f"), p("    to", v(f"D_REG_CAP_{y}_DSM10", "TH", "battery_GWh"), ".0f")
        n = net(f"D_REG_CAP_{y}_DSM10")
        up = n.links.index[n.links.index.str.endswith("DSM up")]
        dn = n.links.index[n.links.index.str.endswith("DSM down")]
        shift = (n.links_t.p0[up].sum(axis=1) - n.links_t.p0[dn].sum(axis=1)) / 1e3
        loc = shift.set_axis(shift.index + LOCAL)
        prof = loc.groupby(loc.index.hour).mean()
        p(f"{y} mean extra demand 10-15h (GW)", prof.loc[10:14].mean(), ".1f")
        print("    hourly mean shift (GW):", prof.round(1).to_dict())

    print("Contracts")
    for y in ["2037", "2050"]:
        print(f"  {y} contracted Lao lines TWh: " + ", ".join(f"{t} {v(f'A_{t}_CAP_{y}', 'REGION', 'Lao_IPP_export_TWh'):.1f}" for t in ["ISO", "BIL", "REG"])
              + " | must-take: " + ", ".join(f"{t} {v(f'B_{t}_CAP_{y}', 'REGION', 'Lao_IPP_export_TWh'):.1f}" for t in ["ISO", "BIL", "REG"]))
        print(f"  {y} Thai net imports MT: " + ", ".join(f"{t} {v(f'B_{t}_CAP_{y}', 'TH', 'net_imports_TWh'):.1f}" for t in ["ISO", "BIL", "REG"])
              + " | rise vs base: " + ", ".join(f"{t} {v(f'B_{t}_CAP_{y}', 'TH', 'net_imports_TWh') - v(f'A_{t}_CAP_{y}', 'TH', 'net_imports_TWh'):.1f}" for t in ["ISO", "BIL", "REG"]))
        print(f"  {y} Thai wind MT: " + ", ".join(f"{t} {v(f'B_{t}_CAP_{y}', 'TH', 'wind_GW'):.1f}" for t in ["ISO", "BIL", "REG"])
              + " | base: " + ", ".join(f"{t} {v(f'A_{t}_CAP_{y}', 'TH', 'wind_GW'):.1f}" for t in ["ISO", "BIL", "REG"]))
        print(f"  {y} Thai RE fall: " + ", ".join(f"{t} {v(f'A_{t}_CAP_{y}', 'TH', 'domestic_RE_share_pct') - v(f'B_{t}_CAP_{y}', 'TH', 'domestic_RE_share_pct'):.1f}" for t in ["ISO", "BIL", "REG"]))
        print(f"  {y} cost fall: " + ", ".join(f"{t} {cost(f'A_{t}_CAP_{y}') - cost(f'B_{t}_CAP_{y}'):.2f}" for t in ["ISO", "BIL", "REG"]))
        print(f"  {y} regional CO2 change MT-base: " + ", ".join(f"{t} {regional_co2(f'B_{t}_CAP_{y}') - regional_co2(f'A_{t}_CAP_{y}'):.1f}" for t in ["ISO", "BIL", "REG"]))
        print(f"  {y} Lao solar TWh MT vs base: " + ", ".join(f"{t} {v(f'B_{t}_CAP_{y}', 'LA', 'solar_TWh'):.1f}/{v(f'A_{t}_CAP_{y}', 'LA', 'solar_TWh'):.1f}" for t in ["ISO", "BIL", "REG"]))
        p(f"{y} value of trade expansion under MT", cost(f"B_ISO_CAP_{y}") - cost(f"B_REG_CAP_{y}"))

    print("Weather years (CAP 2037)")
    for y in ["2020", "2025"]:
        iso, reg_ = cost(f"C_ISO_CAP_2037_w{y}"), cost(f"C_REG_CAP_2037_w{y}")
        p(f"{y} value ISO-REG", iso - reg_), p(f"{y} ISO cost - 2022 ISO", iso - cost("A_ISO_CAP_2037")), p(f"{y} REG cost - 2022 REG", reg_ - cost("A_REG_CAP_2037"))
        p(f"{y} Lao hydro TWh REG/ISO", v(f"C_REG_CAP_2037_w{y}", "LA", "hydro_TWh"), ".1f"), p("    ISO", v(f"C_ISO_CAP_2037_w{y}", "LA", "hydro_TWh"), ".1f")
        p(f"{y} unserved (all countries, TWh)", sum(v(f"C_{t}_CAP_2037_w{y}", c, "load_shedding_TWh") for t in ["ISO", "REG"] for c in ["TH", "LA", "KH", "MY"]), ".3f")
    p("2022 value", cost("A_ISO_CAP_2037") - cost("A_REG_CAP_2037"))

    print("Drought week (2020, CAP 2037)")
    runs = {t: net(f"C_{t}_CAP_2037_w2020") for t in ["ISO", "REG"]}
    start, low, mean = mfr.drought_week(runs["REG"])
    p("start (UTC)", 0), print("   ", start, f"ratio {low:.3f}, mean {mean:.3f}, below mean {100 * (1 - low / mean):.0f}%")
    week = slice(start, start + pd.Timedelta(hours=167))
    for t, n in runs.items():
        sup, load = mfr.thai_dispatch(n)
        s = sup.loc[week]
        imp = s["Net imports"]
        th = n.buses.index[n.buses.country == "TH"]
        g = n.generators
        opc = (n.generators_t.p.loc[week] * g.marginal_cost).sum().sum()
        dem = n.loads_t.p_set.loc[week, n.loads.index[n.loads.bus.isin(th)]].sum().sum() / 1e3
        gas = s.filter(like="Gas").sum().sum() if any("Gas" in c or "gas" in c for c in s.columns) else float("nan")
        print(f"  {t}: Thai net imports {imp.sum() / 1e3:.2f} TWh, max {imp.max():.1f} GW, generator operating cost {opc / 1e6:.1f} m EUR,"
              f" gas share {100 * s[[c for c in s.columns if 'as' in c]].sum().sum() / dem:.0f}% of Thai demand", list(s.columns))

    print("2050 emissions and cap test")
    print("  PLAN 2050 Thai CO2: " + ", ".join(f"{t} {v(f'A_{t}_PLAN_2050', 'TH', 'CO2_Mt'):.1f}" for t in ["ISO", "BIL", "REG"]))
    print("  PLAN 2050 Thai RE: " + ", ".join(f"{t} {v(f'A_{t}_PLAN_2050', 'TH', 'domestic_RE_share_pct'):.1f}" for t in ["ISO", "BIL", "REG"]))
    print("  PLAN 2050 Thai gas TWh: " + ", ".join(f"{t} {v(f'A_{t}_PLAN_2050', 'TH', 'gas_TWh'):.0f}" for t in ["ISO", "BIL", "REG"]))
    print("  PLAN 2050 Thai wind GW: " + ", ".join(f"{t} {v(f'A_{t}_PLAN_2050', 'TH', 'wind_GW'):.1f}" for t in ["ISO", "BIL", "REG"]))
    print("  CAP 2050 Thai solar/wind/bat: " + ", ".join(f"{t} {v(f'A_{t}_CAP_2050', 'TH', 'solar_GW'):.0f}/{v(f'A_{t}_CAP_2050', 'TH', 'wind_GW'):.1f}/{v(f'A_{t}_CAP_2050', 'TH', 'battery_GWh'):.0f}" for t in ["ISO", "BIL", "REG"]))
    print("  CAP 2050 Thai gas TWh: " + ", ".join(f"{t} {v(f'A_{t}_CAP_2050', 'TH', 'gas_TWh'):.0f}" for t in ["ISO", "BIL", "REG"]))
    t = net("TEST_ISO_PLAN_2050_CO2")
    ls = t.generators.index[t.generators.carrier == "load shedding"]
    th = t.buses.index[t.buses.country == "TH"]
    u = t.generators_t.p[ls].mul(t.snapshot_weightings.generators, axis=0).sum()
    uth = u[t.generators.loc[ls, "bus"].isin(th).values].sum() / 1e6
    dem = t.loads_t.p_set[t.loads.index[t.loads.bus.isin(th)]].mul(t.snapshot_weightings.generators, axis=0).sum().sum() / 1e6
    p("cap test Thai unserved TWh", uth, ".1f"), p("  share of Thai demand %", 100 * uth / dem, ".1f")

    print("Sensitivity: Lao hydropower 2050 at 18 GW (technically exploitable without the Mekong mainstream) instead of 23 GW")
    from analyze_regional import LAO_EXPORT_PRICE, country_metrics

    def objective_cost(n):  # same convention as regional_summary.csv: objective minus contracted Lao payments
        w = n.snapshot_weightings.generators
        ipp = n.links.index[(n.links.carrier == "Lao IPP export") & ~n.links.index.str.contains("Hongsa")]
        return (n.objective - n.links_t.p0[ipp].mul(w, axis=0).sum().sum() * LAO_EXPORT_PRICE) / 1e9

    for wld in ["CAP", "PLAN"]:
        c = {}
        for t in ["ISO", "REG"]:
            a, s = net(f"A_{t}_{wld}_2050"), net(f"S_LA18_{t}_{wld}_2050")
            c[(t, 23)], c[(t, 18)] = objective_cost(a), objective_cost(s)
            ma, ms = country_metrics(a)[0], country_metrics(s)[0]
            shed = s.generators_t.p.filter(like="load shedding").sum().sum() / 1e6
            print(f"  {wld} {t}: cost {c[(t, 23)]:.2f} -> {c[(t, 18)]:.2f} ({c[(t, 18)] - c[(t, 23)]:+.2f}, {100 * (c[(t, 18)] / c[(t, 23)] - 1):+.1f}%);"
                  f" TH solar {ma.at['solar_GW', 'TH']:.0f} -> {ms.at['solar_GW', 'TH']:.0f} GW; TH CO2 {ma.at['CO2_Mt', 'TH']:.1f} -> {ms.at['CO2_Mt', 'TH']:.1f} Mt;"
                  f" TH net imports {ma.at['net_imports_TWh', 'TH']:.1f} -> {ms.at['net_imports_TWh', 'TH']:.1f} TWh; unserved {shed:.3f} TWh")
        print(f"  {wld} value of expanded trade: 23 GW {c[('ISO', 23)] - c[('REG', 23)]:.2f}, 18 GW {c[('ISO', 18)] - c[('REG', 18)]:.2f} bn EUR/yr")

    print("Sensitivity: Peninsular Malaysia gas 2050 at 23 GW (18% share of the peninsular plan) instead of 28 GW")
    for wld in ["CAP", "PLAN"]:
        c = {}
        for t in ["ISO", "REG"]:
            a, s = net(f"A_{t}_{wld}_2050"), net(f"S_MYG23_{t}_{wld}_2050")
            c[(t, 28)], c[(t, 23)] = objective_cost(a), objective_cost(s)
            ma, ms = country_metrics(a)[0], country_metrics(s)[0]
            shed = s.generators_t.p.filter(like="load shedding").sum().sum() / 1e6
            rows = [r for r in ["solar_GW", "battery_GWh", "gas_TWh", "CO2_Mt", "net_imports_TWh"] if r in ma.index]
            chg = "; ".join(f"{cty} {r} {ma.at[r, cty]:.1f} -> {ms.at[r, cty]:.1f}" for cty in ["TH", "MY"] for r in rows)
            print(f"  {wld} {t}: cost {c[(t, 28)]:.2f} -> {c[(t, 23)]:.2f} ({c[(t, 23)] - c[(t, 28)]:+.2f}, {100 * (c[(t, 23)] / c[(t, 28)] - 1):+.1f}%); {chg}; unserved {shed:.3f} TWh")
        print(f"  {wld} value of expanded trade: 28 GW {c[('ISO', 28)] - c[('REG', 28)]:.2f}, 23 GW {c[('ISO', 23)] - c[('REG', 23)]:.2f} bn EUR/yr")

    print("Sensitivity: contract price of the Lao hydropower imports at 45 and 65 EUR/MWh instead of 55 (price-based dispatch, CAP)")
    lp_rows = []
    for y in ["2037", "2050"]:
        for t in ["ISO", "REG"]:
            row = []
            for pr, name in [(45, f"S_LAOP45_{t}_CAP_{y}"), (55, f"A_{t}_CAP_{y}"), (65, f"S_LAOP65_{t}_CAP_{y}")]:
                m, _, tot = country_metrics(net(name))  # cost without the payment at each link's own price
                row.append((pr, tot["Lao_IPP_export_TWh"], tot["system_cost_excl_Lao_payment_bnEUR"], m.at["domestic_RE_share_pct", "TH"]))
            mt = v(f"B_{t}_CAP_{y}", "REGION", "system_cost_excl_Lao_payment_bnEUR")
            lp_rows += [{"year": y, "trade": t, "price_EURperMWh": pr, "contracted_lines_TWh": e, "regional_cost_excl_Lao_payment_bnEUR": c,
                         "must_take_saving_bnEUR": c - mt, "Thai_domestic_RE_share_pct": re} for pr, e, c, re in row]
            print(f"  {y} {t}: " + "; ".join(f"{pr} EUR/MWh: contracted lines {e:.1f} TWh, regional cost {c:.2f}, must-take saving {c - mt:.2f}, Thai RE {re:.1f}%"
                                              for pr, e, c, re in row))
        vt = {pr: country_metrics(net(n_iso))[2]["system_cost_excl_Lao_payment_bnEUR"] - country_metrics(net(n_reg))[2]["system_cost_excl_Lao_payment_bnEUR"]
              for pr, n_iso, n_reg in [(45, f"S_LAOP45_ISO_CAP_{y}", f"S_LAOP45_REG_CAP_{y}"), (55, f"A_ISO_CAP_{y}", f"A_REG_CAP_{y}"),
                                       (65, f"S_LAOP65_ISO_CAP_{y}", f"S_LAOP65_REG_CAP_{y}")]}
        print(f"  {y} value of expanded trade (CAP): " + ", ".join(f"{pr} EUR/MWh {x:.2f}" for pr, x in vt.items()) + " bn EUR/yr")
    pd.DataFrame(lp_rows).round(4).to_csv(ROOT / "results/REG2037_M0/scenarios/sensitivity_lao_price.csv", index=False)
    print("  wrote results/REG2037_M0/scenarios/sensitivity_lao_price.csv")
