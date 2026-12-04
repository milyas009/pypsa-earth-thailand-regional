"""
P2: indicators per country for solved regional networks (thailand/solve_regional.py).

Usage (from the repository root):
    python thailand/analyze_regional.py M1_PLAN M1_CAP
Writes results/REG2037_M0/scenarios/regional_summary.csv (rows: indicator, columns: scenario/country).
"""

import sys
from pathlib import Path

import pandas as pd
import pypsa

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results/REG2037_M0/scenarios"
RE = ["solar", "onwind", "offwind-ac", "offwind-dc", "biomass", "ror", "geothermal"]
VRE = ["solar", "onwind", "offwind-ac", "offwind-dc"]
LAO_EXPORT_PRICE = 55.0


def country_metrics(n):
    w = n.snapshot_weightings.generators
    cty = n.buses.country.copy()
    cty[cty.isna() | (cty == "")] = cty.index[cty.isna() | (cty == "")].str[:2]  # e.g. "LA Hongsa" -> "LA"
    g = n.generators.assign(c=cty.reindex(n.generators.bus).values)
    gen = n.generators_t.p.mul(w, axis=0).sum().groupby([g.c, g.carrier]).sum().unstack(fill_value=0) / 1e6
    su = n.storage_units.assign(c=cty.reindex(n.storage_units.bus).values)
    hyd = n.storage_units_t.p_dispatch[su.index[su.carrier == "hydro"]].mul(w, axis=0).sum().groupby(su.c).sum() / 1e6
    cap = g.groupby([g.c, g.carrier]).p_nom_opt.sum().unstack(fill_value=0) / 1e3
    pot = (n.get_switchable_as_dense("Generator", "p_max_pu") * g.p_nom_opt).mul(w, axis=0).sum()
    vre_i = g.index[g.carrier.isin(VRE)]
    curt = (pot[vre_i] - n.generators_t.p[vre_i].mul(w, axis=0).sum()).groupby(g.c[vre_i]).sum()
    vre_pot = pot[vre_i].groupby(g.c[vre_i]).sum()
    ld = n.loads_t.p_set.mul(w, axis=0).sum()
    dem = ld.groupby(cty.reindex(n.loads.loc[ld.index, "bus"]).values).sum() / 1e6
    em = (n.generators_t.p.mul(w, axis=0).sum() / g.efficiency * g.carrier.map(n.carriers.co2_emissions).fillna(0))
    co2 = em.groupby(g.c).sum() / 1e6
    st = n.stores[n.stores.carrier == "battery"].assign(c=lambda d: cty.reindex(d.bus.str.replace(" battery", "")).values)
    rows = {}
    for c in sorted(dem.index):
        G = gen.loc[c] if c in gen.index else pd.Series(dtype=float)
        C = cap.loc[c] if c in cap.index else pd.Series(dtype=float)
        re_twh = G.reindex(RE).fillna(0).sum() + hyd.get(c, 0)
        rows[c] = {
            "demand_TWh": dem[c],
            "domestic_RE_share_pct": 100 * re_twh / dem[c],
            "hydro_TWh": hyd.get(c, 0) + G.get("ror", 0),
            "solar_TWh": G.get("solar", 0), "wind_TWh": G.get("onwind", 0),
            "gas_TWh": G.get("CCGT", 0) + G.get("OCGT", 0), "coal_lignite_TWh": G.get("coal", 0) + G.get("lignite", 0),
            "solar_GW": C.get("solar", 0), "wind_GW": C.get("onwind", 0), "CCGT_GW": C.get("CCGT", 0), "OCGT_GW": C.get("OCGT", 0),
            "battery_GWh": st[st.c == c].e_nom_opt.sum() / 1e3,
            "VRE_curtailment_pct": 100 * curt.get(c, 0) / vre_pot.get(c, 1) if vre_pot.get(c, 0) > 0 else 0,
            "CO2_Mt": co2.get(c, 0),
            "load_shedding_TWh": G.get("load shedding", 0) if "load shedding" in G.index else 0,
        }
    df = pd.DataFrame(rows)
    # net imports per country = demand - generation - storage dispatch balance (from flows on cross-border branches)
    flows = {}
    L = n.lines.assign(c0=cty.reindex(n.lines.bus0).values, c1=cty.reindex(n.lines.bus1).values)
    for l, r in L[L.c0 != L.c1].iterrows():
        f = (n.lines_t.p0[l] * w).sum() / 1e6
        flows[(r.c0, r.c1)] = flows.get((r.c0, r.c1), 0) + f
    lk = n.links[n.links.carrier.isin(["DC", "Lao IPP export", "cross-border AC"])]
    for l, r in lk.iterrows():
        f = (n.links_t.p0[l] * w).sum() / 1e6
        key = (cty[r.bus0], cty[r.bus1])
        flows[key] = flows.get(key, 0) + f
    net_imp = pd.Series(0.0, index=df.columns)
    for (a, b), f in flows.items():
        net_imp[b] = net_imp.get(b, 0) + f
        net_imp[a] = net_imp.get(a, 0) - f
    df.loc["net_imports_TWh"] = net_imp
    hydro_links = n.links.index[(n.links.carrier == "Lao IPP export") & ~n.links.index.str.contains("Hongsa")]
    exp = n.links_t.p0[hydro_links].mul(w, axis=0).sum().sum()  # contracted hydro exports (priced); Hongsa unpriced
    # costs are annual in every weather year: PyPSA-Earth scales the 8,784 snapshot weights of 2020 to 8,760 h
    total = {"system_cost_bnEUR": n.objective / 1e9 if n.objective else float("nan"),
             # payment at each link's own contract price (55 EUR/MWh except in the price sensitivity S_LAOP*)
             "system_cost_excl_Lao_payment_bnEUR": (n.objective - (n.links_t.p0[hydro_links].mul(w, axis=0).sum()
                                                                   * n.links.loc[hydro_links, "marginal_cost"]).sum()) / 1e9,
             "Lao_IPP_export_TWh": exp / 1e6}
    return df, flows, total


if __name__ == "__main__":
    names = sys.argv[1:] or ["M1_PLAN", "M1_CAP"]
    out = {}
    for s in names:
        n = pypsa.Network(next(ROOT.glob(f"results/*/scenarios/{s}.nc")))  # weather-year runs have their own run name
        df, flows, total = country_metrics(n)
        for c in df.columns:
            out[(s, c)] = df[c]
        out[(s, "REGION")] = pd.Series(total)
        print(f"== {s}: " + ", ".join(f"{k} {v:.2f}" for k, v in total.items()))
        print("   cross-border energy (TWh, positive = first to second):", {f"{a}->{b}": round(v, 1) for (a, b), v in flows.items()})
    res = pd.DataFrame(out)
    res.round(6).to_csv(RES / "regional_summary.csv")  # full precision; rounding only in tables and figures
    pd.set_option("display.width", 250)
    print(res.round(1).to_string())
