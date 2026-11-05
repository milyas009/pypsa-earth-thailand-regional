"""
P4 (operational security): indicators of the constrained runs P4_* (thailand/solve_regional.py, constraints in
thailand/p4_security.py) against the unconstrained A runs. Writes results/P4/p4_summary.csv and prints the numbers cited
in the paper.

Costs: annualised investment plus operating cost (PyPSA statistics), excluding the payments for contracted Lao imports
(a transfer within the region), so that constrained and unconstrained runs are compared on the same basis.

Usage (from the model root, pypsa-earth environment):
    python thailand/p4_numbers.py
"""

import logging
import sys
from pathlib import Path

import pandas as pd
import pypsa

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "thailand"))
logging.disable(logging.WARNING)
import p4_metrics as pm  # noqa: E402
from analyze_regional import LAO_EXPORT_PRICE  # noqa: E402
from solve_regional import P4_C, P4_H, P4_VARIANTS  # noqa: E402

RES = ROOT / "results/REG2037_M0/scenarios"
OUT = ROOT / "results/P4"
MAIN = ["I", "R", "S", "RSI", "RSIG"]
SENS = ["S65", "S85", "RSI-thai", "RSI-C1225", "RSI-Rhigh"]
ROBUST = ["I-nohydro"]  # both trade cases


def cost(n):
    w = n.snapshot_weightings.generators
    ipp = n.links.index[(n.links.carrier == "Lao IPP export") & ~n.links.index.str.contains("Hongsa")]
    lao = n.links_t.p0[ipp].mul(w, axis=0).sum().sum() * LAO_EXPORT_PRICE
    return (n.statistics.capex().sum() + n.statistics.opex().sum() - lao) / 1e9


def thai(n):
    w = n.snapshot_weightings.generators
    g = n.generators
    th = g.index[g.bus.str.startswith("TH")]
    gen = n.generators_t.p[th].mul(w, axis=0).sum().groupby(g.carrier[th]).sum() / 1e6
    cap = g.p_nom_opt[th].groupby(g.carrier[th]).sum() / 1e3
    vre = th[g.carrier[th].isin(["solar", "onwind"])]
    pot = (n.get_switchable_as_dense("Generator", "p_max_pu")[vre] * g.p_nom_opt[vre]).mul(w, axis=0).sum().sum() / 1e6
    em = (n.generators_t.p[th].mul(w, axis=0).sum() / g.efficiency[th] * g.carrier[th].map(n.carriers.co2_emissions).fillna(0)).sum() / 1e6
    st = n.stores[(n.stores.carrier == "battery") & n.stores.bus.str.startswith("TH")]
    dis = n.links[(n.links.carrier == "battery discharger") & n.links.bus1.str.startswith("TH")]
    return {"TH_gas_TWh": gen.reindex(["CCGT", "OCGT"]).fillna(0).sum(), "TH_coal_TWh": gen.reindex(["coal", "lignite"]).fillna(0).sum(),
            "TH_CO2_Mt": em, "TH_solar_GW": cap.get("solar", 0), "TH_wind_GW": cap.get("onwind", 0), "TH_OCGT_GW": cap.get("OCGT", 0),
            "TH_CCGT_GW": cap.get("CCGT", 0), "TH_battery_GWh": st.e_nom_opt.sum() / 1e3, "TH_battery_GW": dis.p_nom_opt.sum() / 1e3,
            "TH_VRE_curt_pct": 100 * (pot - gen.reindex(["solar", "onwind"]).fillna(0).sum()) / pot}


def security(n, variant):
    m = pm.metrics(n)
    out = {"snsp_max": m.snsp.max(), "h_snsp_gt_75": int((m.snsp > 0.7501).sum()), "inertia_dispatch_min_GWs": m.inertia_GWs.min()}
    on_g, on_s = n.generators_t.get("online"), n.storage_units_t.get("online")
    if on_g is not None and not on_g.empty:
        Hv = P4_VARIANTS.get(variant, {}).get("H", P4_H)
        E = (on_g * n.generators.carrier[on_g.columns].map(Hv)).sum(axis=1) + (on_s * n.storage_units.carrier[on_s.columns].map(Hv)).sum(axis=1)
        p = n.generators_t.p[on_g.columns].sum(axis=1) + n.storage_units_t.p_dispatch[on_s.columns].sum(axis=1)
        out.update({"inertia_online_min_GWs": E.min() / 1e3, "online_minus_output_mean_GW": (on_g.sum(axis=1) + on_s.sum(axis=1) - p).mean() / 1e3})
        v = P4_VARIANTS.get(variant, {})
        if v.get("E_min"):
            out["h_inertia_binding"] = int((E <= v["E_min"] * 1.001).sum())
        if v.get("snsp"):
            out["h_snsp_binding"] = int((m.snsp >= v["snsp"] - 1e-3).sum())
    return out


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    rows = {}
    for t in ["ISO", "REG"]:
        for y in ["2037", "2050"]:
            base = pypsa.Network(RES / f"A_{t}_CAP_{y}.nc")
            c0 = cost(base)
            rows[f"A_{t}_CAP_{y}"] = {"trade": t, "year": y, "variant": "base", "cost_bnEUR": c0, "d_cost_bnEUR": 0.0, "d_cost_pct": 0.0,
                                     **thai(base), **security(base, "base")}
            for v in MAIN + ROBUST + (SENS if t == "REG" else []):
                name = f"P4_{t}_CAP_{y}_{v}"
                f = RES / f"{name}.nc"
                if not f.exists():
                    print("missing", name)
                    continue
                n = pypsa.Network(f)
                c = cost(n)
                rows[name] = {"trade": t, "year": y, "variant": v, "cost_bnEUR": c, "d_cost_bnEUR": c - c0, "d_cost_pct": 100 * (c - c0) / c0,
                              **thai(n), **security(n, v)}
    df = pd.DataFrame(rows).T
    df.to_csv(OUT / "p4_summary.csv")
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 40)
    cols = ["d_cost_bnEUR", "d_cost_pct", "TH_gas_TWh", "TH_CO2_Mt", "TH_solar_GW", "TH_wind_GW", "TH_battery_GWh", "TH_OCGT_GW",
            "TH_VRE_curt_pct", "h_snsp_gt_75", "inertia_online_min_GWs", "h_inertia_binding", "h_snsp_binding", "online_minus_output_mean_GW"]
    print(df[["variant"] + [c for c in cols if c in df]].to_string(float_format=lambda x: f"{x:.2f}"))
    print(f"E_min = {25 * P4_C:.0f} MWs (largest in-feed {P4_C:.0f} MW)")
    for name in ["A_ISO_CAP_2037", "A_REG_CAP_2037"]:
        h = pd.read_csv(OUT / f"hourly_{name}.csv", index_col=0, parse_dates=True)
        loc = (h.index[h.snsp > 0.75] + pd.Timedelta(hours=7)).hour
        print(f"{name}: hours with SNSP > 75% at local hours {sorted(set(loc))}")
