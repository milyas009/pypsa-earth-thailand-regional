"""
P4 (operational security), RQ1: hourly security metrics of the solved regional runs (thailand/solve_regional.py), without
re-optimisation. Writes results/P4/metrics.csv and prints the numbers cited in the paper.

Metrics for the Thai synchronous area (Thai plants plus the contracted Lao plants and Hongsa, which feed the Thai grid
through AC lines):
- SNSP: (solar + wind + battery discharge + HVDC imports) / (demand + battery charging + electrolysis + net exports), as
  defined by EirGrid (non-synchronous generation and net HVDC imports over demand and net HVDC exports); batteries count
  as non-synchronous, as in the EirGrid SNSP constraint. Net exports over the AC ties to Lao PDR and Cambodia are added
  to the denominator (signed); DC exports get no credit. Same definition as the constraint in thailand/p4_security.py.
- Inertia (lower bound): sum of H x dispatched output of synchronous plants, i.e. every online unit at full load. The LP
  has no commitment, so the online capacity is unknown; dispatch is its lower bound.
Parameters: H on the MW base (papers/P4_Operational_Security/LITERATURE.md, section 1.6): Wogrin et al. 2020 (CCGT 4,
OCGT 2.5), Mehigan et al. 2020 (coal/lignite 5.33, hydro 4.67, run-of-river 4.10, biomass 4.07, nuclear 4.83, oil 2.25).

Usage (from the model root, pypsa-earth environment):
    python thailand/p4_metrics.py
"""

import logging
from pathlib import Path

import pandas as pd
import pypsa

ROOT = Path(__file__).resolve().parents[1]
logging.disable(logging.WARNING)
OUT = ROOT / "results/P4"
H = {"CCGT": 4.0, "OCGT": 2.5, "coal": 5.33, "lignite": 5.33, "hydro": 4.67, "PHS": 4.67, "ror": 4.10, "biomass": 4.07,
     "nuclear": 4.83, "oil": 2.25, "geothermal": 0.0}
VRE = ["solar", "onwind", "offwind-ac", "offwind-dc"]
SNSP_LIMIT = 0.75  # EirGrid, in force on 2 Nov 2026 (LITERATURE.md section 3)
RUNS = [f"A_{t}_{w}_{y}" for y in ["2037", "2050"] for w in ["PLAN", "CAP"] for t in ["ISO", "REG"]]


def thai_area(n):
    """Buses of the Thai synchronous area: Thai buses and the buses of the contracted Lao plants and Hongsa."""
    th = set(n.buses.index[n.buses.index.str.startswith("TH")])
    ipp = n.links[n.links.carrier == "Lao IPP export"]
    return th, th | set(ipp.bus0)


def metrics(n):
    th, area = thai_area(n)
    g, su = n.generators, n.storage_units
    gp, sp = n.generators_t.p, n.storage_units_t.p_dispatch
    sync_g = g.index[g.bus.isin(area) & g.carrier.isin(H)]
    sync_s = su.index[su.bus.isin(area) & su.carrier.isin(H)]
    inertia = (gp[sync_g] * g.carrier[sync_g].map(H)).sum(axis=1) + (sp[sync_s] * su.carrier[sync_s].map(H)).sum(axis=1)
    sync_out = gp[sync_g].sum(axis=1) + sp[sync_s].sum(axis=1)
    vre = gp[g.index[g.bus.isin(th) & g.carrier.isin(VRE)]].sum(axis=1)
    dis = n.links.index[(n.links.carrier == "battery discharger") & n.links.bus1.isin(th)]
    chg = n.links.index[(n.links.carrier == "battery charger") & n.links.bus0.isin(th)]
    bat_out, bat_in = -n.links_t.p1[dis].sum(axis=1), n.links_t.p0[chg].sum(axis=1)
    dc = n.links[(n.links.carrier == "DC") & (n.links.bus0.isin(th) ^ n.links.bus1.isin(th))]
    into = pd.Series(0.0, index=n.snapshots)
    for i, r in dc.iterrows():
        into += -n.links_t.p1[i] if r.bus1 in th else -n.links_t.p0[i]
    load = n.loads_t.p_set[n.loads.index[n.loads.bus.isin(th)]].sum(axis=1)
    h2 = n.links.index[(n.links.carrier == "H2 electrolysis") & n.links.bus0.isin(th)]
    ac = n.links[(n.links.carrier == "cross-border AC") & (n.links.bus0.isin(th) ^ n.links.bus1.isin(th))]
    ac_out = pd.Series(0.0, index=n.snapshots)
    for i, r in ac.iterrows():
        ac_out += n.links_t.p0[i] if r.bus0 in th else n.links_t.p1[i]  # flow out of Thailand (positive)
    snsp = (vre + bat_out + into.clip(lower=0)) / (load + bat_in + n.links_t.p0[h2].sum(axis=1) + ac_out)
    # same definition as the P4 constraint (thailand/p4_security.py): net AC exports signed, no credit for DC exports
    return pd.DataFrame({"inertia_GWs": inertia / 1e3, "sync_GW": sync_out / 1e3, "snsp": snsp, "load_GW": load / 1e3})


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    rows = {}
    for name in RUNS:
        n = pypsa.Network(ROOT / f"results/REG2037_M0/scenarios/{name}.nc")
        m = metrics(n)
        m.to_csv(OUT / f"hourly_{name}.csv")
        rows[name] = {"snsp_max": m.snsp.max(), "snsp_mean": m.snsp.mean(), "h_snsp_gt_75": int((m.snsp > SNSP_LIMIT).sum()),
                      "h_snsp_gt_65": int((m.snsp > 0.65).sum()), "h_snsp_gt_85": int((m.snsp > 0.85).sum()),
                      "inertia_min_GWs": m.inertia_GWs.min(), "inertia_p5_GWs": m.inertia_GWs.quantile(0.05),
                      "inertia_mean_GWs": m.inertia_GWs.mean(), "sync_min_GW": m.sync_GW.min()}
        r = rows[name]
        print(f"{name}: SNSP max {r['snsp_max']:.2f}, mean {r['snsp_mean']:.2f}, hours >65/75/85%: {r['h_snsp_gt_65']}/{r['h_snsp_gt_75']}/"
              f"{r['h_snsp_gt_85']}; inertia (lower bound) min {r['inertia_min_GWs']:.1f} GWs, 5th pct {r['inertia_p5_GWs']:.1f}, mean"
              f" {r['inertia_mean_GWs']:.1f}; min synchronous output {r['sync_min_GW']:.1f} GW")
    pd.DataFrame(rows).T.to_csv(OUT / "metrics.csv")
