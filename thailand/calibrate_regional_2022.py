"""
P2 Table 1: compare the regional 2022 calibration run (solve_regional.py CAL2022) with observed 2022 generation.

Observed (TWh): Thailand, Laos, Cambodia from Ember yearly data 2022 (Hongsa counted in Laos, as Ember does);
Peninsular Malaysia from Salleh (2025, UNCTAD project paper No. 17, p. 6): shares of 130,614 GWh read from the chart
(coal 55.3%, gas 37.1%, hydro 5.4%, solar and other RE 2.2%).

Usage: python thailand/calibrate_regional_2022.py
Writes results/REG2037_M0/scenarios/calibration_regional_2022.csv
"""

from pathlib import Path

import pandas as pd
import pypsa

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results/REG2037_M0/scenarios"

OBSERVED = {
    "TH": {"Gas": 114.64, "Coal and lignite": 35.52, "Hydro": 6.60, "Solar": 5.03, "Wind": 2.99, "Bioenergy": 13.86,
           "Oil and other": 1.73, "Net imports": 33.4},
    "LA": {"Gas": 0.0, "Coal and lignite": 12.18, "Hydro": 38.74, "Solar": 0.08, "Wind": 0.0, "Bioenergy": 0.04,
           "Oil and other": 0.0, "Net imports": -39.1},
    "KH": {"Gas": 0.0, "Coal and lignite": 3.14, "Hydro": 5.90, "Solar": 0.70, "Wind": 0.0, "Bioenergy": 0.01,
           "Oil and other": 0.35, "Net imports": 4.8},
    "MY": {"Gas": 0.371 * 130.614, "Coal and lignite": 0.553 * 130.614, "Hydro": 0.054 * 130.614,
           "Solar": 0.022 * 130.614, "Wind": 0.0, "Bioenergy": float("nan"), "Oil and other": float("nan"),
           "Net imports": float("nan")},
}
GROUPS = {"Gas": ["CCGT", "OCGT"], "Coal and lignite": ["coal", "lignite"], "Hydro": ["hydro", "ror"],
          "Solar": ["solar"], "Wind": ["onwind", "offwind-ac", "offwind-dc"], "Bioenergy": ["biomass"],
          "Oil and other": ["oil"]}

if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(ROOT / "thailand"))
    from analyze_regional import country_metrics  # noqa: E402

    n = pypsa.Network(RES / "CAL2022.nc")
    w = n.snapshot_weightings.generators
    cty = n.buses.country.copy()
    cty[cty.isna() | (cty == "")] = cty.index[cty.isna() | (cty == "")].str[:2]
    g = n.generators.assign(c=cty.reindex(n.generators.bus).values)
    gen = n.generators_t.p.mul(w, axis=0).sum().groupby([g.c, g.carrier]).sum() / 1e6
    su = n.storage_units.assign(c=cty.reindex(n.storage_units.bus).values)
    disp = n.storage_units_t.p_dispatch.mul(w, axis=0).sum().groupby([su.c, su.carrier]).sum() / 1e6
    model = gen.add(disp, fill_value=0)
    df, _, _ = country_metrics(n)
    rows = []
    for c, obs in OBSERVED.items():
        for k, v in obs.items():
            m = df.at["net_imports_TWh", c] if k == "Net imports" else sum(model.get((c, x), 0) for x in GROUPS[k])
            rows.append({"country": c, "item": k, "model_TWh": m, "observed_TWh": v,
                         "diff_TWh": m - v, "diff_pct": 100 * (m - v) / v if v and v == v and abs(v) > 0.5 else float("nan")})
    t = pd.DataFrame(rows)
    t.round(2).to_csv(RES / "calibration_regional_2022.csv", index=False)
    pd.set_option("display.width", 200)
    print(t.round(1).to_string(index=False))
