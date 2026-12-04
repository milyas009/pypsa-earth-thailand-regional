"""
P5 (Energy for Sustainable Development): who gains from regional power trade? Country accounting of the solved P2 networks.

For every country c and run:
  consumer payments  P_c  = sum over hours of load x nodal price (wholesale value of the electricity consumed)
  net cost of supply CoS_c = capital and operating cost of the assets in c
                             + payments for imports - receipts for exports, where
                               grid-to-grid ties  : trade valued at the mean of the two nodal prices (congestion rent
                                                    shared equally), tie capital and operating cost shared equally;
                               contracted Lao     : trade valued at the contract price of the link (55 EUR/MWh; 45/65 in
                               hydropower links     S_LAOP*), a transfer from Thailand to Lao PDR, not a regional cost;
                               Hongsa export      : valued at the nodal price of the Hongsa bus (exporter price)
                             (sensitivities: ties valued at the exporter's or at the importer's nodal price)
  rents              R_c  = P_c - CoS_c (producers, storage, domestic network and scarcity rents), of which the
                             Thai CO2-cap rent = implied CO2 price x Thai emissions (2050 CAP runs)
Capital costs count only for extendable assets (existing fixed assets are sunk), as in the objective; the sum of CoS_c
therefore equals the objective plus its constant less the contract payments, and differences between runs equal P2's.

Checks: (1) nodal balance: the price-weighted injections of all ports in a country sum to zero; (2) the sum of CoS_c
equals the total cost of the run less the contract payments.

Usage (from the repository root):  python thailand/p5_distribution.py
Writes results/P5/country_accounts.csv (one row per run and country), results/P5/flows.csv (annual energy by
exporter, importer and kind: contract, tie, Hongsa) and results/P5/checks.csv.
"""

import logging
import warnings
from pathlib import Path

import pandas as pd
import pypsa

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/P5"
SCEN = ROOT / "results/REG2037_M0/scenarios"

RUNS = {f"A_{t}_{w}_{y}": SCEN for t in ["ISO", "BIL", "REG"] for w in ["PLAN", "CAP"] for y in ["2037", "2050"]}
RUNS |= {f"B_{t}_CAP_{y}": SCEN for t in ["ISO", "BIL", "REG"] for y in ["2037", "2050"]}
RUNS |= {f"S_LAOP{p}_{t}_CAP_{y}": SCEN for p in [45, 65] for t in ["ISO", "REG"] for y in ["2037", "2050"]}
RUNS |= {f"S_LA18_{t}_{w}_2050": SCEN for t in ["ISO", "REG"] for w in ["PLAN", "CAP"]}
RUNS |= {f"C_{t}_CAP_2037_w{y}": ROOT / f"results/REG2037_w{y}/scenarios" for t in ["ISO", "REG"] for y in [2020, 2025]}
# not used: S_MYG23_* (isolated Peninsular Malaysia sheds load, so prices reach the value of lost load) and the
# fixed-design stress tests E_* (load shedding in the drought years); consumer payments are not meaningful there

TIES = ["cross-border AC", "DC"]  # grid-to-grid ties (existing and expansion)


def country_of(n):
    c = n.buses.country.copy()
    miss = c.isna() | (c == "")
    c[miss] = c.index[miss].str[:2]  # "LA Hongsa" -> LA; DSM, battery and H2 buses carry the country already
    return c


def implied_co2_price(n):
    """Shadow price of the Thai CO2 cap (EUR/t), recovered from the Thai fossil generators that run between zero and
    full output: there the nodal price equals marginal cost + price x emission factor. The cap is added as a custom
    constraint (solve_regional.add_th_co2_cap), whose dual is not stored in the network file. Zero without a cap."""
    g = n.generators
    f = g.carrier.map(n.carriers.co2_emissions).fillna(0) / g.efficiency
    th = g.index[(country_of(n).reindex(g.bus).values == "TH") & (f > 0)]
    p = n.generators_t.p[th]
    cap = n.get_switchable_as_dense("Generator", "p_max_pu")[th] * g.loc[th, "p_nom_opt"]
    lam = n.buses_t.marginal_price[g.loc[th, "bus"]].set_axis(th, axis=1)
    mu = ((lam - g.loc[th, "marginal_cost"]) / f[th]).where((p > 1) & (p < cap - 1)).stack()
    if mu.empty:
        return 0.0, 0.0
    return float(mu.median()), float(mu.quantile(0.9) - mu.quantile(0.1))


def accounts(n):
    w = n.snapshot_weightings.objective
    we = n.snapshot_weightings.generators
    lam = n.buses_t.marginal_price
    cty = country_of(n)
    countries = sorted(cty[n.loads.bus].unique())
    acc = {c: dict.fromkeys(["consumer", "cost_domestic", "cost_tie_share", "tie_receipts", "contract_receipts",
                             "hongsa_receipts", "port_revenue", "demand_TWh", "net_export_TWh", "contract_export_TWh",
                             "CO2_Mt", "tie_capex_share", "tie_receipts_exporter_price", "tie_receipts_importer_price"],
                            0.0) for c in countries}

    flows = {}  # annual energy by (exporter, importer, kind), TWh

    def flow(c0, c1, kind, p0):
        fwd, bwd = float((p0.clip(lower=0) * we).sum()) / 1e6, float((-p0.clip(upper=0) * we).sum()) / 1e6
        flows[(c0, c1, kind)] = flows.get((c0, c1, kind), 0.0) + fwd
        flows[(c1, c0, kind)] = flows.get((c1, c0, kind), 0.0) + bwd

    def rev(bus, p):  # price-weighted injection of a port (p = injection, MW, time series)
        return float((p * lam[bus] * w).sum())

    # loads
    for ld, b in n.loads.bus.items():
        c, p = cty[b], n.loads_t.p_set[ld] if ld in n.loads_t.p_set else pd.Series(n.loads.at[ld, "p_set"], n.snapshots)
        acc[c]["consumer"] += rev(b, p) / 1e9
        acc[c]["port_revenue"] -= rev(b, p) / 1e9
        acc[c]["demand_TWh"] += float((p * we).sum()) / 1e6
    # one-port components
    em = n.carriers.co2_emissions
    for comp, pn, ser in [("Generator", "p_nom_opt", "p"), ("StorageUnit", "p_nom_opt", "p"), ("Store", "e_nom_opt", "p")]:
        df, pnl = n.df(comp), n.pnl(comp)
        for i in df.index:
            c = cty[df.at[i, "bus"]]
            p = pnl[ser][i] if i in pnl[ser] else pd.Series(0.0, n.snapshots)
            disp = pnl["p_dispatch"][i] if comp == "StorageUnit" and i in pnl["p_dispatch"] else p.clip(lower=0)
            opex = float((disp * w).sum()) * df.at[i, "marginal_cost"] if comp != "Store" else float((p.clip(lower=0) * w).sum()) * df.at[i, "marginal_cost"]
            ext = df.at[i, pn.replace("_opt", "_extendable")]  # capital cost of fixed (existing) assets is sunk, as in the objective
            acc[c]["cost_domestic"] += (df.at[i, "capital_cost"] * df.at[i, pn] * ext + opex) / 1e9
            acc[c]["port_revenue"] += rev(df.at[i, "bus"], p) / 1e9
            if comp == "Generator":
                acc[c]["CO2_Mt"] += float((p * we).sum()) / df.at[i, "efficiency"] * em.get(df.at[i, "carrier"], 0.0) / 1e6
    # branches
    for comp, pn in [("Line", "s_nom_opt"), ("Link", "p_nom_opt")]:
        df, pnl = n.df(comp), n.pnl(comp)
        for i in df.index:
            b0, b1 = df.at[i, "bus0"], df.at[i, "bus1"]
            c0, c1 = cty[b0], cty[b1]
            p0, p1 = pnl["p0"][i], pnl["p1"][i]
            mc = df.at[i, "marginal_cost"] if "marginal_cost" in df else 0.0
            capex = df.at[i, "capital_cost"] * df.at[i, pn] * df.at[i, pn.replace("_opt", "_extendable")]
            opex = float((p0 * w).sum()) * mc  # as in the objective (bidirectional ties: marginal cost x p0)
            acc[c0]["port_revenue"] += rev(b0, -p0) / 1e9
            acc[c1]["port_revenue"] += rev(b1, -p1) / 1e9
            carrier = df.at[i, "carrier"]
            if c0 == c1:
                acc[c0]["cost_domestic"] += (capex + opex) / 1e9
            elif carrier == "Lao IPP export" and b0 != "LA Hongsa":  # contracted hydropower: transfer at contract price
                pay = float((p0 * w).sum()) * mc / 1e9
                acc[c0]["contract_receipts"] += pay
                acc[c1]["contract_receipts"] -= pay
                e = float((p0 * we).sum()) / 1e6
                acc[c0]["contract_export_TWh"] += e
                acc[c0]["net_export_TWh"] += e
                flow(c0, c1, "contract", p0)
                acc[c1]["net_export_TWh"] -= e
            elif b0 == "LA Hongsa":  # Hongsa export at the Hongsa bus price; link cost to Lao PDR
                pay = rev(b0, p0) / 1e9
                acc[c0]["hongsa_receipts"] += pay
                acc[c1]["hongsa_receipts"] -= pay
                acc[c0]["cost_domestic"] += (capex + opex) / 1e9
                flow(c0, c1, "Hongsa", p0)
                e = float((p0 * we).sum()) / 1e6
                acc[c0]["net_export_TWh"] += e
                acc[c1]["net_export_TWh"] -= e
            elif carrier in TIES:
                m = (lam[b0] + lam[b1]) / 2
                r0 = float((p0 * m * w).sum()) / 1e9  # receipt of c0 for flows c0 -> c1 (negative if it imports)
                acc[c0]["tie_receipts"] += r0
                acc[c1]["tie_receipts"] -= r0
                # sensitivities: trade valued at the nodal price of the exporting or of the importing end, hour by hour
                pe = lam[b0].where(p0 >= 0, lam[b1])
                pi = lam[b1].where(p0 >= 0, lam[b0])
                for key, pr in [("tie_receipts_exporter_price", pe), ("tie_receipts_importer_price", pi)]:
                    r = float((p0 * pr * w).sum()) / 1e9
                    acc[c0][key] += r
                    acc[c1][key] -= r
                for c in (c0, c1):
                    acc[c]["cost_tie_share"] += (capex + opex) / 2 / 1e9
                    acc[c]["tie_capex_share"] += capex / 2 / 1e9
                flow(c0, c1, "tie", p0)
                e = float((p0 * we).sum()) / 1e6
                acc[c0]["net_export_TWh"] += e
                acc[c1]["net_export_TWh"] -= e
            else:
                raise ValueError(f"unclassified cross-border branch {i} ({carrier})")
    df = pd.DataFrame(acc).T
    df["trade_receipts"] = df.tie_receipts + df.contract_receipts + df.hongsa_receipts
    df["cost_of_supply"] = df.cost_domestic + df.cost_tie_share - df.trade_receipts
    df["rents"] = df.consumer - df.cost_of_supply
    # part of the Thai rents is the scarcity rent of the Thai CO2 cap (price x emissions); under a carbon tax or an
    # auctioned emissions trading system it would be public revenue
    mu, spread = implied_co2_price(n)
    df["co2_price_EURt"] = 0.0
    df["carbon_rent"] = 0.0
    if "TH" in df.index:
        df.loc["TH", "co2_price_EURt"] = mu
        df.loc["TH", "carbon_rent"] = mu * df.at["TH", "CO2_Mt"] / 1e3
    df["other_rents"] = df.rents - df.carbon_rent
    for k in ["exporter", "importer"]:  # net cost of supply with ties valued at the exporter's or importer's price
        df[f"cost_of_supply_{k}_price"] = df.cost_of_supply + df.tie_receipts - df[f"tie_receipts_{k}_price"]
    df["avg_price_EURMWh"] = 1e3 * df.consumer / df.demand_TWh
    # check 1: nodal balance per country (price-weighted injections incl. loads sum to zero)
    df["balance_check"] = df.port_revenue
    # check 2: sum of CoS = total cost less contract payments
    contract = n.links.index[(n.links.carrier == "Lao IPP export") & (n.links.bus0 != "LA Hongsa")]
    pay = float((n.links_t.p0[contract].mul(w, axis=0).sum() * n.links.loc[contract, "marginal_cost"]).sum()) / 1e9
    total = df.cost_domestic.sum() + df.cost_tie_share.sum()
    fl = pd.Series(flows, dtype=float).rename_axis(["exporter", "importer", "kind"]).rename("TWh").reset_index()
    return df, fl, {"co2_price_spread_p90_p10": spread, "sum_CoS": df.cost_of_supply.sum(), "total_cost_excl_contract": total, "contract_payment": pay,
                "objective_plus_constant": (n.objective + getattr(n, "objective_constant", 0.0)) / 1e9}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, checks, flow_rows = [], [], []
    for name, folder in RUNS.items():
        f = folder / f"{name}.nc"
        if not f.exists():
            print(f"missing {f}")
            continue
        n = pypsa.Network(f)
        df, fl, chk = accounts(n)
        fl.insert(0, "run", name)
        flow_rows.append(fl)
        df.insert(0, "country", df.index)
        df.insert(0, "run", name)
        rows.append(df)
        checks.append(dict(run=name, **chk, max_abs_balance=df.balance_check.abs().max()))
        print(f"{name}: CoS sum {chk['sum_CoS']:.3f}, balance max {df.balance_check.abs().max():.2e} bn EUR")
    pd.concat(rows).round(6).to_csv(OUT / "country_accounts.csv", index=False)
    pd.DataFrame(checks).round(6).to_csv(OUT / "checks.csv", index=False)
    pd.concat(flow_rows).round(4).to_csv(OUT / "flows.csv", index=False)


if __name__ == "__main__":
    main()
