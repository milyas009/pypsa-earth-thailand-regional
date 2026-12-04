"""
P2: solve the regional network (Thailand, Lao PDR, Cambodia, Peninsular Malaysia) prepared by the PyPSA-Earth v0.10
workflow (overlays config_REG2037_M0.yaml and, for weather years, config_REG2037_w2020/w2025.yaml), with the regional
steps that the configuration cannot express; then PyPSA-Earth's own prepare_network / solve_network is called, as in
solve_thailand.py (P1).

Regional steps
1. Remove Malaysian Borneo (not connected to the peninsula); connect isolated nodes to the nearest node of the same
   country.
2. Cross-border ties as controllable two-way links with the existing transfer capacities of the ASEAN Centre for
   Energy (2024); the contracted Lao export plants as one-way links priced at the P1 contract price (55 EUR/MWh);
   Hongsa on its own bus with links to Thailand and to the Lao grid.
3. Neighbour demand: Ember 2024 x ERIA EAS Outlook 2025 BAU growth; Laos takes the hourly shape of the Thai node
   nearest to Vientiane. Hydropower inflow rescaled to the observed 2022 yield per GW (and to the observed yield
   ratio of the weather year).
4. Trade cases ISO / BIL / REG, capacity limits PLAN / CAP, 2037 and 2050 (retirements, 2050 costs and fuel prices,
   Thai CO2 cap), must-take Lao exports (annual take-or-pay), Thai within-day demand flexibility, weather years.

Usage (from the repository root):
    python thailand/solve_regional.py A_REG_CAP_2037 [more scenario names ...]
Scenario names: see SCENARIOS below (blocks A-D and CAL2022).
"""

import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pypsa

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "thailand"))
from solve_thailand import add_ocgt, cap_availability, load_config, pe  # noqa: E402

PE_EXTRA_FUNCTIONALITY = pe.extra_functionality  # restored before every solve (the 2050 CO2 cap wraps it)

# existing cross-border capacity in MW (ASEAN Centre for Energy, 2024, ASEAN Power Grid Interconnections
# Project Profiles; https://aseanenergy.org/wp-content/uploads/2024/11/ASEAN-Power-Grid-Interconnections-Project-Profiles.pdf)
AIMS_EXISTING = {("KH", "LA"): 300, ("KH", "TH"): 250, ("MY", "TH"): 380, ("LA", "TH"): 955}
LAO_IPP_EXPORT_MW = 3565 + 3500  # contracted Lao export plants in 2037 (P1)
MY_TH_HVDC_MW = 300  # Khlong Ngae - Gurun HVDC (AIMS existing); remaining 80 MW on the AC tie
LAO_EXPORT_PRICE = 55.0  # EUR/MWh, contract price of Lao hydropower imports as in P1
LAO_TAKE_OR_PAY_CF = 0.60  # block B: contracted availability, as P1 (solve_thailand.LAO_HYDRO_CF)
HONGSA_EXPORT_MW = 1473  # Hongsa capacity contracted to EGAT
HONGSA_EDL_MW = 100  # Hongsa capacity sold to Electricite du Laos
VIENTIANE_XY = (102.6, 17.97)  # Laos demand takes the hourly shape of the Thai node nearest to Vientiane

# Ember yearly electricity data, demand 2022 (TWh); Thailand 213.8 (P1 base)
EMBER_DEMAND_2022 = {"LA": 12.0, "KH": 14.9, "TH": 213.8}

# M1 neighbour demand (TWh): Ember 2024 x growth rates of ERIA (2026) EAS Energy Outlook 2025, BAU;
# Peninsular Malaysia = 75.9% of Malaysia (Energy Commission 2022). Thailand keeps the P1 demand.
DEMAND_TWH = {"2037": {"LA": 37.1, "KH": 38.8, "MY": 236.1}, "2050": {"LA": 84.7, "KH": 87.0, "MY": 310.6}}

# Hydro yield (TWh per GW) observed in 2022 (Ember: generation / capacity). PyPSA-Earth fixes each country's inflow
# to one historical year's output, so a fleet that grows by 2037 gets no extra water; inflow is rescaled so that
# the 2037 fleet produces the observed yield per GW (new dams assumed to perform like the existing fleet).
# Thailand keeps the P1 calibration. Peninsular Malaysia: 5.4% of 130,614 GWh in 2022 (Salleh 2025, UNCTAD project
# paper No. 17, chart "Generation 2022, % by source", read from the figure; national bar reproduces Ember within 4%)
# over 2,646 MW of peninsular hydro (Energy Commission, Malaysia Energy Statistics Handbook 2023, p. 12).
HYDRO_YIELD_TWH_PER_GW = {"LA": 38.74 / 9.65, "KH": 5.90 / 1.33, "MY": 0.054 * 130.614 / 2.646}
# Block C: PyPSA-Earth normalises annual hydro to fixed statistics (IRENA 2023), so weather years change only the
# timing; the annual amount is set from observed yield per GW relative to 2022 (Ember yearly data: generation/capacity).
# Thailand as in P1 (solve_thailand.WEATHER: 4.54/6.60, 7.62/6.60); Laos 2025 is not in Ember, so P1's ratio of Lao
# hydro imports into Thailand (26.4/22.9 TWh) is used; Malaysia national values (no peninsular series).
WEATHER_HYDRO = {
    2020: {"TH": 4.54 / 6.60, "LA": (28.51 / 8.02) / (38.74 / 9.65), "KH": 3.86 / 5.90, "MY": (27.30 / 6.19) / (31.78 / 6.23)},
    2025: {"TH": 7.62 / 6.60, "LA": 26.4 / 22.9, "KH": (5.31 / 1.80) / (5.90 / 1.33), "MY": (35.24 / 6.27) / (31.78 / 6.23)},
}
# Drought years of P3 (C1 conference paper): the same ratios, computed by thailand/p3_extract.py (results/P3/hydro_ratios.csv;
# its 2020 and 2025 rows reproduce the values above)
_P3_RATIOS = pd.read_csv(ROOT / "results/P3/hydro_ratios.csv", index_col=0)
WEATHER_HYDRO.update({y: _P3_RATIOS.loc[y].to_dict() for y in [2016, 2024]})
DROUGHT_YEARS = [2016, 2024]  # P3: 2016 driest hydrology of 2016-2025; 2024 longest solar-wind drought and largest Thai deficit
TH_HYDRO_INFLOW_2022_TWH = 8.169  # Thai reservoir inflow + run-of-river potential in the REG2037_M0 network (weather 2022)

# Trade cases (PLAN.md section 5). REG: maximum transfer capacity per corridor (MW) and annualised cost from the
# processed technology-data file (HVAC overhead 64.8 EUR/MW/km; HVDC overhead 52.2 EUR/MW/km + converter pair 54,005 EUR/MW).
REG_MAX_MW = {
    ("LA", "TH"): 10500 - LAO_IPP_EXPORT_MW - HONGSA_EXPORT_MW,  # Thai-Lao MOU 10,500 MW incl. contracted plants
    ("KH", "LA"): 3095,  # Cambodia PDP 2022-2040, planned imports from Laos (Table 4)
    ("KH", "TH"): 1000,  # Cambodia PDP 2022-2040, planned imports from Thailand (Table 4)
    ("MY", "TH"): 80,    # AC tie unchanged; the HVDC link may grow to 1,043 MW (AIMS upgraded link, 2030)
}
MY_TH_HVDC_MAX_MW = 1043

# P4 parameters (LITERATURE.md): H on the MW base, Wogrin et al. 2020 (CCGT, OCGT) and Mehigan et al. 2020 (others);
# minimum stable generation Mehigan et al. 2020 Table 4 (oil: Schill, Pahle and Gambardella 2016, DIW DP 1540, "other steam turbines"); Thai sensitivity IEA
# 2021 Table 2.4 (existing CCGT 60%, coal 45%). Largest single unit BLCP 717 MW; sensitivity: Xayaburi export 1,225 MW.
# Minimum inertia for RoCoF 1 Hz/s at 50 Hz: 25 x largest in-feed (Mehigan Table 5). Reserve: 100% of the largest in-feed
# (EirGrid tertiary); high case adds 6% of load, 12% of wind, 15% of solar (IEA 2018, linear sum = upper bound of their
# geometric sum). SNSP 75% (EirGrid). Grid-forming batteries: H 10 s on rated power, +6.25% investment (Wogrin Table 4).
P4_H = {"CCGT": 4.0, "OCGT": 2.5, "coal": 5.33, "lignite": 5.33, "hydro": 4.67, "PHS": 4.67, "ror": 4.10, "biomass": 4.07,
        "nuclear": 4.83, "oil": 2.25}
P4_MIN = {"CCGT": 0.40, "OCGT": 0.20, "coal": 0.30, "lignite": 0.30, "hydro": 0.10, "PHS": 0.10, "ror": 0.10, "biomass": 0.30,
          "nuclear": 0.50, "oil": 0.38}
P4_MIN_THAI = {**P4_MIN, "CCGT": 0.60, "coal": 0.45, "lignite": 0.45}
P4_C, P4_C_HIGH = 717.0, 1225.0
_R = dict(contingency=P4_C, load=0.0, wind=0.0, solar=0.0)
_RSI = dict(H=P4_H, min_stable=P4_MIN, E_min=25 * P4_C, reserve=_R, snsp=0.75)
P4_VARIANTS = {
    "I": dict(H=P4_H, min_stable=P4_MIN, E_min=25 * P4_C),
    "R": dict(H=P4_H, min_stable=P4_MIN, reserve=_R),
    "S": dict(H=P4_H, min_stable=P4_MIN, snsp=0.75),
    "RSI": _RSI,
    "RSIG": {**_RSI, "gfm": dict(H=10.0, cost_premium=0.0625)},
    "S65": dict(H=P4_H, min_stable=P4_MIN, snsp=0.65),
    "S85": dict(H=P4_H, min_stable=P4_MIN, snsp=0.85),
    "RSI-thai": {**_RSI, "min_stable": P4_MIN_THAI},
    "RSI-C1225": {**_RSI, "E_min": 25 * P4_C_HIGH, "reserve": dict(_R, contingency=P4_C_HIGH)},
    "RSI-Rhigh": {**_RSI, "reserve": dict(_R, load=0.06, wind=0.12, solar=0.15)},
    # robustness of (I): hydro gets no credit for inertia (H = 0), so the minimum must come from thermal plants
    "I-nohydro": dict(H={**P4_H, "hydro": 0.0, "PHS": 0.0, "ror": 0.0}, min_stable=P4_MIN, E_min=25 * P4_C),
}

BASE = dict(run="REG2037_M0", clusters=15, horizon="2037", cost_year="2035", overlay="config_REG2037_M0.yaml")
LIMITS = {"PLAN": "data/thailand/agg_p_nom_minmax_REG_PLAN_2037.csv", "CAP": "data/thailand/agg_p_nom_minmax_REG_CAP_2037.csv"}
SCENARIOS = {
    "M0_TEST": dict(BASE, limits="data/thailand/agg_p_nom_minmax_LC_CAP_2037.csv", m1=False),
    # block A (2037): trade case x limits world
    **{f"A_{t}_{w}_2037": dict(BASE, limits=LIMITS[w], trade=t) for t in ["ISO", "BIL", "REG"] for w in ["PLAN", "CAP"]},
    # block A (2050): same network, 2050 demand/costs/retirements/hydro/contracts, Thai power-sector CO2 cap
    # PLAN world without CO2 cap: the plan's capacities without CCS cannot reach 19.1 Mt (EPPO Case 4 relies on 21 Mt
    # of CCS), so its emissions are reported against the target (plan-consistency test, as in P1); CAP world is capped
    **{f"A_{t}_{w}_2050": dict(BASE, horizon="2050", cost_year="2050", limits=f"data/thailand/agg_p_nom_minmax_REG_{w}_2050.csv",
                               trade=t, co2_cap=(w == "CAP"))
       for t in ["ISO", "BIL", "REG"] for w in ["PLAN", "CAP"]},
    # block B: contracted Lao hydro exports must-take (annual take-or-pay), CAP world, all trade cases
    **{f"B_{t}_CAP_{y}": dict(BASE, **({} if y == "2037" else dict(horizon="2050", cost_year="2050", co2_cap=True)),
                              limits=f"data/thailand/agg_p_nom_minmax_REG_CAP_{y}.csv", trade=t, must_take=True)
       for t in ["ISO", "BIL", "REG"] for y in ["2037", "2050"]},
    # block D: demand-side flexibility (share of daily Thai demand shiftable within the day), REG trade, CAP world
    **{f"D_REG_CAP_{y}_DSM{k}": dict(BASE, **({} if y == "2037" else dict(horizon="2050", cost_year="2050", co2_cap=True)),
                                    limits=f"data/thailand/agg_p_nom_minmax_REG_CAP_{y}.csv", trade="REG", dsm=k / 100)
       for y in ["2037", "2050"] for k in [5, 10]},
    # block C: weather years 2020 (dry) and 2025 (wet), ISO and REG, CAP world 2037; same 15 nodes (custom busmap)
    **{f"C_{t}_CAP_2037_w{y}": dict(BASE, run=f"REG2037_w{y}", limits=LIMITS["CAP"], trade=t, weather=y)
       for t in ["ISO", "REG"] for y in [2020, 2025]},
    # C1: drought years, re-optimised (as block C) and stress test (E): the capacities optimised for the 2022 weather
    # (block A, CAP world) are fixed and operated in the drought year, with load shedding at 100,000 EUR/MWh
    **{f"C_{t}_CAP_2037_w{y}": dict(BASE, run=f"REG2037_w{y}", limits=LIMITS["CAP"], trade=t, weather=y)
       for t in ["ISO", "REG"] for y in DROUGHT_YEARS},
    **{f"E_{t}_CAP_2037_w{y}": dict(BASE, run=f"REG2037_w{y}", limits=LIMITS["CAP"], trade=t, weather=y,
                                    fixed=f"results/REG2037_M0/scenarios/A_{t}_CAP_2037.nc")
       for t in ["ISO", "REG"] for y in [2020, 2025] + DROUGHT_YEARS},
    # check of block E: the design operated in its own weather year must reproduce the operating cost of block A
    **{f"E_{t}_CAP_2037_w2022": dict(BASE, limits=LIMITS["CAP"], trade=t, fixed=f"results/REG2037_M0/scenarios/A_{t}_CAP_2037.nc")
       for t in ["ISO", "REG"]},
    # P4 (operational security): constraints on the Thai synchronous area (thailand/p4_security.py), CAP world;
    # parameters frozen 2026-11-02 (P4 PLAN.md section 4, sources in LITERATURE.md)
    **{f"P4_{t}_CAP_{y}_{v}": dict(BASE, **({} if y == "2037" else dict(horizon="2050", cost_year="2050", co2_cap=True)),
                                  limits=f"data/thailand/agg_p_nom_minmax_REG_CAP_{y}.csv", trade=t, security=P4_VARIANTS[v])
       for t in ["ISO", "REG"] for y in ["2037", "2050"] for v in ["I", "R", "S", "RSI", "RSIG"]},
    **{f"P4_REG_CAP_{y}_{v}": dict(BASE, **({} if y == "2037" else dict(horizon="2050", cost_year="2050", co2_cap=True)),
                                  limits=f"data/thailand/agg_p_nom_minmax_REG_CAP_{y}.csv", trade="REG", security=P4_VARIANTS[v])
       for y in ["2037", "2050"] for v in ["S65", "S85", "RSI-thai", "RSI-C1225", "RSI-Rhigh"]},
    **{f"P4_{t}_CAP_{y}_I-nohydro": dict(BASE, **({} if y == "2037" else dict(horizon="2050", cost_year="2050", co2_cap=True)),
                                        limits=f"data/thailand/agg_p_nom_minmax_REG_CAP_{y}.csv", trade=t, security=P4_VARIANTS["I-nohydro"])
       for t in ["ISO", "REG"] for y in ["2037", "2050"]},
    # sensitivity: Lao hydropower 2050 at the technically exploitable potential without the Mekong mainstream (18 GW)
    **{f"S_LA18_{t}_{w}_2050": dict(BASE, horizon="2050", cost_year="2050", limits=f"data/thailand/agg_p_nom_minmax_REG_{w}_2050.csv",
                                   trade=t, co2_cap=(w == "CAP"), lao_hydro_gw=18.0)
       for t in ["ISO", "REG"] for w in ["PLAN", "CAP"]},
    # sensitivity: Peninsular Malaysia gas 2050 at 23 GW, the 18% gas share of the peninsular plan (PETRA 2025, slide 6)
    # applied to the about 127 GW peninsular fleet of the main 2050 runs, instead of the national NETR gas fleet (28 GW)
    **{f"S_MYG23_{t}_{w}_2050": dict(BASE, horizon="2050", cost_year="2050", limits=f"data/thailand/agg_p_nom_minmax_REG_{w}_2050.csv",
                                    trade=t, co2_cap=(w == "CAP"), my_gas_mw=23000.0)
       for t in ["ISO", "REG"] for w in ["PLAN", "CAP"]},
    # sensitivity (P2 pre-submission review, 2026-12-04, user agreed): contract price of the Lao hydropower imports at 45 and
    # 65 EUR/MWh instead of 55 (price-based dispatch, CAP world); must-take runs need no variant (dispatch is fixed)
    **{f"S_LAOP{pr}_{t}_CAP_{y}": dict(BASE, **({} if y == "2037" else dict(horizon="2050", cost_year="2050", co2_cap=True)),
                                       limits=f"data/thailand/agg_p_nom_minmax_REG_CAP_{y}.csv", trade=t, lao_price=float(pr))
       for pr in [45, 65] for t in ["ISO", "REG"] for y in ["2037", "2050"]},
    # test of the planned 2050 capacities against the 19.1 Mt value (Chapter 6 of the thesis): PLAN world with the cap
    "TEST_ISO_PLAN_2050_CO2": dict(BASE, horizon="2050", cost_year="2050", limits="data/thailand/agg_p_nom_minmax_REG_PLAN_2050.csv",
                                   trade="ISO", co2_cap=True),
    # regional 2022 calibration: observed fleet and demand, no investment, no capacity-limit constraint
    "CAL2022": dict(BASE, limits="data/thailand/agg_p_nom_minmax_REG_CAP_2037.csv", calib=True),
}


def remove_buses(n, buses):
    for c in n.iterate_components():
        cols = [col for col in c.df.columns if col.startswith("bus")]
        if cols:
            mask = c.df[cols].isin(buses).any(axis=1)
            if mask.any():
                n.mremove(c.name, c.df.index[mask])
    n.mremove("Bus", buses)


def drop_borneo(n):
    ac = n.buses.index[n.buses.index.str.startswith("MY_Borneo") & (n.buses.carrier == "AC")]
    attached = n.buses.index[n.buses.index.str.startswith(tuple(ac))]  # battery/H2 buses at these nodes
    remove_buses(n, attached)
    return list(ac)


def haversine_km(x0, y0, x1, y1):
    x0, y0, x1, y1 = map(np.radians, (x0, y0, x1, y1))
    a = np.sin((y1 - y0) / 2) ** 2 + np.cos(y0) * np.cos(y1) * np.sin((x1 - x0) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def connect_isolated(n):
    """Connect every AC sub-network other than the largest to the nearest AC bus of the same country."""
    n.determine_network_topology()
    ac = n.buses[n.buses.carrier == "AC"]
    main = ac.sub_network.value_counts().idxmax()
    ref = n.lines[n.lines.length > 0]
    line_type = ref.type.mode().iat[0]  # reactance comes from the line type (x column is 0 for typed lines)
    cost_per_km = (ref.capital_cost / ref.length).median()
    added = []
    for sn, group in ac[ac.sub_network != main].groupby("sub_network"):
        b = group.index[0]
        cands = ac[(ac.sub_network == main) & (ac.country == ac.at[b, "country"])]
        d = haversine_km(ac.at[b, "x"], ac.at[b, "y"], cands.x, cands.y)
        target = d.idxmin()
        length = float(d.min()) * 1.25  # routing factor
        name = f"connect {b} <-> {target}"
        n.add("Line", name, bus0=b, bus1=target, carrier="AC", type=line_type, num_parallel=1.0,
              s_nom=0.0, s_nom_extendable=True, length=length, capital_cost=cost_per_km * length)
        added.append((b, target, round(length)))
    return added


def set_cross_border(n):
    cty = n.buses.country
    L = n.lines.assign(c0=cty.reindex(n.lines.bus0).values, c1=cty.reindex(n.lines.bus1).values)
    L["pair"] = [tuple(sorted((a, b))) for a, b in zip(L.c0, L.c1)]
    out = {}
    for pair, cap in AIMS_EXISTING.items():
        if pair == ("MY", "TH"):
            cap = cap - MY_TH_HVDC_MW
        idx = L.index[(L.pair == pair) & (L.c0 != L.c1)]
        if len(idx) == 0:
            continue
        share = L.loc[idx, "s_nom"] / L.loc[idx, "s_nom"].sum()
        # Cross-border ties become controllable two-way links with the AIMS transfer capacity (full rating, no
        # derating). As AC lines, the small 115-230 kV ties formed loops with the 500 kV Thai corridors and their
        # loop flows capped exports from northern Thailand; cross-border trade is scheduled at the border points.
        if "cross-border AC" not in n.carriers.index:
            n.add("Carrier", "cross-border AC")
        for l in idx:
            n.add("Link", f"border {l}", bus0=n.lines.at[l, "bus0"], bus1=n.lines.at[l, "bus1"],
                  carrier="cross-border AC", p_nom=cap * share[l], p_min_pu=-1.0, efficiency=1.0, marginal_cost=0.01)
        n.mremove("Line", idx)
        out[pair] = cap
    dc = n.links.index[n.links.carrier == "DC"]
    n.links.loc[dc, ["p_nom", "p_nom_min", "p_nom_max"]] = MY_TH_HVDC_MW
    n.links.loc[dc, "p_nom_extendable"] = False
    out[("MY", "TH", "DC")] = MY_TH_HVDC_MW
    return out


def assert_connected(n):
    """All AC buses must be reachable over lines and links (countries are AC islands joined by links)."""
    import networkx as nx
    ac = n.buses.index[n.buses.carrier == "AC"]
    G = nx.Graph()
    G.add_nodes_from(ac)
    for comp in [n.lines, n.links]:
        G.add_edges_from((a, b) for a, b in zip(comp.bus0, comp.bus1) if a in G and b in G)
    k = nx.number_connected_components(G)
    assert k == 1, f"network not connected over lines and links ({k} parts)"


def add_lao_export_links(n):
    """Dedicated export lines of the contracted Lao IPP plants (7,065 MW in 2037, as in P1), as one-way links
    from each Lao node to the nearest Thai node, sized in proportion to the hydropower capacity at the Lao node.
    The P1 contract price (55 EUR/MWh) is applied as the link's marginal cost; it is a payment between countries,
    so regional system cost is also reported without it (flow x price is subtracted in the analysis)."""
    ac = n.buses[n.buses.carrier == "AC"]
    la, th = ac[ac.country == "LA"], ac[ac.country == "TH"]
    hydro = pd.concat([
        n.storage_units[n.storage_units.carrier == "hydro"].groupby("bus").p_nom.sum(),
        n.generators[n.generators.carrier == "ror"].groupby("bus").p_nom.sum(),
    ]).groupby(level=0).sum().reindex(la.index, fill_value=0)
    share = hydro / hydro.sum()
    if "Lao IPP export" not in n.carriers.index:
        n.add("Carrier", "Lao IPP export")
    out = {}
    for b in la.index:
        target = haversine_km(la.at[b, "x"], la.at[b, "y"], th.x, th.y).idxmin()
        p = LAO_IPP_EXPORT_MW * share[b]
        n.add("Link", f"{b} Lao IPP export", bus0=b, bus1=target, carrier="Lao IPP export",
              p_nom=p, p_min_pu=0.0, efficiency=1.0, marginal_cost=LAO_EXPORT_PRICE)
        out[f"{b}->{target}"] = round(p)
    # Hongsa (lignite, Laos) sells 1,473 MW to EGAT over its own line (Power Technology 2015; P1 counted it as Thai
    # lignite at its fuel cost): one-way link from the Lao node with the plant to the nearest Thai node, no extra price.
    # The plant gets its own bus so that only Hongsa's output uses this line (a shared bus let Lao hydro take the
    # free link); a second link carries the 100 MW sold to Electricite du Laos (Power Technology 2015).
    hs = n.generators.index[(n.generators.carrier == "lignite") & n.generators.bus.isin(la.index)]
    if len(hs):
        b = n.generators.at[hs[0], "bus"]
        target = haversine_km(la.at[b, "x"], la.at[b, "y"], th.x, th.y).idxmin()
        # own carrier so that no other plant (e.g. new OCGT) is added at this bus
        n.add("Bus", "LA Hongsa", carrier="Hongsa", x=la.at[b, "x"], y=la.at[b, "y"], v_nom=n.buses.at[b, "v_nom"])
        n.buses.loc["LA Hongsa", "country"] = "LA"
        if "Hongsa" not in n.carriers.index:
            n.add("Carrier", "Hongsa")
        n.generators.loc[hs, "bus"] = "LA Hongsa"
        n.add("Link", "LA Hongsa export", bus0="LA Hongsa", bus1=target, carrier="Lao IPP export",
              p_nom=HONGSA_EXPORT_MW, p_min_pu=0.0, efficiency=1.0, marginal_cost=0.0)
        n.add("Link", "LA Hongsa to EDL", bus0="LA Hongsa", bus1=b, carrier="Lao IPP export",
              p_nom=HONGSA_EDL_MW, p_min_pu=0.0, efficiency=1.0, marginal_cost=0.0)
        out[f"Hongsa ->{target} / ->{b}"] = (HONGSA_EXPORT_MW, HONGSA_EDL_MW)
    return out


def set_neighbour_demand(n):
    """M0 placeholder: Ember 2022 demand x Thailand's 2037/2022 ratio; Laos uses Thailand's hourly shape."""
    w = n.snapshot_weightings.generators
    cty = n.buses.country.reindex(n.loads.bus)
    th = n.loads.index[cty == "TH"]
    th_profile = n.loads_t.p_set[th].sum(axis=1)
    growth = th_profile.mul(w).sum() / 1e6 / EMBER_DEMAND_2022["TH"]
    for c in ["LA", "KH"]:
        target = EMBER_DEMAND_2022[c] * growth * 1e6  # MWh
        buses = n.buses.index[(n.buses.country == c) & (n.buses.carrier == "AC")]
        loads = n.loads.index[cty == c]
        if c == "KH" and len(loads):
            scale = target / n.loads_t.p_set[loads].mul(w, axis=0).sum().sum()
            n.loads_t.p_set[loads] *= scale
        else:  # Laos: no GEGIS load (no public hourly data); hourly shape of the Thai node nearest to Vientiane
            if len(loads):
                n.mremove("Load", loads)
            thb = n.buses[(n.buses.country == "TH") & (n.buses.carrier == "AC")]
            near = haversine_km(*VIENTIANE_XY, thb.x, thb.y).idxmin()
            prof = n.loads_t.p_set[n.loads.index[n.loads.bus == near]].sum(axis=1)
            shape = prof / prof.mul(w).sum()
            for b in buses:
                n.add("Load", f"{b} load", bus=b, p_set=shape * target / len(buses))
    return growth


def set_demand(n, horizon):
    """M1: neighbour demand to the ERIA-based totals; Laos with the hourly shape of the Thai node nearest Vientiane."""
    w = n.snapshot_weightings.generators
    out = {}
    for c, twh in DEMAND_TWH[horizon].items():
        target = twh * 1e6
        # look up loads afresh each time (removing the Lao loads changes the order of n.loads)
        loads = n.loads.index[n.buses.country.reindex(n.loads.bus).values == c]
        if c == "LA":
            if len(loads):
                n.mremove("Load", loads)
            buses = n.buses.index[(n.buses.country == c) & (n.buses.carrier == "AC")]
            thb = n.buses[(n.buses.country == "TH") & (n.buses.carrier == "AC")]
            near = haversine_km(*VIENTIANE_XY, thb.x, thb.y).idxmin()
            prof = n.loads_t.p_set[n.loads.index[n.loads.bus == near]].sum(axis=1)
            for b in buses:
                n.add("Load", f"{b} load", bus=b, p_set=prof / prof.mul(w).sum() * target / len(buses))
        else:
            n.loads_t.p_set[loads] *= target / n.loads_t.p_set[loads].mul(w, axis=0).sum().sum()
        out[c] = twh
    return out


def scale_hydro_yield(n, weather=2022):
    """Rescale reservoir inflow and run-of-river availability per neighbour to the observed 2022 yield per GW; for
    another weather year also Thailand, and all countries by the observed yield ratio of that year (WEATHER_HYDRO)."""
    w = n.snapshot_weightings.generators
    cty = n.buses.country
    su = n.storage_units[n.storage_units.carrier == "hydro"]
    ror = n.generators[n.generators.carrier == "ror"]
    pmax = n.get_switchable_as_dense("Generator", "p_max_pu")
    out = {}
    targets = {c: yld for c, yld in HYDRO_YIELD_TWH_PER_GW.items()}
    if weather != 2022:
        targets = {c: y * WEATHER_HYDRO[weather][c] for c, y in targets.items()}
        targets["TH"] = None  # absolute target below
    for c, yld in targets.items():
        s_i = su.index[cty.reindex(su.bus).values == c]
        r_i = ror.index[cty.reindex(ror.bus).values == c]
        energy = (n.storage_units_t.inflow[s_i].mul(w, axis=0).sum().sum()
                  + (pmax[r_i] * ror.loc[r_i, "p_nom"]).mul(w, axis=0).sum().sum()) / 1e6
        gw = (su.loc[s_i, "p_nom"].sum() + ror.loc[r_i, "p_nom"].sum()) / 1e3
        f = (yld * gw if yld is not None else TH_HYDRO_INFLOW_2022_TWH * WEATHER_HYDRO[weather]["TH"]) / energy
        n.storage_units_t.inflow[s_i] *= f
        n.generators_t.p_max_pu[r_i] = (pmax[r_i] * f).clip(upper=1.0)
        out[c] = round(f, 3)
    return out


# --- 2022 calibration (Table 1) ---------------------------------------------------------------------------------
# Observed 2022 fleet (MW). Thailand: fleet of the P1 calibration run (Hongsa moved to Laos); Laos and Cambodia:
# Ember 2022 capacity; Peninsular Malaysia: Energy Commission, Malaysia Energy Statistics Handbook 2023, p. 12
# (capacity as of 31 Dec 2021). Hydro = reservoir + run-of-river.
FLEET_2022 = {
    "TH": {"CCGT": 28350, "coal": 3680, "lignite": 2220, "biomass": 1870, "oil": 30, "solar": 3210, "onwind": 1500},
    "LA": {"lignite": 1880, "coal": 0, "solar": 60, "onwind": 0, "biomass": 120, "hydro": 9650},
    "KH": {"coal": 1460, "oil": 640, "solar": 480, "biomass": 80, "CCGT": 0, "hydro": 1330},
    "MY": {"CCGT": 12406, "coal": 12180, "oil": 55, "solar": 1585, "biomass": 304, "hydro": 2646},
}
DEMAND_2022_TWH = {"TH": 212.0, "LA": 12.0, "KH": 14.9, "MY": 130.6}  # P1 calibration; Ember 2022; Salleh (2025)
LAO_IPP_EXPORT_2022_MW = 3985  # contracted Lao hydro exports operating in 2022 (P1 calibration)


def apply_2022_fleet(n):
    """Fix every country's fleet to its observed 2022 capacity (no investment), hydro inflow scaled with capacity."""
    w = n.snapshot_weightings.generators
    cty = n.buses.country.copy()
    cty["LA Hongsa"] = "LA"
    g = n.generators
    for c, fleet in FLEET_2022.items():
        for carrier, mw in fleet.items():
            if carrier == "hydro":
                if c == "TH":
                    continue
                su = n.storage_units.index[(n.storage_units.carrier == "hydro") & (cty.reindex(n.storage_units.bus).values == c)]
                ror = g.index[(g.carrier == "ror") & (cty.reindex(g.bus).values == c)]
                f = mw / (n.storage_units.loc[su, "p_nom"].sum() + g.loc[ror, "p_nom"].sum())
                n.storage_units.loc[su, "p_nom"] *= f
                n.storage_units_t.inflow[su] *= f  # same yield per GW as calibrated
                n.generators.loc[ror, "p_nom"] *= f
                continue
            i = g.index[(g.carrier == carrier) & (cty.reindex(g.bus).values == c) & ~g.index.str.contains("new")]
            if len(i) == 0:
                continue
            base = g.loc[i, "p_nom"] if g.loc[i, "p_nom"].sum() > 0 else pd.Series(1.0, index=i)
            n.generators.loc[i, "p_nom"] = mw * base / base.sum()
    ext = n.generators.index[n.generators.p_nom_extendable & (n.generators.carrier != "load shedding")]
    n.generators.loc[ext, ["p_nom_min", "p_nom_max"]] = np.c_[n.generators.loc[ext, "p_nom"], n.generators.loc[ext, "p_nom"]]
    n.generators.loc[ext, "p_nom_extendable"] = False
    # generation and storage fixed; internal transmission stays extendable as in the P1 calibration (cross-border
    # lines are already fixed at the AIMS capacities; connection lines of isolated nodes stand for grid missing in OSM)
    for comp in ["storage_units", "stores", "links"]:
        df = getattr(n, comp)
        col = "e_nom_extendable" if comp == "stores" else "p_nom_extendable"
        df.loc[df[col], col] = False
    # 2022 fuel prices: marginal costs of the P1 calibration run (technology-data 2025), applied to all countries
    p1 = pypsa.Network(ROOT / "results/TH2022_calib/scenarios/CALIB2022.nc")
    mc = p1.generators.groupby("carrier").marginal_cost.mean()
    for carrier in ["CCGT", "OCGT", "coal", "lignite", "oil", "biomass"]:
        if carrier in mc.index:
            n.generators.loc[n.generators.carrier == carrier, "marginal_cost"] = mc[carrier]
    nuc = n.generators.index[n.generators.carrier == "nuclear"]
    n.generators.loc[nuc, "p_nom"] = 0.0  # Thai SMR is a 2037 plan
    # 2022 Lao export contracts
    hyd = n.links.index[(n.links.carrier == "Lao IPP export") & ~n.links.index.str.contains("Hongsa")]
    n.links.loc[hyd, "p_nom"] *= LAO_IPP_EXPORT_2022_MW / n.links.loc[hyd, "p_nom"].sum()
    # 2022 demand
    for c, twh in DEMAND_2022_TWH.items():
        loads = n.loads.index[n.buses.country.reindex(n.loads.bus).values == c]
        n.loads_t.p_set[loads] *= twh * 1e6 / n.loads_t.p_set[loads].mul(w, axis=0).sum().sum()
    return {c: sum(v for k, v in f.items()) for c, f in FLEET_2022.items()}


# --- 2050 (PLAN.md sections 5, 13, 17) ----------------------------------------------------------------------------
TH_DEMAND_2050_FACTOR = 429.2 / 322.2  # GEGIS SSP2-2.6 2050/2037 (weather 2013 files of the bundle) applied to P1's 2037 demand
TH_CO2_CAP_2050_T = 19.1e6  # LT-LEDS / NDC 3.0 high-ambition power-sector target (EPPO 2026, slide 22)
# Laos pipeline capped at the exploitable potential of about 23 GW including the Lao share of the Mekong mainstream
# (ADB 2019, p. 25); the technically exploitable potential without the mainstream is 18 GW (MEM 2021, cited in
# Phongsavath 2024, ERIA, p. 200): sensitivity runs S_LA18_*. Pen. Malaysia plan; Cambodia ERIA EAS Outlook 2023 (MME-authored),
# APS5 7,127 MW (PLAN) and LCET 9,000 MW (CAP), Tables 4.3-4.4 (approved 2026-10-29)
HYDRO_GW_2050 = {"PLAN": {"LA": 23.0, "KH": 7.127, "MY": 2.8}, "CAP": {"LA": 23.0, "KH": 9.0, "MY": 2.8}}
LAO_IPP_EXPORT_2050_MW = 4462 + 3407  # imported hydropower in EPPO 2026 (existing + committed)
COAL_PHASE_OUT_2050 = ["TH", "MY"]  # Thai LT-LEDS timeline; Malaysia NETR (no coal in 2050)


def retirement_factors():
    """Share of 2037 capacity per (country, carrier) whose DateOut is before 2050 (plant list of the run)."""
    p = pd.read_csv(ROOT / "resources/REG2037_M0/powerplants.csv")
    fmap = {"CCGT": "CCGT", "OCGT": "OCGT", "Hard Coal": "coal", "Lignite": "lignite", "Oil": "oil", "Bioenergy": "biomass", "Biomass": "biomass"}
    p["carrier"] = p.Fueltype.map(fmap)
    p = p.dropna(subset=["carrier"])
    g = p.groupby(["Country", "carrier"])
    return (g.apply(lambda d: d.loc[d.DateOut < 2050, "Capacity"].sum()) / g.Capacity.sum()).to_dict()


def apply_2050(n, run, world, lao_hydro_gw=None):
    w = n.snapshot_weightings.generators
    cty = n.buses.country.copy()
    cty["LA Hongsa"] = "LA"
    g = n.generators
    gc = pd.Series(cty.reindex(g.bus).values, index=g.index)
    out = {}
    # demand (neighbours are set by set_demand with horizon 2050)
    th = n.loads.index[n.buses.country.reindex(n.loads.bus).values == "TH"]
    n.loads_t.p_set[th] *= TH_DEMAND_2050_FACTOR
    # retirements 2037 -> 2050 and coal phase-out
    for (c, carrier), f in retirement_factors().items():
        i = g.index[(gc == c) & (g.carrier == carrier) & ~g.index.str.contains("new")]
        n.generators.loc[i, "p_nom"] *= 1 - f
        n.generators.loc[i, "p_nom_min"] = n.generators.loc[i, "p_nom_min"] * (1 - f)
    for c in COAL_PHASE_OUT_2050:
        i = g.index[(gc == c) & g.carrier.isin(["coal", "lignite"])]
        n.generators.loc[i, ["p_nom", "p_nom_min"]] = 0.0
    # hydro fleets 2050 (capacity and inflow scaled together: same yield per GW)
    for c, gw in {**HYDRO_GW_2050[world], **({"LA": lao_hydro_gw} if lao_hydro_gw else {})}.items():
        su = n.storage_units.index[(n.storage_units.carrier == "hydro") & (cty.reindex(n.storage_units.bus).values == c)]
        ror = g.index[(g.carrier == "ror") & (gc == c)]
        f = gw * 1e3 / (n.storage_units.loc[su, "p_nom"].sum() + g.loc[ror, "p_nom"].sum())
        n.storage_units.loc[su, "p_nom"] *= f
        n.storage_units_t.inflow[su] *= f
        n.generators.loc[ror, "p_nom"] *= f
        out[f"hydro {c}"] = gw
    # Lao export contracts 2050: hydro IPP lines resized; Hongsa's EGAT contract ends in 2041 (Thai plant list)
    hyd = n.links.index[(n.links.carrier == "Lao IPP export") & ~n.links.index.str.contains("Hongsa")]
    n.links.loc[hyd, "p_nom"] *= LAO_IPP_EXPORT_2050_MW / n.links.loc[hyd, "p_nom"].sum()
    n.links.loc[n.links.index == "LA Hongsa export", "p_nom"] = 0.0
    # 2050 technology costs (technology-data v0.15.0, 2050)
    c50 = pd.read_csv(ROOT / f"resources/{run}/costs_2050_elec.csv", index_col=0)
    ext = n.generators.index[n.generators.p_nom_extendable & n.generators.carrier.isin(c50.index)]
    n.generators.loc[ext, "capital_cost"] = n.generators.loc[ext, "carrier"].map(c50.capital_cost)
    # 2050 fuel prices and efficiencies for all thermal plants (the new OCGT is added with 2050 values,
    # so existing CCGT, coal and oil must not keep the 2035 ones)
    th = n.generators.index[n.generators.carrier.isin(["CCGT", "OCGT", "coal", "lignite", "oil", "biomass", "nuclear"])]
    for col in ["marginal_cost", "efficiency"]:
        n.generators.loc[th, col] = n.generators.loc[th, "carrier"].map(c50[col])
    n.stores.loc[n.stores.carrier == "battery", "capital_cost"] = c50.at["battery storage", "capital_cost"]
    n.links.loc[n.links.carrier == "battery charger", "capital_cost"] = c50.at["battery inverter", "capital_cost"]
    out["TH demand factor"] = round(TH_DEMAND_2050_FACTOR, 3)
    return out


def add_th_co2_cap(cap_t):
    """Wrap PyPSA-Earth's extra_functionality to cap CO2 from Thailand's generators (t/yr)."""
    import xarray as xr
    original = pe.extra_functionality

    def extra(n, snapshots):
        original(n, snapshots)
        g = n.generators
        th = g.index[n.buses.country.reindex(g.bus).values == "TH"]
        factor = (g.loc[th, "carrier"].map(n.carriers.co2_emissions).fillna(0) / g.loc[th, "efficiency"])
        th = factor.index[factor > 0]
        p = n.model["Generator-p"].sel(Generator=th)
        w = xr.DataArray(n.snapshot_weightings.generators.loc[snapshots].values, coords={"snapshot": snapshots})
        n.model.add_constraints((p * xr.DataArray(factor[th].values, coords={"Generator": th}) * w).sum() <= cap_t,
                                name="TH_CO2_cap")

    pe.extra_functionality = extra


def add_lao_take_or_pay(cf=LAO_TAKE_OR_PAY_CF):
    """Block B: the contracted Lao hydro exports deliver at least cf x contracted capacity x 8,760 h over the year
    (same energy as P1's must-take, 60% availability), with the hourly shape left to the model (reservoir operation)."""
    import xarray as xr
    original = pe.extra_functionality

    def extra(n, snapshots):
        original(n, snapshots)
        lk = n.links.index[(n.links.carrier == "Lao IPP export") & ~n.links.index.str.contains("Hongsa")]
        w = xr.DataArray(n.snapshot_weightings.generators.loc[snapshots].values, coords={"snapshot": snapshots})
        p = n.model["Link-p"].sel(Link=lk)
        n.model.add_constraints((p * w).sum() >= cf * n.links.loc[lk, "p_nom"].sum() * float(w.sum()),
                                name="Lao_take_or_pay")

    pe.extra_functionality = extra


def add_dsm(n, share, countries=("TH",)):
    """Block D: a share of demand can be moved to other hours of the same day. Per load bus a DSM bus with a virtual
    store (shifted energy, may be negative = deferred demand) and two one-way links, 'up' (demand added at the bus)
    and 'down' (demand removed), each at most share x load in every hour, so at most share x daily demand is moved per
    day. The store is empty at the end of every day (shifts stay within the day). No investment cost; 0.1 EUR/MWh on
    'down' prevents arbitrary cycling."""
    cty = n.buses.country.reindex(n.loads.bus).values
    loads = n.loads[np.isin(cty, countries)]
    L = n.loads_t.p_set[loads.index].T.groupby(loads.bus).sum().T  # MW per bus
    if "DSM" not in n.carriers.index:
        n.add("Carrier", "DSM", co2_emissions=0.0)
    b, dsm = L.columns, L.columns + " DSM"
    p_nom = share * L.max()
    pu = (share * L / p_nom).fillna(0)
    day = (pd.Index(n.snapshots) + pd.Timedelta(hours=7)).normalize()  # snapshots in UTC; days in local time (UTC+7)
    e_nom = share * L.groupby(day).sum().max()  # largest daily shift per bus (MWh)
    n.madd("Bus", dsm, carrier="DSM", x=n.buses.loc[b, "x"].values, y=n.buses.loc[b, "y"].values,
           country=n.buses.loc[b, "country"].values)
    n.madd("Link", b + " DSM up", bus0=b, bus1=dsm, carrier="DSM", p_nom=p_nom.values, efficiency=1.0,
           p_max_pu=pu.set_axis(b + " DSM up", axis=1), marginal_cost=0.0)
    n.madd("Link", b + " DSM down", bus0=dsm, bus1=b, carrier="DSM", p_nom=p_nom.values, efficiency=1.0,
           p_max_pu=pu.set_axis(b + " DSM down", axis=1), marginal_cost=0.1)
    n.madd("Store", dsm, bus=dsm, carrier="DSM", e_nom=e_nom.values, e_min_pu=-1.0, e_max_pu=1.0, e_cyclic=True)
    ends = n.snapshots[pd.Series(day).shift(-1, fill_value=pd.NaT).values != day.values]  # last hour of each day
    original = pe.extra_functionality

    def extra(n, snapshots):
        original(n, snapshots)
        e = n.model["Store-e"].sel(snapshot=ends, Store=list(dsm))
        n.model.add_constraints(e == 0, name="DSM_within_day")

    pe.extra_functionality = extra
    return {"buses": len(b), "share": share, "max shift GW": round(p_nom.sum() / 1e3, 1), "days": len(ends)}


def limit_neighbour_gas(n, limits, my_gas_mw=None):
    """The neighbours' gas limits (§13: Laos 0, Cambodia and Malaysia from national plans) are total gas capacity, so
    the new OCGT added at every bus must count against them: no new OCGT in Laos (no gas supply), and in Cambodia and
    Malaysia new OCGT plus extendable CCGT <= the CCGT maximum of the limit file. Thailand as in P1 (OCGT not capped)."""
    cty = n.buses.country.reindex(n.generators.bus).values
    new = n.generators.index[n.generators.index.str.endswith("OCGT new")]
    n.mremove("Generator", new[cty[n.generators.index.get_indexer(new)] == "LA"])
    lim = pd.read_csv(ROOT / limits, skiprows=3, header=None, index_col=[0, 1])[3]  # max column
    caps = {c: lim[(c, "CCGT")] for c in ["KH", "MY"] if (c, "CCGT") in lim.index}
    if my_gas_mw:
        caps["MY"] = my_gas_mw
    original = pe.extra_functionality

    def extra(n, snapshots):
        original(n, snapshots)
        g = n.generators
        c = n.buses.country.reindex(g.bus).values
        for country, cap in caps.items():
            i = g.index[g.p_nom_extendable & g.carrier.isin(["CCGT", "OCGT"]) & (c == country)]
            if i.empty:  # capacities fixed (block E)
                continue
            p = n.model["Generator-p_nom"].sel({"Generator-ext": i})
            n.model.add_constraints(p.sum() <= cap, name=f"{country}_gas_cap")

    pe.extra_functionality = extra
    return caps


def remove_proposed_lao_coal(n):
    """No new coal (decision 2026-10-29): Lao 'coal' in the database is two proposed plants (Nam Phan, Phonesack
    Xekong); Hongsa (lignite) stays."""
    i = n.generators.index[(n.generators.carrier == "coal") & (n.buses.country.reindex(n.generators.bus).values == "LA")]
    n.mremove("Generator", i)
    return list(i)


def set_trade(n, trade, cost_year, run):
    """ISO: only the contracted Lao export lines; BIL: + existing AIMS ties (as set); REG: ties may grow."""
    cty = n.buses.country
    border = n.links.index[n.links.carrier == "cross-border AC"]
    dc = n.links.index[n.links.carrier == "DC"]
    if trade == "ISO":
        n.links.loc[border.union(dc), ["p_nom", "p_nom_min", "p_nom_max"]] = 0.0
        return {"closed": len(border) + len(dc)}
    if trade == "BIL":
        return {}
    c = pd.read_csv(ROOT / f"resources/{run}/costs_{cost_year}_elec.csv", index_col=0)
    lk = n.links.loc[border]
    pair = pd.Series([tuple(sorted((cty[a], cty[b]))) for a, b in zip(lk.bus0, lk.bus1)], index=border)
    km = haversine_km(n.buses.x[lk.bus0].values, n.buses.y[lk.bus0].values, n.buses.x[lk.bus1].values, n.buses.y[lk.bus1].values) * 1.25
    out = {}
    for p, mx in REG_MAX_MW.items():
        i = pair.index[pair == p]
        if len(i) == 0:
            continue
        share = n.links.loc[i, "p_nom"] / n.links.loc[i, "p_nom"].sum()
        kmi = pd.Series(km, index=border)[i]
        # existing ties stay fixed (no cost, as in BIL); a parallel link carries only new capacity and pays for it
        for l in i:
            room = max(mx * share[l] - n.links.at[l, "p_nom"], 0.0)
            n.add("Link", f"{l} expansion", bus0=n.links.at[l, "bus0"], bus1=n.links.at[l, "bus1"],
                  carrier="cross-border AC", p_nom_extendable=True, p_nom_max=room, p_min_pu=-1.0,
                  efficiency=1.0, marginal_cost=0.01, capital_cost=c.at["HVAC overhead", "capital_cost"] * kmi[l])
        out[p] = mx
    for l in dc:
        dkm = haversine_km(n.buses.x[n.links.at[l, "bus0"]], n.buses.y[n.links.at[l, "bus0"]],
                           n.buses.x[n.links.at[l, "bus1"]], n.buses.y[n.links.at[l, "bus1"]]) * 1.25
        n.add("Link", f"{l} expansion", bus0=n.links.at[l, "bus0"], bus1=n.links.at[l, "bus1"], carrier="DC",
              p_nom_extendable=True, p_nom_max=MY_TH_HVDC_MAX_MW - n.links.at[l, "p_nom"], p_min_pu=-1.0,
              efficiency=1.0, marginal_cost=0.01,
              capital_cost=c.at["HVDC overhead", "capital_cost"] * dkm + c.at["HVDC inverter pair", "capital_cost"])
    out[("MY", "TH", "DC")] = MY_TH_HVDC_MAX_MW
    return out


def fix_capacities(n, design):
    """Fix every extendable capacity at its optimum in the solved design network (stress test of block E)."""
    d = pypsa.Network(ROOT / design)
    out = {}
    for c, attr in [("Generator", "p_nom"), ("Link", "p_nom"), ("Line", "s_nom"), ("StorageUnit", "p_nom"), ("Store", "e_nom")]:
        df, dd = n.df(c), d.df(c)
        ext = df.index[df[f"{attr}_extendable"]]
        missing = ext.difference(dd.index)
        assert missing.empty, f"{c} not in the design network: {list(missing)[:5]}"
        df.loc[ext, attr] = dd.loc[ext, f"{attr}_opt"]
        df.loc[ext, f"{attr}_extendable"] = False
        out[c] = len(ext)
    return out


def solve(name, run, clusters, horizon, cost_year, limits, overlay, m1=True, calib=False, trade="BIL", co2_cap=False, must_take=False, dsm=0.0, weather=2022, fixed=None, security=None, lao_hydro_gw=None, my_gas_mw=None, lao_price=None):
    config = load_config(overlay)
    config["electricity"]["agg_p_nom_limits"]["file"] = limits
    opts = [] if calib or fixed else ["CCL"]
    pe.snakemake = SimpleNamespace(
        config=config,
        params=SimpleNamespace(policy_config=config["policy_config"]),
        input=SimpleNamespace(agg_p_nom_minmax=str(ROOT / limits)),
        wildcards=SimpleNamespace(planning_horizons=horizon, opts="-".join(opts)),
    )
    pe.opts = opts
    pe.n_ref = None
    pe.extra_functionality = PE_EXTRA_FUNCTIONALITY

    n = pypsa.Network(ROOT / f"networks/{run}/elec_s_{clusters}_ec_lcopt_CCL.nc")
    print("hourly availability values above 1 capped:", cap_availability(n))
    print("dropped Borneo:", drop_borneo(n))
    print("connected isolated nodes:", connect_isolated(n))
    n.determine_network_topology()
    assert n.buses[n.buses.carrier == "AC"].sub_network.nunique() == 1, "network not connected"
    print("cross-border capacities (MW):", set_cross_border(n))
    assert_connected(n)
    print("Lao IPP export links (MW):", add_lao_export_links(n))
    if m1:
        print("neighbour demand (TWh):", set_demand(n, horizon))
        print("hydro inflow factors:", scale_hydro_yield(n, weather))
        print("removed proposed Lao coal:", remove_proposed_lao_coal(n))
    else:
        print("demand growth factor 2022->2037 (placeholder):", round(set_neighbour_demand(n), 3))
    if calib:
        print("2022 fleet (MW, sum by country):", apply_2022_fleet(n))
    else:
        if horizon == "2050":
            print("2050 setup:", apply_2050(n, run, "PLAN" if "PLAN" in limits else "CAP", lao_hydro_gw))
        if lao_price is not None:
            hyd = n.links.index[(n.links.carrier == "Lao IPP export") & ~n.links.index.str.contains("Hongsa")]
            n.links.loc[hyd, "marginal_cost"] = lao_price
            print(f"Lao contract price: {lao_price} EUR/MWh")
        if co2_cap:
            add_th_co2_cap(TH_CO2_CAP_2050_T)
            print(f"Thai power-sector CO2 cap: {TH_CO2_CAP_2050_T / 1e6} Mt")
        if must_take:
            add_lao_take_or_pay()
            print(f"Lao hydro exports take-or-pay: >= {LAO_TAKE_OR_PAY_CF:.0%} of contracted capacity over the year")
        if dsm:
            print("demand-side flexibility (Thailand):", add_dsm(n, dsm))
        add_ocgt(n, run, cost_year)
        print("neighbour gas limits incl. new OCGT (MW):", limit_neighbour_gas(n, limits, my_gas_mw))
        print(f"trade case {trade}:", set_trade(n, trade, cost_year, run))
        if fixed:
            print("capacities fixed from", fixed, fix_capacities(n, fixed))
        if security:
            from p4_security import add_security
            print("P4 security constraints:", add_security(n, pe, **security))

    t0 = time.time()
    n = pe.prepare_network(n, config["solving"]["options"], config=config["solving"]["options"])
    n = pe.solve_network(n, config=config, solving=config["solving"])
    out = ROOT / f"results/{run}/scenarios"
    out.mkdir(parents=True, exist_ok=True)
    n.export_to_netcdf(out / f"{name}.nc")
    print(f"{name}: objective {n.objective / 1e9:.3f} bn EUR; solve time {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    for name in sys.argv[1:] or ["M0_TEST"]:
        try:
            solve(name, **SCENARIOS[name])
        except RuntimeError as e:  # e.g. infeasible: report and continue with the next scenario
            print(f"{name}: FAILED ({e})")
