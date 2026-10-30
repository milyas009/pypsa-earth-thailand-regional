"""
P2 figures, generated from the solved regional scenarios (thailand/solve_regional.py) and regional_summary.csv
(thailand/analyze_regional.py); no hand-edited numbers.

Usage (from the repository root):
    PAPER_DIR=<P2 paper folder> python thailand/make_figures_regional.py [fig1 fig2 ...]
Writes PDFs (and PNG previews) into $PAPER_DIR/figures/.
"""

import os
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pypsa

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results/REG2037_M0/scenarios"
PAPER = Path(os.environ.get("PAPER_DIR", ROOT / "paper_outputs_P2"))
FIG = PAPER / "figures"

# validated palettes (dataviz reference palette): categorical slots 1-3 (all-pairs safe) and an ordinal blue ramp
CAT = ["#2a78d6", "#eb6834", "#1baf7a"]
TRADE = {"ISO": "#86b6ef", "BIL": "#2a78d6", "REG": "#104281"}  # ordinal: more trade = darker
TRADE_LABEL = {"ISO": "ISO (contracts only)", "BIL": "BIL (existing ties)", "REG": "REG (expanded corridors)"}
INK, MUTED, GRID, LAND = "#0b0b0b", "#52514e", "#e4e3df", "#f1f0ec"
HALO = [pe.withStroke(linewidth=2.2, foreground="white")]  # keeps map labels legible over lines
COUNTRY_NAME = {"TH": "Thailand", "LA": "Lao PDR", "KH": "Cambodia", "MY": "Peninsular\nMalaysia"}

plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42, "mathtext.fontset": "stix",
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"], "font.size": 8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True, "legend.frameon": False,
})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("wrote", FIG / f"{name}.pdf")


def summary():
    return pd.read_csv(RES / "regional_summary.csv", header=[0, 1], index_col=0)


def segment(ax, n, a, b, offset=0.0, **kw):
    """Straight segment between buses a and b, shifted sideways by offset (degrees) to separate parallel links."""
    x0, y0, x1, y1 = n.buses.at[a, "x"], n.buses.at[a, "y"], n.buses.at[b, "x"], n.buses.at[b, "y"]
    dx, dy = x1 - x0, y1 - y0
    L = np.hypot(dx, dy) or 1.0
    ox, oy = -dy / L * offset, dx / L * offset
    ax.plot([x0 + ox, x1 + ox], [y0 + oy, y1 + oy], solid_capstyle="round", **kw)


def fig1_network():
    """Regional network: 13 nodes, internal lines, existing cross-border ties (AIMS 2024), contracted Lao export lines."""
    n = pypsa.Network(RES / "A_BIL_CAP_2037.nc")
    shapes = gpd.read_file(ROOT / "resources/REG2037_M0/shapes/country_shapes.geojson")
    fig, ax = plt.subplots(figsize=(3.6, 5.2))
    shapes.plot(ax=ax, color=LAND, edgecolor=MUTED, linewidth=0.4)
    ac = n.buses[n.buses.carrier == "AC"]
    for _, l in n.lines.iterrows():
        segment(ax, n, l.bus0, l.bus1, color=MUTED, lw=1.0, zorder=2)
    border = n.links[n.links.carrier.isin(["cross-border AC", "DC"]) & ~n.links.index.str.contains("expansion")]
    for _, l in border.iterrows():
        segment(ax, n, l.bus0, l.bus1, offset=-0.12, color=CAT[0], lw=0.6 + l.p_nom / 250, zorder=3)
    ipp = n.links[(n.links.carrier == "Lao IPP export") & (n.links.p_nom > 0) & (n.links.bus0 != "LA Hongsa")]
    for _, l in ipp.iterrows():
        segment(ax, n, l.bus0, l.bus1, offset=0.12, color=CAT[1], lw=0.6 + l.p_nom / 2000, zorder=3)
    ax.scatter(ac.x, ac.y, s=14, color=INK, zorder=4, edgecolor="white", linewidth=0.6)
    hs = n.buses.loc["LA Hongsa"]
    ax.scatter([hs.x], [hs.y], s=14, marker="s", color=INK, zorder=4, edgecolor="white", linewidth=0.6)
    for c, (x, y) in {"TH": (99.3, 12.9), "LA": (103.6, 20.3), "KH": (104.6, 13.0), "MY": (103.9, 2.4)}.items():
        ax.text(x, y, COUNTRY_NAME[c], ha="center", va="center", fontsize=7.5, color=INK, style="italic", path_effects=HALO)
    notes = {(106.5, 17.4): "LA–TH ties 955 MW\nIPP lines 7,065 MW", (106.4, 14.1): "KH–LA 300",
             (101.3, 11.4): "KH–TH 250", (101.2, 7.3): "MY–TH 300 HVDC\n+ 80 AC"}
    for (x, y), t in notes.items():
        ax.text(x, y, t, fontsize=6.5, color=MUTED, ha="left", va="center", path_effects=HALO)
    ax.text(hs.x - 0.3, hs.y + 0.3, "Hongsa (lignite)\n1,473 MW to TH", fontsize=6.5, color=MUTED, ha="right", va="bottom", path_effects=HALO)
    ax.plot([], [], color=MUTED, lw=1.0, label="Internal AC corridor")
    ax.plot([], [], color=CAT[0], lw=2.0, label="Cross-border tie (existing)")
    ax.plot([], [], color=CAT[1], lw=2.0, label="Contracted Lao export line")
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 0.0), fontsize=6.5, handlelength=1.6)
    ax.set_xlim(95.0, 109.8), ax.set_ylim(0.8, 22.6)
    ax.set_aspect("equal"), ax.grid(False)
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    save(fig, "fig1_network")


def fig2_cost_curtailment():
    """(a) Regional cost saving of BIL and REG relative to ISO; (b) Thai VRE curtailment, per world and year."""
    r = summary()
    cases = [("PLAN", "2037"), ("CAP", "2037"), ("PLAN", "2050"), ("CAP", "2050")]
    xl = [f"{w}\n{y}" for w, y in cases]
    cost = lambda t, w, y: r.at["system_cost_excl_Lao_payment_bnEUR", (f"A_{t}_{w}_{y}", "REGION")]
    curt = lambda t, w, y: r.at["VRE_curtailment_pct", (f"A_{t}_{w}_{y}", "TH")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.6))
    x = np.arange(len(cases))
    for k, t in enumerate(["BIL", "REG"]):
        v = [cost("ISO", w, y) - cost(t, w, y) for w, y in cases]
        bars = a.bar(x + (k - 0.5) * 0.36, v, 0.34, color=TRADE[t], label=TRADE_LABEL[t], edgecolor="white", linewidth=0.8)
        if t == "REG":
            a.bar_label(bars, fmt="%.2f", fontsize=6.5, color=INK, padding=1.5)
    a.set_xticks(x, xl), a.set_ylabel("Saving vs ISO (bn EUR/yr)")
    a.set_title("(a) Regional system cost saving", loc="left", fontsize=8)
    a.legend(fontsize=6.5, loc="upper left")
    for k, t in enumerate(["ISO", "BIL", "REG"]):
        v = [curt(t, w, y) for w, y in cases]
        b.bar(x + (k - 1) * 0.26, v, 0.24, color=TRADE[t], label=TRADE_LABEL[t], edgecolor="white", linewidth=0.8)
    b.set_xticks(x, xl), b.set_ylabel("Thai VRE curtailment (%)")
    b.set_title("(b) Curtailment of Thai wind and solar", loc="left", fontsize=8)
    b.legend(fontsize=6.5, loc="upper left")
    fig.tight_layout()
    save(fig, "fig2_cost_curtailment")


def fig3_substitution():
    """Trade vs batteries vs demand flexibility (CAP world): Thai battery capacity and regional cost saving vs ISO
    along ISO -> BIL -> REG -> REG + 5% DSM -> REG + 10% DSM, for 2037 and 2050."""
    r = summary()
    steps = [("ISO", "A_ISO_CAP_{y}", TRADE["ISO"], None), ("BIL", "A_BIL_CAP_{y}", TRADE["BIL"], None),
             ("REG", "A_REG_CAP_{y}", TRADE["REG"], None), ("REG +\nDSM 5%", "D_REG_CAP_{y}_DSM5", TRADE["REG"], "///"),
             ("REG +\nDSM 10%", "D_REG_CAP_{y}_DSM10", TRADE["REG"], "xxx")]
    fig, ax = plt.subplots(2, 2, figsize=(7.0, 4.4))
    x = np.arange(len(steps))
    for j, y in enumerate(["2037", "2050"]):
        names = [s.format(y=y) for _, s, _, _ in steps]
        batt = [r.at["battery_GWh", (s, "TH")] for s in names]
        cost = [r.at["system_cost_excl_Lao_payment_bnEUR", (s, "REGION")] for s in names]
        for i, (_, _, c, h) in enumerate(steps):
            for k, v in [(0, batt[i]), (1, cost[0] - cost[i])]:
                bar = ax[k, j].bar(x[i], v, 0.62, color=c, hatch=h, edgecolor="white", linewidth=0.8)
                if k == 0 or i > 0:  # no label on the ISO reference bar of the saving panel
                    ax[k, j].bar_label(bar, fmt="%.0f" if k == 0 else "%.2f", fontsize=6.5, color=INK, padding=1.5)
        for k in range(2):
            ax[k, j].set_xticks(x, [lab for lab, _, _, _ in steps])
            ax[k, j].margins(y=0.15)
        ax[0, j].set_title(f"({'ab'[j]}) Thai battery storage, {y}", loc="left", fontsize=8)
        ax[1, j].set_title(f"({'cd'[j]}) Regional cost saving vs ISO, {y}", loc="left", fontsize=8)
    ax[0, 0].set_ylabel("Battery energy (GWh)"), ax[1, 0].set_ylabel("Saving (bn EUR/yr)")
    fig.tight_layout()
    save(fig, "fig3_substitution")


def fig6_weather():
    """Weather-year robustness (CAP 2037, ISO and REG): (a) cost change vs 2022 of the same trade case,
    (b) value of trade (ISO - REG), (c) Thai net imports."""
    r = summary()
    years = [("2020\n(dry)", "_w2020", "C"), ("2022\n(base)", "", "A"), ("2025\n(wet)", "_w2025", "C")]
    name = lambda t, suf, blk: f"{blk}_{t}_CAP_2037{suf}"
    cost = lambda s: r.at["system_cost_excl_Lao_payment_bnEUR", (s, "REGION")]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.0, 2.5))
    x = np.arange(len(years))
    for k, t in enumerate(["ISO", "REG"]):
        base = cost(name(t, "", "A"))
        dv = [cost(name(t, suf, blk)) - base for _, suf, blk in years]
        imp = [r.at["net_imports_TWh", (name(t, suf, blk), "TH")] for _, suf, blk in years]
        bars = a.bar(x + (k - 0.5) * 0.36, dv, 0.34, color=TRADE[t], label=TRADE_LABEL[t], edgecolor="white", linewidth=0.8)
        a.bar_label(bars, labels=[f"{v:+.2f}" if abs(v) > 1e-9 else "" for v in dv], fontsize=6.5, color=INK, padding=1.5)
        c.bar(x + (k - 0.5) * 0.36, imp, 0.34, color=TRADE[t], label=TRADE_LABEL[t], edgecolor="white", linewidth=0.8)
    vot = [cost(name("ISO", suf, blk)) - cost(name("REG", suf, blk)) for _, suf, blk in years]
    bars = b.bar(x, vot, 0.5, color=TRADE["REG"], edgecolor="white", linewidth=0.8)
    b.bar_label(bars, fmt="%.2f", fontsize=6.5, color=INK, padding=1.5)
    a.axhline(0, color=MUTED, lw=0.6)
    for p_, t_, yl in [(a, "(a) Cost change vs 2022 weather", "bn EUR/yr"), (b, "(b) Value of trade (ISO − REG)", "bn EUR/yr"),
                       (c, "(c) Thai net imports", "TWh/yr")]:
        p_.set_xticks(x, [lab for lab, _, _ in years]), p_.set_title(t_, loc="left", fontsize=8), p_.set_ylabel(yl)
        p_.margins(y=0.15)
    a.legend(fontsize=6.5, loc="upper right")
    fig.tight_layout()
    save(fig, "fig6_weather")


# Thai dispatch groups in P1's stacking order and colour slots (make_figures.py), with imports and batteries
DISPATCH = {"Hydro (domestic)": ["hydro", "ror"], "Gas (CCGT + OCGT)": ["CCGT", "OCGT"], "Wind": ["onwind", "offwind-ac", "offwind-dc"],
            "Solar PV": ["solar"], "Net imports": [], "Biomass and other": ["biomass", "oil", "nuclear", "geothermal"],
            "Battery discharge": [], "Coal and lignite": ["coal", "lignite"]}
P1_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
FLOW_CARRIERS = ["cross-border AC", "DC", "Lao IPP export"]


def drought_week(n, hours=168):
    """Start of the 7-day window with the lowest regional ratio of wind, solar and hydro availability to demand."""
    g = n.generators
    pm = n.get_switchable_as_dense("Generator", "p_max_pu")
    i = g.index[g.carrier.isin(["solar", "onwind", "offwind-ac", "offwind-dc", "ror"])]
    avail = (pm[i] * g.loc[i, "p_nom_opt"]).sum(axis=1) + n.storage_units_t.inflow.sum(axis=1)
    ratio = avail.rolling(hours).sum() / n.loads_t.p_set.sum(axis=1).rolling(hours).sum()
    return ratio.idxmin() - pd.Timedelta(hours=hours - 1), ratio.min(), ratio.mean()


def thai_dispatch(n):
    """Hourly Thai supply by group (MW) and load incl. battery charging and exports."""
    th = n.buses.index[n.buses.country == "TH"]
    g = n.generators[n.generators.bus.isin(th)]
    p = n.generators_t.p[g.index].T.groupby(g.carrier).sum().T
    su = n.storage_units[n.storage_units.bus.isin(th) & (n.storage_units.carrier == "hydro")]
    p["hydro"] = n.storage_units_t.p_dispatch[su.index].sum(axis=1)
    out = pd.DataFrame({k: p.reindex(columns=v).fillna(0).sum(axis=1) for k, v in DISPATCH.items()})
    lk = n.links[n.links.carrier.isin(FLOW_CARRIERS)]
    inflow = -n.links_t.p1[lk.index[lk.bus1.isin(th) & ~lk.bus0.isin(th)]].sum(axis=1) \
        - n.links_t.p0[lk.index[lk.bus0.isin(th) & ~lk.bus1.isin(th)]].sum(axis=1)
    out["Net imports"] = inflow.clip(lower=0)
    dis = n.links.index[(n.links.carrier == "battery discharger") & n.links.bus1.isin(th)]
    chg = n.links.index[(n.links.carrier == "battery charger") & n.links.bus0.isin(th)]
    out["Battery discharge"] = -n.links_t.p1[dis].sum(axis=1)
    load = n.loads_t.p_set[n.loads.index[n.loads.bus.isin(th)]].sum(axis=1) + n.links_t.p0[chg].sum(axis=1) \
        + (-inflow).clip(lower=0)
    return out / 1e3, load / 1e3


def fig4_drought_week():
    """Hourly Thai dispatch in the regional energy-drought week of the dry year 2020 (CAP 2037), ISO vs REG."""
    runs = {t: pypsa.Network(ROOT / f"results/REG2037_w2020/scenarios/C_{t}_CAP_2037_w2020.nc") for t in ["ISO", "REG"]}
    start, low, mean = drought_week(runs["REG"])
    week = slice(start, start + pd.Timedelta(hours=167))
    print(f"drought week from {start} (UTC): availability/demand {low:.3f} vs annual mean {mean:.3f}")
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 4.6), sharex=True, sharey=True)
    for ax, (t, n) in zip(axes, runs.items()):
        sup, load = thai_dispatch(n)
        sup, load = sup.loc[week], load.loc[week]
        local0 = start + pd.Timedelta(hours=7)  # snapshots in UTC; axis in local time (UTC+7)
        hrs = (sup.index - sup.index[0]).total_seconds() / 3600 + local0.hour  # hours from local midnight of day 1
        ax.stackplot(hrs, sup.T.values, colors=P1_COLORS, labels=sup.columns, linewidth=0)
        ax.plot(hrs, load.values, color=INK, lw=1.0, label="Load incl. battery charging and exports")
        ax.set_title(f"({'ab'[list(runs).index(t)]}) {TRADE_LABEL[t]}", loc="left", fontsize=8)
        ax.set_ylabel("GW"), ax.set_xlim(hrs[0], hrs[-1])
    days = pd.date_range((start + pd.Timedelta(hours=7)).normalize(), periods=8, freq="D")
    axes[1].set_xticks(np.arange(8) * 24, [d.strftime("%d %b") for d in days])
    axes[1].set_xlabel("Local time (UTC+7), ticks at midnight")
    axes[1].set_xlim(hrs[0], hrs[-1])  # after the ticks, which would otherwise widen the view to midnight
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h[::-1], lab[::-1], loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=6.5)
    fig.tight_layout()
    save(fig, "fig4_drought_week")


CORRIDORS = {"Lao PDR → Thailand": [("LA", "TH", 1)], "Lao PDR → Cambodia": [("KH", "LA", -1)],
             "Cambodia → Thailand": [("KH", "TH", 1)], "Malaysia → Thailand": [("MY", "TH", 1), ("TH", "MY", -1)]}
LINE_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # categorical slots 1-4, adjacent-pair validated


def monthly_corridor_flows(n):
    cty = n.buses.country.copy()
    cty[cty.isna() | (cty == "")] = cty.index[cty.isna() | (cty == "")].str[:2]
    lk = n.links[n.links.carrier.isin(FLOW_CARRIERS)]
    f = n.links_t.p0[lk.index].mul(n.snapshot_weightings.generators, axis=0)
    by = f.T.groupby([f"{cty[a]}-{cty[b]}" for a, b in zip(lk.bus0, lk.bus1)]).sum().T.resample("MS").sum() / 1e6
    return pd.DataFrame({k: sum(s * by[f"{a}-{b}"] for a, b, s in v if f"{a}-{b}" in by) for k, v in CORRIDORS.items()})


def fig5_seasonal_flows():
    """Monthly net energy over each corridor (REG, CAP, weather 2022) in 2037 and 2050; wet season May-October shaded."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True)
    for j, (ax, y) in enumerate(zip(axes, ["2037", "2050"])):
        m = monthly_corridor_flows(pypsa.Network(RES / f"A_REG_CAP_{y}.nc"))
        x = np.arange(1, 13)
        ax.axvspan(4.5, 10.5, color=GRID, alpha=0.6, lw=0, zorder=0)
        ax.axhline(0, color=MUTED, lw=0.6)
        for c, (k, v) in zip(LINE_COLORS, m.items()):
            ax.plot(x, v.values, color=c, lw=2.0, marker="o", ms=3.5, label=k)
        ax.set_xticks(x, ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
        ax.set_title(f"({'ab'[j]}) {y}", loc="left", fontsize=8)
    for ax in axes:
        ax.text(7.5, ax.get_ylim()[1], "wet season", ha="center", va="top", fontsize=6.5, color=MUTED)
    axes[0].set_ylabel("Net flow (TWh/month)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.legend(h, lab, loc="lower center", ncol=4, fontsize=6.5, bbox_to_anchor=(0.5, 0.0))
    save(fig, "fig5_seasonal_flows")


FIGURES = {"fig1": fig1_network, "fig2": fig2_cost_curtailment, "fig3": fig3_substitution, "fig4": fig4_drought_week,
           "fig5": fig5_seasonal_flows, "fig6": fig6_weather}

if __name__ == "__main__":
    for k in sys.argv[1:] or FIGURES:
        FIGURES[k]()
