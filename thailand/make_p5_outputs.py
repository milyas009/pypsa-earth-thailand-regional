"""
P5 tables, figures and text numbers from results/P5/country_accounts.csv and flows.csv (thailand/p5_distribution.py);
no hand-edited numbers.

Usage (from the repository root):
    PAPER_DIR=<P5 paper folder> python thailand/make_p5_outputs.py
Writes results/P5/changes.csv, results/P5/text_numbers.txt, $PAPER_DIR/tables/*.tex and $PAPER_DIR/figures/*.pdf/png.

Sign convention: a gain is positive. Country net gain = -(change in net cost of supply); consumer gain = -(change in
consumer payments); producer and network gain = change in rents other than the Thai CO2-cap rent; carbon gain = change
in the CO2-cap rent (implied CO2 price x Thai emissions). The three sum to the country net gain.
"""

import os
from pathlib import Path

import geopandas as gpd
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results/P5"
PAPER = Path(os.environ.get("PAPER_DIR", ROOT / "paper_outputs_P5"))
FIG, TAB = PAPER / "figures", PAPER / "tables"

CTY = ["TH", "LA", "KH", "MY"]
WORLD = {"CAP": "LC", "PLAN": "PLAN"}  # the CAP world of the companion study is called least-cost (LC) in P5
NAME = {"TH": "Thailand", "LA": "Lao PDR", "KH": "Cambodia", "MY": "Pen. Malaysia", "SUM": "Region"}
# validated palettes (dataviz reference palette, as in the P2 figures): categorical slots 1-3, ordinal blue ramp
CAT = ["#2a78d6", "#eb6834", "#1baf7a"]
TRADE = {"ISO": "#86b6ef", "BIL": "#2a78d6", "REG": "#104281"}
TRADE_LABEL = {"ISO": "ISO (contracts only)", "BIL": "BIL (existing ties)", "REG": "REG (expanded ties)"}
INK, MUTED, GRID, LAND = "#0b0b0b", "#52514e", "#e4e3df", "#f1f0ec"
HALO = [pe.withStroke(linewidth=2.2, foreground="white")]

plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42, "mathtext.fontset": "stix",
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"], "font.size": 8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True, "legend.frameon": False,
})

D = pd.read_csv(RES / "country_accounts.csv").set_index(["run", "country"])
FL = pd.read_csv(RES / "flows.csv")


def acc(run):
    return D.loc[run].reindex(CTY)


def change(a, b, cost="cost_of_supply"):
    """Gains of moving from run a to run b, per country and for the region."""
    A, B = acc(a), acc(b)
    out = pd.DataFrame({
        "net_gain": -(B[cost] - A[cost]),
        "consumer_gain": -(B.consumer - A.consumer),
        "producer_gain": B.other_rents - A.other_rents,  # producers, storage and networks, excluding the CO2-cap rent
        "carbon_gain": B.carbon_rent - A.carbon_rent,     # Thai CO2-cap rent (public revenue under a carbon price)
        "co2_price_a": A.co2_price_EURt, "co2_price_b": B.co2_price_EURt,
        "corridor_cost": B.cost_tie_share - A.cost_tie_share,
        "d_price": B.avg_price_EURMWh - A.avg_price_EURMWh,
        "price_a": A.avg_price_EURMWh, "price_b": B.avg_price_EURMWh,
        "d_net_export_TWh": B.net_export_TWh - A.net_export_TWh,
        "d_trade_receipts": B.trade_receipts - A.trade_receipts,
        "d_CO2_Mt": B.CO2_Mt - A.CO2_Mt,
    })
    out["gross_gain"] = out.net_gain + out.corridor_cost  # before paying for new corridors
    tot = out[["net_gain", "consumer_gain", "producer_gain", "carbon_gain", "corridor_cost", "d_trade_receipts", "d_CO2_Mt", "gross_gain"]].sum()
    out.loc["SUM"] = tot
    return out


def beneficiary_pays(ch):
    """Corridor cost allocated in proportion to positive gross gains; countries with a gross loss pay nothing."""
    c = ch.loc[CTY]
    C = c.corridor_cost.sum()
    pos = c.gross_gain.clip(lower=0)
    alloc = C * pos / pos.sum()
    return pd.DataFrame({"alloc": alloc, "net": c.gross_gain - alloc})


# comparisons used in the paper ---------------------------------------------------------------------------------
COMP = {}
for w in ["CAP", "PLAN"]:
    for y in ["2037", "2050"]:
        COMP[f"ISO-BIL {w} {y}"] = (f"A_ISO_{w}_{y}", f"A_BIL_{w}_{y}")
        COMP[f"BIL-REG {w} {y}"] = (f"A_BIL_{w}_{y}", f"A_REG_{w}_{y}")
        COMP[f"ISO-REG {w} {y}"] = (f"A_ISO_{w}_{y}", f"A_REG_{w}_{y}")
for y in ["2037", "2050"]:
    for t in ["ISO", "BIL", "REG"]:
        COMP[f"MT-{t} CAP {y}"] = (f"A_{t}_CAP_{y}", f"B_{t}_CAP_{y}")  # must-take vs price-based
    for t in ["ISO", "REG"]:
        for p in [45, 65]:
            COMP[f"P{p}-{t} CAP {y}"] = (f"A_{t}_CAP_{y}", f"S_LAOP{p}_{t}_CAP_{y}")  # contract price vs 55
    COMP[f"BIL-REGmt CAP {y}"] = (f"B_BIL_CAP_{y}", f"B_REG_CAP_{y}")
for wy, (a, b) in {"2022": ("A_ISO_CAP_2037", "A_REG_CAP_2037"), "2020": ("C_ISO_CAP_2037_w2020", "C_REG_CAP_2037_w2020"),
                   "2025": ("C_ISO_CAP_2037_w2025", "C_REG_CAP_2037_w2025")}.items():
    COMP[f"ISO-REG weather {wy}"] = (a, b)
for w in ["CAP", "PLAN"]:
    COMP[f"ISO-REG LA18 {w} 2050"] = (f"S_LA18_ISO_{w}_2050", f"S_LA18_REG_{w}_2050")


def all_changes():
    rows = []
    for k, (a, b) in COMP.items():
        ch = change(a, b)
        for cost in ["cost_of_supply_exporter_price", "cost_of_supply_importer_price"]:
            ch[f"net_gain_{cost.split('_')[3]}_price"] = change(a, b, cost).net_gain
        ch.insert(0, "comparison", k)
        rows.append(ch.rename_axis("country").reset_index())
    out = pd.concat(rows)
    out.round(4).to_csv(RES / "changes.csv", index=False)
    return out


# tables -----------------------------------------------------------------------------------------------------------
def f(x, d=2):
    s = f"{x:,.{d}f}"
    return s.replace("-", "$-$") if x < -0.5 * 10 ** -d else s.lstrip("-")


def tab_accounts():
    """Country accounts in the BIL and REG cases, CAP world."""
    lines = [r"\begin{tabular}{@{}llrrrrrrrr@{}}", r"\toprule",
             r" & & \multicolumn{2}{c}{Price (EUR/MWh)} & \multicolumn{2}{c}{Net exports (TWh)} & "
             r"\multicolumn{2}{c}{Consumer payments} & \multicolumn{2}{c}{Net cost of supply} \\",
             r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(l){9-10}",
             r"Year & Country & BIL & REG & BIL & REG & BIL & REG & BIL & REG \\", r"\midrule"]
    for y in ["2037", "2050"]:
        A, B = acc(f"A_BIL_CAP_{y}"), acc(f"A_REG_CAP_{y}")
        for i, c in enumerate(CTY):
            lines.append(f"{y if i == 0 else ''} & {NAME[c]} & {f(A.at[c, 'avg_price_EURMWh'], 0)} & {f(B.at[c, 'avg_price_EURMWh'], 0)} & "
                         f"{f(A.at[c, 'net_export_TWh'], 1)} & {f(B.at[c, 'net_export_TWh'], 1)} & {f(A.at[c, 'consumer'])} & "
                         f"{f(B.at[c, 'consumer'])} & {f(A.at[c, 'cost_of_supply'])} & {f(B.at[c, 'cost_of_supply'])} \\\\")
        lines.append(f" & Region & & & & & {f(A.consumer.sum())} & {f(B.consumer.sum())} & {f(A.cost_of_supply.sum())} & "
                     f"{f(B.cost_of_supply.sum())} \\\\")
        if y == "2037":
            lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "tab_accounts.tex").write_text("\n".join(lines) + "\n")


def tab_allocation():
    """Gains from the corridor expansion (BIL to REG) before and after paying for the new corridors."""
    lines = [r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule",
             r" & & Gain before & \multicolumn{2}{c}{Equal sharing} & \multicolumn{2}{c}{Beneficiary pays} \\",
             r"\cmidrule(lr){4-5}\cmidrule(l){6-7}",
             r"Case & Country & cost of new ties & Cost & Net gain & Cost & Net gain \\", r"\midrule"]
    for j, (w, y) in enumerate([("CAP", "2037"), ("CAP", "2050"), ("PLAN", "2037"), ("PLAN", "2050")]):
        ch = change(f"A_BIL_{w}_{y}", f"A_REG_{w}_{y}")
        bp = beneficiary_pays(ch)
        for i, c in enumerate(CTY + ["SUM"]):
            lab = f"{WORLD[w]} {y}" if i == 0 else ""
            r = ch.loc[c]
            if c == "SUM":
                lines.append(f"{lab} & {NAME[c]} & {f(r.gross_gain)} & {f(r.corridor_cost)} & {f(r.net_gain)} & "
                             f"{f(bp.alloc.sum())} & {f(bp.net.sum())} \\\\")
            else:
                lines.append(f"{lab} & {NAME[c]} & {f(r.gross_gain)} & {f(r.corridor_cost)} & {f(r.net_gain)} & "
                             f"{f(bp.at[c, 'alloc'])} & {f(bp.at[c, 'net'])} \\\\")
        if j < 3:
            lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "tab_allocation.tex").write_text("\n".join(lines) + "\n")


def tab_robust(ch):
    """Country net gains (billion EUR per year) across valuation rules, worlds, weather years and Lao hydropower."""
    spec = [
        ("Tie expansion (BIL to REG), least-cost world (LC)", None),
        ("2037, mean price (main)", ("BIL-REG CAP 2037", "net_gain")),
        ("2037, exporter's price", ("BIL-REG CAP 2037", "net_gain_exporter_price")),
        ("2037, importer's price", ("BIL-REG CAP 2037", "net_gain_importer_price")),
        ("2050, mean price (main)", ("BIL-REG CAP 2050", "net_gain")),
        ("2050, exporter's price", ("BIL-REG CAP 2050", "net_gain_exporter_price")),
        ("2050, importer's price", ("BIL-REG CAP 2050", "net_gain_importer_price")),
        ("Tie expansion (BIL to REG), planned world (PLAN)", None),
        ("2037", ("BIL-REG PLAN 2037", "net_gain")),
        ("2050", ("BIL-REG PLAN 2050", "net_gain")),
        ("Tie expansion under must-take contract terms (BIL to REG), LC", None),
        ("2037", ("BIL-REGmt CAP 2037", "net_gain")),
        ("2050", ("BIL-REGmt CAP 2050", "net_gain")),
        ("All grid-to-grid trade (ISO to REG), LC, 2037", None),
        ("Weather 2022 (base)", ("ISO-REG weather 2022", "net_gain")),
        ("Weather 2020 (dry)", ("ISO-REG weather 2020", "net_gain")),
        ("Weather 2025 (wet)", ("ISO-REG weather 2025", "net_gain")),
        ("All grid-to-grid trade (ISO to REG), 2050", None),
        ("LC, Lao hydropower 23 GW (main)", ("ISO-REG CAP 2050", "net_gain")),
        ("LC, Lao hydropower 18 GW", ("ISO-REG LA18 CAP 2050", "net_gain")),
        ("PLAN, Lao hydropower 23 GW (main)", ("ISO-REG PLAN 2050", "net_gain")),
        ("PLAN, Lao hydropower 18 GW", ("ISO-REG LA18 PLAN 2050", "net_gain")),
    ]
    lines = [r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
             "Case & " + " & ".join(NAME[c] for c in CTY) + r" & Region \\", r"\midrule"]
    for lab, key in spec:
        if key is None:
            if len(lines) > 4:
                lines.append(r"\addlinespace")
            lines.append(r"\multicolumn{6}{@{}l}{\textit{" + lab + r"}} \\")
            continue
        x = ch[ch.comparison == key[0]].set_index("country")[key[1]]
        lines.append(r"\quad " + lab + " & " + " & ".join(f(x[c]) for c in CTY) + f" & {f(x[CTY].sum())} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "tab_robust.tex").write_text("\n".join(lines) + "\n")


# figures ----------------------------------------------------------------------------------------------------------
def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("wrote", FIG / f"{name}.pdf")


def fig1_map():
    """Annual cross-border exchanges and average prices, REG case, CAP world, 2037 and 2050."""
    pos = pd.DataFrame({"TH": [100.9, 15.4], "LA": [103.4, 20.5], "KH": [104.9, 12.4], "MY": [102.3, 4.2]}, index=["x", "y"]).T
    # arrow ends near the border crossings of each pair (label anchors stay inside the countries)
    END = {frozenset({"LA", "TH"}): {"LA": (102.6, 18.7), "TH": (101.6, 16.7)},
           frozenset({"LA", "KH"}): {"LA": (106.1, 15.6), "KH": (105.8, 13.7)},
           frozenset({"KH", "TH"}): {"KH": (103.6, 13.2), "TH": (102.1, 14.4)},
           frozenset({"MY", "TH"}): {"TH": (100.3, 9.0), "MY": (100.9, 5.9)}}
    shapes = gpd.read_file(ROOT / "resources/REG2037_M0/shapes/country_shapes.geojson")
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 4.9))
    for k, y in enumerate(["2037", "2050"]):
        ax = axes[k]
        shapes.plot(ax=ax, color=LAND, edgecolor=MUTED, linewidth=0.4)
        fl = FL[FL.run == f"A_REG_CAP_{y}"]
        fl = fl.assign(kind=fl.kind.replace({"Hongsa": "contract"})).groupby(["exporter", "importer", "kind"]).TWh.sum()
        drawn = set()
        for (e, i, kind), v in fl.items():
            if (i, e, kind) in drawn or (e, i, kind) in drawn:
                continue
            back = fl.get((i, e, kind), 0.0)
            net, a, b = (v - back, e, i) if v >= back else (back - v, i, e)
            drawn.add((e, i, kind))
            if net < 0.5:
                continue
            two = (i, e, "contract") in fl.index or (e, i, "contract") in fl.index
            off = (0.3 if kind == "contract" else -0.3) if two else 0.0
            x0, y0 = END[frozenset({a, b})][a]
            x1, y1 = END[frozenset({a, b})][b]
            dx, dy = x1 - x0, y1 - y0
            L = np.hypot(dx, dy)
            ox, oy = -dy / L * off, dx / L * off
            col = CAT[1] if kind == "contract" else CAT[0]
            ax.annotate("", xy=(x1 + ox, y1 + oy), xytext=(x0 + ox, y0 + oy),
                        arrowprops=dict(arrowstyle="-|>", color=col, lw=0.6 + net / 5, mutation_scale=7 + net / 4,
                                        shrinkA=0, shrinkB=0), zorder=3)
            sx = 2.6 if two else 1.0
            lx, ly = (-dy / L * 0.85, dx / L * 0.85) if not two else (ox * sx, oy * sx)
            ax.text(x0 + dx * 0.5 + lx, y0 + dy * 0.5 + ly, f"{net:.1f}", fontsize=6.5, color=INK,
                    ha="center", va="center", path_effects=HALO, zorder=4)
        A, B = acc(f"A_BIL_CAP_{y}"), acc(f"A_REG_CAP_{y}")
        for c in CTY:
            x, yy = pos.loc[c]
            ax.text(x, yy, f"{NAME[c]}\n{A.at[c, 'avg_price_EURMWh']:.0f} $\\rightarrow$ {B.at[c, 'avg_price_EURMWh']:.0f} EUR/MWh",
                    ha="center", va="center", fontsize=6.8, color=INK, path_effects=HALO, zorder=5)
        ax.set_xlim(96.8, 108.2)
        ax.set_ylim(0.8, 22.8)
        ax.set_aspect("equal")
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"({'ab'[k]}) {y}", loc="left", fontsize=8)
    axes[0].plot([], [], color=CAT[1], lw=2.0, label="Dedicated export lines (contracted\nhydropower and Hongsa)")
    axes[0].plot([], [], color=CAT[0], lw=2.0, label="Grid-to-grid ties")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, [x.replace("\n", " ") for x in l], loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0), fontsize=6.8,
               handlelength=1.6)
    save(fig, "fig1_map")


def gain_bars(ax, ch, groups, labels, title):
    """Consumer gain and producer/network gain as adjacent bars, country net gain as a marker."""
    x = np.arange(len(groups))
    cg = [ch.loc[g, "consumer_gain"] for g in groups]
    pg = [ch.loc[g, "producer_gain"] for g in groups]
    kg = [ch.loc[g, "carbon_gain"] for g in groups]
    ng = [ch.loc[g, "net_gain"] for g in groups]
    ax.bar(x - 0.26, cg, 0.25, color=CAT[0], edgecolor="white", linewidth=0.8, label="Consumers")
    ax.bar(x, pg, 0.25, color=CAT[1], edgecolor="white", linewidth=0.8, label="Producers and networks")
    ax.bar(x + 0.26, kg, 0.25, color=CAT[2], edgecolor="white", linewidth=0.8, label="CO$_2$-cap rent (Thailand)")
    ax.scatter(x, ng, marker="D", s=22, color=INK, zorder=4, edgecolor="white", linewidth=0.6, label="Country (net)")
    ax.axhline(0, color=MUTED, lw=0.6)
    ax.set_xticks(x, [f"{lab}\n({v:+.2f})".replace("-", "$-$") for lab, v in zip(labels, ng)])
    ax.set_title(title, loc="left", fontsize=8)


def fig2_prices():
    """Average wholesale price by country and trade case, CAP world."""
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5), sharey=True)
    for k, y in enumerate(["2037", "2050"]):
        ax = axes[k]
        x = np.arange(len(CTY))
        for j, t in enumerate(["ISO", "BIL", "REG"]):
            v = acc(f"A_{t}_CAP_{y}").avg_price_EURMWh.values
            bars = ax.bar(x + (j - 1) * 0.27, v, 0.25, color=TRADE[t], edgecolor="white", linewidth=0.8, label=TRADE_LABEL[t])
            ax.bar_label(bars, fmt="%.0f", fontsize=6, color=INK, padding=1.2)
        ax.set_xticks(x, [NAME[c].replace("Pen. ", "Pen.\n") for c in CTY])
        ax.set_title(f"({'ab'[k]}) {y}", loc="left", fontsize=8)
        ax.set_ylim(0, 125)
    axes[0].set_ylabel("Average nodal price (EUR/MWh)")
    axes[1].legend(fontsize=6.5, loc="upper right")
    save(fig, "fig2_prices")


def fig3_gains(ch):
    """Gains from the corridor expansion (BIL to REG) by country, CAP world."""
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7), sharey=True)
    for k, y in enumerate(["2037", "2050"]):
        c = ch[ch.comparison == f"BIL-REG CAP {y}"].set_index("country")
        gain_bars(axes[k], c, CTY, [NAME[x].replace("Pen. ", "Pen.\n") for x in CTY], f"({'ab'[k]}) {y}")
    axes[0].set_ylabel("Gain (billion EUR per year)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=6.5, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.07))
    save(fig, "fig3_gains")


def fig4_contracts(ch):
    """Gains from must-take instead of price-based contract terms, Thailand and Lao PDR, CAP world."""
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7), sharey=True)
    groups = [(t, y) for y in ["2037", "2050"] for t in ["ISO", "BIL", "REG"]]
    for k, c in enumerate(["TH", "LA"]):
        sub = pd.DataFrame({f"{t} {y}": ch[(ch.comparison == f"MT-{t} CAP {y}")].set_index("country").loc[c]
                            for t, y in groups}).T
        gain_bars(axes[k], sub, list(sub.index), [f"{t}\n{y}" for t, y in groups], f"({'ab'[k]}) {NAME[c]}")
    axes[0].set_ylabel("Gain (billion EUR per year)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=6.5, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.07))
    save(fig, "fig4_contracts")


def text_numbers(ch):
    """Numbers quoted in the text, written to results/P5/text_numbers.txt."""
    out = []
    for k in COMP:
        c = ch[ch.comparison == k].set_index("country")
        out.append(f"[{k}] " + "; ".join(
            f"{x}: net {c.at[x, 'net_gain']:+.3f}, cons {c.at[x, 'consumer_gain']:+.3f}, prod {c.at[x, 'producer_gain']:+.3f}, "
            f"price {c.at[x, 'price_a']:.1f}->{c.at[x, 'price_b']:.1f}, dNX {c.at[x, 'd_net_export_TWh']:+.2f}, "
            f"gross {c.at[x, 'gross_gain']:+.3f}, corr {c.at[x, 'corridor_cost']:.3f}, "
            f"exp {c.at[x, 'net_gain_exporter_price']:+.3f}, imp {c.at[x, 'net_gain_importer_price']:+.3f}, dCO2 {c.at[x, 'd_CO2_Mt']:+.2f}, "
            f"carbon {c.at[x, 'carbon_gain']:+.3f}, co2p {c.at[x, 'co2_price_a']:.1f}->{c.at[x, 'co2_price_b']:.1f}"
            for x in CTY) + f" | REGION net {c.loc['SUM', 'net_gain']:+.3f} cons {c.loc['SUM', 'consumer_gain']:+.3f} "
                            f"prod {c.loc['SUM', 'producer_gain']:+.3f} carbon {c.loc['SUM', 'carbon_gain']:+.3f} corr {c.loc['SUM', 'corridor_cost']:.3f}")
    for r in sorted(set(D.index.get_level_values(0))):
        a = acc(r)
        out.append(f"<{r}> " + "; ".join(f"{x}: price {a.at[x, 'avg_price_EURMWh']:.1f}, cons {a.at[x, 'consumer']:.3f}, "
                                         f"CoS {a.at[x, 'cost_of_supply']:.3f}, rents {a.at[x, 'rents']:.3f}, NX {a.at[x, 'net_export_TWh']:.2f}, "
                                         f"contractNX {a.at[x, 'contract_export_TWh']:.2f}, trade {a.at[x, 'trade_receipts']:.3f}, "
                                         f"dem {a.at[x, 'demand_TWh']:.1f}, CO2 {a.at[x, 'CO2_Mt']:.2f}, co2p {a.at[x, 'co2_price_EURt']:.1f}, "
                                         f"crent {a.at[x, 'carbon_rent']:.3f}" for x in CTY))
    (RES / "text_numbers.txt").write_text("\n".join(out) + "\n")


def diagnostics():
    """Checks quoted in the text, from the solved networks: weight of scarcity hours in consumer payments, prices of
    Lao-Thai tie trade and its congestion rent, use of the tie expansion limits, Cambodian hydropower by weather year.
    Writes results/P5/diagnostics.txt."""
    import logging
    import warnings
    warnings.filterwarnings("ignore")
    logging.disable(logging.WARNING)
    import pypsa
    S = ROOT / "results/REG2037_M0/scenarios"
    out, SPIKE = [], 300.0  # EUR/MWh: hours above this are scarcity hours (peak capacity is paid in them)

    def load(r):
        folder = S if "_w20" not in r else ROOT / f"results/REG2037_w{r[-4:]}/scenarios"
        return pypsa.Network(folder / f"{r}.nc")

    def country(n):
        c = n.buses.country.copy()
        m = c.isna() | (c == "")
        c[m] = c.index[m].str[:2]
        return c

    def hourly(n):
        """Hourly demand (MW) and demand-weighted price per country."""
        c = country(n)
        L = n.loads_t.p_set
        lam = n.buses_t.marginal_price[n.loads.loc[L.columns, "bus"].values].set_axis(L.columns, axis=1)
        g = c[n.loads.loc[L.columns, "bus"]].values
        d = L.T.groupby(g).sum().T
        pay = (L * lam).T.groupby(g).sum().T
        return d, pay

    for y in ["2037", "2050"]:
        res = {}
        for t in ["BIL", "REG"]:
            n = load(f"A_{t}_CAP_{y}")
            w = n.snapshot_weightings.objective
            d, pay = hourly(n)
            price = pay / d
            res[t] = (d, pay, price, w)
            for c in CTY:
                spike = price[c] > SPIKE
                share = float((pay[c] * w)[spike].sum() / (pay[c] * w).sum())
                pe = float((pay[c] * w)[~spike].sum() / (d[c] * w)[~spike].sum())
                out.append(f"{t} CAP {y} {c}: hours>{SPIKE:.0f} {int(spike.sum())}, share of consumer payments in them "
                           f"{share:.3f}, average price without them {pe:.1f}, median hourly price {price[c].median():.1f}, "
                           f"max {price[c].max():.0f} EUR/MWh")
            # Lao-Thai ties: gross flow, price paid (mean of nodal prices), price gap, Thai half of the congestion rent
            c = country(n)
            lam = n.buses_t.marginal_price
            ties = n.links.index[n.links.carrier.isin(["cross-border AC", "DC"])
                                 & (c.reindex(n.links.bus0).values == "LA") & (c.reindex(n.links.bus1).values == "TH")]
            flow, paid, gap, rent = 0.0, 0.0, 0.0, 0.0
            for i in ties:
                p0 = n.links_t.p0[i]
                la, th = lam[n.links.at[i, "bus0"]], lam[n.links.at[i, "bus1"]]
                fw = p0.clip(lower=0) * w
                flow += float(fw.sum())
                paid += float((fw * (la + th) / 2).sum())
                gap += float((fw * (th - la)).sum())
                rent += float((p0 * (th - la) / 2 * w).sum())
            out.append(f"{t} CAP {y} LA->TH ties: gross flow {flow / 1e6:.2f} TWh, price paid {paid / flow:.1f}, "
                       f"price gap {gap / flow:.1f} EUR/MWh, Thai half of congestion rent {rent / 1e9:.3f} bn EUR")
            if t == "REG":
                ext = n.links[n.links.p_nom_extendable & n.links.carrier.isin(["cross-border AC", "DC"])]
                out.append(f"REG CAP {y} tie expansion: " + "; ".join(
                    f"{i} {c.get(ext.at[i, 'bus0'])}-{c.get(ext.at[i, 'bus1'])} {ext.at[i, 'p_nom_opt']:.0f}/{ext.at[i, 'p_nom_max']:.0f} MW"
                    for i in ext.index))
        (dB, pB, prB, w), (dR, pR, prR, _) = res["BIL"], res["REG"]
        for c in CTY:
            spike = (prB[c] > SPIKE) | (prR[c] > SPIKE)
            gain = (pB[c] - pR[c]) * w
            out.append(f"BIL->REG CAP {y} {c}: consumer gain {float(gain.sum()) / 1e9:.3f} bn EUR, of which in "
                       f"{int(spike.sum())} scarcity hours {float(gain[spike].sum()) / 1e9:.3f}; average price without "
                       f"them {float((pB[c] * w)[~spike].sum() / (dB[c] * w)[~spike].sum()):.1f} -> "
                       f"{float((pR[c] * w)[~spike].sum() / (dR[c] * w)[~spike].sum()):.1f} EUR/MWh")
    for r in ["A_ISO_CAP_2037", "C_ISO_CAP_2037_w2020", "C_ISO_CAP_2037_w2025"]:
        n = load(r)
        c = country(n)
        su = n.storage_units[n.storage_units.carrier == "hydro"]
        h = n.storage_units_t.p_dispatch[su.index].mul(n.snapshot_weightings.generators, axis=0).sum().groupby(
            c.reindex(su.bus).values).sum() / 1e6
        ror = n.generators[n.generators.carrier == "ror"]
        hr = n.generators_t.p[ror.index].mul(n.snapshot_weightings.generators, axis=0).sum().groupby(
            c.reindex(ror.bus).values).sum() / 1e6
        out.append(f"{r} hydropower TWh: " + ", ".join(f"{k} {h.get(k, 0) + hr.get(k, 0):.1f}" for k in CTY))
    (RES / "diagnostics.txt").write_text("\n".join(out) + "\n")
    print("\n".join(out))


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    ch = all_changes()
    tab_accounts()
    tab_allocation()
    tab_robust(ch)
    text_numbers(ch)
    fig1_map()
    fig2_prices()
    fig3_gains(ch)
    fig4_contracts(ch)
    diagnostics()


if __name__ == "__main__":
    main()
