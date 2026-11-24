"""
C1 (drought-year adequacy) figures and table, from results/C1/c1_summary.csv (thailand/c1_numbers.py) and the solved
networks of blocks C and E (thailand/solve_regional.py); no hand-edited numbers.

Usage (from the model root, pypsa-earth environment):
    PAPER_DIR=<C1 paper folder> python thailand/make_c1_outputs.py
Writes figures/fig1_adequacy.pdf, fig2_critical_week.pdf, fig3_capacity.pdf, fig4_reservoirs.pdf and tables/tab_results.tex, tab_years.tex
(weather-year characteristics from P3: results/P3/hydro_ratios.csv and B_events.csv).
"""

import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pypsa

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "thailand"))
import make_figures_regional as mfr  # noqa: E402  (style, colours, Thai dispatch)

PAPER = Path(os.environ.get("PAPER_DIR", ROOT / "paper_outputs_C1"))
mfr.FIG = PAPER / "figures"
S = pd.read_csv(ROOT / "results/C1/c1_summary.csv", index_col=0)
YEARS = [2022, 2020, 2025, 2016, 2024]
YEAR_LABEL = {2022: "2022\n(design)", 2020: "2020\n(dry)", 2025: "2025\n(wet)", 2016: "2016\n(driest\nhydro)",
              2024: "2024\n(longest\ndrought)"}
LOCAL = pd.Timedelta(hours=7)
# figures are printed at full text width (about 7 in), so text is drawn at 7.5-8 pt (template: 8 pt labels)
plt.rcParams.update({"font.size": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5})


def row(block, t, y):
    name = f"A_{t}_CAP_2037" if (block == "C" and y == 2022) else f"{block}_{t}_CAP_2037_w{y}"
    return S.loc[name]


def net(name):
    return pypsa.Network(next(ROOT.glob(f"results/*/scenarios/{name}.nc")))


def shed_by_country(name):
    n = net(name)
    w = n.snapshot_weightings.generators
    p = n.generators_t.p.filter(like="load shedding")
    return p.mul(w, axis=0).sum().groupby(p.columns.str[:2]).sum() / 1e3  # GWh


def fig1_adequacy():
    """(a) unserved demand of the 2022 design operated in each year; (b) cost change vs the 2022 design."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9))
    x = np.arange(len(YEARS))
    wdt = 0.38
    for k, t in enumerate(["ISO", "REG"]):
        sh = [shed_by_country(f"E_{t}_CAP_2037_w{y}") if y != 2022 else pd.Series(dtype=float) for y in YEARS]
        th = np.array([s.get("TH", 0.0) for s in sh])
        other = np.array([s.sum() - s.get("TH", 0.0) for s in sh])
        xs = x + (k - 0.5) * wdt
        axes[0].bar(xs, th, wdt * 0.95, color=mfr.TRADE[t], label=f"{t}: Thailand")
        axes[0].bar(xs, other, wdt * 0.95, bottom=th, color=mfr.TRADE[t], alpha=0.45, hatch="////", edgecolor="white",
                    linewidth=0, label=f"{t}: neighbours")
        a0 = row("C", t, 2022).cost_bnEUR
        stress = [row("E", t, y).cost_bnEUR - a0 for y in YEARS]
        redesign = [row("C", t, y).cost_bnEUR - a0 for y in YEARS]
        axes[1].plot(x, stress, marker="o", ms=3.5, lw=1.2, color=mfr.TRADE[t], label=f"{t}: 2022 design operated")
        axes[1].plot(x, redesign, marker="s", ms=3.5, lw=1.2, ls="--", color=mfr.TRADE[t], label=f"{t}: designed for the year")
    axes[0].set_yscale("symlog", linthresh=1)
    axes[0].set_ylabel("Unserved demand (GWh)")
    axes[0].set_title("(a) Unserved demand, 2022 design", loc="left", fontsize=8)
    axes[1].axhline(0, color=mfr.MUTED, lw=0.6)
    axes[1].set_ylabel("Change in system cost (bn EUR/yr)")
    axes[1].set_title("(b) Cost excluding lost load, vs 2022", loc="left", fontsize=8)
    for ax in axes:
        ax.set_xticks(x, [YEAR_LABEL[y] for y in YEARS], fontsize=7.5)
    axes[0].set_ylim(0, 3e5)  # room above the bars for the legend
    axes[0].legend(fontsize=7, loc="upper left", ncol=2, columnspacing=0.8, handlelength=1.4)
    axes[1].set_ylim(top=1.5)
    axes[1].legend(fontsize=7, loc="upper left", ncol=2, columnspacing=0.8, handlelength=1.8)
    fig.tight_layout()
    mfr.save(fig, "fig1_adequacy")


def critical_week(n, days=7):
    """Seven-day window with the largest Thai unserved demand (UTC start)."""
    p = n.generators_t.p.filter(like="load shedding")
    th = p.loc[:, p.columns.str.startswith("TH")].sum(axis=1)
    roll = th.rolling(days * 24).sum()
    end = roll.idxmax()
    return end - pd.Timedelta(hours=days * 24 - 1)


def fig2_critical_week():
    """Thai dispatch in the week with the largest unserved demand: 2022 design (REG) in 2025 and (ISO) in 2024."""
    cases = [("E_REG_CAP_2037_w2025", "(a) REG, 2022 design operated in 2025"),
             ("E_ISO_CAP_2037_w2024", "(b) ISO, 2022 design operated in 2024")]
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 4.3), sharey=True)
    cols = mfr.P1_COLORS
    for ax, (name, title) in zip(axes, cases):
        n = net(name)
        start = critical_week(n)
        # start the window at local midnight
        start = (start + LOCAL).normalize() - LOCAL
        week = slice(start, start + pd.Timedelta(hours=167))
        sup, load = mfr.thai_dispatch(n)
        p = n.generators_t.p.filter(like="load shedding")
        uns = (p.loc[:, p.columns.str.startswith("TH")].sum(axis=1) / 1e3).loc[week]
        sup, load = sup.loc[week], load.loc[week]
        hrs = (sup.index - sup.index[0]).total_seconds() / 3600
        ax.stackplot(hrs, sup.T.values, colors=cols[:sup.shape[1]], labels=sup.columns, linewidth=0)
        top = sup.sum(axis=1).values
        ax.fill_between(hrs, top, top + uns.values, facecolor="white", edgecolor="#d6001c", hatch="xxxx", lw=0.6, label="Unserved demand")
        ax.plot(hrs, load.values, color=mfr.INK, lw=1.0, label="Load incl. battery charging and exports")
        ax.set_title(title, loc="left", fontsize=8)
        ax.set_ylabel("GW")
        days = pd.date_range(start + LOCAL, periods=8, freq="D")
        ax.set_xticks(np.arange(8) * 24, [d.strftime("%d %b") for d in days])
        ax.set_xlim(0, hrs[-1])
        print(f"{name}: critical week from {(start + LOCAL).date()} (local); unserved {uns.sum():.1f} GWh")
    axes[1].set_xlabel("Local time (UTC+7), ticks at midnight")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=5, fontsize=7.5, bbox_to_anchor=(0.5, 0.0), columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    mfr.save(fig, "fig2_critical_week")


def tab_results():
    lines = []
    for y in YEARS[1:]:
        cells = []
        for t in ["ISO", "REG"]:
            e, c = row("E", t, y), row("C", t, y)
            sh = shed_by_country(f"E_{t}_CAP_2037_w{y}")
            a0 = row("C", t, 2022).cost_bnEUR
            cells += [f"{sh.get('TH', 0):.1f}", f"{sh.sum() - sh.get('TH', 0):.1f}", f"{e.shed_peak_GW:.2f}",
                      f"${e.cost_bnEUR - a0:+.2f}$", f"${c.cost_bnEUR - a0:+.2f}$"]  # math mode: true minus sign
        lines.append(f"{y} & " + " & ".join(cells) + r" \\")
    PAPER.joinpath("tables").mkdir(parents=True, exist_ok=True)
    (PAPER / "tables/tab_results.tex").write_text("\n".join(lines) + "\n")
    print("wrote tables/tab_results.tex")


def fig3_capacity():
    """Change of selected capacities when the system is designed for the weather year (C) instead of 2022 (A)."""
    items = [("Thai onshore wind (GW)", lambda n: gen(n, "TH", "onwind")), ("Thai OCGT (GW)", lambda n: gen(n, "TH", "OCGT")),
             ("Thai batteries (10 GWh)", lambda n: bat(n, "TH") / 10), ("Malaysian batteries (10 GWh)", lambda n: bat(n, "MY") / 10),
             ("Lao PDR-Cambodia corridor (GW)", corridor)]
    yrs = YEARS[1:]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=True)
    for ax, t in zip(axes, ["ISO", "REG"]):
        a = net(f"A_{t}_CAP_2037")
        base = [f(a) for _, f in items]
        x = np.arange(len(items))
        w = 0.8 / len(yrs)
        for k, y in enumerate(yrs):
            c = net(f"C_{t}_CAP_2037_w{y}")
            d = [f(c) - b for (_, f), b in zip(items, base)]
            ax.bar(x + (k - (len(yrs) - 1) / 2) * w, d, w * 0.92, color=YEAR_COLOR[y], label=YEAR_LABEL[y].replace("\n", " "))
        ax.axhline(0, color=mfr.MUTED, lw=0.6)
        ax.set_xticks(x, [lab for lab, _ in items], rotation=25, ha="right", fontsize=7.5)
        ax.set_title(f"({'ab'[['ISO', 'REG'].index(t)]}) {mfr.TRADE_LABEL[t]}", loc="left", fontsize=8)
    axes[0].set_ylabel("Change vs 2022 design")
    axes[1].legend(fontsize=7.5, loc="upper right")
    fig.tight_layout()
    mfr.save(fig, "fig3_capacity")


YEAR_COLOR = {2020: "#2a78d6", 2025: "#1baf7a", 2016: "#eb6834", 2024: "#6250d6"}


def gen(n, c, carrier):
    g = n.generators
    return g.p_nom_opt[g.bus.str.startswith(c) & (g.carrier == carrier)].sum() / 1e3


def bat(n, c):
    st = n.stores[(n.stores.carrier == "battery") & n.stores.bus.str.startswith(c)]
    return st.e_nom_opt.sum() / 1e3


def corridor(n):
    lk = n.links
    i = lk.index[lk.index.str.endswith("expansion") & (lk.bus0.str[:2] == "KH") & (lk.bus1.str[:2] == "LA")]
    return (lk.p_nom_opt[i].sum() + lk.p_nom[i.str.replace(" expansion", "")].sum() if len(i) else 0.0) / 1e3


def tab_years():
    """Hydropower yield relative to 2022 and solar-wind droughts (P3, least-cost fleet, 10th percentile) by year."""
    hr = pd.read_csv(ROOT / "results/P3/hydro_ratios.csv", index_col=0)
    ev = pd.read_csv(ROOT / "results/P3/B_events.csv", parse_dates=["start"])
    lines = []
    for y in YEARS:
        cells = [f"{hr.at[y, c]:.2f}" for c in ["TH", "LA", "KH", "MY"]]
        for c in ["TH", "Region"]:
            x = ev[(ev.fleet == "LC-CAP") & (ev.resource == "vre") & (ev["quantile"] == 0.1) & (ev.country == c)]
            days = pd.DatetimeIndex([d for _, r in x.iterrows() for d in pd.date_range(r.start, periods=r.days, freq="D")])
            xx = x[x.start.dt.year == y]
            cells += [f"{(days.year == y).sum()}", f"{int(xx.days.max()) if len(xx) else 0}"]
        lines.append(f"{y} & " + " & ".join(cells) + r" \\")
    (PAPER / "tables/tab_years.tex").write_text("\n".join(lines) + "\n")
    print("wrote tables/tab_years.tex")


def fig4_reservoirs():
    """Monthly mean filling of the contracted Lao reservoirs (share of their energy capacity), 2022 design operated
    in each year (REG), and Thai unserved demand by month."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
    for y in YEARS:
        name = "A_REG_CAP_2037" if y == 2022 else f"E_REG_CAP_2037_w{y}"
        n = net(name)
        ipp = n.links[n.links.carrier == "Lao IPP export"]
        su = n.storage_units[n.storage_units.bus.isin(ipp.bus0)]
        soc = n.storage_units_t.state_of_charge[su.index].sum(axis=1) / (su.p_nom * su.max_hours).sum()
        soc.index = soc.index + LOCAL
        m = soc.groupby(soc.index.month).mean() * 100
        print(f"  {name}: Lao reservoirs monthly mean filling, max {m.max():.0f}% ({m.idxmax()}), min {m.min():.0f}% ({m.idxmin()})")
        col = YEAR_COLOR.get(y, mfr.INK)
        axes[0].plot(m.index, m.values, marker="o", ms=2.5, lw=1.2, color=col, label=YEAR_LABEL[y].replace("\n", " "))
        if y != 2022:
            name_i = f"E_ISO_CAP_2037_w{y}"
            p = net(name_i).generators_t.p.filter(like="load shedding")
            th = p.loc[:, p.columns.str.startswith("TH")].sum(axis=1)
            th.index = th.index + LOCAL
            mm = th.groupby(th.index.month).sum() / 1e3
            print(f"  {name_i}: Thai unserved by month (GWh) {mm[mm > 0.05].round(1).to_dict()}")
            axes[1].plot(mm.index, mm.reindex(range(1, 13), fill_value=0).values, marker="o", ms=2.5, lw=1.2, color=col,
                         label=YEAR_LABEL[y].replace("\n", " "))
    axes[0].set_ylabel("Filling of Lao reservoirs (%)"), axes[1].set_ylabel("Thai unserved demand (GWh)")
    axes[0].set_title("(a) Contracted Lao reservoirs, REG", loc="left", fontsize=8)
    axes[1].set_title("(b) Thai unserved demand, ISO", loc="left", fontsize=8)
    for ax in axes:
        ax.set_xticks(range(1, 13), list("JFMAMJJASOND")), ax.axvspan(3.5, 5.5, color=mfr.GRID, alpha=0.6, lw=0)
    axes[0].set_ylim(0, 128), axes[0].set_yticks([0, 25, 50, 75, 100])  # legend above the curves
    axes[0].legend(fontsize=7, loc="upper center", ncol=3, columnspacing=0.8, handlelength=1.5)
    fig.tight_layout()
    mfr.save(fig, "fig4_reservoirs")


if __name__ == "__main__":
    fig1_adequacy()
    fig2_critical_week()
    tab_results()
    fig3_capacity()
    tab_years()
    fig4_reservoirs()
