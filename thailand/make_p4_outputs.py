"""
P4 (operational security) figures and tables, from results/P4 (thailand/p4_metrics.py, thailand/p4_numbers.py) and the
solved networks; no hand-edited numbers.

Usage (from the model root, pypsa-earth environment):
    PAPER_DIR=<P4 paper folder> python thailand/make_p4_outputs.py
Writes figures/fig1_metrics.pdf, fig2_cost.pdf, fig3_snsp_limit.pdf, fig4_week.pdf and tables/tab_metrics.tex,
tables/tab_results.tex.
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
from solve_regional import P4_C  # noqa: E402

PAPER = Path(os.environ.get("PAPER_DIR", ROOT / "paper_outputs_P4"))
mfr.FIG = PAPER / "figures"
RES = ROOT / "results/REG2037_M0/scenarios"
P4 = ROOT / "results/P4"
S = pd.read_csv(P4 / "p4_summary.csv", index_col=0)
M = pd.read_csv(P4 / "metrics.csv", index_col=0)
VAR_LABEL = {"I": "Inertia\n(I)", "R": "Reserve\n(R)", "S": "SNSP\n75%\n(S)", "RSI": "R + S\n+ I", "RSIG": "R + S\n+ I, grid-\nforming",
             "I-nohydro": "I, no\nhydro\ninertia"}
LOCAL = pd.Timedelta(hours=7)
# figures are printed at the EPSR text width (about 6 in), so they are drawn at that width with 7.5-8 pt text
plt.rcParams.update({"font.size": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5})


def hourly(name):
    return pd.read_csv(P4 / f"hourly_{name}.csv", index_col=0, parse_dates=True)


def fig1_metrics():
    """Duration curves of SNSP and of the inertia lower bound, Thai synchronous area, planned and least-cost (REG)."""
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.7))
    cases = [("A_REG_PLAN_2037", "Planned 2037", mfr.CAT[0], "--"), ("A_REG_CAP_2037", "Least-cost 2037", mfr.CAT[0], "-"),
             ("A_REG_PLAN_2050", "Planned 2050", mfr.CAT[1], "--"), ("A_REG_CAP_2050", "Least-cost 2050", mfr.CAT[1], "-")]
    for name, lab, col, ls in cases:
        h = hourly(name)
        x = np.arange(len(h)) / len(h) * 100
        axes[0].plot(x, np.sort(h.snsp.values)[::-1] * 100, color=col, ls=ls, lw=1.2, label=lab)
        axes[1].plot(x, np.sort(h.inertia_GWs.values)[::-1], color=col, ls=ls, lw=1.2, label=lab)
    axes[0].axhline(75, color=mfr.INK, lw=0.7, ls=":")
    axes[0].text(98, 77, "EirGrid limit 75%", ha="right", va="bottom", fontsize=7, color=mfr.INK, bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.5), zorder=5)
    axes[1].axhline(25 * P4_C / 1e3, color=mfr.INK, lw=0.7, ls=":")
    axes[1].text(98, 25 * P4_C / 1e3 + 4, f"Minimum {25 * P4_C / 1e3:.1f} GWs", ha="right", va="bottom", fontsize=7, color=mfr.INK, bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.5), zorder=5)
    axes[0].set_ylabel("SNSP (%)"), axes[1].set_ylabel("Inertia, lower bound (GWs)")
    axes[0].set_title("(a) Non-synchronous penetration", loc="left", fontsize=8)
    axes[1].set_title("(b) Inertia of dispatched synchronous plants", loc="left", fontsize=8)
    for ax in axes:
        ax.set_xlabel("Share of hours (%)"), ax.set_xlim(0, 100)
    axes[1].set_ylim(bottom=0)
    axes[0].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    mfr.save(fig, "fig1_metrics")


def fig2_cost():
    """Change in regional system cost by constraint, 2037 and 2050, ISO and REG."""
    vs = ["I", "I-nohydro", "R", "S", "RSI", "RSIG"]
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 3.0), sharey=False)
    for ax, y in zip(axes, [2037, 2050]):
        x = np.arange(len(vs))
        for k, t in enumerate(["ISO", "REG"]):
            vals = [S.loc[f"P4_{t}_CAP_{y}_{v}", "d_cost_bnEUR"] for v in vs]
            ax.bar(x + (k - 0.5) * 0.38, vals, 0.36, color=mfr.TRADE[t], label=mfr.TRADE_LABEL[t])
        ax.set_xticks(x, [VAR_LABEL[v] for v in vs], fontsize=6.8)
        ax.set_title(f"({'ab'[[2037, 2050].index(y)]}) {y}", loc="left", fontsize=8)
        ax.axhline(0, color=mfr.MUTED, lw=0.6)
    axes[0].set_ylabel("Change in system cost (bn EUR/yr)")
    axes[0].legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    mfr.save(fig, "fig2_cost")


def fig3_snsp_limit():
    """Cost and curtailment against the SNSP limit (REG), with grid-forming batteries at 75%."""
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.8))
    lim = [65, 75, 85, 100]
    for y, col in [(2037, mfr.CAT[0]), (2050, mfr.CAT[1])]:
        names = [f"P4_REG_CAP_{y}_S65", f"P4_REG_CAP_{y}_S", f"P4_REG_CAP_{y}_S85", f"A_REG_CAP_{y}"]
        axes[0].plot(lim, [S.loc[n, "d_cost_bnEUR"] for n in names], marker="o", ms=3.5, color=col, lw=1.2, label=f"{y}")
        axes[1].plot(lim, [S.loc[n, "TH_VRE_curt_pct"] for n in names], marker="o", ms=3.5, color=col, lw=1.2, label=f"{y}")
        g = f"P4_REG_CAP_{y}_RSIG"
        axes[0].plot([75], [S.loc[g, "d_cost_bnEUR"]], marker="D", ms=5, color=col, ls="none", markerfacecolor="white",
                     label=f"{y}, R + S + I with grid-forming batteries")
        axes[1].plot([75], [S.loc[g, "TH_VRE_curt_pct"]], marker="D", ms=5, color=col, ls="none", markerfacecolor="white")
    axes[0].set_ylabel("Change in system cost (bn EUR/yr)"), axes[1].set_ylabel("Thai solar and wind curtailment (%)")
    axes[0].set_title("(a) Cost of the SNSP limit (REG)", loc="left", fontsize=8)
    axes[1].set_title("(b) Curtailment", loc="left", fontsize=8)
    for ax in axes:
        ax.set_xticks(lim, ["65%", "75%", "85%", "none"]), ax.set_xlabel("SNSP limit")
    axes[0].legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    mfr.save(fig, "fig3_snsp_limit")


def fig4_week():
    """Thai dispatch in the week with the largest curtailment under the SNSP limit, REG 2050: without and with the limit."""
    n0, n1 = pypsa.Network(RES / "A_REG_CAP_2050.nc"), pypsa.Network(RES / "P4_REG_CAP_2050_S.nc")
    g = n1.generators
    vre = g.index[g.bus.str.startswith("TH") & g.carrier.isin(["solar", "onwind"])]
    curt = ((n1.get_switchable_as_dense("Generator", "p_max_pu")[vre] * g.p_nom_opt[vre]) - n1.generators_t.p[vre]).sum(axis=1)
    end = curt.rolling(168).sum().idxmax()
    start = ((end - pd.Timedelta(hours=167)) + LOCAL).normalize() - LOCAL
    week = slice(start, start + pd.Timedelta(hours=167))
    fig, axes = plt.subplots(2, 1, figsize=(6.0, 4.8), sharex=True, sharey=True)
    for ax, (n, title) in zip(axes, [(n0, "(a) Least-cost 2050, no security constraints"), (n1, "(b) With SNSP limit of 75%")]):
        sup, load = mfr.thai_dispatch(n)
        gg = n.generators
        v = gg.index[gg.bus.str.startswith("TH") & gg.carrier.isin(["solar", "onwind"])]
        c = ((n.get_switchable_as_dense("Generator", "p_max_pu")[v] * gg.p_nom_opt[v]) - n.generators_t.p[v]).sum(axis=1) / 1e3
        sup, load, c = sup.loc[week], load.loc[week], c.loc[week]
        hrs = (sup.index - sup.index[0]).total_seconds() / 3600
        ax.stackplot(hrs, sup.T.values, colors=mfr.P1_COLORS, labels=sup.columns, linewidth=0)
        ax.stackplot(hrs, c.values, baseline="zero", colors=["none"], linewidth=0)
        ax.fill_between(hrs, sup.sum(axis=1).values, sup.sum(axis=1).values + c.values, facecolor="none", hatch="////",
                        edgecolor=mfr.MUTED, linewidth=0, label="Curtailed solar and wind")
        ax.plot(hrs, load.values, color=mfr.INK, lw=1.0, label="Load incl. battery charging and exports")
        ax.set_title(title, loc="left", fontsize=8), ax.set_ylabel("GW")
    days = pd.date_range(start + LOCAL, periods=8, freq="D")
    axes[1].set_xticks(np.arange(8) * 24, [d.strftime("%d %b") for d in days])
    axes[1].set_xlim(0, 167)
    axes[1].set_xlabel("Local time (UTC+7), ticks at midnight")
    h, lab = axes[1].get_legend_handles_labels()
    fig.legend(h[::-1], lab[::-1], loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0), fontsize=7.5, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    mfr.save(fig, "fig4_week")
    print(f"fig4 week from {(start + LOCAL).date()} (local)")


def tables():
    (PAPER / "tables").mkdir(parents=True, exist_ok=True)
    lines = []
    for y in ["2037", "2050"]:
        for w, wl in [("PLAN", "Planned"), ("CAP", "Least-cost")]:
            cells = []
            for t in ["ISO", "REG"]:
                r = M.loc[f"A_{t}_{w}_{y}"]
                cells += [f"{int(r.h_snsp_gt_75):,}", f"{100 * r.snsp_mean:.0f}", f"{r.inertia_min_GWs:.1f}", f"{r.inertia_p5_GWs:.1f}"]
            lines.append(f"{y} & {wl} & " + " & ".join(cells) + r" \\")
    (PAPER / "tables/tab_metrics.tex").write_text("\n".join(lines) + "\n")
    lines = []
    for y in ["2037", "2050"]:
        for t in ["ISO", "REG"]:
            for v in ["base", "I", "I-nohydro", "R", "S", "RSI", "RSIG"] + (["S65", "S85", "RSI-thai", "RSI-C1225", "RSI-Rhigh"] if t == "REG" else []):
                name = f"A_{t}_CAP_{y}" if v == "base" else f"P4_{t}_CAP_{y}_{v}"
                r = S.loc[name]
                lab = "none" if v == "base" else v
                dc = r.d_cost_bnEUR if abs(r.d_cost_bnEUR) >= 0.005 else 0.0  # solver tolerance: no "-0.00"
                dp = r.d_cost_pct if abs(r.d_cost_pct) >= 0.05 else 0.0
                lines.append(f"{y} & {t} & {lab} & {dc:+.2f} & {dp:+.1f} & {r.TH_gas_TWh:.1f} & {r.TH_CO2_Mt:.1f} &"
                             f" {r.TH_solar_GW:.1f} & {r.TH_battery_GWh:.0f} & {r.TH_VRE_curt_pct:.1f} \\\\")
            lines.append(r"\addlinespace")
    (PAPER / "tables/tab_results.tex").write_text("\n".join(lines[:-1]) + "\n")
    print("wrote tables")


if __name__ == "__main__":
    fig1_metrics()
    fig2_cost()
    fig3_snsp_limit()
    fig4_week()
    tables()
