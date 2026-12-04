"""
P3 tables and figures from the series and analysis files of thailand/p3_extract.py and thailand/p3_analyze.py
(no hand-typed numbers). Fleet for the drought and complementarity results: LC-CAP (REG-CAP 2037); both fleets in
the flexibility results.

Usage (from the model root, pypsa-earth environment):
    PAPER_DIR=../PhD_Research_Work/PhD/papers/P3_Energy_Droughts python thailand/make_p3_outputs.py
Writes $PAPER_DIR/tables/tab_*.tex and $PAPER_DIR/figures/fig*.pdf (with PNG previews).
"""

import os
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results/P3"
PAPER = Path(os.environ.get("PAPER_DIR", ROOT / "paper_outputs_P3"))
(PAPER / "tables").mkdir(parents=True, exist_ok=True)
(PAPER / "figures").mkdir(parents=True, exist_ok=True)

COUNTRIES = ["TH", "LA", "KH", "MY"]
NAME = {"TH": "Thailand", "LA": "Lao PDR", "KH": "Cambodia", "MY": "Pen. Malaysia", "Region": "Region (pooled)"}
CAT = {"TH": "#2a78d6", "LA": "#eb6834", "KH": "#1baf7a", "MY": "#eda100"}  # categorical slots 1-4 (validated)
POOL = "#6250d6"  # slot 7, used only next to slot 1 (Thailand) with a different line style
BLUES = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
DIVERGING = ["#a82a29", "#e34948", "#f2a3a2", "#f0efec", "#86b6ef", "#2a78d6", "#104281"]  # red <- gray -> blue
INK, MUTED, GRID, LAND = "#0b0b0b", "#52514e", "#e4e3df", "#f1f0ec"
FLEET = "LC-CAP"
FLEET_NAME = {"PDP": "Planned", "LC-CAP": "Least-cost"}  # labels used in the paper
Q = 0.10
LOCAL = pd.Timedelta(hours=7)
plt.rcParams.update({"pdf.fonttype": 42, "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
                     "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
                     "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
                     "legend.frameon": False})


def years():
    return sorted(int(f.stem[-4:]) for f in RES.glob("series_*.nc"))


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(PAPER / f"figures/{name}.{ext}", bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("wrote", name)


def write(name, lines):
    (PAPER / f"tables/{name}.tex").write_text("\n".join(lines) + "\n")
    print("wrote", name)


def minus(x, fmt):
    return f"{x:{fmt}}".replace("-", "$-$")


# ---------------------------------------------------------------- tables
def tab_data():
    y = years()
    rows = [
        ("Weather years", f"{y[0]}--{y[-1]} ({len(y)} years), ERA5 reanalysis at 0.3$^\\circ$, hourly"),
        ("Region", "Thailand (6 nodes), Lao PDR (3), Cambodia (2), Peninsular Malaysia (2), as in the regional model"),
        ("Solar PV", "atlite, crystalline silicon modules at latitude-optimal tilt; calibrated to 2022 (factor 1.09)"),
        ("Onshore wind", "atlite, NREL 2020 ATB 4~MW turbine; factor 2.08; hourly availability capped at 1"),
        ("Hydropower", "ERA5 runoff per plant; annual amount from observed yield per GW relative to 2022"),
        ("Demand", "2037 demand of the regional model (hourly shape of 2022), re-dated to each weather year"),
        ("Fleets", "solar and wind per node of the planned and the least-cost 2037 systems of the regional model"),
        ("Drought index", "daily available solar and wind of the fleet divided by daily demand (local time)"),
        ("Drought", f"windows of $d$ = 1--14 days whose mean is below the {int(Q * 100)}th percentile of all days; overlapping or adjacent windows form one event"),
        ("Flexibility needs", "residual load after solar, wind and hydropower (monthly inflow spread over the month)"),
    ]
    lines = [r"\begin{tabular}{@{}l>{\raggedright\arraybackslash}p{11.2cm}@{}}", r"\toprule", r"Item & Setting \\", r"\midrule"]
    lines += [f"{a} & {b} \\\\" for a, b in rows]
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_data", lines)


def tab_droughts():
    ev = pd.read_csv(RES / "B_events.csv", parse_dates=["start"])
    ev = ev[(ev.fleet == FLEET) & (ev.resource == "vre") & (ev["quantile"] == Q)]
    cols = COUNTRIES + ["Region"]
    lines = [r"\begin{tabular}{@{}l" + "rr" * len(cols) + "@{}}", r"\toprule",
             " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{NAME[c]}}}" for c in cols) + r" \\",
             "".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(cols))),
             "Year" + " & days & max" * len(cols) + r" \\", r"\midrule"]
    # days: calendar days of the year inside drought events (events spanning New Year count in both years), as in the
    # text (thailand/text_numbers_p3.py); max: longest event starting in the year
    def days_in(e):
        return pd.DatetimeIndex([d for _, r in e.iterrows() for d in pd.date_range(r.start, periods=r.days, freq="D")])
    for y in years():
        cells = []
        for c in cols:
            e_all = ev[ev.country == c]
            e = e_all[e_all.start.dt.year == y]
            cells += [f"{(days_in(e_all).year == y).sum()}", f"{int(e.days.max()) if len(e) else 0}"]
        lines.append(f"{y} & " + " & ".join(cells) + r" \\")
    cells = []
    for c in cols:
        e = ev[ev.country == c]
        cells += [f"{e.days.sum() / len(years()):.0f}", f"{int(e.days.max())}"]
    lines += [r"\midrule", "Mean / longest & " + " & ".join(cells) + r" \\", r"\bottomrule", r"\end{tabular}"]
    write("tab_droughts", lines)


def tab_complementarity():
    corr = pd.read_csv(RES / "C_correlation.csv", index_col=[0, 1])
    corr = corr[corr.fleet == FLEET].drop(columns="fleet")
    co = pd.read_csv(RES / "C_coincidence.csv").query("fleet == @FLEET").set_index("country")
    lines = [r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule", r" & & " + " & ".join(NAME[c] for c in COUNTRIES) + r" & Region \\", r"\midrule"]
    for res, lab in [("solar", "Solar"), ("onwind", "Wind"), ("vre", "Solar and wind (fleet)")]:
        m = corr.loc[res]
        for i, c in enumerate(COUNTRIES):
            first = lab if i == 0 else ""
            cells = [minus(m.at[c, o], ".2f") if j > i else ("" if j < i else "1") for j, o in enumerate(COUNTRIES)]
            lines.append(f"{first} & {NAME[c]} & " + " & ".join(cells) + r" & \\")
        lines.append(r"\midrule")
    lines.append(r"\multicolumn{7}{@{}l}{\textit{Share of the drought days of the row that are also drought days of the column}} \\")
    for c in COUNTRIES + ["Region"]:
        lines.append(f" & {NAME[c]} & " + " & ".join(f"{co.at[c, f'share_also_{o}']:.2f}" for o in COUNTRIES + ["Region"]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_complementarity", lines)


def tab_flexibility():
    d = pd.read_csv(RES / "D_flexibility.csv")
    keys = [("peak_GW", "Peak residual load (GW)", ".1f"), ("ramp1h_GW", "Largest 1-hour ramp (GW)", ".1f"),
            ("ramp3h_GW", "Largest 3-hour ramp (GW)", ".1f"), ("deficit_7d_TWh", "Largest 7-day deficit above mean (TWh)", ".2f"),
            ("deficit_14d_TWh", "Largest 14-day deficit above mean (TWh)", ".2f"),
            ("storage_daily_GWh", "Storage to flatten each day (GWh)", ".0f"), ("storage_annual_TWh", "Storage to flatten the year (TWh)", ".1f")]
    combos = [(f, s) for f in ["PDP", "LC-CAP"] for s in ["TH", "SUM", "Region"]]
    lines = [r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{3.3cm}rrrrrr@{}}", r"\toprule",
             r" & \multicolumn{3}{c}{Planned fleet} & \multicolumn{3}{c}{Least-cost fleet} \\", r"\cmidrule(lr){2-4}\cmidrule(l){5-7}",
             r" & Thailand & Sum$^a$ & Region & Thailand & Sum$^a$ & Region \\", r"\midrule"]
    for k, lab, fmt in keys:
        cells = []
        for f, s in combos:
            if s == "SUM":  # sum of the four national values, year by year (mean over the years)
                x = d[(d.fleet == f) & d.scope.isin(COUNTRIES)].groupby("year")[k].sum()
                cells.append(f"{x.mean():{fmt}}")
                continue
            x = d[(d.fleet == f) & (d.scope == s)][k]
            cells.append(f"{x.mean():{fmt}} ({x.min():{fmt}}--{x.max():{fmt}})")
        lines.append(f"{lab} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_flexibility", lines)


def tab_robustness():
    """Drought statistics under the alternative index and definition (thailand/p3_robustness.py), main fleet and percentile."""
    a = pd.read_csv(RES / "R_a_timing_summary.csv").query("fleet == @FLEET and quantile == 0.1").set_index(["index", "country"])
    b = pd.read_csv(RES / "R_b_durations.csv").query("fleet == @FLEET and quantile == 0.1").set_index(["definition", "country"])
    lines = [r"\begin{tabular}{@{}lrrrrrrrr@{}}", r"\toprule",
             r" & \multicolumn{4}{c}{Share of drought days} & \multicolumn{2}{c}{Events of $\geq$7 days per year} & \multicolumn{2}{c}{Longest event (days)} \\",
             r"\cmidrule(lr){2-5}\cmidrule(lr){6-7}\cmidrule(l){8-9}",
             r" & \multicolumn{2}{c}{May--Jul} & \multicolumn{2}{c}{Jul--Sep} & & & & \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
             r" & S/D$^a$ & S$^b$ & S/D$^a$ & S$^b$ & merged$^c$ & runs$^d$ & merged$^c$ & runs$^d$ \\", r"\midrule"]
    for c in COUNTRIES + ["Region"]:
        sd, s = a.loc[("supply/demand", c)], a.loc[("supply only", c)]
        w, r = b.loc[("windows (paper)", c)], b.loc[("consecutive days", c)]
        lines.append(f"{NAME[c]} & {sd['share_May-Jul']:.2f} & {s['share_May-Jul']:.2f} & {sd['share_Jul-Sep']:.2f} & {s['share_Jul-Sep']:.2f} & "
                     f"{w.events_ge7_per_yr:.1f} & {r.events_ge7_per_yr:.1f} & {w.longest_days:.0f} & {r.longest_days:.0f}" + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_robustness", lines)


# ---------------------------------------------------------------- figures
def series(var):
    return pd.concat([xr.open_dataset(RES / f"series_{y}.nc")[var].to_pandas() for y in years()])


def fig1_map():
    """Mean capacity factor of solar and wind per node over all weather years."""
    reg = gpd.read_file(ROOT / "resources/REG2037_M0/bus_regions/regions_onshore_elec_s_15.geojson").set_index("name")
    reg = reg[~reg.index.str.startswith("MY_Borneo")]
    shapes = gpd.read_file(ROOT / "resources/REG2037_M0/shapes/country_shapes.geojson")
    cmap = LinearSegmentedColormap.from_list("blues", BLUES)
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 4.4))
    for ax, (tech, lab) in zip(axes, [("solar", "(a) Solar PV"), ("onwind", "(b) Onshore wind")]):
        cf = series(f"cfnode_{tech}").mean()
        g = reg.assign(cf=cf.reindex(reg.index).values)
        shapes.plot(ax=ax, color=LAND, edgecolor=MUTED, linewidth=0.3)
        g.plot(ax=ax, column="cf", cmap=cmap, linewidth=0, legend=True, legend_kwds={"shrink": 0.6, "label": "mean capacity factor"})
        g.dissolve(by=g.index).boundary.plot(ax=ax, color="white", linewidth=0.6)
        ax.set_title(lab, loc="left", fontsize=8)
        ax.set_xlim(97.0, 108.5), ax.set_ylim(0.8, 22.6), ax.set_aspect("equal"), ax.set_xticks([]), ax.set_yticks([])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.tight_layout()
    save(fig, "fig1_map")


def fig2_profiles():
    d = pd.read_csv(RES / "A_diurnal.csv", index_col=[0, 1])
    m = pd.read_csv(RES / "A_monthly.csv", index_col=[0, 1])
    fig, axes = plt.subplots(2, 3, figsize=(6.6, 3.9))
    panels = [(axes[0, 0], d.loc["cf_solar"], "(a) Solar, hour of day", "capacity factor"),
              (axes[0, 1], d.loc["cf_onwind"], "(b) Wind, hour of day", "capacity factor"),
              (axes[1, 0], m.loc["cf_solar"], "(c) Solar, month", "capacity factor"),
              (axes[1, 1], m.loc["cf_onwind"], "(d) Wind, month", "capacity factor"),
              (axes[1, 2], m.loc["hydro_rel"], "(e) Hydropower inflow, month", "relative to annual mean")]
    for ax, df, title, ylab in panels:
        for c in COUNTRIES:
            ax.plot(df.index, df[c], color=CAT[c], lw=1.6, marker="o" if "month" in title else None, ms=3, label=NAME[c])
        ax.set_title(title, loc="left", fontsize=8), ax.set_ylabel(ylab)
        if "month" in title:
            ax.set_xticks(range(1, 13), list("JFMAMJJASOND"))
        else:
            ax.set_xticks([0, 6, 12, 18, 23])
    axes[0, 2].axis("off")
    h, lab = axes[0, 0].get_legend_handles_labels()
    axes[0, 2].legend(h, lab, loc="center", fontsize=7.5)
    fig.tight_layout()
    save(fig, "fig2_profiles")


def fig3_duration_frequency():
    df = pd.read_csv(RES / "B_duration_frequency.csv")
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6), sharey=True)
    for ax, fleet in zip(axes, ["PDP", "LC-CAP"]):
        for scope, col, ls in [("TH", CAT["TH"], "-"), ("Region", POOL, "--")]:
            for q, lw, mk in [(0.10, 1.8, "o"), (0.20, 1.0, None)]:
                x = df[(df.fleet == fleet) & (df.resource == "vre") & (df.country == scope) & (df["quantile"] == q)]
                ax.plot(x.duration_days, x.events_per_year, color=col, ls=ls, lw=lw, marker=mk, ms=3,
                        label=f"{NAME[scope]}, {int(q * 100)}th percentile")
        ax.set_title(f"({'ab'[['PDP', 'LC-CAP'].index(fleet)]}) {FLEET_NAME[fleet]} fleet", loc="left", fontsize=8)
        ax.set_xlabel("duration (days)"), ax.set_xticks([1, 3, 5, 7, 10, 14])
    axes[0].set_ylabel("events per year lasting at least this long")
    h, lab = axes[1].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.12), fontsize=7)
    fig.tight_layout()
    save(fig, "fig3_duration_frequency")


def fig4_calendar():
    ev = pd.read_csv(RES / "B_events.csv", parse_dates=["start"])
    ev = ev[(ev.fleet == FLEET) & (ev.resource == "vre") & (ev["quantile"] == Q)]
    ys = years()
    fig, axes = plt.subplots(2, 1, figsize=(6.6, 0.32 * len(ys) * 2 + 0.9), sharex=True)
    for ax, scope in zip(axes, ["TH", "Region"]):
        grid = np.zeros((len(ys), 366))
        for _, r in ev[ev.country == scope].iterrows():
            for d in pd.date_range(r.start, periods=r.days, freq="D"):
                if d.year in ys:
                    grid[ys.index(d.year), d.dayofyear - 1] = 1
        ax.imshow(grid, aspect="auto", cmap=LinearSegmentedColormap.from_list("c", ["#fcfcfb", CAT["TH"] if scope == "TH" else POOL]),
                  interpolation="nearest", extent=(0.5, 366.5, len(ys) - 0.5, -0.5))
        ax.set_yticks(range(len(ys)), ys), ax.grid(False)
        ax.set_title(f"({'ab'[['TH', 'Region'].index(scope)]}) {NAME[scope]}: days in a solar and wind drought", loc="left", fontsize=8)
    starts = pd.date_range("2021-01-01", periods=12, freq="MS")
    axes[1].set_xticks([d.dayofyear for d in starts], [d.strftime("%b") for d in starts])
    fig.tight_layout()
    save(fig, "fig4_calendar")


def fig5_correlation():
    corr = pd.read_csv(RES / "C_correlation.csv", index_col=[0, 1])
    corr = corr[corr.fleet == FLEET].drop(columns="fleet")
    co = pd.read_csv(RES / "C_coincidence.csv").query("fleet == @FLEET").set_index("country")
    cmap = LinearSegmentedColormap.from_list("div", DIVERGING)
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.8))
    m = corr.loc["vre"].loc[COUNTRIES, COUNTRIES]
    im = axes[0].imshow(m.values, cmap=cmap, norm=TwoSlopeNorm(0, -1, 1))
    c2 = co.loc[COUNTRIES, [f"share_also_{o}" for o in COUNTRIES]].values
    im2 = axes[1].imshow(c2, cmap=LinearSegmentedColormap.from_list("b", BLUES), vmin=0, vmax=1)
    for ax, mat, title in [(axes[0], m.values, "(a) Correlation of daily anomalies"), (axes[1], c2, "(b) Shared drought days")]:
        ax.set_xticks(range(4), [NAME[c] for c in COUNTRIES], rotation=30, ha="right"), ax.set_yticks(range(4), [NAME[c] for c in COUNTRIES])
        ax.grid(False), ax.set_title(title, loc="left", fontsize=8)
        for i in range(4):
            for j in range(4):
                v = mat[i, j]
                ax.text(j, i, f"{v:.2f}".replace("-", "−"), ha="center", va="center", fontsize=7,
                        color="white" if abs(v) > 0.6 else INK)
    fig.colorbar(im, ax=axes[0], shrink=0.8), fig.colorbar(im2, ax=axes[1], shrink=0.8, label="share of row's drought days")
    fig.tight_layout()
    save(fig, "fig5_correlation")


def fig6_flexibility():
    d = pd.read_csv(RES / "D_flexibility.csv")
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.6), gridspec_kw={"width_ratios": [2.2, 1, 1]})
    durs = [1, 3, 7, 14]
    w = 0.2
    combos = [("PDP", "TH", "#86b6ef"), ("PDP", "Region", "#d9d3f6"), ("LC-CAP", "TH", "#2a78d6"), ("LC-CAP", "Region", POOL)]

    def bars(ax, pos, s, col, label=None):
        ax.bar(pos, s.mean(), w * 0.9, color=col, label=label)
        ax.vlines(pos, s.min(), s.max(), color=INK, lw=0.8)

    for k, (f, sc, col) in enumerate(combos):
        x = d[(d.fleet == f) & (d.scope == sc)]
        off = (k - 1.5) * w
        for i, n in enumerate(durs):
            bars(axes[0], i + off, x[f"deficit_{n}d_TWh"], col, f"{FLEET_NAME[f]} fleet, {NAME[sc]}" if i == 0 else None)
        bars(axes[1], off, x["storage_daily_GWh"], col)
        bars(axes[2], off, x["storage_annual_TWh"], col)
    for k, sc in enumerate(["TH", "Region"]):
        base = d[d.scope == sc]["storage_daily_demand_only_GWh"].mean()
        axes[1].hlines(base, -0.45, 0.45, color=MUTED, lw=1.0, ls=":" if sc == "TH" else "--",
                       label=f"demand alone, {NAME[sc]}")
    axes[0].set_xticks(range(len(durs)), [f"{n} d" for n in durs]), axes[0].set_ylabel("TWh")
    axes[0].set_title("(a) Largest deficit above the annual mean", loc="left", fontsize=8)
    axes[1].set_xticks([]), axes[1].set_ylabel("GWh"), axes[1].set_title("(b) Storage within each day", loc="left", fontsize=8)
    axes[2].set_xticks([]), axes[2].set_ylabel("TWh"), axes[2].set_title("(c) Storage over the year", loc="left", fontsize=8)
    h, lab = axes[0].get_legend_handles_labels()
    h2, lab2 = axes[1].get_legend_handles_labels()
    fig.legend(h + h2, lab + lab2, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.16), fontsize=7)
    fig.tight_layout()
    save(fig, "fig6_flexibility")


if __name__ == "__main__":
    print("years:", years())
    tab_data(), tab_droughts(), tab_complementarity(), tab_flexibility(), tab_robustness()
    fig1_map(), fig2_profiles(), fig3_duration_frequency(), fig4_calendar(), fig6_flexibility()  # fig5 duplicated Table 3 (dropped 2026-12-04)
