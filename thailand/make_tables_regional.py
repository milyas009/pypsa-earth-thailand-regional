"""
P2 LaTeX tables, written directly from result files and the solve script's constants (no hand-typed numbers).

Usage (from the repository root):
    PAPER_DIR=<P2 paper folder> python thailand/make_tables_regional.py
Writes tab_calibration.tex, tab_scenarios.tex, tab_results.tex and tab_weather.tex into $PAPER_DIR/tables/.
"""

import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results/REG2037_M0/scenarios"
PAPER = Path(os.environ.get("PAPER_DIR", ROOT / "paper_outputs_P2"))
sys.path.insert(0, str(ROOT / "thailand"))
import solve_regional as sr  # noqa: E402

COUNTRY = {"TH": "Thailand", "LA": "Lao PDR", "KH": "Cambodia", "MY": "Peninsular Malaysia"}


def write(name, lines):
    (PAPER / "tables").mkdir(parents=True, exist_ok=True)
    (PAPER / f"tables/{name}.tex").write_text("\n".join(lines) + "\n")
    print("wrote", PAPER / f"tables/{name}.tex")


def minus(text):
    """Typeset a leading minus sign as a proper minus in LaTeX."""
    return "$-$" + text[1:] if text.startswith("-") else text


def num(v, fmt="{:.1f}"):
    return "--" if pd.isna(v) else minus(fmt.format(v))


def calibration_table():
    """Table 1: regional 2022 run against observed generation (Ember 2022; Peninsular Malaysia: Salleh 2025)."""
    df = pd.read_csv(RES / "calibration_regional_2022.csv")
    lines = [r"\begin{tabular}{@{}llrrr@{}}", r"\toprule",
             r"Country & Item & Model (TWh) & Observed (TWh) & Difference (\%) \\", r"\midrule"]
    for k, (c, d) in enumerate(df.groupby("country", sort=False)):
        if k:
            lines.append(r"\midrule")
        d = d[(d.observed_TWh.abs() >= 0.5) | (d.model_TWh.abs() >= 0.5)]  # items that matter for the country
        for j, (_, r) in enumerate(d.iterrows()):
            lines.append(f"{COUNTRY[c].replace('Peninsular', 'Pen.') if j == 0 else ''} & {r['item']} & {num(r.model_TWh)} & {num(r.observed_TWh)} & "
                         f"{num(r.diff_pct, '{:+.0f}')} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_calibration", lines)


def scenarios_table():
    """Table 2: scenario dimensions and the 26 runs; values from solve_regional.py."""
    aims = sr.AIMS_EXISTING
    ties = f"LA--TH {aims[('LA', 'TH')]:,}, MY--TH {sr.MY_TH_HVDC_MW} HVDC + {aims[('MY', 'TH')] - sr.MY_TH_HVDC_MW} AC, " \
           f"KH--LA {aims[('KH', 'LA')]}, KH--TH {aims[('KH', 'TH')]} MW"
    reg = sr.REG_MAX_MW
    exp = f"LA--TH up to {reg[('LA', 'TH')]:,}, KH--LA {reg[('KH', 'LA')]:,}, KH--TH {reg[('KH', 'TH')]:,} MW; " \
          f"MY--TH HVDC up to {sr.MY_TH_HVDC_MAX_MW:,} MW"
    rows = [
        ("Trade", "ISO", f"contracted Lao export lines only ({sr.LAO_IPP_EXPORT_MW:,} MW hydropower in 2037, {sr.LAO_IPP_EXPORT_2050_MW:,} MW in 2050; Hongsa {sr.HONGSA_EXPORT_MW:,} MW)"),
        ("", "BIL", f"ISO + existing grid ties ({ties})"),
        ("", "REG", f"BIL + optimised corridor expansion ({exp})"),
        ("Limits", "PLAN", "Thailand: draft PDP2024 (2037) and draft PDP2026 (2050); neighbours: national plans"),
        ("", "CAP", "Thailand: least cost within published potentials; neighbours: published potentials"),
        ("Year", "2037, 2050", f"2050: demand, costs, retirements; Thai power-sector CO$_2$ $\\leq$ {sr.TH_CO2_CAP_2050_T / 1e6:.1f} Mt (CAP)"),
        ("Lao exports", "price", f"contracted hydropower dispatched at {sr.LAO_EXPORT_PRICE:.0f} EUR/MWh (sensitivity 45 and 65)"),
        ("", "MT", f"must-take (take-or-pay): at least {sr.LAO_TAKE_OR_PAY_CF:.0%} of contracted capacity over the year".replace("%", r"\%")),
        ("Weather", "2022, 2020, 2025", "base year; dry year; wet year (ERA5; hydropower scaled to observed yield)"),
        ("DSM", "0, 5, 10\\%", "demand-side management: share of Thai demand that can be shifted within the day"),
    ]
    lines = [r"\begin{tabular}{@{}ll>{\raggedright\arraybackslash}p{8.4cm}@{}}", r"\toprule",
             r"Dimension & Value & Definition \\", r"\midrule"]
    lines += [f"{a} & {b} & {c} \\\\" for a, b, c in rows]
    lines += [r"\midrule", r"\multicolumn{3}{@{}>{\raggedright\arraybackslash}p{12.6cm}@{}}{Runs: A core (ISO/BIL/REG $\times$ PLAN/CAP $\times$ 2037/2050) 12; "
              r"B contract terms (MT, CAP) 6; C weather (ISO/REG, CAP 2037) 4; D DSM (REG, CAP) 4; sensitivities (ISO/REG) Lao hydropower 18 GW (2050) 4, Malaysian gas 23 GW (2050) 4 and contract price 45 and 65 EUR/MWh (CAP, 2037/2050) 8; emission cap test (PLAN, 2050) 1} \\",
              r"\bottomrule", r"\end{tabular}"]
    write("tab_scenarios", lines)


def summary():
    return pd.read_csv(RES / "regional_summary.csv", header=[0, 1], index_col=0)


RESULT_ROWS = [
    ("Regional system cost (bn EUR/yr)$^a$", "REGION", "system_cost_excl_Lao_payment_bnEUR", "{:.2f}"),
    ("Thai domestic RE share (\\%)", "TH", "domestic_RE_share_pct", "{:.1f}"),
    ("Thai CO$_2$ (Mt)", "TH", "CO2_Mt", "{:.1f}"),
    ("Regional CO$_2$ (Mt)", "SUM", "CO2_Mt", "{:.1f}"),
    ("Thai batteries (GWh)", "TH", "battery_GWh", "{:.0f}"),
    ("Thai VRE curtailment (\\%)", "TH", "VRE_curtailment_pct", "{:.1f}"),
    ("Thai net imports (TWh)", "TH", "net_imports_TWh", "{:.1f}"),
]


def value(r, run, where, key):
    if where == "SUM":
        return sum(r.at[key, (run, c)] for c in ["TH", "LA", "KH", "MY"])
    return r.at[key, (run, where)]


def results_table():
    """Table 3: blocks A and B by trade case and year."""
    r = summary()
    blocks = [("PLAN world", "A_{t}_PLAN_{y}"), ("CAP world", "A_{t}_CAP_{y}"), ("CAP world, must-take Lao exports", "B_{t}_CAP_{y}")]
    lines = [r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
             r" & \multicolumn{3}{c}{2037} & \multicolumn{3}{c}{2050} \\",
             r"\cmidrule(lr){2-4}\cmidrule(l){5-7}", r" & ISO & BIL & REG & ISO & BIL & REG \\"]
    for title, pat in blocks:
        lines += [r"\midrule", f"\\multicolumn{{7}}{{@{{}}l}}{{\\textit{{{title}}}}} \\\\"]
        for lab, where, key, fmt in RESULT_ROWS:
            vals = [value(r, pat.format(t=t, y=y), where, key) for y in ["2037", "2050"] for t in ["ISO", "BIL", "REG"]]
            lines.append(lab + " & " + " & ".join(minus(fmt.format(v)) for v in vals) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_results", lines)


def weather_table():
    """Table 4: weather years (CAP 2037), ISO and REG."""
    r = summary()
    runs = {"2020": "C_{t}_CAP_2037_w2020", "2022": "A_{t}_CAP_2037", "2025": "C_{t}_CAP_2037_w2025"}
    rows = RESULT_ROWS + [("Lao hydropower (TWh)", "LA", "hydro_TWh", "{:.1f}")]
    lines = [r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
             r" & \multicolumn{2}{c}{2020 (dry)} & \multicolumn{2}{c}{2022 (base)} & \multicolumn{2}{c}{2025 (wet)} \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}", r" & ISO & REG & ISO & REG & ISO & REG \\", r"\midrule"]
    for lab, where, key, fmt in rows:
        vals = [value(r, pat.format(t=t), where, key) for pat in runs.values() for t in ["ISO", "REG"]]
        lines.append(lab + " & " + " & ".join(minus(fmt.format(v)) for v in vals) + r" \\")
    vot = [value(r, runs[y].format(t="ISO"), "REGION", RESULT_ROWS[0][2]) - value(r, runs[y].format(t="REG"), "REGION", RESULT_ROWS[0][2])
           for y in runs]
    lines.append(r"Value of trade, ISO $-$ REG (bn EUR/yr) & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{v:.2f}}}" for v in vot) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_weather", lines)


def limits_table():
    """Table A1: upper capacity limits (GW) by country, world and year, from the limit files; hydropower fleets fixed."""
    import pypsa

    techs = [("solar", "Solar PV"), ("onwind", "Onshore wind"), ("CCGT", "Gas$^a$"), ("biomass", "Biomass"),
             ("nuclear", "Nuclear"), ("battery", "Battery power")]
    cols = [(w, y) for y in ["2037", "2050"] for w in ["PLAN", "CAP"]]
    lim = {c: pd.read_csv(ROOT / f"data/thailand/agg_p_nom_minmax_REG_{w}_{y}.csv", skiprows=3, header=None,
                          index_col=[0, 1])[3] / 1e3 for c in cols for w, y in [c]}
    n = pypsa.Network(RES / "A_REG_CAP_2037.nc")
    cty = n.buses.country
    su = n.storage_units[n.storage_units.carrier == "hydro"]
    ror = n.generators[n.generators.carrier == "ror"]
    hyd37 = (su.p_nom.groupby(cty.reindex(su.bus).values).sum()
             .add(ror.p_nom.groupby(cty.reindex(ror.bus).values).sum(), fill_value=0) / 1e3)
    lines = [r"\begin{tabular}{@{}llrrrr@{}}", r"\toprule",
             r" & & \multicolumn{2}{c}{2037} & \multicolumn{2}{c}{2050} \\", r"\cmidrule(lr){3-4}\cmidrule(l){5-6}",
             r"Country & Technology & PLAN & CAP & PLAN & CAP \\"]
    for c in ["TH", "LA", "KH", "MY"]:
        lines.append(r"\midrule")
        first = True
        for key, lab in techs:
            vals = [lim[col].get((c, key)) for col in cols]
            if all(v is None or pd.isna(v) for v in vals) or all(v == 0 for v in vals):
                continue
            cells = ["n.l." if v is None or pd.isna(v) else f"{v:.1f}" for v in vals]
            lines.append(f"{COUNTRY[c] if first else ''} & {lab} & " + " & ".join(cells) + r" \\")
            first = False
        h50 = [hyd37.get(c, 0) if c == "TH" else sr.HYDRO_GW_2050[w][c] for w, _ in cols[2:]]
        lines.append(f" & Hydropower$^b$ & {hyd37.get(c, 0):.1f} & {hyd37.get(c, 0):.1f} & {h50[0]:.1f} & {h50[1]:.1f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_limits", lines)


if __name__ == "__main__":
    limits_table()
    calibration_table()
    scenarios_table()
    results_table()
    weather_table()
