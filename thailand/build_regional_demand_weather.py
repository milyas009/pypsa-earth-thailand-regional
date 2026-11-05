"""
P2 block C (and the drought-year runs): add Cambodia (KH) and Malaysia (MY) to the 2037 demand files of weather years
(default 2020 and 2025). For other years, the Thai file is first created by re-dating the 2022 Thai profile.

As for Thailand (data/ssp2-2.6/2037/README_weather_years.txt), the 2022 profile of each country is re-dated to the
weather year (2020: 29 Feb filled from 28 Feb, rescaled to the same annual total), so that weather-year runs differ
only in renewable and hydro availability. Thailand's rows are kept unchanged; Laos takes the Thai shape in the solve
script and annual totals are set there (solve_regional.set_demand).

Usage (from the repository root):
    python thailand/build_regional_demand_weather.py [year ...]
"""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SSP = ROOT / "data/ssp2-2.6/2037"
NEIGHBOURS = ["KH", "MY"]
FEB28 = slice(58 * 24, 59 * 24)  # hours of 28 Feb in a non-leap year

def redate(x, year):
    """Re-date a 2022 profile (8,760 h) to the weather year; in leap years 29 Feb repeats 28 Feb, same annual total."""
    x = x.reset_index(drop=True)
    times = pd.date_range(f"{year}-01-01", f"{year + 1}-01-01", freq="h", inclusive="left")
    if len(times) == 8784:
        total = x["Electricity demand"].sum()
        x = pd.concat([x.iloc[:FEB28.stop], x.iloc[FEB28], x.iloc[FEB28.stop:]], ignore_index=True)
        x["Electricity demand"] *= total / x["Electricity demand"].sum()
    x["time"] = times.strftime("%Y-%m-%d %H:%M:%S")
    return x


if __name__ == "__main__":
    src = pd.read_csv(SSP / "era5_2022/Asia.csv", sep=";")
    for year in [int(y) for y in sys.argv[1:]] or [2020, 2025]:
        target, th_only = SSP / f"era5_{year}/Asia.csv", SSP / f"era5_{year}/Asia_TH_only.csv"
        if not th_only.exists():
            if target.exists():
                th_only.write_bytes(target.read_bytes())
            else:
                th_only.parent.mkdir(exist_ok=True)
                th0 = pd.read_csv(SSP / "era5_2022/Asia_TH_only.csv", sep=";")
                redate(th0, year)[th0.columns].to_csv(th_only, sep=";", index=False)
        th = pd.read_csv(th_only, sep=";")
        assert set(th.region_code) == {"TH"}, "expected the Thailand-only file"
        times = th.time.reset_index(drop=True)
        parts = [th]
        for c in NEIGHBOURS:
            x = src[src.region_code == c].reset_index(drop=True)
            if len(times) == 8784:
                x = pd.concat([x.iloc[:FEB28.stop], x.iloc[FEB28], x.iloc[FEB28.stop:]], ignore_index=True)
                x["Electricity demand"] *= src[src.region_code == c]["Electricity demand"].sum() / x["Electricity demand"].sum()
            assert len(x) == len(times)
            x["time"] = times
            parts.append(x[th.columns])
            print(f"{year} {c}: {x['Electricity demand'].sum() / 1e6:.1f} TWh, {len(x)} h")
        pd.concat(parts, ignore_index=True).to_csv(target, sep=";", index=False)
