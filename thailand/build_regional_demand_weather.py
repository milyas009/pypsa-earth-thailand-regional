"""
P2 block C: add Cambodia (KH) and Malaysia (MY) to the 2037 demand files of weather years 2020 and 2025.

As for Thailand (data/ssp2-2.6/2037/README_weather_years.txt), the 2022 profile of each country is re-dated to the
weather year (2020: 29 Feb filled from 28 Feb, rescaled to the same annual total), so that weather-year runs differ
only in renewable and hydro availability. Thailand's rows are kept unchanged; Laos takes the Thai shape in the solve
script and annual totals are set there (solve_regional.set_demand).

Usage (from the repository root):
    python thailand/build_regional_demand_weather.py
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SSP = ROOT / "data/ssp2-2.6/2037"
NEIGHBOURS = ["KH", "MY"]
FEB28 = slice(58 * 24, 59 * 24)  # hours of 28 Feb in a non-leap year

if __name__ == "__main__":
    src = pd.read_csv(SSP / "era5_2022/Asia.csv", sep=";")
    for year in [2020, 2025]:
        target, th_only = SSP / f"era5_{year}/Asia.csv", SSP / f"era5_{year}/Asia_TH_only.csv"
        if not th_only.exists():
            th_only.write_bytes(target.read_bytes())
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
