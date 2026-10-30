"""
P2 feasibility (M0): add neighbouring countries to the 2037 demand file used with weather year 2022.

Thailand's rows are kept unchanged (same file as P1). Cambodia (KH) and Malaysia (MY) come from the
PyPSA-Earth GEGIS bundle (SSP2-2.6, weather 2013), interpolated to 2037 between the 2030 and 2040 files
(0.3 x 2030 + 0.7 x 2040) and re-dated by position to the 2022 calendar. Laos (LA) is not in the GEGIS
data and is left out here (known gap, to be filled from national statistics before M1).

Usage (from the repository root):
    python thailand/build_regional_demand.py
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SSP = ROOT / "data/ssp2-2.6"
TARGET = SSP / "2037/era5_2022/Asia.csv"
TH_ONLY = SSP / "2037/era5_2022/Asia_TH_only.csv"  # untouched copy of the P1 file
NEIGHBOURS = ["KH", "MY"]


def gegis(year, codes):
    d = pd.read_csv(SSP / f"{year}/era5_2013/Asia.csv", sep=";")
    return d[d.region_code.isin(codes)].reset_index(drop=True)


if __name__ == "__main__":
    if not TH_ONLY.exists():
        TH_ONLY.write_bytes(TARGET.read_bytes())
    th = pd.read_csv(TH_ONLY, sep=";")
    assert set(th.region_code) == {"TH"}, "expected the Thailand-only P1 file"
    times_2022 = th.time.iloc[:8760].reset_index(drop=True)

    a, b = gegis(2030, NEIGHBOURS), gegis(2040, NEIGHBOURS)
    parts = [th]
    for c in NEIGHBOURS:
        x = a[a.region_code == c].reset_index(drop=True)
        y = b[b.region_code == c].reset_index(drop=True)
        z = y.copy()
        z["Electricity demand"] = 0.3 * x["Electricity demand"] + 0.7 * y["Electricity demand"]
        z["time"] = times_2022
        parts.append(z[th.columns])
        print(f"{c}: {z['Electricity demand'].sum() / 1e6:.1f} TWh in 2037")
    out = pd.concat(parts, ignore_index=True)
    out.to_csv(TARGET, sep=";", index=False)
    print("TH unchanged:", abs(out[out.region_code == "TH"]["Electricity demand"].sum() - th["Electricity demand"].sum()) < 1e-6)
