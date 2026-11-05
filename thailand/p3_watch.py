"""
P3: build profiles and series for each weather year as soon as its ERA5 cutout is complete, then rerun the analyses.

Waits for the line "done cutout-YYYY-era5-REG.nc:" in the log of thailand/build_cutouts.py, runs
thailand/p3_build_profiles.py and thailand/p3_extract.py for that year, and finally thailand/p3_analyze.py.

Usage (from the model root, pypsa-earth environment; runs until all years are done):
    python thailand/p3_watch.py logs/build_cutouts_REG_P3.log 2024 2023 2021 2019 2018 2017 2016
"""

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run(*args):
    print(time.strftime("%H:%M"), " ".join(args), flush=True)
    return subprocess.run([PY, *args], cwd=ROOT).returncode == 0


if __name__ == "__main__":
    log, years = ROOT / sys.argv[1], [int(y) for y in sys.argv[2:]]
    pending = list(years)
    while pending:
        text = log.read_text(errors="ignore") if log.exists() else ""
        for y in list(pending):
            if f"done cutout-{y}-era5-REG.nc:" in text or (ROOT / f"results/P3/series_{y}.nc").exists():
                ok = run("thailand/p3_build_profiles.py", str(y)) and run("thailand/p3_extract.py", str(y))
                print(time.strftime("%H:%M"), y, "ok" if ok else "FAILED", flush=True)
                pending.remove(y)
        if "giving up" in text or "Traceback" in text:
            print("cutout download failed; stopping with pending years", pending, flush=True)
            break
        if pending:
            time.sleep(300)
    run("thailand/p3_analyze.py")
