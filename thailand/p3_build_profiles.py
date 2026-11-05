"""
P3: renewable profiles (solar, onshore wind, hydro inflow) of the regional model for further weather years.

For each year, writes the overlay config_REG2037_wYYYY.yaml (same pattern as the P2 weather years 2020 and 2025) and runs
the PyPSA-Earth workflow only up to the renewable profiles; no network is clustered or solved. Requires the regional
ERA5 cutout cutouts/cutout-YYYY-era5-REG.nc (thailand/build_cutouts.py REG YYYY).

Usage (from the model root, pypsa-earth environment):
    python thailand/p3_build_profiles.py 2016 2017 ...
Writes resources/REG2037_wYYYY/renewable_profiles/profile_{solar,onwind,hydro}.nc and logs/p3_profiles_YYYY.log.
"""

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CARRIERS = ["solar", "onwind", "hydro"]
# weather-independent inputs reused from the P2 weather year 2020, so that every year has the same OSM network, shapes,
# bus regions and plant list (copied with their time stamps, so that the workflow does not rebuild them)
TEMPLATE = "REG2037_w2020"
SHARED = ["resources/{r}/osm", "resources/{r}/shapes", "resources/{r}/base_network", "resources/{r}/bus_regions",
          "resources/{r}/powerplants.csv", "resources/{r}/powerplants_osm2pm.csv", "resources/{r}/natura.tiff",
          "networks/{r}/base.nc"]


def copy_shared(run):
    for pattern in SHARED:
        src, dst = ROOT / pattern.format(r=TEMPLATE), ROOT / pattern.format(r=run)
        if dst.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, dst, copy_function=shutil.copy2)
        else:
            shutil.copy2(src, dst)


OVERLAY = """# P3 overlay: regional network with ERA5 {y} weather, used only for the renewable profiles (no solve).
# Written by thailand/p3_build_profiles.py; same pattern as config_REG2037_w2020.yaml (P2).
run:
  name: "REG2037_w{y}"
snapshots:
  start: "{y}-01-01"
  end: "{y1}-01-01"
enable:
  custom_busmap: true
atlite:
  cutouts:
    cutout-{y}-era5-REG:
      module: era5
      dx: 0.3
      dy: 0.3
  default: cutout-{y}-era5-REG
"""


def build(year):
    cutout = ROOT / f"cutouts/cutout-{year}-era5-REG.nc"
    if not cutout.exists():
        print(f"{year}: cutout missing ({cutout.name}), skipped")
        return False
    cfg = ROOT / f"config_REG2037_w{year}.yaml"
    if not cfg.exists():
        cfg.write_text(OVERLAY.format(y=year, y1=year + 1))
    copy_shared(f"REG2037_w{year}")
    targets = [f"resources/REG2037_w{year}/renewable_profiles/profile_{c}.nc" for c in CARRIERS]
    if all((ROOT / t).exists() for t in targets):
        print(f"{year}: profiles exist")
        return True
    cmd = [str(Path(sys.executable).parent / "snakemake"), "-j4", "--configfile", "config_REG2037_M0.yaml", cfg.name, "--", *targets]
    with open(ROOT / f"logs/p3_profiles_{year}.log", "w") as log:
        r = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    ok = r.returncode == 0 and all((ROOT / t).exists() for t in targets)
    print(f"{year}: {'done' if ok else 'FAILED (see logs/p3_profiles_%d.log)' % year}")
    return ok


if __name__ == "__main__":
    years = [int(y) for y in sys.argv[1:]]
    results = {y: build(y) for y in years}
    sys.exit(0 if all(results.values()) else 1)
