"""
Write subregion shape files for a run whose shapes were built before subregions were enabled, using
PyPSA-Earth's own functions (scripts/build_shapes.py: crop_country, crop_offshore) on the existing
gadm/country/offshore shapes. Avoids re-running build_shapes and all downstream rules.

Usage: python thailand/build_subregion_shapes.py REG2037_M0 config_REG2037_M0.yaml
"""

import sys
from pathlib import Path

import geopandas as gpd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from _helpers import save_to_geojson  # noqa: E402
from build_shapes import crop_country, crop_offshore  # noqa: E402

run, overlay = sys.argv[1], sys.argv[2]
cfg = yaml.safe_load(open(ROOT / "config.default.yaml"))
sub = yaml.safe_load(open(ROOT / overlay))["subregion"]
d = ROOT / f"resources/{run}/shapes"
gadm = gpd.read_file(d / "gadm_shapes.geojson").set_index("GADM_ID")
country = gpd.read_file(d / "country_shapes.geojson").set_index("name")
offshore = gpd.read_file(d / "offshore_shapes.geojson").set_index("name")
subregions = crop_country(gadm, sub["define_by_gadm"])
save_to_geojson(subregions, d / "subregion_shapes.geojson")
crop_offshore(subregions, country.geometry, offshore.geometry, distance_crs=cfg["crs"]["distance_crs"]).reset_index().to_file(d / "subregion_offshore.geojson")
print(subregions.index.tolist())
