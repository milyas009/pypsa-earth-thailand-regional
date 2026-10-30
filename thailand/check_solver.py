"""
Solver check: re-solve one case of each model with tighter barrier tolerance and crossover, to show that the
results do not depend on the default settings (BarConvTol 1e-6, no crossover).

Usage (from the model root, pypsa-earth environment):
    python thailand/check_solver.py
Writes results/{run}/checks/{name}_tight.nc for LC_CAP (model of Thailand) and A_REG_CAP_2037 (regional model).
"""

import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import solve_regional as sr  # noqa: E402
import solve_thailand as st  # noqa: E402

TIGHT = {"crossover": 1, "BarConvTol": 1e-8}
_load = st.load_config


def load_tight(overlay=None):
    cfg = _load(overlay)
    cfg["solving"]["solver_options"]["gurobi-default"].update(TIGHT)
    return cfg


st.load_config = sr.load_config = load_tight


def move(run, name):
    src = sr.ROOT / f"results/{run}/scenarios/{name}.nc"
    dst = sr.ROOT / f"results/{run}/checks/{name}.nc"
    dst.parent.mkdir(exist_ok=True)
    shutil.move(src, dst)
    print("moved to", dst)


if __name__ == "__main__":
    for which in sys.argv[1:] or ["TH", "REG"]:
        if which == "TH":
            kw = st.SCENARIOS["LC_CAP"]
            st.solve("LC_CAP_tight", **kw)
            move(kw["run"], "LC_CAP_tight")
        else:
            kw = sr.SCENARIOS["A_REG_CAP_2037"]
            sr.solve("A_REG_CAP_2037_tight", **kw)
            move(kw["run"], "A_REG_CAP_2037_tight")
