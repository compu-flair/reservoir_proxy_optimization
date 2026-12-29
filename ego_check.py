#!/usr/bin/env python3
"""Check Dakota's efficient_global (adaptive kriging, EGO) on this problem.

Writes a Dakota input that runs efficient_global on the same problem as
dakota_opt.py: the same controls, bounds (scaled to 0..1) and Flow + NPV
driver. It only writes the input; run Dakota yourself to see the result.

efficient_global searches expected improvement with the DIRECT algorithm,
which Dakota limits to 64 variables. With the Norne case's 80 controls,
Dakota stops with an error before it runs a single Flow job:

  Error (NCSUOptimizer): 80 variables specified exceeds NCSU DIRECT limit
                         of 64 variables.

Usage, from the repo root
  python ego_check.py -c inputs/norne_well_rates/config.yml
      # writes results/ego_check/dakota_work/ego.in
  cd results/ego_check/dakota_work
  dakota -i ego.in -o ego.out

  python ego_check.py -c inputs/norne_well_rates/config.yml --mock
      # same, with a synthetic NPV instead of Flow

ego.in uses relative paths only. Run Dakota from its folder (dakota_work/),
with a `python` on PATH that has this repo's requirements.
"""
import argparse
import json
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dakota_opt as d          # noqa: E402  (same variables/interface blocks)
from problem import Problem    # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-c", "--config", required=True,
                    help="the problem's config, e.g. inputs/norne_well_rates/config.yml")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--mock", action="store_true",
                    help="synthetic NPV instead of Flow (no simulator needed)")
    a = ap.parse_args()

    cfg_path = Path(a.config).resolve()
    cfg = yaml.safe_load(open(cfg_path))
    tag = "ego_check" + ("_mock" if a.mock else "")
    cfg["runs_dir"] = f"{cfg['runs_dir']}/{tag}"
    prob = Problem(cfg)

    out = HERE / cfg["output_dir"] / tag
    work = out / "dakota_work"
    work.mkdir(parents=True, exist_ok=True)
    json.dump({"config": str(cfg_path), "runs_dir": cfg["runs_dir"],
               "mock": a.mock, "csv": str(out / "evaluations.csv")},
              open(out / "dakota_state.json", "w"), indent=1)

    # dakota_opt.py's interface block, with relative paths: Dakota forks the
    # driver in dakota_work/, three levels below the repo root.
    interface = d.interface_block(cfg["simulator"]["max_running"]).replace(
        f"{sys.executable} {HERE / 'dakota_driver.py'}",
        "env DAKOTA_ARM_STATE=../dakota_state.json DAKOTA_ARM_PHASE=ego "
        "python ../../../dakota_driver.py")
    assert str(HERE) not in interface, "absolute path left in interface block"

    (work / "ego.in").write_text(f"""# Adaptive kriging (EGO) on {prob.spec.get('name', 'this problem')}: {prob.dim} controls
environment
  tabular_data
    tabular_data_file = 'ego.dat'
method
  efficient_global
    seed = {a.seed}
""" + d.variables_block(prob) + interface)

    rel = work.relative_to(HERE)
    print(f"{prob.dim} controls -> {rel / 'ego.in'}")
    print("Run it with:")
    print(f"  cd {rel}")
    print("  dakota -i ego.in -o ego.out")


if __name__ == "__main__":
    main()
