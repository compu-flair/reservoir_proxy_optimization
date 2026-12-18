#!/usr/bin/env python3
"""Analysis driver that Dakota forks for every Flow run.

Dakota calls:  python dakota_driver.py <params file> <results file>
It reads the scaled controls (0..1), converts them to physical values,
renders the prediction deck, runs the simulator and the problem's NPV job
(problem.py), logs the run to evaluations.csv, and returns -NPV
(Dakota minimizes). A failed run returns FAIL.

Settings come from the JSON file named in $DAKOTA_ARM_STATE, written by
dakota_opt.py; $DAKOTA_ARM_PHASE and $DAKOTA_ARM_OFFSET say which stage
is running and how to turn Dakota's eval_id into a global run number.
"""
import csv
import fcntl
import json
import os
import sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from problem import Evaluator, Problem  # noqa: E402


def read_params(path):
    lines = Path(path).read_text().splitlines()
    n = int(lines[0].split()[0])
    vals = {}
    for line in lines[1:1 + n]:
        v, name = line.split()
        vals[name] = float(v)
    eval_id = None
    for line in lines[1 + n:]:
        parts = line.split()
        if len(parts) == 2 and parts[1] == "eval_id":
            eval_id = int(parts[0])
    return vals, eval_id


def log_run(csv_path, names, res, phase, run_id):
    """Append one row to evaluations.csv ."""
    with open(csv_path, "a+", newline="") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        rows = list(csv.reader(f))
        if not rows:
            csv.writer(f).writerow(["eval_id", "iteration", "phase", "npv_musd",
                                    "predicted_musd", "best_so_far_musd", "status",
                                    "wall_s"] + names)
            prev = []
        else:
            prev = [float(r[3]) for r in rows[1:]]
        vals = [v for v in prev + [res["npv"]] if np.isfinite(v)]
        best = max(vals) if vals else float("nan")
        csv.writer(f).writerow(
            [run_id, "", phase, f"{res['npv']:.6f}", "", f"{best:.6f}",
             res["status"], res["wall_s"]] + [f"{v:.6g}" for v in res["x"]])
        fcntl.flock(f, fcntl.LOCK_UN)


def main():
    params_file, results_file = sys.argv[1], sys.argv[2]
    state = json.load(open(os.environ["DAKOTA_ARM_STATE"]))
    phase = os.environ.get("DAKOTA_ARM_PHASE", "dakota")
    offset = int(os.environ.get("DAKOTA_ARM_OFFSET", "0"))

    cfg = yaml.safe_load(open(state["config"]))
    cfg["runs_dir"] = state["runs_dir"]
    prob = Problem(cfg)
    ev = Evaluator(cfg, prob, mock=state["mock"])

    vals, eval_id = read_params(params_file)
    u = np.array([vals[n] for n in prob.names])
    x = prob.from_unit(u)
    run_id = offset + eval_id
    res = ev.run(run_id, x)
    log_run(state["csv"], prob.names, res, phase, run_id)

    with open(results_file, "w") as f:
        if np.isfinite(res["npv"]):
            f.write(f"{-res['npv']:.9e} neg_npv\n")
        else:
            f.write("FAIL\n")


if __name__ == "__main__":
    main()
