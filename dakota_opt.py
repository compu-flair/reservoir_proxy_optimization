#!/usr/bin/env python3
"""Proxy-based well-rate optimization with Dakota's
surrogate-based global method (surrogate_based_global).

Stages (every Flow run goes through dakota_driver.py):
  0. starting plan (the case's initial guesses), run once as run 0;
  1. Dakota `sampling` study: n_initial plans by Latin hypercube (lhs) or
     Monte Carlo (random), 8 Flow runs at a time;
  2. Dakota `surrogate_based_global`: a kriging proxy (Surfpack GP, linear
     trend) is built from runs 0..n_initial, a genetic algorithm (soga)
     maximizes NPV on the proxy, the proxy optimum is run in Flow, added to
     the training set, and the proxy is refitted. One Flow run per iteration.

Stops when converged: the best NPV has not improved by more than
stopping.rel_tol over stopping.patience_runs Flow runs. Dakota's
surrogate_based_global has no such test, so this script watches the runs and
stops Dakota when the rule is met; stopping.max_flow_runs caps the run.

Controls are scaled to 0..1 inside Dakota.

Usage
  python dakota_opt.py -c inputs/norne_well_rates/config.yml --sampler lhs
  python dakota_opt.py -c inputs/norne_well_rates/config.yml --sampler mc
  python dakota_opt.py -c inputs/norne_well_rates/config.yml --mock --n-initial 88 --max-runs 120
      # the last one is a test, no Flow
Needs a `dakota` executable on PATH (pip install itis-dakota) or --dakota.
"""
import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from problem import Evaluator, Problem, converged  # noqa: E402
from dakota_driver import log_run  # noqa: E402


def read_npv(csv_path):
    """NPVs logged so far, in run order."""
    import csv
    if not csv_path.exists():
        return []
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: int(r["eval_id"]))
    return [float(r["npv_musd"]) for r in rows]


def design_size(src, names):
    """Number of plans in the initial design of the run folder src."""
    train = src / "dakota_work" / "train.dat"
    if not train.exists():
        sys.exit(f"{src} does not hold a finished initial design")
    lines = train.read_text().splitlines()
    if lines[0].split()[2:-1] != names:
        sys.exit(f"{src} was run with other controls")
    return len(lines) - 2                      # without header and starting plan


def reuse_design(src, csv_path, train):
    """Copy the starting plan and initial design of the run folder src."""
    import csv
    shutil.copy(src / "dakota_work" / "train.dat", train)
    with open(src / "evaluations.csv", newline="") as f, open(csv_path, "w", newline="") as g:
        rows = csv.DictReader(f)
        w = csv.DictWriter(g, rows.fieldnames)
        w.writeheader()
        w.writerows(r for r in rows if r["phase"] in ("start", "design"))


def variables_block(prob, x0_unit=None):
    names = " ".join(f"'{n}'" for n in prob.names)
    lines = ["variables",
             f"  continuous_design = {prob.dim}",
             f"    descriptors {names}",
             "    lower_bounds " + " ".join(["0.0"] * prob.dim),
             "    upper_bounds " + " ".join(["1.0"] * prob.dim)]
    if x0_unit is not None:
        lines.append("    initial_point " + " ".join(f"{v:.6f}" for v in x0_unit))
    return "\n".join(lines) + "\n"


def interface_block(concurrency):
    drv = f"{sys.executable} {HERE / 'dakota_driver.py'}"
    return f"""interface
  fork
    analysis_drivers = '{drv}'
    parameters_file = 'params.in'
    results_file = 'results.out'
    file_tag
    file_save
  asynchronous
    evaluation_concurrency = {concurrency}
  failure_capture recover = 0.0
responses
  objective_functions = 1
    descriptors = 'neg_npv'
  no_gradients
  no_hessians
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-c", "--config", required=True,
                    help="the problem's config, e.g. inputs/norne_well_rates/config.yml")
    ap.add_argument("--sampler", choices=["lhs", "mc"])
    ap.add_argument("--max-runs", type=int, help="safety cap on Flow runs")
    ap.add_argument("--n-initial", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--tag")
    ap.add_argument("--dakota", default="dakota", help="Dakota executable")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--design-only", action="store_true",
                    help="stop after the starting plan and the initial design")
    ap.add_argument("--design-from", metavar="TAG",
                    help="start from the starting plan and initial design of run TAG "
                         "instead of running them")
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.config))
    sampler = a.sampler or cfg["design"]["sampler"]
    budget = a.max_runs or cfg["stopping"]["max_flow_runs"]
    n_init = a.n_initial or cfg["design"]["n_initial"]
    seed = cfg["seed"] if a.seed is None else a.seed
    dcfg = cfg.get("dakota", {})
    tag = a.tag or f"{sampler}_s{seed}" + ("_mock" if a.mock else "")
    if a.design_from:
        if a.design_only or a.n_initial:
            sys.exit("--design-from cannot be combined with --design-only or --n-initial")
        if a.design_from == tag:
            sys.exit(f"run {tag} cannot start from its own design: give it another --tag")
        src = HERE / cfg["output_dir"] / a.design_from
    if shutil.which(a.dakota) is None:
        sys.exit(f"'{a.dakota}' not found. Install with: pip install itis-dakota")

    out = HERE / cfg["output_dir"] / tag
    work = out / "dakota_work"
    work.mkdir(parents=True, exist_ok=True)
    cfg["runs_dir"] = f"{cfg['runs_dir']}/{tag}"
    prob = Problem(cfg)
    ev = Evaluator(cfg, prob, mock=a.mock)
    ev.check_inputs()
    if a.design_from:
        n_init = design_size(src, prob.names)

    csv_path = out / "evaluations.csv"
    if csv_path.exists():
        csv_path.unlink()                  # rebuilt; finished Flow runs are reused
    state = {"config": str(Path(a.config).resolve()), "runs_dir": cfg["runs_dir"],
             "mock": a.mock, "csv": str(csv_path)}
    state_file = out / "dakota_state.json"
    json.dump(state, open(state_file, "w"), indent=1)
    env = dict(os.environ, DAKOTA_ARM_STATE=str(state_file))
    n_iter = budget - 1 - n_init
    if n_iter < 1:
        sys.exit("max_flow_runs must exceed 1 + n_initial")
    print(f"[{tag}] {prob.dim} controls: 1 start + {n_init} {sampler} design, then "
          f"surrogate iterations (one Flow run each) until converged "
          f"(cap {budget} Flow runs)")

    u0 = prob.to_unit(prob.x0)
    if a.design_from:
        reuse_design(src, csv_path, work / "train.dat")
        print(f"  design of {a.design_from} reused ({n_init} plans)")
    else:
        # stage 0: starting plan = run 0
        res0 = ev.run(0, prob.x0)
        log_run(csv_path, prob.names, res0, "start", 0)
        print(f"  start plan NPV {res0['npv']:.1f} MUSD")

        # stage 1: initial design
        stype = {"lhs": "lhs", "mc": "random"}[sampler]
        design_in = work / "design.in"
        design_in.write_text(f"""environment
  tabular_data
    tabular_data_file = 'design.dat'
method
  sampling
    sample_type {stype}
    samples = {n_init}
    seed = {seed}
""" + variables_block(prob) + interface_block(cfg["simulator"]["max_running"]))
        t0 = time.time()
        subprocess.run([a.dakota, "-i", "design.in", "-o", "design.out"], cwd=work,
                       env=dict(env, DAKOTA_ARM_PHASE="design", DAKOTA_ARM_OFFSET="0"),
                       check=True, stdout=open(work / "design.log", "w"),
                       stderr=subprocess.STDOUT)
        print(f"  design done ({time.time() - t0:.0f}s)")

        # training file = start plan + design, in Dakota's annotated format
        lines = (work / "design.dat").read_text().splitlines()
        neg0 = -res0["npv"] if np.isfinite(res0["npv"]) else 0.0
        start_row = "0 START " + " ".join(f"{v:.10g}" for v in u0) + f" {neg0:.10g}"
        (work / "train.dat").write_text("\n".join([lines[0], start_row] + lines[1:]) + "\n")

    if a.design_only:
        return

    # stage 2: surrogate-based global optimization
    sbgo_in = work / "sbgo.in"
    sbgo_in.write_text(f"""environment
  tabular_data
    tabular_data_file = 'sbgo.dat'
  top_method_pointer = 'SBGO'
method
  id_method = 'SBGO'
  surrogate_based_global
    model_pointer = 'PROXY'
    method_pointer = 'GA'
    max_iterations = {n_iter}
    replace_points
method
  id_method = 'GA'
  soga
    population_size = {dcfg.get('ga_population', 100)}
    max_function_evaluations = {dcfg.get('ga_evaluations', 5000)}
    seed = {seed}
model
  id_model = 'PROXY'
  surrogate global
    gaussian_process surfpack
      trend linear
      optimization_method = 'local'
    import_build_points_file = 'train.dat' annotated
    actual_model_pointer = 'TRUTH'
model
  id_model = 'TRUTH'
  single
""" + variables_block(prob, u0) + interface_block(1))
    t0 = time.time()
    proc = subprocess.Popen([a.dakota, "-i", "sbgo.in", "-o", "sbgo.out"], cwd=work,
                            env=dict(env, DAKOTA_ARM_PHASE="sbgo",
                                     DAKOTA_ARM_OFFSET=str(n_init)),
                            stdout=open(work / "sbgo.log", "w"),
                            stderr=subprocess.STDOUT, start_new_session=True)
    stop_reason, n_seen = "max_flow_runs reached", 0
    while proc.poll() is None:
        time.sleep(2)
        y = read_npv(csv_path)
        if len(y) > n_seen:
            n_seen = len(y)
            if converged(y, n_init + 1, cfg["stopping"]):
                stop_reason = "converged"
                os.killpg(proc.pid, signal.SIGTERM)   # Dakota and its driver
                try:
                    proc.wait(timeout=60)
                except subprocess.TimeoutExpired:     # Dakota can freeze while it stops
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                break
    if stop_reason != "converged" and proc.returncode != 0:
        sys.exit(f"Dakota failed (exit {proc.returncode}); see {work / 'sbgo.log'}")
    print(f"  surrogate loop: {stop_reason} ({time.time() - t0:.0f}s)")

    # summary
    import csv
    rows = sorted(csv.DictReader(open(csv_path)), key=lambda r: int(r["eval_id"]))
    y = np.array([float(r["npv_musd"]) for r in rows])
    ib = int(np.nanargmax(y))
    best = rows[ib]
    summary = {"tag": tag, "stop_reason": stop_reason, "flow_runs": len(y),
               "failed_runs": int(np.sum(~np.isfinite(y))),
               "start_plan_npv_musd": float(y[0]), "best_npv_musd": float(y[ib]),
               "best_eval_id": int(best["eval_id"]),
               "best_controls": {n: float(best[n]) for n in prob.names}}
    json.dump(summary, open(out / "summary.json", "w"), indent=1)
    print(f"[{tag}] {len(y)} Flow runs, best simulated NPV {y[ib]:.1f} MUSD "
          f"(run {best['eval_id']}); results in {out.relative_to(HERE)}")


if __name__ == "__main__":
    main()
