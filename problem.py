#!/usr/bin/env python3
"""Problem definition and one simulator run -> NPV.

Shared by dakota_opt.py and dakota_driver.py. Everything that defines the
problem is read from the problem folder named by `problem` in the config
(e.g. inputs/norne_well_rates/config.yml), through its problem.yml:
  - controls, bounds, starting plan: the `controls:` block of controls_config
  - prediction deck:                  template (Jinja2), rendered to deck_name.DATA
  - NPV:                              npv_job run with npv_args in the run folder
A problem with its own forward model names it as run_job instead of template and
npv_job: it reads the controls from <control>.json files, as in Everest, runs the
simulator itself and writes the file npv.
"""
import shutil
import subprocess
import sys
import time
import json
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Problem definition, read from the problem folder's problem.yml
# ---------------------------------------------------------------------------
def load_spec(cfg):
    """(problem folder, contents of its problem.yml)."""
    pdir = (HERE / cfg["problem"]).resolve()
    return pdir, yaml.safe_load(open(pdir / "problem.yml"))


class Problem:
    def __init__(self, cfg):
        self.dir, self.spec = load_spec(cfg)
        ev = yaml.safe_load(open(self.dir / self.spec["controls_config"]))
        self.names, self.groups, lo, hi, x0 = [], [], [], [], []
        for ctrl in ev["controls"]:
            for var in ctrl["variables"]:
                self.names.append(f"{ctrl['name']}.{var['name']}")
                self.groups.append((ctrl["name"], var["name"]))
                lo.append(float(var.get("min", ctrl["min"])))
                hi.append(float(var.get("max", ctrl["max"])))
                x0.append(float(var.get("initial_guess", ctrl.get("initial_guess"))))
        self.lo, self.hi, self.x0 = map(np.array, (lo, hi, x0))
        self.dim = len(self.names)

    def to_unit(self, x):
        return (np.asarray(x) - self.lo) / (self.hi - self.lo)

    def from_unit(self, u):
        return self.lo + np.clip(np.asarray(u), 0.0, 1.0) * (self.hi - self.lo)

    def context(self, x):
        """Jinja context in Everest's shape: {control: {variable: value}}."""
        ctx = {}
        for (grp, var), val in zip(self.groups, x):
            ctx.setdefault(grp, {})[var] = float(val)
        return ctx


# ---------------------------------------------------------------------------
# One Flow run = one NPV
# ---------------------------------------------------------------------------
class Evaluator:
    def __init__(self, cfg, prob, mock=False):
        self.cfg, self.prob, self.mock = cfg, prob, mock
        s = prob.spec
        self.run_job = prob.dir / s["run_job"] if s.get("run_job") else None
        if self.run_job is None:
            import jinja2
            self.template = jinja2.Template(
                open(prob.dir / s["template"]).read(),
                undefined=jinja2.StrictUndefined,
            )
            self.npv_job = prob.dir / s["npv_job"]
        self.links = {k: prob.dir / v for k, v in s.get("links", {}).items()}
        self.deck = f"{s['deck_name']}.DATA"
        self.command = [a.replace("{deck}", self.deck)
                        for a in cfg["simulator"]["command"]]
        self.runs_dir = HERE / cfg["runs_dir"]
        self.runs_dir.mkdir(parents=True, exist_ok=True)

    def check_inputs(self):
        if self.mock:
            return
        missing = [str(p) for p in self.links.values() if not p.exists()]
        if missing:
            msg = "Missing problem inputs: " + ", ".join(missing)
            if self.prob.spec.get("setup"):
                msg += (f"\nPrepare them once, from {self.prob.dir}:\n  "
                        + self.prob.spec["setup"])
            sys.exit(msg)
        if shutil.which(self.command[0]) is None:
            sys.exit(f"'{self.command[0]}' is not on PATH")

    def run(self, eval_id, x):
        """Run (or reuse) one evaluation. Returns dict with npv (or nan)."""
        rdir = self.runs_dir / f"eval_{eval_id:04d}"
        done = rdir / "result.json"
        if done.exists():
            res = json.load(open(done))
            if np.allclose(res["x"], x, rtol=1e-9, atol=1e-6):
                return res                      # resume: same plan already run
            shutil.rmtree(rdir)                 # different plan: redo
        rdir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        npv, status = float("nan"), "ok"
        try:
            if self.mock:
                npv = mock_npv(self.prob.to_unit(x))
            else:
                npv = self._flow_npv(rdir, x)
        except Exception as e:                  # failed run: keep going
            status = f"failed: {e}"
        res = {"eval_id": eval_id, "npv": npv, "status": status,
               "wall_s": round(time.time() - t0, 1), "x": [float(v) for v in x]}
        json.dump(res, open(done, "w"))
        return res

    def _flow_npv(self, rdir, x):
        s = self.prob.spec
        for name, src in self.links.items():
            dst = rdir / name
            if not dst.exists():
                dst.symlink_to(src)
        if self.run_job:
            for grp, vals in self.prob.context(x).items():
                (rdir / f"{grp}.json").write_text(json.dumps(vals))
            args = [a.replace("{simulator}", self.command[0])
                    for a in s.get("run_args", [])]
            with open(rdir / "run_job.log", "w") as log:
                subprocess.run([sys.executable, str(self.run_job)] + args, cwd=rdir,
                               stdout=log, stderr=subprocess.STDOUT, check=True)
        else:
            (rdir / self.deck).write_text(self.template.render(**self.prob.context(x)))
            with open(rdir / "flow.log", "w") as log:
                subprocess.run(self.command, cwd=rdir,
                               stdout=log, stderr=subprocess.STDOUT, check=True)
            subprocess.run([sys.executable, str(self.npv_job)] + s.get("npv_args", []),
                           cwd=rdir, check=True, capture_output=True)
        npv = float((rdir / "npv").read_text().split()[0])
        if not self.cfg["simulator"].get("keep_restart_files", True):
            for f in rdir.glob("*.UNRST"):
                f.unlink()
        return npv


def mock_npv(u):
    """Cheap stand-in objective for testing without Flow (MUSD)."""
    u = np.asarray(u)
    w = np.linspace(0.5, 1.5, u.size)
    return float(2000 + 300 * np.sum(w * (np.sin(3 * u) - (u - 0.4) ** 2)) / u.size * 10)


# ---------------------------------------------------------------------------
# Stopping rule
# ---------------------------------------------------------------------------
def best_curve(y):
    """Best finite value so far after each run."""
    out, best = [], -np.inf
    for v in y:
        if np.isfinite(v):
            best = max(best, v)
        out.append(best)
    return np.array(out)


def converged(y, n_design, stop):
    """True when, after the design, the best NPV has not improved by more than
    rel_tol (relative) over the last patience_runs Flow runs."""
    p = stop["patience_runs"]
    if len(y) < n_design + p:
        return False
    b = best_curve(y)
    old, new = b[-p - 1], b[-1]
    return np.isfinite(old) and (new - old) <= stop["rel_tol"] * abs(old)
