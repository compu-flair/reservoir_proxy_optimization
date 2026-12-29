#!/usr/bin/env python3
"""Report the quality of the optimum found by the Dakota proxy-based runs.

Quality = best simulated NPV reached (no proxy prediction counts); Flow runs
are shown as cost. Runs named <sampler>_s<seed> (the default tags of
dakota_opt.py) are grouped by sampler, with mean / min / max over seeds.

Optionally, results of another optimizer run elsewhere on the same case can
be shown for reference with --reference DIR [DIR ...]: each DIR is searched
for run folders holding the rendered deck and the npv file written by the NPV job
(for example an Everest output folder). Nothing is run for them here.

Writes results/report.md and results/report.png.

Usage
  python report.py -c inputs/norne_well_rates/config.yml
  python report.py -c inputs/norne_well_rates/config.yml --runs lhs_s123 mc_s123
  python report.py -c inputs/norne_well_rates/config.yml --reference /path/to/everest_output/opt1
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from problem import Problem  # noqa: E402


def natural_key(path):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", str(path))]


def read_reference(out_dir, deck):
    decks = sorted(Path(out_dir).rglob(deck), key=lambda p: natural_key(p.parent))
    npv = []
    for d in decks:
        f = d.parent / "npv"
        npv.append(float(f.read_text().split()[0]) if f.exists() else np.nan)
    return np.array(npv)


def read_proxy(res_dir):
    with open(Path(res_dir) / "evaluations.csv") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r["eval_id"]))
    y = np.array([float(r["npv_musd"]) for r in rows])
    s = Path(res_dir) / "summary.json"
    stop = json.load(open(s)).get("stop_reason", "?") if s.exists() else "unfinished"
    return y, stop


def best_so_far(y):
    out, best = [], -np.inf
    for v in y:
        if np.isfinite(v):
            best = max(best, v)
        out.append(best if np.isfinite(best) else np.nan)
    return np.array(out)


def label(tag):
    base = re.sub(r"(_s\d+)?(_mock)?$", "", tag)
    names = {"lhs": "Latin hypercube", "mc": "Monte Carlo"}
    return f"Dakota proxy, {names.get(base, base)} design"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-c", "--config", required=True,
                    help="the problem's config, e.g. inputs/norne_well_rates/config.yml")
    ap.add_argument("--runs", nargs="*", help="result tags under results/ (default: all)")
    ap.add_argument("--reference", nargs="*", default=[],
                    help="output folders of another optimizer, shown for reference")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    prob = Problem(cfg)

    res_root = HERE / cfg["output_dir"]
    res_root.mkdir(exist_ok=True)
    tags = a.runs or sorted(p.name for p in res_root.iterdir()
                             if (p / "evaluations.csv").exists() and not p.name.endswith("_mock"))

    runs = []                                   # (group, run name, y, stop reason)
    deck = prob.spec["deck_name"] + ".DATA"
    for d in a.reference:
        y = read_reference(d, deck)
        if y.size:
            runs.append(("Reference", Path(d).name, y, "its own rule"))
        else:
            print(f"No runs found under {d}")
    for t in tags:
        y, stop = read_proxy(res_root / t)
        runs.append((label(t), t, y, stop))
    if not runs:
        raise SystemExit("Nothing to compare.")

    ref_best = max((np.nanmax(y) for g, _, y, _ in runs if g == "Reference"),
                   default=None)

    L = [f"# {prob.spec.get('name', prob.dir.name)}: Dakota proxy optimization, quality of the optimum", "",
         f"Problem: {prob.dim} controls, bounds and starting plan from "
         f"`{Path(prob.spec['controls_config']).name}`, the problem's "
         "deck template, NPV job and prices. **Quality** is the best simulated NPV reached; "
         "Flow runs are shown as **cost** only.", "",
         "## Each run", "",
         "| Method | Run | Best NPV (MUSD) | Gain vs start | vs best reference run "
         "| Stopped because | Flow runs (cost) | Failed runs |",
         "|---|---|---|---|---|---|---|---|"]
    for g, name, y, stop in runs:
        best, start = np.nanmax(y), y[0]
        gain = (best / start - 1) * 100 if np.isfinite(start) and start else np.nan
        vs_ev = f"{(best / ref_best - 1) * 100:+.1f} %" if ref_best else "n/a"
        L.append(f"| {g} | {name} | **{best:,.1f}** | {gain:+.1f} % | {vs_ev} | {stop} "
                 f"| {len(y)} | {int(np.sum(~np.isfinite(y)))} |")

    groups = {}
    for g, _, y, _ in runs:
        groups.setdefault(g, []).append((np.nanmax(y), len(y)))
    if any(len(v) > 1 for v in groups.values()):
        L += ["", "## Over seeds", "",
              "| Method | Seeds | Best NPV mean (MUSD) | min | max | Flow runs, mean |",
              "|---|---|---|---|---|---|"]
        for g, v in groups.items():
            b = np.array([x[0] for x in v]); n = np.array([x[1] for x in v])
            L.append(f"| {g} | {len(v)} | **{b.mean():,.1f}** | {b.min():,.1f} "
                     f"| {b.max():,.1f} | {n.mean():.0f} |")
    else:
        L += ["", "Only one run per design: differences smaller than the run-to-run "
              "scatter are not meaningful. Run more seeds (see README)."]

    starts = [y[0] for _, _, y, _ in runs if np.isfinite(y[0])]
    if len(starts) > 1 and (max(starts) - min(starts)) > 1e-3 * abs(np.mean(starts)):
        L += ["", "**Warning:** the start-plan NPVs differ by more than 0.1 %. The runs may "
              "not use the same deck, Flow version or NPV code, so they are not comparable."]
    L += ["", "Best NPV is the best *simulated* NPV of any run. No proxy prediction is counted."]
    (res_root / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5),
                                   gridspec_kw={"width_ratios": [1, 1.4]})
    names = [f"{g}\n{n}" for g, n, _, _ in runs]
    bests = [np.nanmax(y) for _, _, y, _ in runs]
    order = np.argsort(bests)
    ax1.barh(np.array(names)[order], np.array(bests)[order], color="#3b6ea5")
    ax1.axvline(runs[0][2][0], color="k", ls="--", lw=1, label="starting plan")
    lo = min(min(bests), runs[0][2][0])
    ax1.set_xlim(lo - 0.05 * abs(lo), max(bests) * 1.02)
    ax1.set_xlabel("Best simulated NPV (million USD)")
    ax1.set_title("Quality of the optimum")
    ax1.legend(loc="lower right")
    ax1.tick_params(axis="y", labelsize=8)

    for (g, n, y, _), name in zip(runs, names):
        ax2.step(np.arange(1, len(y) + 1), best_so_far(y), where="post",
                 lw=2, label=name.replace("\n", ", "))
    ax2.set_xlabel("Flow runs (cost)")
    ax2.set_ylabel("Best NPV so far (million USD)")
    ax2.set_title("How each method got there")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(res_root / "report.png", dpi=150)
    print(f"Wrote {res_root / 'report.png'} and {res_root / 'report.md'}")


if __name__ == "__main__":
    main()
