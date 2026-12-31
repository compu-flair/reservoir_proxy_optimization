# Proxy-based optimization with Dakota & OPM Flow 

**Equivalent to the commercial AI-assisted "proxy-based" optimizers in the market.**

This repo optimizes **any objective** that a simulation run produces, over any set of controls, with a **proxy model**. Dakota fits a kriging proxy of that objective to simulator (OPM Flow) runs, optimizes the proxy, checks the proxy's best plan in the simulator (OPM Flow), and refits. The initial design is a **Latin hypercube** or **Monte Carlo** sample.

Each problem is a folder under `inputs/`. 

**Example: Well-rate optimization** on Norne (`inputs/norne_well_rates/`, NPV over 80 well-rate controls) is a use; other controls (well settings, schedules, completions) and other objectives (recovery, cumulative oil, a weighted sum, a penalized NPV) are set up the same way: see [Adding a problem](#adding-a-problem).

### How this compares

- **Commercial "AI-assisted optimizers".** The loop here (sample the controls, fit a machine-learning
  proxy of the objective, optimize the proxy, verify the best plan in the simulator, refit) is close to
  what commercial vendors sell as AI-assisted or proxy-assisted optimization. This repo does it with
  open-source tools: Dakota and OPM Flow.
- **Proxy of the objective, not of the simulator.** The proxy maps the controls directly to the one
  objective value. It doesn't predict the simulator's outputs (rates, pressures, saturations over time),
  so it can't stand in for the simulator, and a new objective means new simulator runs and a new proxy.

## The problem

The problem is read from the folder named by `problem` in the config passed with `-c`
(for Norne, `inputs/norne_well_rates/config.yml`), rather than restated here. That folder's `problem.yml`
lists its files; for Norne (paths relative to `inputs/norne_well_rates/`):

| Item | Source |
|---|---|
| 80 controls (16 wells × 5 two-year intervals), bounds, starting plan | `everest/config_opt1.yml` |
| Prediction deck | `everest/NORNE_PRED.DATA.tmpl`, rendered with Jinja2 |
| Restart from history | `data/hist/NORNE_HIST`, step 247 (linked into each run folder) |
| NPV | the case's own `everest/jobs/npv.py` with `everest/input/prices.yml` (8 % discount rate, t0 = end of history) |

Only these files are used. No Everest optimization is run here; the controls are simply written in
Everest's `controls:` format.

### Adding a problem

Create `inputs/<field>/` with the field's files and a `problem.yml` (copy `inputs/norne_well_rates/problem.yml`):

| Key | Meaning |
|---|---|
| `name` | title used in the report |
| `controls_config` | YAML file whose `controls:` block gives the controls, bounds and starting plan |
| `template` | Jinja2 deck template; control values are available as `{{ <control>.<variable> }}` |
| `deck_name` | the rendered deck is `<deck_name>.DATA`; the simulator command's `{deck}` becomes this |
| `links` | `{name in run folder: path in the problem folder}`, symlinked into every run folder |
| `npv_job`, `npv_args` | the objective: a Python script run in the run folder after the simulator; it must write a file `npv` whose first token is the objective value. The names say NPV because of the Norne case, but any number works |
| `run_job`, `run_args` | instead of `template`, `npv_job` and `npv_args`, for a problem with its own forward model: a Python script that reads the controls from `<control>.json` files in the run folder, as in Everest, runs the simulator and writes `npv`. `{simulator}` in `run_args` becomes the simulator in the config |
| `setup` | (optional) command that prepares missing linked inputs, shown if they are missing |

Then copy `inputs/norne_well_rates/config.yml` to `inputs/<field>/config.yml`, set `problem: inputs/<field>` in it, and
give it its own `output_dir` and `runs_dir` (e.g. `results/<field>`, `runs/<field>`), because run names repeat
across problems. These paths are relative to the repo root. Pass the config with `-c`.

The optimizer **maximizes** the single number the objective script writes; to minimize something, write its negative. Everest objective weights and
input/output constraints in the controls file are not used: put a weighting or a penalty in the
objective script instead.

## The algorithm

`dakota_opt.py` runs Dakota 6.24 in three stages:

1. **Starting plan.** The case's initial guesses are run once (run 0).
2. **Initial design.** A Dakota `sampling` study of 96 plans over the 80 controls, scaled to [0, 1]:
   `sample_type lhs` (Latin hypercube, `--sampler lhs`) or `random` (Monte Carlo, `--sampler mc`).
   8 Flow runs at a time. 96 is a low-cost setting, not a recommendation: see [Best practices](#best-practices).
3. **Proxy loop** (`surrogate_based_global`):
   - fit a Surfpack kriging proxy with a linear trend to all runs so far;
   - maximize NPV on the proxy with a genetic algorithm (`soga`: population 100, 5,000 proxy
     evaluations);
   - run the proxy's best plan in Flow, add it to the training set, refit;
   - repeat until the stopping rule is met. Each iteration is one Flow run.

The answer is the plan with the highest **simulated** NPV; a proxy prediction never counts.

The Dakota input files are written to `results/<run>/dakota_work/` (`design.in`, `sbgo.in`), next to
Dakota's outputs and logs, so they can be read and rerun by hand.

### Stopping rule

The run stops when **the best simulated NPV has not improved by more than 10⁻⁴ (relative) over the last
40 Flow runs**. A cap of 1,000 Flow runs is only a safety net. Dakota's `surrogate_based_global` has no
convergence test of its own, so `dakota_opt.py` watches the runs and stops Dakota when the rule is met.
Settings are under `stopping` in the problem's `config.yml`.

The window (`patience_runs`) matters: a run stopped too early reports an unfinished optimization. If the
best-so-far curve in `report.png` is still rising at the end, raise `patience_runs` and rerun. Finished
Flow runs are reused.

### Why `surrogate_based_global` and not `efficient_global`

Dakota's `efficient_global` is adaptive kriging (EGO): it picks each new plan by expected improvement,
which uses the proxy's uncertainty as well as its prediction. It searches expected improvement with the
DIRECT algorithm, which Dakota limits to 64 variables. This case has 80 controls, so `efficient_global`
stops with an error; this was checked on Dakota 6.16 and 6.24.

To see it yourself, `ego_check.py` writes an `efficient_global` input for the same problem (same
controls, bounds and Flow driver):

```bash
python ego_check.py -c inputs/norne_well_rates/config.yml
cd results/ego_check/dakota_work
dakota -i ego.in -o ego.out
# Error (NCSUOptimizer): 80 variables specified exceeds NCSU DIRECT limit of 64 variables.
```

Dakota stops before it runs a single Flow job, so this check needs neither Flow nor the history run.

`surrogate_based_global` searches the proxy with a genetic algorithm, which has no such limit. For the
same reason its kriging fit uses `optimization_method = 'local'`: the default global fit also uses DIRECT.

**With 64 controls or fewer**, both methods run. `surrogate_based_global` simulates the plan with the best
prediction; `efficient_global` also favours plans where the proxy is uncertain. On test functions with 5 to 10
controls, the best prediction beat expected improvement in most cases
([Rehbach et al., 2020](https://arxiv.org/abs/2001.02957)), so `surrogate_based_global` is a good default from
5 controls on. For up to 3 controls, `efficient_global` is the better choice.

## Requirements

- OPM Flow on your `PATH`.
- Python 3 with `pip install -r requirements.txt`. This installs `itis-dakota`, a pip build of Dakota 6.24
  that provides the `dakota` command. That wheel was tested on Linux. On macOS (6.24.19), its `dakota`
  launcher fails: run it with the Python of the environment you installed it in, and make
  `libpython3.x.dylib` findable under the name `Python` (e.g. a symlink named `Python` in a folder on
  `DYLD_LIBRARY_PATH`). Sandia's own Dakota builds also work: pass `--dakota /path/to/dakota`.

## How to run

```bash
# 0. Once: run the history that every plan restarts from (the `setup` in problem.yml;
#    creates inputs/norne_well_rates/data/hist/)
(cd inputs/norne_well_rates/data && flow NORNE_HIST.DATA --output-dir=hist)

# 1. Optimize, from the repo root
python dakota_opt.py -c inputs/norne_well_rates/config.yml --sampler lhs       # Latin hypercube design
python dakota_opt.py -c inputs/norne_well_rates/config.yml --sampler mc        # Monte Carlo design

# 2. Report
python report.py -c inputs/norne_well_rates/config.yml
```

Options for `dakota_opt.py`:
- `-c FILE` selects the problem's config (required, also for `report.py` and `ego_check.py`).
- `--seed S` sets the seed for the design and the genetic algorithm (default 123).
- `--n-initial N` sets the size of the initial design. The minimum is 81 for Norne: the kriging proxy with a
  linear trend needs one more point than there are controls. For how many to use, see [Best practices](#best-practices).
- `--max-runs N` changes the safety cap.
- `--tag NAME` names the run. The default is `<sampler>_s<seed>`, e.g. `lhs_s123`.
- `--design-only` stops after the starting plan and the initial design.
- `--design-from TAG` starts from the starting plan and initial design of run `TAG` instead of running them.
- `--dakota PATH` points to a Dakota executable that isn't on `PATH`.

Re-running a command **resumes** it: Flow runs already finished for the same plan are reused.

**Several seeds.** The design and the genetic algorithm are random, so one run can be lucky or unlucky.
`report.py` groups runs named `<sampler>_s<seed>` and reports mean, min and max best NPV:

```bash
for s in 123 124 125; do python dakota_opt.py -c inputs/norne_well_rates/config.yml --sampler lhs --seed $s; done
python report.py -c inputs/norne_well_rates/config.yml
```

**One design for several seeds.** Seeds can also share one initial design, so that they differ only in the genetic algorithm. This
saves the Flow runs of the other designs:

```bash
python dakota_opt.py -c inputs/norne_well_rates/config.yml --sampler lhs --design-only --tag design
for s in 123 124 125; do python dakota_opt.py -c inputs/norne_well_rates/config.yml --seed $s --design-from design; done
```

**Reference results.** To show results of another optimizer run elsewhere on the same case next to these,
pass its output folder: `python report.py -c inputs/norne_well_rates/config.yml --reference <folder>`. `report.py` only reads the `npv` files in
that folder; it doesn't run anything.

**Test without Flow.** `python dakota_opt.py -c inputs/norne_well_rates/config.yml --mock --n-initial 88 --max-runs 120` runs everything on a
synthetic objective in a few minutes.

## Best practices

The commands use the Norne case. The numbers are starting values, not guarantees.

### Before the first run

- **Keep the number of controls low.** The runs needed for a good proxy grow with it. Start with long control
  periods, and set realistic bounds.
- **Start from the best plan you know.** The starting plan in the controls file is run first and is part of the
  proxy's training data.
- **Put the field limits in the objective.** A plan that breaks a pressure or capacity limit is useless even if
  its NPV is high. Penalize it in the objective script.
- **Repair invalid plans** (such as a well outside the active grid) in your forward model (`run_job`): move them
  to the nearest valid plan and record the plan that was really run. Round ordered whole-number controls, such as
  grid cells, there too. Controls without an order, such as well types, don't suit this proxy.

### Initial design

- **Use a Latin hypercube** (`--sampler lhs`). It spreads the values of every control evenly over its range.
- **Plan about 10 runs per control**, the usual rule
  ([Loeppky et al., 2009](https://www.asc.ohio-state.edu/statistics/comp_exp/jour.club/LoeppkySacksWelch_TNX2009.pdf)),
  if you can afford it: about 800 for Norne. The rule was studied for up to 20 controls. Fewer can work, because the
  loop keeps adding runs where the good plans are: a [study on the Egg model](https://arxiv.org/abs/2206.03127)
  with 144 controls started from 200 runs. The default of 96 is close to the minimum.
- **Keep runs for the proxy loop.** `max_flow_runs` includes the design, so raise it with a large design.
- **Check the design before you go on.** Run it alone:

  ```bash
  python dakota_opt.py -c inputs/norne_well_rates/config.yml --sampler lhs --n-initial 800 --design-only --tag design
  ```

  The NPV printed for the starting plan must match the value you know for it. Then look for failed runs
  (`nan` in `results/design/evaluations.csv`). If they are all in one part of the range, the proxy learns
  nothing useful there: fix the cause first.

### Proxy loop

- **Run about 5 seeds from one design, at the same time.** The loop can get stuck near one good plan, and each
  one runs only one Flow job at a time:

  ```bash
  for s in 123 124 125 126 127; do
    python dakota_opt.py -c inputs/norne_well_rates/config.yml --seed $s --design-from design --max-runs 1500 &
  done
  wait
  ```

  If the best plans of the seeds differ much, the search has not converged.
- **Compare predicted and simulated NPV** of the plans the proxy proposed. This shows the proxy's error where it
  matters, near the good plans:

  ```bash
  cd results/lhs_s123/dakota_work
  for n in $(seq 1 $(ls finaldatatruth*.dat | wc -l)); do     # iteration, predicted, simulated
    echo "$n $(awk '{print -$NF}' finaldata$n.dat) $(awk '{print -$NF}' finaldatatruth$n.dat)"
  done
  ```

  The difference should shrink. If it doesn't, the proxy isn't learning where it matters: use a larger design.
  A simulated value of 0 is a failed run. Don't judge the proxy by its fit to its own training runs: kriging
  passes through them.
- **Time one proxy fit** on the machine that will run the searches before you estimate the duration. The fit time
  grows quickly with the number of runs.
- **On Linux, use OpenBLAS for large designs.** The `itis-dakota` package brings a slow linear algebra library.
  With 1,029 plans and 96 controls, one fit took 6-7 minutes with it and 1.5 minutes with OpenBLAS (Ubuntu
  package `libopenblas0-pthread`). Put the settings before the `python dakota_opt.py` command:

  ```bash
  X=/usr/lib/x86_64-linux-gnu/openblas-pthread
  OPENBLAS_NUM_THREADS=3 LD_PRELOAD="$X/libblas.so.3 $X/liblapack.so.3" python dakota_opt.py ...
  ```

  Keep it away from the simulator: set `command: ["env", "-u", "LD_PRELOAD", "flow", "{deck}", "--output-dir=."]` in
  the config. With your own `run_job`, unset `LD_PRELOAD` in that script instead. Choose the threads so that
  seeds × threads fits the cores, with room for Flow.


## Outputs

| Path | Content |
|---|---|
| `runs/<run>/eval_NNNN/` | one Flow run: the rendered deck, `flow.log`, `npv`, `result.json` |
| `results/<run>/evaluations.csv` | every Flow run: phase (start/design/sbgo), simulated NPV, best so far, wall time, all 80 controls |
| `results/<run>/summary.json` | best NPV and its controls, why the run stopped |
| `results/<run>/dakota_work/` | Dakota's input files, outputs, logs and tabular data |
| `results/report.md`, `results/report.png` | best simulated NPV per run and per design over seeds, gain over the starting plan, best-so-far curves against Flow runs |

## Files

| File | Role |
|---|---|
| `inputs/<field>/` | one problem: `problem.yml`, controls file, deck template, NPV job, prices, field data (`inputs/norne_well_rates/LICENSE.md` covers the Norne data) |
| `inputs/<field>/config.yml` | how to run that problem, passed with `-c`: problem folder to run, simulator command, design, Dakota and stopping settings |
| `dakota_opt.py` | writes the Dakota inputs, runs the three stages, applies the stopping rule |
| `dakota_driver.py` | the analysis driver Dakota calls for each Flow run |
| `problem.py` | reads the problem from `problem.yml`; renders the deck, runs the simulator and the NPV job |
| `report.py` | summary table and plots |
| `ego_check.py` | writes an `efficient_global` (EGO) input for the same problem, to check the 64-variable limit |

## Notes

- **Wall time.** The proxy loop runs one Flow job per iteration (a limit of `surrogate_based_global`), so
  it takes longer in wall time than the design stage, which runs 8 at a time.
- **Failed runs.** A failed Flow run is logged with no NPV and returned to Dakota as NPV = 0, so the
  proxy treats it as a poor plan. `report.py` counts failed runs.
- **Disk.** `keep_restart_files: false` deletes each run's `.UNRST` after its NPV is read. The NPV doesn't
  depend on it.

## Acknowledgments

This repo is a thin layer over two open-source projects, which do the real work:

- **[Dakota](https://dakota.sandia.gov)**, developed at **Sandia National Laboratories**, provides the
  sampling designs, the Surfpack kriging proxy and the proxy-based optimization loop.
- **[OPM Flow](https://opm-project.org)**, the reservoir simulator of the Open Porous Media (OPM)
  initiative, developed with major support from **Equinor**, runs every plan.

The Norne field data was released by Equinor and its partners; see `inputs/norne_well_rates/LICENSE.md`.
