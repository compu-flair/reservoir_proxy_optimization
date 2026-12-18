# Norne well-rate optimization with Everest

This case optimizes 10 years of well controls on the Norne field model with
[Everest](https://github.com/equinor/everest), using [OPM Flow](https://opm-project.org) as the simulator. The goal is to maximize the discounted net present value (NPV) of the field.

Norne is a real oil field in the Norwegian Sea. Its full-field simulation model was published by Statoil (now Equinor) and NTNU for the SPE Applied Technology Workshop 2013, and is distributed in [OPM's `opm-data`](https://github.com/OPM/opm-data) repository.

## The problem

- **History:** the published model runs from 6 November 1997 to 1 December 2006 with the field's recorded production and injection.
- **Prediction:** each candidate plan restarts from the end of history (report step 247) and runs to 1 January 2017, with monthly report steps.
- **Wells:** 11 producers and 5 injectors stay open. The other 20 wells in the model are shut for the whole prediction.
- **Controls:** the 10 years are split into 5 two-year intervals (`y1` … `y5`). Each well gets one value per interval, so there are 16 × 5 = **80 controls**:

| Control | Wells | Unit | Bounds |
|---|---|---|---|
| Producer minimum bottom-hole pressure (`prod_bhp`) | B-1BH, B-2H, B-3H, B-4DH, D-1CH, D-2H, D-3BH, E-1H, E-2AH, E-3CH, K-3H | bar | 60 – 250 |
| Gas injection rate | C-1H | Sm³/day | 0 – 4,500,000 |
| Gas injection rate | C-3H | Sm³/day | 0 – 5,500,000 |
| Gas injection rate | C-4AH | Sm³/day | 0 – 600,000 |
| Water injection rate | F-1H | Sm³/day | 0 – 17,000 |
| Water injection rate | F-2H | Sm³/day | 0 – 10,000 |

Injectors also have a 600 bar bottom-hole pressure limit, which can cut a rate below the value set by the control.

### Objective: NPV

The NPV is computed from field cumulative volumes by `everest/jobs/npv.py`:

$$
\text{NPV} = \sum_n \frac{\sum_k p_k \, \Delta V_{k,n}}{(1+b)^{(t_n - t_0)/365.24}}
$$

Here $\Delta V_{k,n}$ is the increase of field total $k$ over report step $n$, $p_k$ is its price, $b$ is the yearly discount rate, and $t_0$ is the end of history. Only the prediction period counts. Prices are in `everest/input/prices.yml`:

| Field total | Meaning | USD per Sm³ |
|---|---|---|
| FOPT | oil produced | +377 (≈ 60 USD/bbl) |
| FGPT | gas produced | +0.10 |
| FWPT | water produced | −6.0 |
| FGIT | gas injected | −0.12 |
| FWIT | water injected | −6.0 |

The discount rate is 8 % per year. The NPV is reported in million USD. These prices are illustrative placeholders, not Norne's actual economics.

### Optimizer

Everest's default gradient-based optimizer, `optpp_q_newton` (a quasi-Newton method), with gradients estimated from 7 perturbed runs per batch. The run stops after 80 batches or at a relative improvement below 10⁻⁴. Random seed 123; 8 Flow runs at a time.

## Folder layout

```
1_norne_well_rates/
├── data/
│   ├── NORNE_HIST.DATA         history deck
│   └── INCLUDE/                grid, faults, rock, fluid, VFP tables, history schedule
└── everest/
    ├── config_opt1.yml         Everest config: controls, bounds, optimizer, forward model
    ├── NORNE_PRED.DATA.tmpl    prediction deck, with a placeholder for each control
    ├── jobs/npv.py             NPV forward-model job
    └── input/prices.yml        prices and discount rate
```

## Requirements

- [OPM Flow](https://opm-project.org/?page_id=36), with `flow` on your `PATH`
- [Everest](https://github.com/equinor/everest) (part of the `ert` package)
- Python 3 with `numpy`, `pyyaml` and `resdata`

## How to run


### From the command line

**1. Run the history once.** Every plan restarts from it. This writes `data/hist/`
(about 320 MB) and takes a few minutes on one core.

```bash
cd data
flow NORNE_HIST.DATA --output-dir=hist
```

**2. Run the optimization.**

```bash
cd ../everest
everest run config_opt1.yml
```

Each Flow run renders `NORNE_PRED.DATA` from the template with the current controls, then
`npv.py` writes the NPV that Everest maximizes. Results go to `everest/everest_output/opt1/`.
To run fewer Flow jobs at a time, lower `simulator.queue_system.max_running` in the config.


### In the CompuFlair app

The app at [reservoir.compu-flair.com](https://reservoir.compu-flair.com) runs this case for you, with Flow
and Everest on its servers. Nothing needs to be installed.

**Anyone with a record of working in the oil and gas industry can use the platform for free. If interested, please send your gmail address (that you need to sign-in and to setup google cloud) in a LinkedIn DM to the following account.**
LinkedIn account: https://www.linkedin.com/in/ardavan-borzou/

**1. Upload the case.** Sign in, then upload the whole `1_norne_well_rates` folder with the folder button (📁).
Leave out `data/hist/` and `everest/everest_output/` if you have them: the app makes its own.

**2. Ask the assistant to reproduce the optimization**, for example:
*"Reproduce the Everest optimization in everest/config_opt1.yml."* The assistant then:
- runs `data/NORNE_HIST.DATA` once, as step 1 of the command-line instructions above (it shows in the **Runs** tab);
- reads `jobs/npv.py` and `input/prices.yml`, and sets up the app's NPV with the same prices, discount rate,
  start date (the end of history) and discounting;
- imports `config_opt1.yml`: the 80 controls, their bounds and starting values, the optimizer settings and the
  random seed carry over unchanged.

**3. Approve the settings.** The imported settings appear as one proposed file in the **Edits** tab. Read them
and approve them.

**4. Check the starting plan.** The app tests the prediction deck at the controls' starting values and at their
bounds. Then it runs the starting plan once and gives its NPV. It also runs your `npv.py` once on that run and
compares the two NPVs. They must agree, or the app refuses to start the optimization. In our run both gave
1,855 million USD (see the version note under [Result](#result)).

**5. Start it.** The **Optimize** tab shows the estimate: the number of runs, the hours and the maximum cost.
Start the optimization there with **Approve**; the tab shows its progress. When it finishes, the assistant runs the best
plan again and compares it with the starting plan.

How this differs from running it yourself: the app reads the config but does not run it, and it does not run
`npv.py` inside the optimization. It turns the config into its own settings and computes the NPV with its own
code, which is why it checks that code against `npv.py` in step 4. `simulator.max_running` is not used: the
app decides how many runs go at once, which changes only how fast the optimization runs, not its results.

## Result

With 80 batches, and 297 Flow runs, this Everest config raised the NPV from **1,858 million USD** for the starting plan to **2,660 million USD**, an increase of 43 %. 
Note: Optimizer results can vary slightly with the Flow and Everest versions.

## License and credit

The Norne model data is © 2015 Statoil (now Equinor) and is licensed under the Open Database License (ODbL). See [LICENSE.md](LICENSE.md) for details and the list of changes made to the published model.
