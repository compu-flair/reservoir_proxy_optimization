#!/usr/bin/env python
"""Discounted NPV of one Flow run, for Everest (Norne well-rate optimization).

NPV = sum_n sum_k price_k * dV_k,n / (1+b)^((t_n - t_0)/365.24), with dV_k,n the increment of the
field cumulative summary vector k (FOPT, FGPT, ...) over report step n, and price_k, b from the
prices YAML. With --start-case (the run this one restarts from), t_0 is the end of that run and
the increments start from its final cumulative volumes, so only the prediction period counts;
otherwise t_0 is the start of the run and the cumulative volumes start at 0. Writes the NPV in
million USD to --out, which Everest reads as the objective value.
"""
import argparse

import numpy as np
import yaml
from resdata.summary import Summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-s", "--summary", required=True, help="Flow case base name (e.g. NORNE_PRED)")
    ap.add_argument("-p", "--prices", required=True, help="prices YAML")
    ap.add_argument("-o", "--out", required=True, help="output file read by Everest")
    ap.add_argument("--start-case", help="case this run restarts from (e.g. hist/NORNE_HIST)")
    args = ap.parse_args()

    with open(args.prices) as f:
        econ = yaml.safe_load(f)
    s = Summary(args.summary, include_restart=False)
    dates = np.array(s.report_dates, dtype="datetime64[D]")
    if args.start_case:
        s0 = Summary(args.start_case)
        t0 = np.datetime64(s0.end_date, "D")
        cum0 = {k: float(s0.numpy_vector(k, report_only=True)[-1]) for k in econ["prices"]}
    else:
        t0 = np.datetime64(s.start_date, "D")
        cum0 = {k: 0.0 for k in econ["prices"]}
    years = (dates - t0).astype(float) / 365.24
    cash = np.zeros(len(dates))
    for key, price in econ["prices"].items():
        cum = np.asarray(s.numpy_vector(key, report_only=True), dtype=float)
        cash += price * np.diff(np.concatenate([[cum0[key]], cum]))
    npv = float(np.sum(cash / (1.0 + econ["discount_rate"]) ** years))
    with open(args.out, "w") as f:
        f.write(f"{npv / 1e6:.9g}\n")


if __name__ == "__main__":
    main()
