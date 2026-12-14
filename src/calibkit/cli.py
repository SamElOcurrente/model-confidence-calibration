from __future__ import annotations

import argparse

import pandas as pd

from .methods import load_calibrator, make_calibrator
from .metrics import (
    brier_score,
    expected_calibration_error,
    max_calibration_error,
    negative_log_likelihood,
)


def _read(path: str):
    df = pd.read_csv(path)
    w = df["weight"] if "weight" in df else None
    return df, df["confidence"].to_numpy(), df["correct"].to_numpy(), w


def report(conf, correct, w) -> dict:
    return {
        "ece": expected_calibration_error(conf, correct, w),
        "mce": max_calibration_error(conf, correct, w),
        "brier": brier_score(conf, correct, w),
        "nll": negative_log_likelihood(conf, correct, w),
    }


def main() -> None:
    ap = argparse.ArgumentParser(prog="calibkit")
    sub = ap.add_subparsers(dest="cmd", required=True)
    ev = sub.add_parser("evaluate")
    ev.add_argument("--csv", required=True)
    ev.add_argument("--plot")
    fit = sub.add_parser("fit")
    fit.add_argument("--csv", required=True)
    fit.add_argument("--method", default="beta", choices=["platt", "beta", "isotonic", "histogram"])
    fit.add_argument("--output", required=True)
    app = sub.add_parser("apply")
    app.add_argument("--csv", required=True)
    app.add_argument("--calibrator", required=True)
    app.add_argument("--output", required=True)
    args = ap.parse_args()

    if args.cmd == "evaluate":
        _, conf, correct, w = _read(args.csv)
        print(pd.Series(report(conf, correct, w)).round(4).to_string())
        if args.plot:
            from .plots import reliability_diagram

            reliability_diagram({"model": (conf, correct, w)}, args.plot)
    elif args.cmd == "fit":
        _, conf, correct, w = _read(args.csv)
        cal = make_calibrator(args.method).fit(conf, correct, w)
        cal.save(args.output)
        print("before:", report(conf, correct, w))
        print("after: ", report(cal.predict(conf), correct, w))
    else:
        df = pd.read_csv(args.csv)
        df["calibrated"] = load_calibrator(args.calibrator).predict(df["confidence"].to_numpy())
        df.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
