"""
Checks the output folder of a test run: one embedding per configuration (one finite row per donor),
AMI + ASW for every configuration x label, and the figure. Prints a PASS/FAIL/SKIP table.

    python benchmarking/tests/check_outputs.py --out <test output> --expect <configs...> [--skipped <configs...>]

Exit code 0 only if every expected configuration passes.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

LABELS = ["disease", "batch", "sex"]
METRICS = ["AMI", "ASW"]


def log_tail(out: Path, config: str, n=15):
    meth = config.split("-")[0]
    log = out / "logs" / f"{meth}.log"
    if not log.exists():
        return "    (no log)"
    lines = log.read_text(errors="replace").splitlines()
    return "\n".join("    | " + s for s in lines[-n:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--expect", nargs="*", default=[])
    ap.add_argument("--skipped", nargs="*", default=[], help="configs not run on purpose (reported as SKIP)")
    args = ap.parse_args()
    out = args.out

    samples = pd.read_csv(out / "input" / "samples.csv", index_col=0)
    mpath = out / "metrics" / "metrics_long.csv"
    metrics = pd.read_csv(mpath) if mpath.exists() else pd.DataFrame(columns=["method", "label", "metric", "value"])

    rows, ok_all = [], True
    for c in args.expect:
        f = out / "embeddings" / f"{c}.csv"
        problems = []
        if not f.exists():
            problems.append("no embedding")
        else:
            e = pd.read_csv(f, index_col=0)
            if set(e.index.astype(str)) != set(samples.index.astype(str)):
                problems.append(f"rows {len(e)} != {len(samples)} donors")
            if e.shape[1] == 0 or not np.isfinite(e.to_numpy(dtype=float)).all():
                problems.append("empty or non-finite values")
            m = metrics[metrics["method"] == c]
            have = {(r.label, r.metric) for r in m.itertuples() if np.isfinite(r.value)}
            miss = [f"{l} {k}" for l in LABELS for k in METRICS if (l, k) not in have]
            if miss:
                problems.append("missing scores: " + ", ".join(miss))
        status = "PASS" if not problems else "FAIL"
        ok_all &= not problems
        rows.append((c, status, "; ".join(problems) or f"{e.shape[1]} dims, {len(LABELS) * 2} scores"))
    rows += [(c, "SKIP", "not run (see above)") for c in args.skipped]

    fig = out / "figures" / "disease_vs_batch.png"
    rows.append(("figure", "PASS" if fig.exists() else "FAIL", str(fig)))
    ok_all &= fig.exists()

    print("\n" + "=" * 78 + "\nTest results\n" + "=" * 78)
    for c, s, msg in rows:
        print(f"  {s:<5} {c:<20} {msg}")
        if s == "FAIL" and c != "figure":
            print(log_tail(out, c))
    n_pass = sum(s == "PASS" for _, s, _ in rows)
    n_fail = sum(s == "FAIL" for _, s, _ in rows)
    print(f"\n{n_pass} passed, {n_fail} failed, {len(args.skipped)} skipped")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
