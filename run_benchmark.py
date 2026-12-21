"""
FLOREN sample-embedding benchmark: one command from an h5ad to AMI/ASW scores and figures.

    python run_benchmark.py --h5ad data.h5ad --out results/ \
        --sample donor_id --disease disease --batch batch --sex sex --celltype cell_type

Steps
  0. prepare   standardised copy of the input (methods/prepare_input.py)  -> <out>/input/
  1. methods   every method and configuration, each in its own environment -> <out>/embeddings/<name>.csv
  2. metrics   AMI + ASW of every embedding for every label column         -> <out>/metrics/
  3. plot      disease vs batch (or --nuisance) AMI/ASW figure            -> <out>/figures/

Run it with the `bench` environment's Python (envs/setup_envs.sh creates all environments).
Finished embeddings are skipped, so re-running after a crash or a time limit resumes; --force redoes them.
A method that fails is reported and the others still run.

Methods and configurations run by default (see README.md for every setting):
    PULSAR      PULSAR-pbmc, PULSAR-aligned                       GPU required
    MrVI        MrVI-u, MrVI-z                                    CPU (GPU optional)
    CloudPred   CloudPred                         supervised      CPU
    GloScope    GloScope                                          CPU (R)
    SampleCLR   SampleCLR-unsup, -bc, -bc-sup, -sup                GPU recommended
    scFeatures  scFeatures                        needs --celltype CPU (R)
    Pseudobulk  Pseudobulk, Pseudobulk-XGB        XGB supervised  CPU
    FLOREN      FLOREN-ssl, FLOREN-softmax        softmax superv. GPU recommended
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
M = HERE / "methods"

METHODS = {
    "PULSAR":     dict(env="pulsar", script="run_pulsar.py", gpu="required",
                       configs=["PULSAR-pbmc", "PULSAR-aligned"]),
    "MrVI":       dict(env="mrvi", script="run_mrvi.py", gpu="optional", configs=["MrVI-u", "MrVI-z"]),
    "CloudPred":  dict(env="cloudpred", script="run_cloudpred.py", gpu="no", configs=["CloudPred"]),
    "GloScope":   dict(env="R", script="run_gloscope.R", gpu="no", configs=["GloScope"]),
    "SampleCLR":  dict(env="sampleclr", script="run_sampleclr.py", gpu="recommended",
                       configs=["SampleCLR-unsup", "SampleCLR-bc", "SampleCLR-bc-sup", "SampleCLR-sup"]),
    "scFeatures": dict(env="R", script="run_scfeatures.R", gpu="no", configs=["scFeatures"]),
    "Pseudobulk": dict(env="pseudobulk", script="run_pseudobulk.py", gpu="no",
                       configs=["Pseudobulk", "Pseudobulk-XGB"]),
    "FLOREN":     dict(env="floren", script="run_floren.py", gpu="recommended",
                       configs=["FLOREN-ssl", "FLOREN-softmax"]),
}
NEEDS_BATCH = {"SampleCLR-bc", "SampleCLR-bc-sup"}

# --quick: tiny settings that only check every step runs (used by tests/run_tests.sh); scores are meaningless
QUICK = {
    "PULSAR":     ["--resample_num", "2", "--sample_cell_num", "64", "--uce_batch_size", "16"],
    "MrVI":       ["--max_epochs", "2", "--n_hvg", "0"],
    "CloudPred":  ["--centers", "2", "--dim", "10"],
    "SampleCLR":  ["--epochs1", "2", "--epochs2", "2", "--n_hvg", "200", "--cells_per_sample", "50", "100"],
    "Pseudobulk": ["--n_trials", "2", "--n_estimators_max", "20"],
    "FLOREN":     ["--ae_epochs", "2", "--gnn_epochs", "2", "--patience", "2", "--n_batch", "2"],
    "GloScope":   dict(N_PCS="10", N_HVG="200"),
    "scFeatures": dict(FEATURE_TYPES="proportion_raw,pathway_mean"),
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group("input")
    g.add_argument("--h5ad", required=True, type=Path, help="cell-level h5ad with raw counts")
    g.add_argument("--out", required=True, type=Path, help="output folder")
    g.add_argument("--sample", nargs="+", required=True,
                   help="obs column(s) identifying a sample/donor (several are joined with '_')")
    g.add_argument("--disease", required=True, help="obs column with the disease / condition label")
    g.add_argument("--batch", default=None, help="obs column with the batch (x axis of the default figure)")
    g.add_argument("--sex", default=None, help="obs column with sex (scored like any other label)")
    g.add_argument("--labels", nargs="*", default=[], help="any other sample-level obs columns to score")
    g.add_argument("--celltype", default=None, help="obs column with cell types (needed by scFeatures)")
    g.add_argument("--counts", default="auto",
                   help="where the RAW counts are: layer name, 'raw', 'X' or 'auto' "
                        "(layers raw_counts/counts, then .raw, then .X)")
    g.add_argument("--normalized", default="compute",
                   help="where the NORMALISED counts are: layer name, 'raw', 'X' or 'compute' "
                        "(library size 1e4 + log1p of the raw counts; default)")
    g.add_argument("--pca", default="auto",
                   help="cell PCA, e.g. Harmony-corrected: obsm key (e.g. X_pca_harmony), 'auto' "
                        "(obsm['X_pca'] if present) or 'none' (each method computes its own)")
    g.add_argument("--gene-symbols", default=None, help="var column with gene symbols if var_names are Ensembl")
    g.add_argument("--min-cells", type=int, default=0, help="drop samples with fewer cells")
    r = p.add_argument_group("what to run")
    r.add_argument("--methods", nargs="+", default=None,
                   help="methods and/or configurations to run (default: all), e.g. MrVI PULSAR-pbmc")
    r.add_argument("--skip", nargs="+", default=[], help="methods/configurations to leave out")
    r.add_argument("--nuisance", nargs="+", default=None,
                   help="label column(s) on the x axis of the figure (default: --batch)")
    r.add_argument("--force", action="store_true", help="recompute embeddings that already exist")
    r.add_argument("--only", choices=["prepare", "methods", "metrics", "plot"], default=None,
                   help="run a single step")
    r.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    r.add_argument("--quick", action="store_true",
                   help="tiny settings (few epochs/trials) to test that every step runs; scores are meaningless")
    e = p.add_argument_group("environments")
    e.add_argument("--envs", type=Path, default=HERE / ".envs", help="folder made by envs/setup_envs.sh")
    e.add_argument("--tools", type=Path, default=HERE / ".tools", help="folder made by envs/setup_envs.sh")
    e.add_argument("--python", action="append", default=[], metavar="ENV=PATH",
                   help="use this interpreter for an environment, e.g. --python floren=/opt/conda/envs/hgt_env/bin/python")
    e.add_argument("--rscript", default=None, help="Rscript to use (default: Rscript on PATH)")
    e.add_argument("--n-cores", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)),
                   help="cores for GloScope / scFeatures / XGBoost")
    return p.parse_args()


def env_python(name: str, args) -> str:
    over = dict(s.split("=", 1) for s in args.python)
    if name in over:
        return over[name]
    roots = [args.envs / name] + ([args.tools / "PULSAR" / ".venv"] if name == "pulsar" else [])
    for root in roots:
        for rel in ("bin/python", "Scripts/python.exe"):
            if (root / rel).exists():
                return str(root / rel)
    raise FileNotFoundError(f"environment '{name}' not found in {args.envs} "
                            f"(run envs/setup_envs.sh {name}, or pass --python {name}=<path>)")


def select(args) -> dict[str, list[str]]:
    wanted = set(args.methods) if args.methods else None
    skip = set(args.skip)
    plan = {}
    for meth, spec in METHODS.items():
        cfgs = []
        for c in spec["configs"]:
            if wanted is not None and meth not in wanted and c not in wanted:
                continue
            if meth in skip or c in skip:
                continue
            if c in NEEDS_BATCH and not args.batch:
                print(f"[skip] {c}: needs --batch")
                continue
            if meth == "scFeatures" and not args.celltype:
                print("[skip] scFeatures: needs --celltype")
                continue
            cfgs.append(c)
        if cfgs:
            plan[meth] = cfgs
    unknown = (wanted or set()) | skip
    unknown -= set(METHODS) | {c for s in METHODS.values() for c in s["configs"]}
    if unknown:
        raise SystemExit(f"unknown method/configuration names: {sorted(unknown)}")
    return plan


def command(meth: str, cfgs: list[str], args):
    spec, out = METHODS[meth], str(args.out.resolve())
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    if spec["env"] == "R":
        rscript = args.rscript or shutil.which("Rscript") or "Rscript"
        rlib = args.envs / "Rlib"
        if rlib.exists():
            env["R_LIBS_USER"] = str(rlib)
        env.update(N_CORES=str(args.n_cores), SEED="0")
        if args.quick:
            env.update(QUICK[meth])
        return [rscript, str(M / spec["script"]), out], env
    cmd = [env_python(spec["env"], args), str(M / spec["script"]), "--out", out]
    if meth == "PULSAR":
        cmd += ["--pulsar_home", str(args.tools / "PULSAR"), "--models_dir", str(args.tools / "hf_models")]
        env.update(HF_HOME=str(args.tools / "hf_cache"), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    if meth == "FLOREN":
        cmd += ["--floren_home", str(args.tools / "FLOREN")]
    if meth == "Pseudobulk":
        cmd += ["--n_jobs", str(args.n_cores)]
    if meth not in ("CloudPred",):
        cmd += ["--configs", *cfgs]
    if args.quick:
        cmd += QUICK[meth]
    return cmd, env


def run_step(name, cmd, env, log_path: Path, dry: bool) -> tuple[str, float]:
    print(f"\n=== {name}\n    {' '.join(cmd)}\n    log: {log_path}", flush=True)
    if dry:
        return "dry-run", 0.0
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(log_path, "a") as log:
        log.write(f"\n##### {datetime.now().isoformat(timespec='seconds')}  {' '.join(cmd)}\n")
        log.flush()
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, text=True,
                                errors="replace")
        for line in proc.stdout:
            sys.stdout.write("    " + line)
            log.write(line)
            log.flush()
        rc = proc.wait()
    return ("ok" if rc == 0 else f"failed (exit {rc})"), time.time() - t0


def main():
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    steps = [args.only] if args.only else ["prepare", "methods", "metrics", "plot"]
    status = []

    if "prepare" in steps:
        labels = list(dict.fromkeys(([args.sex] if args.sex else []) + args.labels))
        cmd = [py, str(M / "prepare_input.py"), "--h5ad", str(args.h5ad), "--out", str(args.out),
               "--sample", *args.sample, "--disease", args.disease, "--counts", args.counts,
               "--normalized", args.normalized, "--pca", args.pca,
               "--min-cells", str(args.min_cells)]
        cmd += ["--batch", args.batch] if args.batch else []
        cmd += ["--labels", *labels] if labels else []
        cmd += ["--celltype", args.celltype] if args.celltype else []
        cmd += ["--gene-symbols", args.gene_symbols] if args.gene_symbols else []
        st, _ = run_step("prepare input", cmd, dict(os.environ), args.out / "logs" / "prepare.log", args.dry_run)
        if st not in ("ok", "dry-run"):
            raise SystemExit("input preparation failed; see the log above")

    if "methods" in steps:
        emb = args.out / "embeddings"
        for meth, cfgs in select(args).items():
            todo = [c for c in cfgs if args.force or not (emb / f"{c}.csv").exists()]
            if not todo:
                print(f"[skip] {meth}: {', '.join(cfgs)} already done")
                status += [dict(method=meth, config=c, status="already done", minutes="") for c in cfgs]
                continue
            if args.force:
                for c in todo:
                    (emb / f"{c}.csv").unlink(missing_ok=True)
            try:
                cmd, env = command(meth, todo, args)
            except FileNotFoundError as exc:
                print(f"[fail] {meth}: {exc}")
                status += [dict(method=meth, config=c, status=f"no environment", minutes="") for c in todo]
                continue
            st, sec = run_step(f"{meth}: {', '.join(todo)}  (GPU: {METHODS[meth]['gpu']})", cmd, env,
                               args.out / "logs" / f"{meth}.log", args.dry_run)
            for c in todo:
                done = (emb / f"{c}.csv").exists()
                s = st if st == "dry-run" else ("ok" if done else (st if st != "ok" else "no output"))
                status.append(dict(method=meth, config=c, status=s, minutes=round(sec / 60, 1)))
        if status and not args.dry_run:
            path = args.out / "run_status.csv"
            with open(path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["method", "config", "status", "minutes"])
                w.writeheader()
                w.writerows(status)
            print("\nRun status:")
            for s in status:
                print(f"  {s['config']:<20} {s['status']:<22} {s['minutes']}")

    if "metrics" in steps:
        run_step("metrics", [py, str(HERE / "metrics.py"), "--out", str(args.out)], dict(os.environ),
                 args.out / "logs" / "metrics.log", args.dry_run)
    if "plot" in steps:
        cmd = [py, str(HERE / "plot.py"), "--out", str(args.out)]
        cmd += ["--nuisance", *args.nuisance] if args.nuisance else []
        run_step("plot", cmd, dict(os.environ), args.out / "logs" / "plot.log", args.dry_run)
    print(f"\nDone. Results in {args.out.resolve()}")


if __name__ == "__main__":
    main()
