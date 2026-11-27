#!/usr/bin/env python3
"""
FLOREN end-to-end test — measures wall time and peak RAM for every pipeline step.

Runs from the repository root directory.

Usage:
    python test_pipeline.py                        # quick test (50 AE epochs, 10 GNN epochs)
    python test_pipeline.py --full                 # full parameters (1000 / 100 epochs)
    python test_pipeline.py --skip-step1           # skip graph construction (reuse existing output)
    python test_pipeline.py --skip-step2           # skip GNN training (reuse existing output)
    python test_pipeline.py --cuda 0               # use GPU 0
    python test_pipeline.py --output-dir ./my_out  # custom output directory
"""

import os, sys, time, subprocess, threading, argparse, shutil, zipfile, traceback, importlib
import importlib.util
import numpy as np
import pandas as pd
from pathlib import Path

# ── psutil (RAM monitoring) ────────────────────────────────────────────────────
try:
    import psutil
    _HAVE_PSUTIL = True
except ImportError:
    _HAVE_PSUTIL = False
    print("WARNING: psutil not installed — RAM tracking disabled. "
          "Install with: pip install psutil")

# ── matplotlib non-interactive backend (needed for headless envs) ──────────────
import matplotlib
matplotlib.use("Agg")

REPO_ROOT = Path(__file__).resolve().parent
SRC_DIR   = REPO_ROOT / "src"
DATA_DIR  = REPO_ROOT / "data"

# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────
ap = argparse.ArgumentParser(description="FLOREN end-to-end test")
ap.add_argument("--full",       action="store_true",
                help="Use full epoch counts (AE=1000, GNN=100). Slow but realistic.")
ap.add_argument("--output-dir", default=str(REPO_ROOT / "test_output"),
                help="Directory for pipeline outputs and test report")
ap.add_argument("--cuda",       type=int, default=1,
                help="0 = GPU 0, 1 = CPU (default)")
ap.add_argument("--skip-step1", action="store_true",
                help="Skip floren_input.py (graph construction). Reuse existing output.")
ap.add_argument("--skip-step2", action="store_true",
                help="Skip floren_training.py. Reuse existing output.")
ap.add_argument("--skip-step3", action="store_true",
                help="Skip the standalone plots_att rebuild (floren_att.py --plots_only).")
cli = ap.parse_args()

OUTPUT_DIR = Path(cli.output_dir)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

AE_EPOCHS  = 1000 if cli.full else 50
GNN_EPOCHS = 100  if cli.full else 10
PYTHON     = sys.executable


# ──────────────────────────────────────────────────────────────────────────────
# Results table
# ──────────────────────────────────────────────────────────────────────────────
_report: list[dict] = []

def _record(step: str, status: str, elapsed_s: float, peak_ram_mb: float, note: str = ""):
    _report.append(dict(step=step, status=status,
                        elapsed_s=round(elapsed_s, 1),
                        peak_ram_mb=round(peak_ram_mb),
                        note=note))
    icon = "✓" if status == "OK" else "✗"
    ram_str = f"{peak_ram_mb:.0f} MB" if peak_ram_mb > 0 else "n/a"
    print(f"\n{icon}  {step}  |  {status}  |  {elapsed_s:.1f}s  |  peak RAM {ram_str}"
          + (f"\n    ↳ {note}" if note else ""), flush=True)


# ──────────────────────────────────────────────────────────────────────────────
# Peak-RAM context manager (background thread, 300 ms poll)
# ──────────────────────────────────────────────────────────────────────────────
class PeakRAM:
    """
    Polls the RSS of a process (and its children) every 300 ms.
    Use as a context manager.  target_pid=None → current process.
    """
    def __init__(self, target_pid: int = None):
        self._pid  = target_pid
        self.peak_mb     = 0.0
        self.baseline_mb = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def __enter__(self):
        if _HAVE_PSUTIL:
            pid = self._pid or os.getpid()
            try:
                self.baseline_mb = psutil.Process(pid).memory_info().rss / 1024 ** 2
            except Exception:
                pass
            self._thread.start()
        return self

    def __exit__(self, *_):
        self._stop.set()
        if _HAVE_PSUTIL:
            self._thread.join(timeout=2)

    def _run(self):
        pid = self._pid or os.getpid()
        while not self._stop.wait(0.3):
            try:
                p = psutil.Process(pid)
                rss = p.memory_info().rss
                for child in p.children(recursive=True):
                    try:
                        rss += child.memory_info().rss
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass
                self.peak_mb = max(self.peak_mb, rss / 1024 ** 2)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                break

    @property
    def delta_mb(self) -> float:
        """Net RAM increase during the monitored block."""
        return max(0.0, self.peak_mb - self.baseline_mb)


# ──────────────────────────────────────────────────────────────────────────────
# Subprocess runner (live stdout + RAM monitor of child process)
# ──────────────────────────────────────────────────────────────────────────────
def run_subprocess(label: str, cmd: list, cwd=None) -> tuple[bool, str]:
    print(f"\n{'━'*66}")
    print(f"  STEP : {label}")
    print(f"  CMD  : {' '.join(str(c) for c in cmd)}")
    print(f"  CWD  : {cwd or REPO_ROOT}")
    print('━'*66, flush=True)

    t0   = time.perf_counter()
    proc = subprocess.Popen(
        [str(c) for c in cmd],
        cwd=str(cwd or REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True, bufsize=1,
    )
    monitor = PeakRAM(proc.pid)
    monitor.__enter__()
    lines: list[str] = []
    for line in proc.stdout:
        print(line, end="", flush=True)
        lines.append(line)
    proc.wait()
    monitor.__exit__()

    elapsed = time.perf_counter() - t0
    ok = (proc.returncode == 0)
    _record(label,
            "OK" if ok else f"FAIL  rc={proc.returncode}",
            elapsed,
            monitor.peak_mb)
    return ok, "".join(lines)


# ──────────────────────────────────────────────────────────────────────────────
# In-process runner (downstream functions, same Python process)
# ──────────────────────────────────────────────────────────────────────────────
def run_inprocess(label: str, fn):
    print(f"\n  ▸ {label} ...", flush=True)
    result = None
    note   = ""
    with PeakRAM() as ram:
        t0 = time.perf_counter()
        try:
            result = fn()
            status = "OK"
        except Exception as exc:
            status = "FAIL"
            note   = str(exc)[:150]
            traceback.print_exc()
        elapsed = time.perf_counter() - t0
    _record(label, status, elapsed, ram.delta_mb, note=note)
    return result


# ──────────────────────────────────────────────────────────────────────────────
# STEP 0 — Environment check
# ──────────────────────────────────────────────────────────────────────────────
def _check_env():
    """
    Verify that all packages required by the FLOREN pipeline are importable and
    carry a minimum version where a floor is enforced.  Prints a table of
    PASS / FAIL / WARN lines and raises RuntimeError if any FAIL is found.
    """
    import importlib.metadata as _meta

    # (package_name, import_name, min_version_or_None, critical)
    REQUIRED = [
        # Deep learning
        ("torch",                  "torch",              "1.13",  True),
        ("torch-geometric",        "torch_geometric",    "2.0",   True),
        # Graph community detection
        ("igraph",                 "igraph",             "0.10",  True),
        ("leidenalg",              "leidenalg",          None,    True),
        # Scientific computing
        ("numpy",                  "numpy",              "1.20",  True),
        ("scipy",                  "scipy",              "1.10",  True),
        ("pandas",                 "pandas",             "1.5",   True),
        ("scikit-learn",           "sklearn",            "1.0",   True),
        ("statsmodels",            "statsmodels",        "0.13",  True),
        ("numba",                  "numba",              None,    False),
        ("dcor",                   "dcor",               None,    False),
        # Single-cell / genomics
        ("anndata",                "anndata",            "0.9",   True),
        ("scanpy",                 "scanpy",             "1.9",   True),
        ("umap-learn",             "umap",               None,    False),
        # Graph & network
        ("networkx",               "networkx",           "2.5",   True),
        # Visualisation
        ("matplotlib",             "matplotlib",         "3.5",   True),
        ("seaborn",                "seaborn",            "0.12",  True),
        # Parallel processing
        ("multiprocessing-on-dill","multiprocess",       None,    False),
        ("dill",                   "dill",               "0.3",   True),
        ("joblib",                 "joblib",             None,    False),
        # Utilities
        ("tqdm",                   "tqdm",               None,    False),
        ("psutil",                 "psutil",             None,    False),
    ]

    fails, warns = [], []
    rows = []

    def _parse(v):
        """Tuple of ints from a version string, ignoring non-numeric suffixes."""
        parts = []
        for p in str(v).split(".")[:3]:
            try:
                parts.append(int(p.split("a")[0].split("b")[0].split("rc")[0]))
            except ValueError:
                parts.append(0)
        return tuple(parts)

    for pkg, imp, minver, critical in REQUIRED:
        try:
            mod = importlib.import_module(imp)
            installed = getattr(mod, "__version__", None)
            if installed is None:
                try:
                    installed = _meta.version(pkg)
                except Exception:
                    installed = "?"

            ok = True
            if minver and installed != "?":
                ok = _parse(installed) >= _parse(minver)

            status = "PASS" if ok else ("FAIL" if critical else "WARN")
            note   = "" if ok else f"need >= {minver}, got {installed}"
            if not ok:
                (fails if critical else warns).append(f"{pkg}: {note}")
        except ImportError as exc:
            status = "FAIL" if critical else "WARN"
            installed = "NOT FOUND"
            note = str(exc)[:80]
            (fails if critical else warns).append(f"{pkg}: {note}")

        rows.append((status, pkg, installed, note))

    # Print table
    print(f"\n  {'Status':<6}  {'Package':<30}  {'Installed':<15}  Note")
    print(f"  {'─'*6}  {'─'*30}  {'─'*15}  {'─'*40}")
    for status, pkg, ver, note in rows:
        icon = {"PASS": "✓", "FAIL": "✗", "WARN": "~"}.get(status, "?")
        print(f"  {icon} {status:<5}  {pkg:<30}  {ver!s:<15}  {note}")

    if warns:
        print(f"\n  Warnings ({len(warns)}): {'; '.join(warns)}")
    if fails:
        raise RuntimeError(
            f"Environment check failed — {len(fails)} critical package(s) missing or too old:\n"
            + "\n".join(f"  • {f}" for f in fails)
        )

print(f"\n{'━'*66}")
print("  STEP 0 — Environment check")
print('━'*66, flush=True)
run_inprocess("Step 0 — environment check", _check_env)


# ──────────────────────────────────────────────────────────────────────────────
# PREFLIGHT — unzip Prior Knowledge reference if not already present
# ──────────────────────────────────────────────────────────────────────────────
prior_csv = DATA_DIR / "Prior_Knowledge_PRECISEADS.csv"
if not prior_csv.exists():
    print(f"\nPreflight: extracting Prior Knowledge reference CSV …")
    zip1 = DATA_DIR / "Prior_Knowledge_PRECISEADS_compI_compII.zip"
    if zip1.exists():
        tmp = DATA_DIR / "_pk_tmp"
        tmp.mkdir(exist_ok=True)
        with zipfile.ZipFile(zip1) as z:
            z.extractall(tmp)
        inner_zips = list(tmp.rglob("*.zip"))
        if inner_zips:
            inner = tmp / "inner"
            inner.mkdir(exist_ok=True)
            with zipfile.ZipFile(inner_zips[0]) as z:
                z.extractall(inner)
            csvs = list(inner.rglob("*.csv"))
        else:
            csvs = list(tmp.rglob("*.csv"))
        if csvs:
            shutil.copy(csvs[0], prior_csv)
            print(f"  ✓ Extracted → {prior_csv}")
        shutil.rmtree(tmp, ignore_errors=True)
    if not prior_csv.exists():
        print("  WARNING: Prior_Knowledge_PRECISEADS.csv could not be extracted. "
              "GRN prior knowledge step in floren_input.py may fail.")
else:
    print(f"Preflight: Prior Knowledge CSV found  ({prior_csv})")


# ──────────────────────────────────────────────────────────────────────────────
# STEP 1 — Graph construction  (floren_input.py)
# ──────────────────────────────────────────────────────────────────────────────
if cli.skip_step1:
    print("\nStep 1 skipped (--skip-step1).")
else:
    run_subprocess(
        "Step 1 — floren_input.py  (AE graph construction)",
        [PYTHON, "src/floren_input.py",
         "--adata_path",     str(DATA_DIR / "binvignat_example.h5ad"),
         "--cell_comm_path", str(DATA_DIR / "cell_connections"),
         "--output_path",    str(OUTPUT_DIR),
         "--epochs",         str(AE_EPOCHS),
         "--grn_cutoff",     "0.5",
         "--cuda",           str(cli.cuda),
         ],
    )


# ──────────────────────────────────────────────────────────────────────────────
# STEP 2 — GNN training  (floren_training.py)
# ──────────────────────────────────────────────────────────────────────────────
if cli.skip_step2:
    print("\nStep 2 skipped (--skip-step2).")
else:
    run_subprocess(
        "Step 2 — floren_training.py  (HGT self-supervised + classifier)",
        [PYTHON, "src/floren_training.py",
         "--adata_path",     str(DATA_DIR / "binvignat_example.h5ad"),
         "--cell_comm_path", str(DATA_DIR / "cell_connections"),
         "--output_path",    str(OUTPUT_DIR),
         "--result_dir",     str(OUTPUT_DIR),
         "--epochs",         str(GNN_EPOCHS),
         "--patient_id",     "patient_id",
         "--metadata_group", "disease",
         "--cuda",           str(cli.cuda),
         "--min_count",      "0",
         "--celltype_col",   "cell_type",
         "--explain_views",  "200" if cli.full else "20",
         ],
    )


# ──────────────────────────────────────────────────────────────────────────────
# STEP 2b — Resume training  (checkpoint recovery test)
# ──────────────────────────────────────────────────────────────────────────────
if cli.skip_step2:
    print("\nStep 2b skipped (--skip-step2).")
else:
    run_subprocess(
        "Step 2b — floren_training.py resume (1 extra epoch from checkpoint)",
        [PYTHON, "src/floren_training.py",
         "--adata_path",     str(DATA_DIR / "binvignat_example.h5ad"),
         "--cell_comm_path", str(DATA_DIR / "cell_connections"),
         "--output_path",    str(OUTPUT_DIR),
         "--result_dir",     str(OUTPUT_DIR),
         "--epochs",         str(GNN_EPOCHS + 1),   # one more than Step 2
         "--patient_id",     "patient_id",
         "--metadata_group", "disease",
         "--cuda",           str(cli.cuda),
         "--min_count",      "0",
         "--celltype_col",   "cell_type",
         "--explain_views",  "200" if cli.full else "20",
         "--resume",
         ],
    )


# ──────────────────────────────────────────────────────────────────────────────
# STEP 3 — Output layout  (what training must and must not write)
# ──────────────────────────────────────────────────────────────────────────────
EXPECTED = ["model", "loss", "job_cache", "floren_patient_embeddings/layers", "floren_gene_embeddings",
            "floren_cell_embeddings", "floren_explanations", "plots_att/_cache", "plots_att/scores",
            "plots_att/cell_type", "plots_att/explain_summary.csv", "plots_att/explain_summary_all.csv",
            "plots_att/gene_embedding_shift.pdf", "plots_att/README.txt", "plots_att/FLOREN_training.pdf",
            "plots_att/FLOREN_umap.pdf", "plots_att/FLOREN_confusion_matrix.pdf"]
NOT_WRITTEN = ["gene", "cell", "att", "interpretability", "floren_attention_embeddings",
               "floren_patient_embeddings/split", "floren_patient_embeddings/patients", "plots", "plots_II"]


def _check_layout():
    missing = [d for d in EXPECTED if not (OUTPUT_DIR / d).exists()]
    extra = [d for d in NOT_WRITTEN if (OUTPUT_DIR / d).exists()]
    if missing or extra:
        raise RuntimeError(f"missing: {missing}; should not exist: {extra}")
    return f"{len(EXPECTED)} outputs present, {len(NOT_WRITTEN)} legacy folders absent"


if cli.skip_step2:
    print("\nStep 3 skipped (--skip-step2).")
else:
    run_inprocess("Step 3 — output layout (plots_att present, no plots / plots_II)", _check_layout)


# ──────────────────────────────────────────────────────────────────────────────
# STEP 3b — plots_att rebuilt alone  (floren_att.py --plots_only)
# ──────────────────────────────────────────────────────────────────────────────
if cli.skip_step3:
    print("\nStep 3b skipped (--skip-step3).")
else:
    run_subprocess(
        "Step 3b — floren_att.py --plots_only  (summaries + figures from the scores)",
        [PYTHON, "src/floren_att.py",
         "--adata_path",     str(DATA_DIR / "binvignat_example.h5ad"),
         "--result_dir",     str(OUTPUT_DIR),
         "--patient_id",     "patient_id",
         "--metadata_group", "disease",
         "--celltype_cols",  "cell_type",
         "--plots_only",
         ],
    )


# ──────────────────────────────────────────────────────────────────────────────
# FINAL REPORT
# ──────────────────────────────────────────────────────────────────────────────
print(f"\n\n{'═'*72}")
print("  FLOREN Pipeline Test Report")
print('═'*72)

df = pd.DataFrame(_report)
if not df.empty:
    df["time"] = df["elapsed_s"].apply(lambda x: f"{x:>7.1f} s")
    df["RAM"]  = df["peak_ram_mb"].apply(lambda x: f"{x:>6.0f} MB" if x > 0 else "     n/a")
    fmt = df[["step", "status", "time", "RAM", "note"]]
    print(fmt.to_string(index=False, max_colwidth=52))
    print('═'*72)

    total_s    = df["elapsed_s"].sum()
    ok_count   = (df["status"] == "OK").sum()
    fail_count = (df["status"] != "OK").sum()

    print(f"\n  Total wall time : {total_s/60:.1f} min ({total_s:.0f} s)")
    print(f"  Passed          : {ok_count} / {ok_count + fail_count}")
    if fail_count:
        print(f"  Failed          : {fail_count}")
        for _, row in df[df["status"] != "OK"].iterrows():
            print(f"    ✗  {row['step']}: {row['status']}  — {row['note']}")

report_csv = OUTPUT_DIR / "test_report.csv"
df.to_csv(report_csv, index=False)
print(f"\n  Report saved → {report_csv}")
print('═'*72 + "\n")

if fail_count:
    sys.exit(1)
