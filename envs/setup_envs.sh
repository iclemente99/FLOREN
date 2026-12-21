#!/usr/bin/env bash
# One-time setup of every environment the benchmark needs (Linux / HPC login node, needs internet).
#
#   bash envs/setup_envs.sh                 # everything
#   bash envs/setup_envs.sh bench mrvi r    # only some of them
#
# Works on Linux, macOS and Windows (Git Bash). Environments  (created under .envs/, method code under .tools/)
#   bench       Python 3.10  input preparation, AMI/ASW, plots, run_benchmark.py
#   pulsar      Python 3.13  PULSAR + UCE 33-layer (uv.lock of the published runs; ~14 GB of UCE model files)
#   mrvi        Python 3.10  scvi-tools 1.3.3 MRVI
#   cloudpred   Python 3.8   CloudPred (github.com/bryanhe/CloudPred, pinned commit + compat patch)
#   sampleclr   Python 3.10  SampleCLR (github.com/sampleclr-iclr2026/SampleCLR, pinned commit + patch)
#   pseudobulk  Python 3.10  Pseudobulk and Pseudobulk-XGB
#   r           R library    GloScope + scFeatures (needs R >= 4.5 on PATH, e.g. `module load R/4.5.2`)
#   floren      Python 3.8   FLOREN (github.com/iclemente99/FLOREN, pinned commit; env/hgt_env.yml, needs conda/mamba)
#
# Re-running is safe: finished environments are skipped (delete the folder to rebuild one).
# Needs `uv` (installed into ~/.local/bin if missing) and `git`.
#
# SampleCLR: to use your own copy of the source instead of the pinned GitHub commit, set
#   SAMPLECLR_REPO=/path/to/SampleCLR bash envs/setup_envs.sh sampleclr
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH="$(dirname "$HERE")"
ENVS="${BENCH_ENVS:-$BENCH/.envs}"
TOOLS="${BENCH_TOOLS:-$BENCH/.tools}"
mkdir -p "$ENVS" "$TOOLS"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$TOOLS/.uv_cache}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$TOOLS/.uv_python}"   # visible from compute nodes

# Pinned upstream code
PULSAR_URL=https://github.com/snap-stanford/PULSAR.git;  PULSAR_COMMIT=7a806fe96221b9d0874661530e94e714879b6b43
UCE_URL=https://github.com/snap-stanford/UCE.git;        UCE_COMMIT=9c416007be15ad6753dc84af4468c1dc10421ab9
CLOUDPRED_URL=https://github.com/bryanhe/CloudPred.git;  CLOUDPRED_COMMIT=c1126f2e7af6e88ce22708599fc2cbb9b4f7e6af
FLOREN_URL=https://github.com/iclemente99/FLOREN.git;     FLOREN_COMMIT=43809277dae94e26b7b409d2ec426b07de555286
SAMPLECLR_URL=https://github.com/sampleclr-iclr2026/SampleCLR.git; SAMPLECLR_COMMIT=918d812d80d766bc411cf42210831456f8b8bcb2

# files edited on Windows may carry CRLF line endings
sed -i 's/\r$//' "$BENCH"/methods/*.py "$BENCH"/methods/*.R "$BENCH"/*.py "$BENCH"/slurm/*.sh "$BENCH"/tests/*.py "$BENCH"/tests/*.sh 2>/dev/null || true

if ! command -v uv >/dev/null 2>&1; then export PATH="$HOME/.local/bin:$PATH"; fi
if ! command -v uv >/dev/null 2>&1; then
  echo "== installing uv"; curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"
fi

clone() {  # clone <url> <dir> <commit>; Git LFS files are not needed (FLOREN's example h5ad) and skipped
  if [ ! -d "$2/.git" ]; then GIT_LFS_SKIP_SMUDGE=1 git clone -q "$1" "$2"; fi
  GIT_LFS_SKIP_SMUDGE=1 git -C "$2" fetch -q origin "$3" 2>/dev/null || true
  GIT_LFS_SKIP_SMUDGE=1 git -C "$2" checkout -q -f "$3"
}

is_windows() { case "$(uname -s)" in MINGW*|MSYS*|CYGWIN*) return 0 ;; *) return 1 ;; esac; }

pybin() {  # pybin <venv dir>: its python (bin/python on Linux/macOS, Scripts/python.exe on Windows)
  if [ -e "$1/bin/python" ]; then echo "$1/bin/python"; else echo "$1/Scripts/python.exe"; fi
}

venv() {  # venv <name> <python-version>; returns 1 if it already exists
  if [ -f "$ENVS/$1/.ready" ]; then echo "[skip] $1 (exists)"; return 1; fi
  rm -rf "$ENVS/$1"; uv venv -q --python "$2" "$ENVS/$1"
}

setup_bench() {
  venv bench 3.10 || return 0
  uv pip install -q --python "$(pybin "$ENVS/bench")" -r "$HERE/bench/requirements.txt"
  touch "$ENVS/bench/.ready"
}

setup_pulsar() {
  if [ -f "$TOOLS/PULSAR/.venv/.ready" ]; then echo "[skip] pulsar (exists)"; return 0; fi
  clone "$PULSAR_URL" "$TOOLS/PULSAR" "$PULSAR_COMMIT"
  clone "$UCE_URL" "$TOOLS/PULSAR/external/UCE" "$UCE_COMMIT"
  cp "$HERE/pulsar/pyproject.toml" "$HERE/pulsar/uv.lock" "$TOOLS/PULSAR/"   # torch 2.8.0+cu128, as in the paper runs
  (cd "$TOOLS/PULSAR" && uv sync --frozen -q && uv pip install -q -e .)
  echo "== UCE 33-layer model files (~14 GB, resumable)"
  "$(pybin "$TOOLS/PULSAR/.venv")" "$BENCH/methods/download_uce_files.py" \
      --dest "$TOOLS/PULSAR/external/UCE/model_files" --workers 16
  echo "== PULSAR weights (KuanP/PULSAR-pbmc, KuanP/PULSAR-aligned) -> $TOOLS/hf_models"
  # plain folders (local_dir), not the HF cache: the cache needs symlinks, which Windows refuses
  # without Developer Mode
  HF_HOME="$TOOLS/hf_cache" "$(pybin "$TOOLS/PULSAR/.venv")" - "$TOOLS/hf_models" <<'EOF'
import sys
from huggingface_hub import snapshot_download
for m in ["KuanP/PULSAR-pbmc", "KuanP/PULSAR-aligned"]:
    print(m, "->", snapshot_download(m, local_dir=f"{sys.argv[1]}/{m.replace('/', '--')}"))
EOF
  ln -sfn "$TOOLS/PULSAR/.venv" "$ENVS/pulsar" 2>/dev/null || true   # run_benchmark.py also finds .tools/PULSAR/.venv
  touch "$TOOLS/PULSAR/.venv/.ready"
}

setup_mrvi() {
  venv mrvi 3.10 || return 0
  uv pip install -q --python "$(pybin "$ENVS/mrvi")" -r "$HERE/mrvi/requirements.txt" --index-strategy unsafe-best-match
  touch "$ENVS/mrvi/.ready"
}

setup_cloudpred() {
  venv cloudpred 3.8 || return 0
  clone "$CLOUDPRED_URL" "$TOOLS/CloudPred" "$CLOUDPRED_COMMIT"
  git -C "$TOOLS/CloudPred" apply --check "$HERE/cloudpred/cloudpred_compat.patch" 2>/dev/null \
    && git -C "$TOOLS/CloudPred" apply "$HERE/cloudpred/cloudpred_compat.patch"
  uv pip install -q --python "$(pybin "$ENVS/cloudpred")" -r "$HERE/cloudpred/requirements.txt"
  uv pip install -q --python "$(pybin "$ENVS/cloudpred")" --no-deps -e "$TOOLS/CloudPred"
  touch "$ENVS/cloudpred/.ready"
}

setup_sampleclr() {
  venv sampleclr 3.10 || return 0
  if [ -n "${SAMPLECLR_REPO:-}" ] && [ -d "$SAMPLECLR_REPO" ]; then   # optional: your own source folder
    rm -rf "$TOOLS/SampleCLR"; cp -r "$SAMPLECLR_REPO" "$TOOLS/SampleCLR"
    rm -rf "$TOOLS/SampleCLR"/{clr_env,.venv,results,experiments}
  else
    clone "$SAMPLECLR_URL" "$TOOLS/SampleCLR" "$SAMPLECLR_COMMIT"
    # discriminator fix for the batch-correction modes + seed 123, as in the published runs
    git -C "$TOOLS/SampleCLR" apply --check "$HERE/sampleclr/sampleclr_published_runs.patch" 2>/dev/null \
      && git -C "$TOOLS/SampleCLR" apply "$HERE/sampleclr/sampleclr_published_runs.patch"
  fi
  uv pip install -q --python "$(pybin "$ENVS/sampleclr")" -r "$HERE/sampleclr/requirements.txt"
  uv pip install -q --python "$(pybin "$ENVS/sampleclr")" --no-deps -e "$TOOLS/SampleCLR"
  if is_windows; then   # PyPI's Windows torch is CPU-only; Linux torch 2.14.0 already ships CUDA 13
    uv pip install -q --python "$(pybin "$ENVS/sampleclr")" --reinstall-package torch \
      "torch==2.14.0+cu130" --index-url https://download.pytorch.org/whl/cu130
  fi
  touch "$ENVS/sampleclr/.ready"
}

setup_pseudobulk() {
  venv pseudobulk 3.10 || return 0
  uv pip install -q --python "$(pybin "$ENVS/pseudobulk")" -r "$HERE/pseudobulk/requirements.txt"
  touch "$ENVS/pseudobulk/.ready"
}

setup_r() {
  if [ -f "$ENVS/Rlib/.ready" ]; then echo "[skip] r (exists)"; return 0; fi
  command -v Rscript >/dev/null || { echo "[warn] r skipped: no Rscript on PATH (load R >= 4.5 first)"; return 0; }
  mkdir -p "$ENVS/Rlib"
  R_LIBS_USER="$ENVS/Rlib" Rscript "$HERE/r/install_r_pkgs.R"
  touch "$ENVS/Rlib/.ready"
}

setup_floren() {
  # FLOREN code + prior knowledge: github.com/iclemente99/FLOREN (main branch), pinned commit
  clone "$FLOREN_URL" "$TOOLS/FLOREN" "$FLOREN_COMMIT"
  local py; py="$(pybin "$ENVS/bench")"; [ -e "$py" ] || py="$(command -v python3 || command -v python)"
  "$py" "$BENCH/methods/unzip_prior_knowledge.py" "$TOOLS/FLOREN"
  if [ -f "$ENVS/floren/.ready" ]; then echo "[skip] floren env (exists)"; return 0; fi
  local conda_bin; conda_bin="$(command -v mamba || command -v conda || true)"
  [ -n "$conda_bin" ] || { echo "[warn] floren env skipped: needs conda or mamba (FLOREN env/hgt_env.yml)"; return 0; }
  "$conda_bin" env create -q -p "$ENVS/floren" -f "$TOOLS/FLOREN/env/hgt_env.yml"
  touch "$ENVS/floren/.ready"
}

TARGETS=("$@"); [ ${#TARGETS[@]} -eq 0 ] && TARGETS=(bench pulsar mrvi cloudpred sampleclr pseudobulk r floren)
for t in "${TARGETS[@]}"; do
  echo "================ $t ================"
  "setup_$t"
done
echo "Done. Environments in $ENVS"
