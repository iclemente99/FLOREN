#!/usr/bin/env bash
# End-to-end test of the benchmark on a tiny synthetic dataset (24 donors x 80 cells x 300 genes).
# Checks that every step runs; the scores of this run mean nothing.
#
#   bash benchmarking/tests/run_tests.sh                  # install envs, then test every method
#   bash benchmarking/tests/run_tests.sh --no-install     # envs already built
#   bash benchmarking/tests/run_tests.sh MrVI GloScope    # only some methods (their envs + bench)
#
# Steps
#   1. install    envs/setup_envs.sh for the environments needed (skipped with --no-install)
#   2. envs       each environment imports its key packages (and the GPU is visible for PULSAR)
#   3. toy data   tests/make_toy_data.py                      -> tests/out/toy.h5ad
#   4. run        run_benchmark.py --quick on the toy data    -> tests/out/   (prepare, methods, scores, plot)
#   5. check      tests/check_outputs.py: every embedding has one finite row per donor, AMI + ASW for
#                 disease / batch / sex, and the figure exists
#
# Options
#   --no-install   do not run setup_envs.sh
#   --cpu-only     skip PULSAR (it needs a GPU; it is skipped automatically when nvidia-smi sees none)
#   --keep         keep the previous tests/out (finished methods are not re-run)
#
# Time with the environments already installed: a few minutes on a GPU node; PULSAR has to load the
# 33-layer UCE model (~1-2 min). The first install takes much longer (UCE model files are ~14 GB).
# Exit code 0 only if everything that was run passed.
set -uo pipefail

TESTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH="$(dirname "$TESTS")"
REPO="$(dirname "$BENCH")"
ENVS="${BENCH_ENVS:-$BENCH/.envs}"
OUT="$TESTS/out"
sed -i 's/\r$//' "$TESTS"/*.py "$TESTS"/*.sh 2>/dev/null || true

INSTALL=1; CPU_ONLY=0; KEEP=0; METHODS=()
for a in "$@"; do
  case "$a" in
    --no-install) INSTALL=0 ;;
    --cpu-only)   CPU_ONLY=1 ;;
    --keep)       KEEP=1 ;;
    -h|--help)    sed -n 2,25p "$0"; exit 0 ;;
    *)            METHODS+=("$a") ;;
  esac
done
ALL=(PULSAR MrVI CloudPred GloScope SampleCLR scFeatures Pseudobulk FloREN)
[ ${#METHODS[@]} -eq 0 ] && METHODS=("${ALL[@]}")

declare -A ENV_OF=([PULSAR]=pulsar [MrVI]=mrvi [CloudPred]=cloudpred [GloScope]=r [SampleCLR]=sampleclr
                   [scFeatures]=r [Pseudobulk]=pseudobulk [FloREN]=floren)
declare -A CONFIGS=([PULSAR]="PULSAR-pbmc PULSAR-aligned" [MrVI]="MrVI-u MrVI-z" [CloudPred]="CloudPred"
                    [GloScope]="GloScope" [SampleCLR]="SampleCLR-unsup SampleCLR-bc SampleCLR-bc-sup SampleCLR-sup"
                    [scFeatures]="scFeatures" [Pseudobulk]="Pseudobulk Pseudobulk-XGB"
                    [FloREN]="FloREN-ssl FloREN-softmax")
for m in "${METHODS[@]}"; do
  [ -n "${ENV_OF[$m]:-}" ] || { echo "unknown method '$m' (choose from: ${ALL[*]})"; exit 2; }
done

declare -A SKIP_WHY=()
skip() { SKIP_WHY[$1]="$2"; echo "[skip] $1: $2"; }
hdr() { echo; echo "################ $* ################"; }

# ---------------------------------------------------------------- 1. install
if [ $INSTALL -eq 1 ]; then
  hdr "1. install environments"
  targets=(bench); for m in "${METHODS[@]}"; do targets+=("${ENV_OF[$m]}"); done
  mapfile -t targets < <(printf '%s\n' "${targets[@]}" | awk '!s[$0]++')
  bash "$BENCH/envs/setup_envs.sh" "${targets[@]}" || echo "[warn] setup_envs.sh reported an error (checked below)"
fi

# ---------------------------------------------------------------- 2. environments
hdr "2. environments"
py() {  # python of an environment (Linux bin/python or Windows Scripts/python.exe)
  local d
  for d in "$ENVS/$1" $([ "$1" = pulsar ] && echo "$BENCH/.tools/PULSAR/.venv"); do
    for p in "$d/bin/python" "$d/Scripts/python.exe"; do [ -e "$p" ] && { echo "$p"; return 0; }; done
  done
  return 1
}
check_py() {  # check_py <env> <python code>
  local p; p="$(py "$1")" || { echo "  FAIL  $1: not installed ($ENVS/$1)"; return 1; }
  if out="$(cd "$TESTS" && "$p" -c "$2" 2>&1)"; then echo "  ok    $1: $out"; else echo "  FAIL  $1:"; echo "$out" | tail -5 | sed 's/^/        /'; return 1; fi
}
check_py bench "import anndata, scanpy, sklearn, matplotlib, adjustText; print('anndata', anndata.__version__)" \
  || { echo "The bench environment is required. Stopping."; exit 1; }
BPY="$(py bench)"

declare -A NEED=([pulsar]="import torch, pulsar; print('torch', torch.__version__, '| CUDA', torch.cuda.is_available())"
                 [mrvi]="import scvi, jax; print('scvi-tools', scvi.__version__, '| jax', jax.__version__, jax.default_backend())"
                 [cloudpred]="import cloudpred, torch; print('torch', torch.__version__)"
                 [sampleclr]="import sampleclr, torch; print('torch', torch.__version__, '| CUDA', torch.cuda.is_available())"
                 [pseudobulk]="import xgboost, optuna; print('xgboost', xgboost.__version__, '| optuna', optuna.__version__)"
                 [floren]="import torch, scanpy, dcor, statsmodels, dill, psutil; print('torch', torch.__version__, '| CUDA', torch.cuda.is_available())")
for m in "${METHODS[@]}"; do
  e="${ENV_OF[$m]}"
  [ -n "${SKIP_WHY[$m]:-}" ] && continue
  if [ "$e" = r ]; then
    if ! command -v Rscript >/dev/null; then skip "$m" "no Rscript on PATH (module load R >= 4.5)"; continue; fi
    pkg=$([ "$m" = GloScope ] && echo GloScope || echo scFeatures)
    if out="$(R_LIBS_USER="$ENVS/Rlib" Rscript -e "suppressMessages({library($pkg); library(rhdf5); library(jsonlite)}); cat('$pkg', as.character(packageVersion('$pkg')), '| R', as.character(getRversion()))" 2>&1)"; then
      echo "  ok    $m (R): $(echo "$out" | tail -1)"
    else echo "  FAIL  $m (R):"; echo "$out" | tail -5 | sed 's/^/        /'; skip "$m" "R packages missing"; fi
    continue
  fi
  check_py "$e" "${NEED[$e]}" || skip "$m" "environment '$e' not usable"
done

want_pulsar=0; for m in "${METHODS[@]}"; do [ "$m" = PULSAR ] && want_pulsar=1; done
if [ $want_pulsar -eq 1 ] && [ -z "${SKIP_WHY[PULSAR]:-}" ]; then
  if [ $CPU_ONLY -eq 1 ]; then skip PULSAR "--cpu-only"
  elif ! nvidia-smi -L >/dev/null 2>&1; then skip PULSAR "no GPU visible (nvidia-smi); PULSAR needs one"
  else echo "  GPU   $(nvidia-smi -L | head -1)"; fi
fi
want_floren=0; for m in "${METHODS[@]}"; do [ "$m" = FloREN ] && want_floren=1; done
if [ $want_floren -eq 1 ] && [ -z "${SKIP_WHY[FloREN]:-}" ] && [ ! -f "$REPO/data/Prior_Knowledge_PRECISEADS.csv" ]; then
  skip FloREN "data/Prior_Knowledge_PRECISEADS.csv missing (unzip it, main README step 3)"
fi

RUN=(); EXPECT=(); SKIPPED=()
for m in "${METHODS[@]}"; do
  if [ -n "${SKIP_WHY[$m]:-}" ]; then SKIPPED+=(${CONFIGS[$m]}); else RUN+=("$m"); EXPECT+=(${CONFIGS[$m]}); fi
done

# ---------------------------------------------------------------- 3. toy data
hdr "3. toy data"
[ $KEEP -eq 1 ] || rm -rf "$OUT"
mkdir -p "$OUT"
"$BPY" "$TESTS/make_toy_data.py" "$OUT/toy.h5ad" || { echo "toy data failed"; exit 1; }

# ---------------------------------------------------------------- 4. run
hdr "4. run_benchmark.py --quick  (${RUN[*]:-no methods})"
T0=$SECONDS
args=(--h5ad "$OUT/toy.h5ad" --out "$OUT" --sample donor_id --disease disease --batch batch --sex sex
      --celltype cell_type --gene-symbols symbol --quick --n-cores "${SLURM_CPUS_PER_TASK:-4}")
if [ ${#RUN[@]} -eq 0 ]; then
  echo "No method can run (all skipped above): nothing to test."; exit 1
fi
"$BPY" "$BENCH/run_benchmark.py" "${args[@]}" --methods "${RUN[@]}"
echo "run time: $(( (SECONDS - T0) / 60 )) min $(( (SECONDS - T0) % 60 )) s"

# ---------------------------------------------------------------- 5. check
hdr "5. check outputs"
for m in "${!SKIP_WHY[@]}"; do echo "  SKIP  $m: ${SKIP_WHY[$m]}"; done
"$BPY" "$TESTS/check_outputs.py" --out "$OUT" --expect "${EXPECT[@]}" --skipped "${SKIPPED[@]}"
rc=$?
echo "Logs: $OUT/logs   Figure: $OUT/figures/disease_vs_batch.png"
exit $rc
