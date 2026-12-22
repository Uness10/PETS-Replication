#!/usr/bin/env bash
# Runs the PETS cartpole replication grid inside the handful-of-trials Docker container.
# Usage (from /root/handful-of-trials):
#   bash replication/run_grid.sh <block> [seeds] [parallel_jobs] [threads_per_job]
# Blocks:
#   pilot    PE and D, 3 trials, seed 0 (timing check)
#   clean    D, P, DE, PE, 50 trials, no noise
#   noise    D, P, DE, PE, 50 trials, action noise std 0.6 (10% of action range [-3, 3])
#   control  D, P, DE, PE all with propagation E (optional)
#   noise_pe P-E with noise (optional, matches a Fig. A.12 panel)
# Examples:
#   bash replication/run_grid.sh pilot
#   bash replication/run_grid.sh clean "0 1 2 3 4" 4 4
# A run is skipped if its folder already has a DONE file, so rerunning the same command resumes.
set -u
BLOCK=${1:?block: pilot|clean|noise|control|noise_pe}
SEEDS=${2:-"0 1 2 3 4"}
JOBS=${3:-1}
THREADS=${4:-0}
OUT=${OUT:-results}
NOISE="-o exp_cfg.sim_cfg.stochastic True -o exp_cfg.sim_cfg.noise_std 0.6"

declare -A CA
CA[D]="-ca model-type D -ca prop-type E"
CA[P]="-ca model-type P -ca prop-type DS"
CA[DE]="-ca model-type DE -ca prop-type TSinf"
CA[PE]="-ca model-type PE -ca prop-type TSinf"
CA[D_E]="-ca model-type D -ca prop-type E"
CA[P_E]="-ca model-type P -ca prop-type E"
CA[DE_E]="-ca model-type DE -ca prop-type E"
CA[PE_E]="-ca model-type PE -ca prop-type E"

EXTRA=""
case "$BLOCK" in
  pilot)    MODELS="PE D"; SEEDS="0"; EXTRA="-o exp_cfg.exp_cfg.ntrain_iters 3" ;;
  clean)    MODELS="D P DE PE" ;;
  noise)    MODELS="D P DE PE"; EXTRA="$NOISE" ;;
  control)  MODELS="D_E P_E DE_E PE_E" ;;
  noise_pe) MODELS="P_E"; EXTRA="$NOISE" ;;
  *) echo "unknown block $BLOCK"; exit 1 ;;
esac

run_one() {
  m=$1; s=$2
  dir="$OUT/$BLOCK/$m/seed$s"
  if [ -f "$dir/DONE" ]; then echo "skip  $BLOCK $m seed$s (already done)"; return; fi
  rm -rf "$dir"; mkdir -p "$dir"
  echo "start $BLOCK $m seed$s $(date)"
  t0=$(date +%s)
  TF_NUM_THREADS=$THREADS ${PYTHON:-python3} scripts/mbexp.py -env cartpole -seed "$s" ${CA[$m]} $EXTRA -logdir "$dir" > "$dir/stdout.log" 2>&1
  code=$?
  t1=$(date +%s)
  echo "$((t1-t0))" > "$dir/seconds.txt"
  if [ $code -eq 0 ]; then touch "$dir/DONE"; echo "done  $BLOCK $m seed$s in $((t1-t0)) s"
  else echo "FAIL  $BLOCK $m seed$s (exit $code), see $dir/stdout.log"; fi
}

# Internal entry point used by xargs for parallel jobs.
if [ "${INTERNAL_ONE:-}" = "1" ]; then run_one "$5" "$6"; exit 0; fi

# Seed-major order: every model gets seed 0 before any model gets seed 1.
for s in $SEEDS; do for m in $MODELS; do echo "$m $s"; done; done \
  | INTERNAL_ONE=1 xargs -P "$JOBS" -L 1 bash "$0" "$BLOCK" "$SEEDS" "$JOBS" "$THREADS"
echo "block $BLOCK finished $(date)"
