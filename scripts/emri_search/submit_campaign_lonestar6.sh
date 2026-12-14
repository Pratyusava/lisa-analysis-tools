#!/bin/bash
# One EMRI search campaign (emri_search.py) on one Lonestar6 CPU node.
#
# Submit from scripts/emri_search/ (paths are relative to it):
#
#   sbatch -J S_svd --export=ALL,CONFIG=configs/S_svd.toml submit_campaign_lonestar6.sh
#
# A campaign saves each search as it finishes and skips the finished ones on a rerun, so a
# job that hits its time limit loses only the searches in flight. To queue continuations
# that start one after another, give the campaign its own job name and chain with singleton
# (it serialises jobs of the same name, so two campaigns need two names):
#
#   for i in 1 2 3; do
#       sbatch -J S_svd --dependency=singleton --export=ALL,CONFIG=configs/S_svd.toml submit_campaign_lonestar6.sh
#   done
#
# (a continuation of a finished campaign only re-runs `collect`, in minutes).
#
# Knobs (pass in --export):
#   CONFIG          campaign file (.toml), required
#   STAGES          stages to run, e.g. "search background" (default: all three)
#   OUT             campaign directory (default: $SCRATCH/emri_search/<config name>)
#   GB_PER_WORKER   memory per worker process [GB] (default 10: an injecting process
#                   holds FEW's Kerr generator, ~10 GB; noise-only searches need less)
#   N_WORKERS       worker processes (default: as many as the node's memory allows,
#                   at most cores / THREADS_PER_WORKER)
#   THREADS_PER_WORKER  BLAS / OpenMP threads per worker (default 4: one JAX CPU process
#                   kept ~4 cores busy on the laptop)
#   SETS            extra overrides, e.g. SETS="statistic.name=H optimizer.n_steps=100"
#   KEEP_DIR        where the summary and config are copied at the end
#                   (default: $WORK/emri_search/<config name>; $SCRATCH is purged)
#   ENV_NAME, MINIFORGE_DIR  the env built by setup_env_lonestar6.sh
#
#SBATCH -J emri-campaign          # job name (singleton chains share it)
#SBATCH -p normal                 # Lonestar6 CPU nodes: 128 cores, 256 GB
#SBATCH -N 1
#SBATCH -n 1                      # one launcher process; it spawns the workers
#SBATCH -c 128                    # ...on all 128 cores (without it, SLURM confines it to 4)
#SBATCH -t 48:00:00               # normal queue maximum
#SBATCH -o %x-%j.out
##SBATCH -A <project>             # needed only if you have more than one allocation
##SBATCH --mail-type=END,FAIL
##SBATCH --mail-user=<you>

set -eo pipefail

: "${CONFIG:?set CONFIG, e.g. sbatch --export=ALL,CONFIG=configs/S_svd.toml $0}"
ENV_NAME="${ENV_NAME:-lat-emri}"
MINIFORGE_DIR="${MINIFORGE_DIR:-$WORK/miniforge3}"
GB_PER_WORKER="${GB_PER_WORKER:-10}"
THREADS_PER_WORKER="${THREADS_PER_WORKER:-4}"

# Paths are relative to the submit directory (sbatch runs a copy of this script).
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
CONFIG="$(realpath "$CONFIG")"
NAME="$(basename "$CONFIG" .toml)"
OUT="${OUT:-$SCRATCH/emri_search/$NAME}"
KEEP_DIR="${KEEP_DIR:-$WORK/emri_search/$NAME}"
LAT_DIR="$(git -C "$(dirname "$CONFIG")" rev-parse --show-toplevel)"
SCRIPT_DIR="$LAT_DIR/scripts/emri_search"

unset PYTHONPATH
source "$MINIFORGE_DIR/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"
export EMRI_SEARCH_DIR="${EMRI_SEARCH_DIR:-$(dirname "$LAT_DIR")/EMRI-Search}"

# Threads: the run owns them (no nested threading inside a worker's kernels).
export OMP_NUM_THREADS="$THREADS_PER_WORKER"
export OPENBLAS_NUM_THREADS="$THREADS_PER_WORKER" MKL_NUM_THREADS="$THREADS_PER_WORKER"

# Cores: the node's, as SLURM allocated them. `nproc` counts the CPUs this process may run on,
# but GNU nproc prints OMP_NUM_THREADS / OMP_THREAD_LIMIT instead when they are set (as they
# are above), so ask it without them. If the launcher is confined to fewer cores than the
# node has (every worker it spawns would share them), widen its CPU set.
usable_cores() { env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc; }
cores="${SLURM_CPUS_ON_NODE:-$(usable_cores)}"
usable=$(usable_cores)
if (( usable < cores )); then
    if taskset -acp "0-$(( cores - 1 ))" $$ > /dev/null 2>&1 && (( $(usable_cores) == cores )); then
        echo "CPU set widened from $usable to $cores cores"
    else
        echo "WARNING: confined to $usable of $cores cores and could not widen; sizing by $usable." >&2
        cores=$usable
    fi
fi

# Workers: what fits in 90 % of the node's memory, capped by the cores.
if [ -z "${N_WORKERS:-}" ]; then
    mem_gb=$(awk '/MemTotal/ {printf "%d", $2 / 1048576}' /proc/meminfo)
    by_memory=$(( mem_gb * 9 / 10 / GB_PER_WORKER ))
    by_cores=$(( cores / THREADS_PER_WORKER ))
    N_WORKERS=$(( by_memory < by_cores ? by_memory : by_cores ))
    (( N_WORKERS >= 1 )) || N_WORKERS=1
    echo "node: ${mem_gb} GB, ${cores} cores -> ${N_WORKERS} workers" \
         "(${GB_PER_WORKER} GB, ${THREADS_PER_WORKER} threads each)"
fi

OVERRIDES=(--set "out=$OUT" --set "n_workers=$N_WORKERS")
for kv in ${SETS:-}; do OVERRIDES+=(--set "$kv"); done
read -r -a STAGE_ARGS <<< "${STAGES:-}"

echo "job ${SLURM_JOB_ID:-local} on $(hostname) at $(date)"
echo "LAT $(git -C "$LAT_DIR" rev-parse --short HEAD) ($(git -C "$LAT_DIR" branch --show-current))"
echo "config $CONFIG -> $OUT"
mkdir -p "$OUT"

python "$SCRIPT_DIR/emri_search.py" "$CONFIG" "${STAGE_ARGS[@]}" "${OVERRIDES[@]}" --show \
    > "$OUT/resolved_config_${SLURM_JOB_ID:-local}.json"
python -u "$SCRIPT_DIR/emri_search.py" "$CONFIG" "${STAGE_ARGS[@]}" "${OVERRIDES[@]}"

# $SCRATCH is purged after 10 days without access: keep the small outputs in $WORK.
mkdir -p "$KEEP_DIR"
for f in summary.csv summary.npz config.json fingerprint; do
    [ -e "$OUT/$f" ] && cp -p "$OUT/$f" "$KEEP_DIR/"
done
echo "done at $(date); summary copied to $KEEP_DIR (results stay in $OUT)"
