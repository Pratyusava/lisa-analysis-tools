#!/usr/bin/env bash
# TACC Lonestar6 (Linux x86_64, CPU-only) environment for the modular EMRI search
# (lisatools.search.emri): the cluster counterpart of setup_env_macos.sh.
#
#   idev -p development -N 1 -t 02:00:00          # build on a compute node (recommended)
#   bash scripts/emri_search/setup_env_lonestar6.sh
#
# Keep this repo in $WORK (e.g. $WORK/LISA/lisa-analysis-tools): install.sh clones the
# dev-stack siblings (GPUBackendTools, Eryn, FastEMRIWaveforms, ...) next to it, and
# EMRI-Search is cloned there too. BBHx / GBGPU / phentax are not needed by the search.
#
# Knobs (environment):
#   ENV_NAME=lat-emri                  conda env name
#   MINIFORGE_DIR=$WORK/miniforge3     where Miniforge lives (installed if missing).
#                                      Not $HOME: its 10 GB quota is too small for the env.
#   CMAKE_BUILD_PARALLEL_LEVEL=8       compile jobs (keep small on a login node)
#
# Re-runnable: an existing Miniforge and env are reused and updated in place.
# No `set -u`: conda's compiler activate scripts read unset variables.
set -eo pipefail

if [ "${TACC_SYSTEM:-}" != "ls6" ]; then
    echo "WARNING: TACC_SYSTEM='${TACC_SYSTEM:-}', not ls6: this script is written for Lonestar6." >&2
fi
if [ -z "${WORK:-}" ]; then
    echo "ERROR: \$WORK is not set (not on a TACC system?)." >&2
    exit 1
fi

ENV_NAME="${ENV_NAME:-lat-emri}"
MINIFORGE_DIR="${MINIFORGE_DIR:-$WORK/miniforge3}"
LAT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
DEV_ROOT="$(dirname "$LAT_DIR")"
export CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-8}"

case "$LAT_DIR" in
    "$HOME"/*) echo "WARNING: the repo is under \$HOME ($LAT_DIR); \$WORK is the place for it." >&2 ;;
esac

# TACC's python modules put their own paths on PYTHONPATH; the env must not see them.
unset PYTHONPATH

# 1. Miniforge in $WORK.
if [ ! -x "$MINIFORGE_DIR/bin/conda" ]; then
    installer="$(mktemp -d)/Miniforge3.sh"
    curl -L -o "$installer" \
        "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh"
    bash "$installer" -b -p "$MINIFORGE_DIR"
    rm -f "$installer"
fi
source "$MINIFORGE_DIR/etc/profile.d/conda.sh"

# 2. Python 3.12 + the whole native toolchain from conda-forge (GCC, gfortran for GBT's
#    CMake project, cmake/ninja for scikit-build-core, LAPACKE found through pkg-config),
#    so the build does not depend on which TACC modules happen to be loaded.
TOOLCHAIN=(python=3.12 cmake ninja pkg-config liblapacke lapack openblas
           gcc gxx gfortran git)
if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    conda install -n "$ENV_NAME" -c conda-forge -y "${TOOLCHAIN[@]}"
else
    conda create -n "$ENV_NAME" -c conda-forge -y "${TOOLCHAIN[@]}"
fi
conda activate "$ENV_NAME"

# 3. The LAT dev stack via the canonical installer, with conda's compilers.
#    No nvcc on the PATH, so LAT and FEW build their CPU backends only.
export CC="$CONDA_PREFIX/bin/gcc" CXX="$CONDA_PREFIX/bin/g++" FC="$CONDA_PREFIX/bin/gfortran"
export PKG_CONFIG_PATH="$CONDA_PREFIX/lib/pkgconfig"
SKIP_BBHX=1 SKIP_GBGPU=1 SKIP_PHENTAX=1 "$LAT_DIR/install.sh"

# 4. Search extras: JAX (CPU), plus Lorenzo Speri's reference package for the parity tests
#    (no deps: it pins lisaanalysistools==1.2.0 and the retired fastlisaresponse; only its
#    jax_utils, which needs interpax, is imported). optax: the optimiser-parity test.
#    EMRI-Search also holds the PSD and SVD basis files the configs read.
pip install jax interpax optax
if [ ! -d "$DEV_ROOT/EMRI-Search" ]; then
    git clone https://github.com/lorenzsp/EMRI-Search.git "$DEV_ROOT/EMRI-Search"
fi
pip install --no-deps -e "$DEV_ROOT/EMRI-Search"

# 5. Validation tools for `make check`.
pip install black isort flake8 mypy

python -W ignore -c "import lisatools, few, jax; print('backends:', [b for b in ('cpu', 'jax') if lisatools.has_backend(b)])"
cat <<EOF

Done. In a new shell (or a job script):
    source $MINIFORGE_DIR/etc/profile.d/conda.sh && conda activate $ENV_NAME
    export EMRI_SEARCH_DIR=$DEV_ROOT/EMRI-Search
Then verify on a compute node:  cd $LAT_DIR && make check
EOF
