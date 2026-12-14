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
#   EMRI_SEARCH_REF=0f4e834            EMRI-Search commit the parity tests match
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

# LAPACKE through pkg-config. On Linux, conda-forge's OpenBLAS-backed liblapacke /
# liblapack / libblas ship the libraries and headers but no lapacke.pc / lapack.pc /
# blas.pc, so GBT's detection fails and it falls back to downloading and building
# reference LAPACK into the wheel. That copy's lapacke.pc keeps the build's temporary
# paths (/tmp/tmp.../wheel/platlib), and FEW's CMake later finds it in site-packages and
# stops on "non-existent path". Describe conda's libraries instead, and drop any stale
# lapacke.pc a previous run left in site-packages.
mkdir -p "$PKG_CONFIG_PATH"
for lib in blas lapack lapacke; do
    pc="$PKG_CONFIG_PATH/$lib.pc"
    if ! pkg-config --exists "$lib" && [ -e "$CONDA_PREFIX/lib/lib$lib.so" ]; then
        echo "writing $pc (conda's lib$lib.so)"
        cat > "$pc" <<PC
prefix=$CONDA_PREFIX
libdir=\${prefix}/lib
includedir=\${prefix}/include

Name: $lib
Description: $lib from conda-forge (OpenBLAS); written by setup_env_lonestar6.sh
Version: 3.11.0
Libs: -L\${libdir} -l$lib
Cflags: -I\${includedir}
PC
    fi
done
if [ ! -e "$CONDA_PREFIX/include/lapacke.h" ]; then
    echo "ERROR: $CONDA_PREFIX/include/lapacke.h is missing; conda's LAPACKE is incomplete." >&2
    exit 1
fi
pkg-config --exists lapacke lapack blas || {
    echo "ERROR: pkg-config still cannot find lapacke / lapack / blas in $PKG_CONFIG_PATH" >&2
    exit 1
}
site_packages="$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
find "$site_packages" -path '*pkgconfig/lapacke.pc' 2>/dev/null | while read -r stale; do
    libdir="$(sed -n 's/^libdir=//p' "$stale")"
    if [ -n "$libdir" ] && [ ! -d "$libdir" ]; then
        echo "removing stale $stale (libdir $libdir does not exist)"
        rm -f "$stale"
    fi
done

SKIP_BBHX=1 SKIP_GBGPU=1 SKIP_PHENTAX=1 "$LAT_DIR/install.sh"

# 4. Search extras: JAX (CPU), plus Lorenzo Speri's reference package for the parity tests
#    (no deps: it pins lisaanalysistools==1.2.0 and the retired fastlisaresponse; only its
#    jax_utils, which needs interpax, is imported). optax: the optimiser-parity test.
#    EMRI-Search also holds the PSD and SVD basis files the configs read.
pip install jax interpax optax
#    Pinned: the parity tests reproduce EMRI-Search at EMRI_SEARCH_REF. Release 1.1.0
#    (2026-10-28) halves det_stat (hh_term lost its /2) and narrows the segment mask
#    (f < 10 mHz, 1e-13 < fdot < 1e-6, phase error < 0.1), so test_det_stat fails on it.
EMRI_SEARCH_REF="${EMRI_SEARCH_REF:-0f4e834}"
if [ ! -d "$DEV_ROOT/EMRI-Search" ]; then
    git clone https://github.com/lorenzsp/EMRI-Search.git "$DEV_ROOT/EMRI-Search"
fi
git -C "$DEV_ROOT/EMRI-Search" fetch -q origin
git -C "$DEV_ROOT/EMRI-Search" checkout -q "$EMRI_SEARCH_REF"
echo "EMRI-Search at $(git -C "$DEV_ROOT/EMRI-Search" log -1 --format='%h %s')"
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
