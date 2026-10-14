#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# cluster_env.sh -- LONGLEAF version. Sourced by every sbatch script and by
# setup_longleaf_env.sh. The ONE place to edit if the environment changes
# (project path, R / Python modules, R library, keras3 virtualenv).
# ══════════════════════════════════════════════════════════════════════════════

# Project root on Longleaf. Every sbatch script cd's here before running R.
# (RC is migrating /proj to /hickory/proj in 2026. If your lab space moves,
#  change this one line -- the R scripts read VISION_ROOT from the job.)
export VISION_ROOT=${VISION_ROOT:-/proj/xihaoli_lab/users/ddshukla/VISION}

# ── Lmod modules ──────────────────────────────────────────────────────────────
# Batch jobs do NOT see modules you loaded or saved at the prompt, so purge and
# load explicitly (help.rc.unc.edu/modules). VERIFY both names on the login node
# with `module avail r` and `module avail python`, then edit them here ONCE.
#  * The R module must be the one you installed R_LIBS_USER packages with.
#  * The Python module must be the one the r-keras virtualenv was created from
#    (a venv links to that interpreter; RC: "load the base module before
#    activating the environment").
VISION_R_MODULE=${VISION_R_MODULE:-r/4.4.0}
VISION_PY_MODULE=${VISION_PY_MODULE:-python/3.12.4}

if ! command -v module >/dev/null 2>&1; then
  # non-login batch shells occasionally lack the `module` function
  for f in /etc/profile.d/lmod.sh /etc/profile.d/z00_lmod.sh /usr/share/lmod/lmod/init/bash; do
    [ -f "$f" ] && source "$f" && break
  done
fi
if ! command -v module >/dev/null 2>&1; then
  echo "ERROR: the Lmod 'module' command is not available in this shell." >&2; return 1 2>/dev/null || exit 1
fi
module purge
module add "$VISION_R_MODULE"  || { echo "ERROR: module add $VISION_R_MODULE failed (see: module avail r)" >&2;      return 1 2>/dev/null || exit 1; }
module add "$VISION_PY_MODULE" || { echo "ERROR: module add $VISION_PY_MODULE failed (see: module avail python)" >&2; return 1 2>/dev/null || exit 1; }

# ── Personal R library ────────────────────────────────────────────────────────
# Rscript --vanilla skips ~/.Renviron, so the library is set here. The R
# version is in the path so a future module upgrade can't mix builds.
export R_LIBS_USER=$HOME/R/vision_lib_r4.4

# ── Python for keras3 ─────────────────────────────────────────────────────────
# Created once by setup_longleaf_env.sh. Setting RETICULATE_PYTHON explicitly
# also stops newer reticulate/keras3 from trying to build a throwaway Python env
# on the compute node (py_require/uv), which needs internet the node may lack.
export VISION_VENV=$HOME/.virtualenvs/r-keras
export RETICULATE_PYTHON=$VISION_VENV/bin/python

# ── Thread pinning (CPU, 1 thread -- Dylan's choice) ──────────────────────────
# Every job asks Slurm for --cpus-per-task=1; pin BLAS/OpenMP and TensorFlow to
# match. This also keeps TF's floating-point reduction order identical across
# array tasks.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=1
export TF_NUM_INTEROP_THREADS=1
export TF_CPP_MIN_LOG_LEVEL=2          # quieter TF logs
# Longleaf's general partition mixes CPU generations. oneDNN picks different
# kernels per CPU, which can move results in the last digits from one node to
# the next; turning it off keeps array tasks comparable (a little slower).
export TF_ENABLE_ONEDNN_OPTS=0

# Which R front end to call (provided by the R module above).
export VISION_RSCRIPT=Rscript
