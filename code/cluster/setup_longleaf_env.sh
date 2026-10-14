#!/bin/bash
# setup_longleaf_env.sh -- ONE-TIME Longleaf environment setup for the VISION jobs.
#
# Run it INTERACTIVELY from the project root, ideally inside an interact session:
#   cd /proj/xihaoli_lab/users/ddshukla/VISION
#   srun -t 4:00:00 -p interact -n 1 --cpus-per-task=2 --mem=8g --pty /bin/bash
#   bash code/cluster/setup_longleaf_env.sh
# If pip/CRAN cannot reach the internet from the interact node, exit and rerun
# the same command on the login node (installs only; no modeling).
#
# It is safe to rerun: existing venv/packages are kept, missing ones are added.
# What it does:
#   1. loads the R + Python modules named in cluster_env.sh
#   2. creates the keras3 virtualenv at $VISION_VENV from that Python module and
#      pip-installs TensorFlow (CPU) + Keras 3 into it
#   3. installs every R package the stage scripts need into R_LIBS_USER,
#      including xgboost pinned to 1.7.11.1
#   4. prints versions -- then submit 00_env_check.sh as the real test
set -eo pipefail
[ -f code/cluster/cluster_env.sh ] || { echo "Run from the VISION project root."; exit 1; }
source code/cluster/cluster_env.sh
echo "R module: $VISION_R_MODULE | Python module: $VISION_PY_MODULE"
echo "python: $(command -v python3) ($(python3 --version))"

# ── 2. Python virtualenv for keras3 ───────────────────────────────────────────
if [ ! -x "$VISION_VENV/bin/python" ]; then
  echo ">> creating virtualenv $VISION_VENV"
  mkdir -p "$(dirname "$VISION_VENV")"
  python3 -m venv "$VISION_VENV"
fi
"$VISION_VENV/bin/python" -m pip install --upgrade pip
# Plain `tensorflow` on Linux is CPU-capable (GPU needs the [and-cuda] extra,
# which is not wanted here). TF >= 2.16 ships Keras 3, which keras3 requires.
"$VISION_VENV/bin/python" -m pip install --upgrade "tensorflow" "keras>=3" numpy
"$VISION_VENV/bin/python" -c "import tensorflow as tf, keras; print('TF', tf.__version__, '| Keras', keras.__version__)"

# ── 3. R packages ─────────────────────────────────────────────────────────────
mkdir -p "$R_LIBS_USER"
Rscript --vanilla code/cluster/install_r_packages.R

echo
echo "Setup finished. Next: sbatch code/cluster/00_env_check.sh  (from the project root)"
