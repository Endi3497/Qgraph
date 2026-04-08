#!/bin/bash
set -eu

source /home/jy6923/miniconda3/etc/profile.d/conda.sh
conda activate quantum_env
export MPLCONFIGDIR=/tmp/matplotlib

python /home/jy6923/Qgraph/code/first_take/main.py \
  --mode inspect \
  --inspect-split train \
  --inspect-slides 1 \
  --max-cells-per-patch 24 \
  --max-patches-per-slide 16
