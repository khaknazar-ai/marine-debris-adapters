#!/usr/bin/env bash
# Every main experiment, one at a time. PY is the Python with PyTorch, timm and scikit-learn.
# Finished methods are skipped, so the script can be stopped and started again. GPU_REST=1 halves the GPU load.
PY=${PY:-python}
mkdir -p results/logs
for s in official central_america hispaniola other; do
  $PY -B train.py $s >> results/logs/train_$s.log 2>&1 || exit 1
  [ -f results/$s/forest_bands_indices_s2.json ] || $PY -B forest.py $s > results/logs/forest_$s.log 2>&1 || exit 1
done
echo done
