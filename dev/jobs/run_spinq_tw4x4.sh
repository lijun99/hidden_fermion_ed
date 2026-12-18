#!/usr/bin/env bash
# Detached driver: jobs_spinq_tw4x4.txt on host B GPUs given as arguments (S(q,w) for the convolution test, 2026-12-03).
HF_RUN=${HF_RUN:?set HF_RUN to the run folder that holds dev/ and hidden-fermion-ed/}
cd $HF_RUN/hidden-fermion-ed || exit 1
rm -f $HF_RUN/run_spinq_tw4x4.done
mkdir -p results/ed2d_spinq_tw4x4
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=${PY:-python}
$PY python/ed2d_batch.py --gpus "$@" --jobs jobs/jobs_spinq_tw4x4.txt --python $PY
date > $HF_RUN/run_spinq_tw4x4.done
