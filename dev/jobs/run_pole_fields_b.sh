#!/usr/bin/env bash
# Detached driver: jobs_pole_fields_b.txt (dev/pole_fields.py, fixed to_numpy module in $HF_RUN/gpu_tonumpy).
# Host RAM: ~120-150 GB per job (fields stored as complex64), so at most 3 jobs at once on host A.
HF_RUN=${HF_RUN:?set HF_RUN to the run folder that holds dev/ and hidden-fermion-ed/}
HF_DATA=${HF_DATA:-$HF_RUN/data}   # large outputs; results/<dir> links there
until [ -e $HF_RUN/run_pfieldQ_hA.done ]; do sleep 300; done   # wait for GPU 0 (pfieldQ batch)
cd $HF_RUN/hidden-fermion-ed || exit 1
rm -f $HF_RUN/run_pole_fields_b.done
mkdir -p $HF_DATA/pole_fields
[ -e results/pole_fields ] || ln -s $HF_DATA/pole_fields results/pole_fields
export ED2D_GPU_DIR=$HF_RUN/gpu_tonumpy OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
PY=${PY:-python}
$PY python/ed2d_batch.py --gpus 0 --jobs jobs/jobs_pole_fields_b.txt --python $PY --script $HF_RUN/dev/pole_fields.py
date > $HF_RUN/run_pole_fields_b.done
