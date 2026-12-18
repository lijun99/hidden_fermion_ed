#!/usr/bin/env bash
# Detached driver: jobs_pole_fields_c.txt on host B GPUs 0 1 (dev/pole_fields_cplx.py wrapper; fixed to_numpy module in gpu_tonumpy).
HF_RUN=${HF_RUN:?set HF_RUN to the run folder that holds dev/ and hidden-fermion-ed/}
HF_DATA=${HF_DATA:-$HF_RUN/data}   # large outputs; results/<dir> links there
cd $HF_RUN/hidden-fermion-ed || exit 1
rm -f $HF_RUN/run_pole_fields_c.done
[ -e results/pole_fields ] || ln -s $HF_DATA/pole_fields results/pole_fields
export ED2D_GPU_DIR=$HF_RUN/gpu_tonumpy OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
PY=${PY:-python}
$PY python/ed2d_batch.py --gpus 0 1 --jobs jobs/jobs_pole_fields_c.txt --python $PY --script $HF_RUN/dev/pole_fields_cplx.py
date > $HF_RUN/run_pole_fields_c.done
