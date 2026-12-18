#!/usr/bin/env bash
# Detached driver: jobs_pole_fields_kw3.txt on host B GPUs 0 1 (both at once; ~60 + ~155 GB host RAM), after run_pole_fields_c.done.
HF_RUN=${HF_RUN:?set HF_RUN to the run folder that holds dev/ and hidden-fermion-ed/}
HF_DATA=${HF_DATA:-$HF_RUN/data}   # large outputs; results/<dir> links there
until [ -e $HF_RUN/run_pole_fields_c.done ]; do sleep 300; done
cd $HF_RUN/hidden-fermion-ed || exit 1
rm -f $HF_RUN/run_pole_fields_kw3.done
mkdir -p $HF_DATA/pole_fields_kw
[ -e results/pole_fields_kw ] || ln -s $HF_DATA/pole_fields_kw results/pole_fields_kw
export ED2D_GPU_DIR=$HF_RUN/gpu_tonumpy OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
PY=${PY:-python}
$PY python/ed2d_batch.py --gpus 0 1 --jobs jobs/jobs_pole_fields_kw3.txt --python $PY --script $HF_RUN/dev/pole_fields_cplx.py
date > $HF_RUN/run_pole_fields_kw3.done
