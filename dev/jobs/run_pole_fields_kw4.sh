#!/usr/bin/env bash
# Detached driver on host C: jobs_pole_fields_kw4.txt (x=1/4 tw(1,1) KW rerun) on GPU 0.
HF_RUN=${HF_RUN:?set HF_RUN to the run folder that holds dev/ and hidden-fermion-ed/}
cd $HF_RUN/hidden-fermion-ed || exit 1
rm -f $HF_RUN/run_pole_fields_kw4.done
export ED2D_GPU_DIR=$HF_RUN/gpu_tonumpy OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
PY=${PY:-python}
$PY python/ed2d_batch.py --gpus 0 --jobs jobs/jobs_pole_fields_kw4.txt --python $PY --script $HF_RUN/dev/pole_fields_cplx.py
date > $HF_RUN/run_pole_fields_kw4.done
