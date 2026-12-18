#!/usr/bin/env bash
# Detached driver: jobs_pole_fields_kw2.txt on host C, float64, at most 3 jobs at once: GPU 0 runs job lines 0 and 1 (the two (7,7)
# jobs, ~250 GB host RAM each) in turn, GPU 1 line 2, GPU 2 line 3. Via dev/pole_fields_cplx.py (forces complex mode for tw(1,1)).
HF_RUN=${HF_RUN:?set HF_RUN to the run folder that holds dev/ and hidden-fermion-ed/}
HF_DATA=${HF_DATA:-$HF_RUN/data}   # large outputs; results/<dir> links there
cd $HF_RUN/hidden-fermion-ed || exit 1
rm -f $HF_RUN/run_pole_fields_kw2.done
mkdir -p $HF_DATA/pole_fields_kw
[ -e results/pole_fields_kw ] || ln -s $HF_DATA/pole_fields_kw results/pole_fields_kw
export ED2D_GPU_DIR=$HF_RUN/gpu_tonumpy OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
PY=${PY:-python}
SCRIPT=$HF_RUN/dev/pole_fields_cplx.py
L=results/logs/jobs_pole_fields_kw2
mkdir -p $L
mapfile -t JOBS < <(grep -v '^#' jobs/jobs_pole_fields_kw2.txt | grep -v '^$')
worker() {  # worker <gpu> <job index> ...
  local g=$1; shift
  for i in "$@"; do
    echo "$(date +%F_%T) start job $i GPU $g" >> $L/driver.log
    CUDA_VISIBLE_DEVICES=$g $PY $SCRIPT run ${JOBS[$i]} > $L/$(printf %03d $i)_gpu$g.log 2>&1
    echo "$(date +%F_%T) job $i GPU $g exit $?" >> $L/driver.log
  done
}
worker 0 0 1 &
worker 1 2 &
worker 2 3 &
wait
date > $HF_RUN/run_pole_fields_kw2.done
