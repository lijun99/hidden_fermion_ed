#!/usr/bin/env bash
# Detached driver: jobs_18x13.txt (18 sites, x = 1/3) on host A GPUs 2 3, 2026-12-03. Each job waits until the FTLM
# pilot worker on its GPU has finished its last job (34 on GPU 2, 35 on GPU 3; driver log ${TMPDIR:-/tmp}/hf_ftlm/logs).
HF_RUN=${HF_RUN:?set HF_RUN to the run folder that holds dev/ and hidden-fermion-ed/}
cd $HF_RUN/hidden-fermion-ed || exit 1
rm -f $HF_RUN/run_18x13.done
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=${PY:-python}
D=${TMPDIR:-/tmp}/hf_ftlm/logs/driver.log
mapfile -t JOBS < <(grep -v '^#' jobs/jobs_18x13.txt | grep -v '^$')
mkdir -p results/logs/jobs_18x13
run() {  # run <job index> <gpu> <last pilot job on that gpu>
  until grep -q "job $3 GPU $2 exit" $D; do sleep 120; done
  echo "$(date +%F_%T) start job $1 GPU $2" >> results/logs/jobs_18x13/driver.log
  CUDA_VISIBLE_DEVICES=$2 $PY python/ed2d.py run ${JOBS[$1]} > results/logs/jobs_18x13/$(printf %03d $1)_gpu$2.log 2>&1
  echo "$(date +%F_%T) job $1 GPU $2 exit $?" >> results/logs/jobs_18x13/driver.log
}
run 0 2 34 &
run 1 3 35 &
wait
date > $HF_RUN/run_18x13.done
