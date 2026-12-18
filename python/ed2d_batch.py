"""Run a list of ed2d.py jobs, one per GPU at a time.

  python python/ed2d_batch.py --gpus 4 5 6 7 --jobs jobs.txt [--python python3]

jobs.txt has one set of `<script> <mode>` arguments per line ('#' comments allowed; mode `run` unless --mode is given). Each job runs from the repository
root with CUDA_VISIBLE_DEVICES=<gpu> and logs to results/logs/<jobs file stem>/<line number>_<gpu>.log; a summary goes
to stdout and batch.done is written in the same folder at the end.
"""
import argparse
import os
import shlex
import subprocess
import sys
import time


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--gpus', nargs='+', required=True)
    p.add_argument('--jobs', required=True)
    p.add_argument('--python', default=sys.executable)
    p.add_argument('--script', default='ed2d.py', help='script to run (default ed2d.py)')
    p.add_argument('--mode', default='run', help="first argument of the script (default 'run'; e.g. 'statics' for dev/fields_sym.py)")
    args = p.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)  # jobs run here; output paths in the job lists are relative to it
    jobs = [(i, line.strip()) for i, line in enumerate(open(args.jobs), 1) if line.strip() and not line.startswith('#')]
    logdir = os.path.join(root, 'results', 'logs', os.path.splitext(os.path.basename(args.jobs))[0])
    os.makedirs(logdir, exist_ok=True)
    done = os.path.join(logdir, 'batch.done')
    if os.path.exists(done):
        os.remove(done)
    free, running, status = list(args.gpus), {}, []
    t0 = time.time()
    while jobs or running:
        while jobs and free:
            i, line = jobs.pop(0)
            gpu = free.pop(0)
            log = open(os.path.join(logdir, f'{i:03d}_gpu{gpu}.log'), 'w')
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
            proc = subprocess.Popen([args.python, os.path.join(here, args.script), args.mode, *shlex.split(line)],
                                    cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
            running[proc] = (i, gpu, line, log, time.time())
            print(f'[{time.time() - t0:7.0f}s] start job {i} on GPU {gpu}: {line}', flush=True)
        time.sleep(5)
        for proc in [q for q in running if q.poll() is not None]:
            i, gpu, line, log, ts = running.pop(proc)
            log.close()
            free.append(gpu)
            status.append((i, proc.returncode, time.time() - ts, line))
            print(f'[{time.time() - t0:7.0f}s] job {i} on GPU {gpu} exit {proc.returncode} after {time.time() - ts:.0f}s',
                  flush=True)
    with open(done, 'w') as f:
        for i, rc, dt, line in sorted(status):
            f.write(f'{i}\t{rc}\t{dt:.0f}s\t{line}\n')
    print('all done', flush=True)


if __name__ == '__main__':
    main()
