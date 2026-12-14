"""Start or resume one local-GPU Kage training arm (all stages, eight styles).

usage: kage_local_start.py RUN_DIR
RUN_DIR/recipe.json holds this arm's settings, e.g.
  {"gpu": 0, "lr": 2e-5, "all_stage_share": 0.5, "practice": 0.6, "envs": 12288,
   "init": ".cache/kage-local-training/training/ckpt_rank0_latest.pt"}
The first start warm-starts from "init" (weights, optimizer, shared archive). Later starts resume
RUN_DIR/training/ckpt_rank0_latest.pt exactly, so a restart after a power cut continues the run.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import sys

here = Path(sys.argv[1]).resolve()
repo = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(repo / 'rl/scripts'))
from kage_worker_source import standalone_source  # noqa: E402

recipe = json.loads((here / 'recipe.json').read_text())
run = here / 'training'
run.mkdir(parents=True, exist_ok=True)
(run / 'STOP').unlink(missing_ok=True)

import torch  # noqa: E402

source = standalone_source()
# A resume keeps per-console state, so a new console count must start as a resized run (weights, optimizer and the
# shared archive carried over; fresh consoles).
latest_ckpt = run / 'ckpt_rank0_latest.pt'
resize = not latest_ckpt.exists() or torch.load(latest_ckpt, weights_only=False, map_location='cpu', mmap=True)[
    'cfg']['envs_per_game'] != recipe.get('envs', 12288)
for key, value in dict(PROGRESS_ONLY=True, PRACTICE_STAGE=recipe.get('focus', 1), PRACTICE_PLACES=True,
                       PRACTICE_SHARE=recipe.get('practice', .6), TRAINING_LR=recipe['lr'],
                       ALL_STAGE_SHARE=recipe.get('all_stage_share', .5), NO_STOP=True,
                       EVAL_MINUTES=recipe.get('eval_minutes', 15), EXPECTED_HANDOFF=None,
                       FORCE_RESIZE=resize,
                       ROUTE_STARTS_BY_STAGE={int(k): v for k, v in recipe.get('route_starts_by_stage', {}).items()},
                       TEACHER_FAIL_WEIGHT=recipe.get('teacher_fail_weight', 0.0),
                       OUTCOME_REWARD=recipe.get('outcome_reward', 0.0),
                       OUTCOME_FAILURE=recipe.get('outcome_failure', 0.0),
                       ROUTE_START_SHARE=recipe.get('route_start_share', 0.0),
                       FULL_HP_PRACTICE=bool(recipe.get('full_hp_practice')),
                       FULL_ROUTE=str(repo / recipe['full_route']) if recipe.get('full_route') else None).items():
    source, n = re.subn(rf'^{key} = .*$', f'{key} = {value!r}', source, flags=re.M)
    assert n == 1, key
worker = here / 'worker.py'
worker.write_text(source)

import torch  # noqa: E402

latest = run / 'ckpt_rank0_latest.pt'
ckpt = latest if latest.exists() else (repo / recipe['init']).resolve()
handoff = here / 'handoff'
handoff.mkdir(exist_ok=True)
link = handoff / 'resume.pt'
link.unlink(missing_ok=True)
link.symlink_to(ckpt)
saved = torch.load(ckpt, weights_only=False, map_location='cpu', mmap=True)
with ckpt.open('rb') as f:
    digest = hashlib.file_digest(f, 'sha256').hexdigest()
(handoff / 'handoff.json').write_text(json.dumps(dict(mode='resume', decisions=saved['decisions'], sha256=digest)))
del saved
print('[kage-local] start from', ckpt, flush=True)

runtime = repo / '.cache/kage-stage1-research/runtime'
gpus = recipe['gpu'] if isinstance(recipe['gpu'], list) else [recipe['gpu']]
env = dict(os.environ, CUDA_VISIBLE_DEVICES=','.join(map(str, gpus)), RL_CPU_LIB=str(runtime / 'librlenv_cpu.so'),
           RL_CUDA_LIB=str(repo / '.cache/kage-full-speed/lane-dataset/librlenv_cuda_sm120.so'),
           RL_ROM_DIR=str(repo / '.cache/kaggle-kage/dataset'), RL_BOOT_DIR=str(runtime / 'boot'),
           PYTHONPATH=str(runtime / 'rl'), OMP_NUM_THREADS='8', MKL_NUM_THREADS='8', PYTHONUNBUFFERED='1',
           PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True', KAGE_CFG=json.dumps(recipe.get('cfg', {})))
# Several GPUs: one data-parallel model (rl/train.py DDP), consoles split per rank.
launch = [sys.executable, '-u'] if len(gpus) == 1 else [
    sys.executable, '-u', '-m', 'torch.distributed.run', '--standalone', f'--nproc_per_node={len(gpus)}']
args = [*launch, str(worker), '--train', '--device', 'cuda', '--envs', str(recipe.get('envs', 12288)),
        '--steps', '32', '--packed-host', '1', '--emulation-lanes', '8', '--lr', str(recipe['lr']),
        '--handoff', str(handoff), '--seeds', str(repo / '.cache/kage-v2-verified-seeds'),
        '--output', str(run), '--seconds', '0',
        '--until-iteration', str(recipe.get('until_iteration', 0))]
os.chdir(repo)
os.execve(sys.executable, args, env)
