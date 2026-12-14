"""Offline Kaggle entry point for Kage style training."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile


# The watcher sets this to the published handoff marker before launching a continuation.
EXPECTED_HANDOFF = None
BENCHMARK_DATASET = None
BENCHMARK_ARGS = []
TRAINING_PROFILE = 'pro6000'


def dataset(inputs, slug, marker):
    roots = (inputs / slug, inputs / 'datasets' / 'kdcyberdude' / slug)
    for root in roots:
        if (root / marker).is_file():
            return root
    # Find alternate mount layouts without walking the competition's asset tree.
    for root in inputs.glob(f'*/kdcyberdude/{slug}'):
        if (root / marker).is_file():
            return root
    raise FileNotFoundError(f'{marker} is missing from the mounted dataset {slug}')


def main():
    inputs = Path('/kaggle/input')
    with tempfile.TemporaryDirectory(prefix='kage-style-') as scratch:
        # Kaggle normally expands uploaded tarballs on ingestion.
        try:
            root = dataset(inputs, 'ghostrun-kage-style-pilot-inputs', 'frontier.npz')
        except FileNotFoundError:
            root = Path(scratch)
            mount = dataset(inputs, 'ghostrun-kage-style-pilot-inputs', 'kage-style-pilot.tar.gz')
            with tarfile.open(mount / 'kage-style-pilot.tar.gz') as bundle:
                bundle.extractall(root, filter='data')
        if EXPECTED_HANDOFF:
            marker = root / EXPECTED_HANDOFF
            if not marker.is_file():
                raise FileNotFoundError(f'Offline checkpoint handoff is missing {marker}')
            expected = json.loads(marker.read_text())
            if (root / 'resume.pt').stat().st_size != expected['bytes']:
                raise RuntimeError('Offline checkpoint handoff contains an incomplete checkpoint')
        rom_dir = dataset(inputs, 'ghostrun-kage-offline-runtime', 'Kage (Japan).nes')
        rom = rom_dir / 'Kage (Japan).nes'
        manifest = json.loads((root / 'rl' / 'games_manifest.json').read_text())['kage']
        if hashlib.sha256(rom.read_bytes()).hexdigest() != manifest['sha256']:
            raise RuntimeError('The mounted Kage ROM differs from the verified ROM')
        env = dict(os.environ, OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', PYTHONUNBUFFERED='1',
                   PYTHONDONTWRITEBYTECODE='1',
                   RL_ROM_DIR=str(rom.parent), RL_BOOT_DIR=str(root / 'boot'),
                   RL_CPU_LIB=str(root / 'librlenv_cpu.so'),
                   RL_CUDA_LIB=str(root / 'librlenv_cuda_sm120.so'))
        import torch

        gpu = torch.cuda.get_device_properties(0)
        if (gpu.major, gpu.minor) != (12, 0) or 'RTX PRO 6000' not in gpu.name:
            raise RuntimeError(f'Expected an RTX PRO 6000 with compute 12.0, received {gpu.name}')
        power_limit = subprocess.check_output([
            'nvidia-smi', '--query-gpu=power.limit', '--format=csv,noheader',
        ], text=True).strip()
        print('[pilot kernel]', gpu.name, torch.__version__, f'{gpu.total_memory / 2**30:.1f} GiB',
              f'configured power limit {power_limit}', flush=True)
        output = Path('/kaggle/working/kage-style-pilot')
        output.mkdir(parents=True, exist_ok=True)
        with (output / 'gpu.csv').open('w') as telemetry:
            sampler = subprocess.Popen([
                'nvidia-smi',
                '--query-gpu=timestamp,name,utilization.gpu,utilization.memory,memory.used,memory.total,'
                'power.draw,power.limit,clocks.sm,clocks.mem',
                '--format=csv', '-l', '15',
            ], stdout=telemetry)
            try:
                if BENCHMARK_DATASET:
                    candidate = dataset(inputs, BENCHMARK_DATASET, 'kage_style_benchmark.py')
                    subprocess.run([sys.executable, '-u', str(candidate / 'kage_style_benchmark.py'),
                                    '--root', str(root), '--candidate', str(candidate),
                                    '--output', str(output), *BENCHMARK_ARGS],
                                   env=env, check=True)
                    return
                args = ['--profile', TRAINING_PROFILE, '--output', str(output),
                        '--seeds', str(root / 'seeds'), '--route', str(root / 'frontier.npz'),
                        '--weights', str(root / 'warm.pt')]
                resume = root / 'resume.pt'
                script = 'kage_style_pilot.py'
                if resume.is_file():
                    script = 'kage_style_campaign.py'
                    args += ['--resume', str(resume)]
                    if EXPECTED_HANDOFF:
                        args += ['--resume-decisions', str(expected['decisions'])]
                    if (history := root / 'campaign.json').is_file():
                        args += ['--history', str(history)]
                else:
                    args += ['--eval-steps', '0']
                subprocess.run([sys.executable, '-u', str(root / 'rl/scripts' / script), *args],
                               env=env, check=True)
            finally:
                sampler.terminate()
                sampler.wait()


if __name__ == '__main__':
    main()
