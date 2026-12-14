"""Monitor and archive Kage checkpoints, with an explicit one-time handoff."""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
from zipfile import is_zipfile

from kaggle_project import configure

configure()
from kaggle import api
from kagglesdk.kernels.types.kernels_api_service import (
    ApiGetKernelRequest,
    ApiListKernelSessionOutputRequest,
)
import requests


OWNER = 'kdcyberdude'
SLUG = 'ghostrun-kage-eight-styles'
KERNEL = f'{OWNER}/{SLUG}'
DATASET = f'{OWNER}/ghostrun-kage-style-pilot-inputs'
BENCHMARK_SLUG = 'ghostrun-kage-rollout-performance'


def kaggle(*args, seconds=60):
    return subprocess.run(
        ['kaggle', *map(str, args)], capture_output=True, text=True, timeout=seconds, check=True,
    ).stdout


def current_version():
    request = ApiGetKernelRequest()
    request.user_name, request.kernel_slug = OWNER, SLUG
    with api.build_kaggle_client() as client:
        return client.kernels.kernels_api_client.get_kernel(request).metadata.current_version_number


def artifacts(slug=SLUG):
    request = ApiListKernelSessionOutputRequest()
    request.user_name, request.kernel_slug, request.page_size = OWNER, slug, 100
    wanted = {'ckpt_rank0_latest.pt', 'campaign.json', 'ckpt_info.json', 'pilot.json', 'benchmark.json', 'STOP'}
    found = {}
    with api.build_kaggle_client() as client:
        while True:
            page = client.kernels.kernels_api_client.list_kernel_session_output(request)
            for row in page.files:
                name = Path(row.file_name).name
                if name in wanted:
                    found[name] = row.url
            if not page.next_page_token:
                return found
            request.page_token = page.next_page_token


def download(url, destination, expected_checkpoint=False):
    """Write atomically and tolerate interruption of a large output transfer."""
    partial = destination.with_suffix('.partial')
    offset = partial.stat().st_size if partial.exists() else 0
    headers = {'Range': f'bytes={offset}-'} if offset else {}
    with requests.get(url, headers=headers, stream=True, timeout=(10, 45)) as response:
        response.raise_for_status()
        append = response.status_code == 206
        if append and not response.headers.get('Content-Range', '').startswith(f'bytes {offset}-'):
            raise RuntimeError('Unexpected resumed download range')
        with partial.open('ab' if append else 'wb') as out:
            for block in response.iter_content(chunk_size=4 * 1024 * 1024):
                out.write(block)
        expected = int(response.headers.get('Content-Length', 0))
        if expected and partial.stat().st_size != expected + (offset if append else 0):
            raise RuntimeError('Incomplete output download')
    if expected_checkpoint and not is_zipfile(partial):
        partial.unlink()
        raise RuntimeError('Kaggle output is not a complete PyTorch checkpoint archive')
    partial.replace(destination)


def save(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2) + '\n')
    tmp.replace(path)


def measured_profile(root, payload, profile):
    candidate = root / 'performance' / 'dataset'
    if profile != 'pro6000' or not (candidate / 'librlenv_cuda_sm120.so').is_file():
        return profile
    try:
        report = candidate.parent / 'benchmark.json'
        if not report.is_file():
            if api.kernels_status(f'{OWNER}/{BENCHMARK_SLUG}').status.name != 'COMPLETE':
                return profile
            download(artifacts(BENCHMARK_SLUG)['benchmark.json'], report)
        cases = json.loads(report.read_text())
        baseline = cases['baseline']
        options = {'optimized_pinned': 'pro6000-pinned-single', 'optimized_vram': 'pro6000-vram-single'}
        if baseline['returncode'] != 0:
            return profile
        fast = [name for name in options if cases[name]['returncode'] == 0 and cases[name].get('place_k') == 6
                and cases[name]['sps'] > 1.05 * baseline['sps']
                and cases[name]['end_to_end_sps'] > 1.05 * baseline['end_to_end_sps']]
    except (requests.RequestException, RuntimeError, ValueError, KeyError) as e:
        print(f'Keeping the measured baseline because benchmark results are unavailable: {e}', flush=True)
        return profile
    if not fast:
        return profile
    winner = max(fast, key=lambda name: cases[name]['end_to_end_sps'])
    for name in ('play_styles.py', 'coverage.py'):
        shutil.copyfile(candidate / name, payload / 'rl' / name)
    shutil.copyfile(candidate / 'librlenv_cuda_sm120.so', payload / 'librlenv_cuda_sm120.so')
    print(f'Using {options[winner]} after the RTX PRO 6000 benchmark '
          f'({baseline["sps"]:.0f} to {cases[winner]["sps"]:.0f} decisions/sec)', flush=True)
    return options[winner]


def status_snapshot(root, status, version):
    if status != 'RUNNING':
        print(f'Kaggle version {version}: {status}', flush=True)
        return
    with (root / 'running.log').open('w+') as log:
        try:
            subprocess.run(['kaggle', 'kernels', 'logs', '-f', KERNEL],
                           stdout=log, stderr=subprocess.STDOUT, timeout=15, check=False)
        except subprocess.TimeoutExpired:
            pass
        log.seek(0)
        lines = log.read().splitlines()
    updates = [line for line in lines if line.startswith('[rl] it ')]
    evaluations = [line for line in lines if line.startswith('[campaign]')]
    print(f'Kaggle version {version}: {status}', flush=True)
    for line in updates[-1:] + evaluations[-1:]:
        print(line.split(' | ')[0], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('staging', type=Path)
    parser.add_argument('--launch-after', type=int, help='approve a one-time launch after this notebook version')
    a = parser.parse_args()
    root = a.staging.resolve()
    state_path = root / 'watch.json'
    state = json.loads(state_path.read_text()) if state_path.is_file() else {}
    version = current_version()
    status = api.kernels_status(KERNEL).status.name
    status_snapshot(root, status, version)
    if status != 'COMPLETE':
        return
    launch = a.launch_after == version
    if state.get('archived_version') != version or (launch and state.get('packaged_version') != version):
        snapshot = root / f'checkpoint-{version}'
        snapshot.mkdir(exist_ok=True)
        files = artifacts()
        for name in ('ckpt_info.json', 'campaign.json', 'pilot.json'):
            if name in files and not (snapshot / name).is_file():
                download(files[name], snapshot / name)
        info = json.loads((snapshot / 'ckpt_info.json').read_text())
        if info['decisions'] <= state.get('decisions', 0):
            raise RuntimeError('The completed session did not advance the checkpoint')
        resume = snapshot / 'resume.pt'
        if not resume.exists():
            download(files['ckpt_rank0_latest.pt'], resume, expected_checkpoint=True)
        if not is_zipfile(resume):
            raise RuntimeError(f'Invalid resume checkpoint at {resume}')
        history = ['campaign.json'] if (snapshot / 'campaign.json').exists() else []
        if history:
            last = json.loads((snapshot / history[0]).read_text())[-1]
            if last['decisions'] != info['decisions']:
                raise RuntimeError('Latest checkpoint and evaluation do not match')
            wins = {style: sum(t['end'] == 'won' for t in result['sampled'])
                    for style, result in last['styles'].items()}
            traces = len({result['greedy'][0]['trace'] for result in last['styles'].values()})
            print(f'Window {last["window"]}, {info["decisions"]:,} decisions, '
                  f'fresh-start sampled wins {wins}, {traces} distinct greedy traces', flush=True)
        print(f'Archived version {version} at {info["decisions"]:,} decisions', flush=True)
        state['archived_version'] = version
        save(state_path, state)
        if not launch:
            return
        bundle = root / 'dataset' / 'kage-style-pilot.tar.gz'
        tmp = bundle.with_suffix('.partial')
        marker = f'handoff-{version}.json'
        save(snapshot / marker, dict(decisions=info['decisions'], bytes=resume.stat().st_size))
        profile = measured_profile(root, root / 'payload', state.get('profile', 'pro6000'))
        scripts = root / 'payload' / 'rl' / 'scripts'
        for name in ('kage_style_campaign.py', 'kage_style_pilot.py'):
            shutil.copyfile(Path(__file__).with_name(name), scripts / name)
        subprocess.run(['tar', '-I', 'pigz -1 -p 4', '-cf', tmp, '-C', root / 'payload', '.',
                        '-C', snapshot, 'resume.pt', *history, marker], check=True)
        os.replace(tmp, bundle)
        print(kaggle('datasets', 'version', '-p', root / 'dataset', '-m',
                     f'Kage continuation from notebook version {version}, {info["decisions"]} decisions',
                     seconds=600).strip(), flush=True)
        state.update(packaged_version=version, decisions=info['decisions'], marker=marker, profile=profile)
        save(state_path, state)
    if not launch:
        return
    marker = state.get('marker')
    expected = json.loads((root / f'checkpoint-{state["packaged_version"]}' / marker).read_text())
    for _ in range(12):
        ready = re.search(r'\bready\b', kaggle('datasets', 'status', DATASET), re.IGNORECASE)
        listed = kaggle('datasets', 'files', DATASET, '--page-size', 100) if ready else ''
        resume_listed = re.search(rf'^resume\.pt\s+{expected["bytes"]}\s', listed, re.MULTILINE)
        if ready and marker in listed and resume_listed:
            break
        time.sleep(5)
    else:
        raise RuntimeError('Kaggle is still processing the checkpoint dataset')
    if current_version() != version or api.kernels_status(KERNEL).status.name != status:
        raise RuntimeError('Notebook changed during preparation; recheck on the next poll')
    template = Path(__file__).with_name('kage_style_kaggle.py').read_text()
    (root / 'kernel' / 'kage_style_kaggle.py').write_text(
        template.replace('EXPECTED_HANDOFF = None', f'EXPECTED_HANDOFF = {marker!r}')
        .replace("TRAINING_PROFILE = 'pro6000'", f'TRAINING_PROFILE = {state.get("profile", "pro6000")!r}'))
    print(kaggle('kernels', 'push', '-p', root / 'kernel', '-t', 12 * 3600,
                 '--accelerator', 'NvidiaRtxPro6000', seconds=120).strip(), flush=True)


if __name__ == '__main__':
    main()
