"""Archive and continue completed full-game sessions on the offline competition GPU."""
import hashlib
import json
import os
from pathlib import Path
import re
import sys

from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest

from kage_kaggle_watch import OWNER, api, artifacts, download, kaggle, save

SLUG = 'ghostrun-kage-full-game'
NOTEBOOK = f'{OWNER}/{SLUG}'
DATASET = f'{NOTEBOOK}-handoff'


def successor_source(root, decisions, stopped, version):
    """Use the preflighted curriculum worker; preserve this lane's own published weights."""
    history = root.parent / 'kage-overnight'
    for path in (history / 'pending.json', history / 'research.json'):
        if not path.is_file():
            continue
        trial = json.loads(path.read_text())
        if not trial.get('template') or int(trial['sequence']) < 3:
            continue
        source = Path(trial['template']).read_bytes()
        digest = hashlib.sha256(source).hexdigest()
        if digest != trial['sha256']:
            raise ValueError('The prepared worker differs from its preflight receipt')
        receipt = root / f'launch-{version}.json'
        if stopped and receipt.is_file() and json.loads(receipt.read_text())['sha256'] == digest:
            print('Checkpoint archived. Waiting for a revised research recipe after the training gate.', flush=True)
            return None
        code = source.decode()
        for name, value in [('EXPECTED_HANDOFF', decisions), ('PARENT_NOTEBOOK', None)]:
            code, count = re.subn(rf'^{name} = .*$', f'{name} = {value!r}', code, flags=re.M)
            if count != 1:
                raise ValueError(f'Cannot pin {name} in the preflighted worker')
        return code, digest
    print('Checkpoint archived. Waiting for the corrected curriculum worker to pass preflight.', flush=True)
    return None


def version():
    q = ApiGetKernelRequest()
    q.user_name, q.kernel_slug = OWNER, SLUG
    with api.build_kaggle_client() as client:
        return client.kernels.kernels_api_client.get_kernel(q).metadata.current_version_number


def check(root):
    v = version()
    status = api.kernels_status(NOTEBOOK).status.name
    print(f'Full-game v{v} {status}', flush=True)
    if status != 'COMPLETE':
        return
    snapshot = root / f'checkpoint-{v}'
    snapshot.mkdir(exist_ok=True)
    files = artifacts(SLUG)
    info = snapshot / 'ckpt_info.json'
    if not info.exists():
        download(files[info.name], info)
    decisions = json.loads(info.read_text())['decisions']
    weight = snapshot / 'resume.pt'
    if not weight.exists():
        download(files['ckpt_rank0_latest.pt'], weight, expected_checkpoint=True)
    handoff = root / 'handoff'
    receipt = handoff / 'handoff.json'
    prior = json.loads(receipt.read_text())
    if decisions < prior['decisions'] or (decisions == prior['decisions'] and prior.get('version') != v):
        raise RuntimeError('Session did not advance the published checkpoint')
    marker = f'full-game-{v}-{decisions}.json'
    if not (handoff / marker).exists():
        with weight.open('rb') as f:
            digest = hashlib.file_digest(f, 'sha256').hexdigest()
        state = dict(mode='resume', decisions=decisions, version=v, sha256=digest)
        # Local checkpoint archive and the upload are on the same filesystem.
        temp = handoff / 'resume.new'
        temp.unlink(missing_ok=True)
        os.link(weight, temp)
        temp.replace(handoff / 'resume.pt')
        save(receipt, state)
        save(handoff / marker, state)

    published = kaggle('datasets', 'files', DATASET, '--page-size', 200)
    if marker not in published:
        if 'ready' in kaggle('datasets', 'status', DATASET).lower():
            kaggle('datasets', 'version', '-p', handoff, '-m', f'Full-game v{v}, {decisions} decisions', seconds=1200)
        return
    if 'ready' not in kaggle('datasets', 'status', DATASET).lower():
        return
    next_job = successor_source(root, decisions, 'STOP' in files, v)
    if next_job is None:
        return
    source, digest = next_job
    (root / 'kernel/kage_full_game.py').write_text(source)
    meta_path = root / 'kernel/kernel-metadata.json'
    meta = json.loads(meta_path.read_text())
    native = f'{OWNER}/ghostrun-kage-emulation-width'
    if native not in meta['dataset_sources']:
        meta['dataset_sources'].append(native)
        save(meta_path, meta)
    if version() == v and api.kernels_status(NOTEBOOK).status.name == 'COMPLETE':
        output = kaggle('kernels', 'push', '-p', root / 'kernel', '-t', 43200, '--accelerator', 'NvidiaRtxPro6000')
        print(output, flush=True)
        if 'Kernel push error:' not in output and re.search(r'\b[Vv]ersion \d+', output):
            save(root / f'launch-{v+1}.json', dict(sha256=digest, source_decisions=decisions))


if __name__ == '__main__':
    check(Path(sys.argv[1]).resolve())
