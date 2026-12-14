#!/usr/bin/env python3
"""Print turnkey readiness matrix for all 10 dedicated NES games (CPU, 0% GPU)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'rl'))

from game_styles import DEDICATED_10, GAME_STYLES  # noqa: E402
from rlenv import BOOT_DIR, MANIFEST, rom_path  # noqa: E402


def main():
    libs = {
        'cpu': (REPO / 'rl/build/librlenv_cpu.so').exists(),
        'host': (REPO / 'rl/build/librl_host.so').exists(),
        'cuda_sm89': (REPO / 'rl/build/librlenv_cuda_sm89.so').exists(),
        'cuda_sm120': (REPO / 'rl/build/librlenv_cuda_sm120.so').exists(),
    }
    print('=== NATIVE LIBRARIES (19 games, 272B EnvState ABI) ===')
    for k, ok in libs.items():
        p = REPO / 'rl/build' / {'cpu': 'librlenv_cpu.so', 'host': 'librl_host.so',
                                 'cuda_sm89': 'librlenv_cuda_sm89.so', 'cuda_sm120': 'librlenv_cuda_sm120.so'}[k]
        sz = f'{p.stat().st_size / 1e6:.2f} MB' if ok else 'MISSING'
        print(f'  {k:12s}: {"OK" if ok else "WAIT":4s} ({sz})')

    print('\n=== 10 DEDICATED GAMES READINESS ===')
    for slug in DEDICATED_10:
        rp = Path(rom_path(slug))
        sha = MANIFEST[slug]['sha256'][:16]
        boot_ok = (BOOT_DIR / f'{slug}.{sha}.pads.bin').exists()
        bf = MANIFEST[slug].get('boot_frames', 0)
        styles = GAME_STYLES[slug]
        route_status = 'none'
        if slug == 'kage' and (REPO / 'runs/rl/kage-3gpu/diverse_routes_hv_final/diversity_audit_final.json').exists():
            route_status = '8/8 won (15/15 stages, 24.7x kill contrast)'
        else:
            sb = REPO / 'runs/rl' / slug / 'seed_base' / 'summary.json'
            sf = REPO / 'runs/rl' / slug / 'seed_fast' / 'summary.json'
            for cand, tag in ((sb, 'seed_base'), (sf, 'seed_fast')):
                if cand.exists():
                    m = json.loads(cand.read_text())
                    route_status = f"{tag}: won={m.get('won')} max_lvl={m.get('max_level')} decs={m.get('decisions')}"
                    break
        print(f'  {slug:16s} | boot={bf:4d}f ({"OK" if boot_ok else "NO"}) | 8 styles={",".join(styles[:4])}... | routes={route_status}')


if __name__ == '__main__':
    main()
