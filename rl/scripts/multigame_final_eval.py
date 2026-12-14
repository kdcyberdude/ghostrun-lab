#!/usr/bin/env python3
"""Unified 10-Game Power-On Multi-Style Evaluator + Diversity Audit Gate.

Runs locked power-on episodes (no resets, no saved starts, lives carry over) for all 8
styles of any of the 10 dedicated games, computes witness-verified style factors via
rl/game_styles.py, checks full-game contrast & #1 rankings, and writes a JSON report.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'rl'))

from actions import pack, unpack  # noqa: E402
from game_styles import DEDICATED_10, GAME_STYLES, GameStyleScorer  # noqa: E402
from model import Policy  # noqa: E402
from rlenv import END_NAMES, RlEnv  # noqa: E402
from scripts.multigame_diversity_audit import evaluate_audit, print_audit, summarize_episode_factors  # noqa: E402


def eval_checkpoint(slug: str, ckpt_path: Path, device: str = 'cpu', max_steps: int = 25000,
                    greedy: bool = True, seed: int = 1000) -> dict:
    dev = torch.device(device)
    sd = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    cfg = sd.get('cfg', {})
    model = Policy(core=cfg.get('core', 512), moods=cfg.get('moods', 8), ram=False,
                   style_film=cfg.get('style_film', True)).to(dev)
    model.load_state_dict(sd['model'], strict=False)
    model.eval()

    scorer = GameStyleScorer(slug, count=8, device=dev, gamma=0.995)
    lib_path = (REPO / 'rl' / 'build' / 'librlenv_cpu.so') if dev.type == 'cpu' else None
    env = RlEnv({slug: 8}, device=dev, seed=seed, sticky=False, idle_max=0, dropout=False,
                level_cap=0, lib_path=lib_path)
    env.bind_ram(scorer.ram_addrs)
    env.start()

    moods = torch.arange(8, dtype=torch.long, device=dev)
    h = torch.zeros(8, model.core, device=dev)
    prev = torch.zeros(8, dtype=torch.long, device=dev)
    finished = [False] * 8
    acc = [{} for _ in range(8)]
    end_meta = [dict(style=GAME_STYLES[slug][i], won=0.0, end_reason='trunc', max_level=0.0,
                     decisions=0.0, return_val=0.0) for i in range(8)]
    before_ram = env.ram.clone()

    with torch.no_grad():
        for step in range(max_steps):
            if all(finished):
                break
            z = model.encode(env.obs, env.emph, env.timeline, unpack(prev), mood=moods)
            h = model.gru(z.float(), h)
            parts, _ = model.act(h, env.masks, greedy=greedy)
            act = pack(parts)
            env.actions.copy_(act.to(torch.int16))
            env.step()
            after_ram = env.ram.clone()
            ev = env.events
            mile = ((ev & 2) != 0) | ((ev & 8) != 0)
            _, fac = scorer.step(before_ram, after_ram, env.done, mile, moods)
            before_ram = after_ram

            for i in range(8):
                if finished[i]:
                    continue
                end_meta[i]['decisions'] += 1.0
                end_meta[i]['return_val'] += float(env.reward[i].item())
                for k, v in fac.items():
                    acc[i][k] = acc[i].get(k, 0.0) + float(v[i].item())
                if bool(env.done[i].item()):
                    inf = env.info[i].cpu().numpy()
                    er = END_NAMES.get(int(inf[2]), str(int(inf[2])))
                    end_meta[i]['end_reason'] = er
                    end_meta[i]['won'] = 1.0 if er == 'won' else 0.0
                    end_meta[i]['max_level'] = float(inf[4])
                    finished[i] = True
            prev = act

    rows = {}
    for i, sname in enumerate(GAME_STYLES[slug]):
        rows[sname] = summarize_episode_factors(slug, acc[i], {
            'style': sname,
            'won': end_meta[i]['won'],
            'end_reason': end_meta[i]['end_reason'],
            'max_level': end_meta[i]['max_level'],
            'decisions': end_meta[i]['decisions'],
            'return': end_meta[i]['return_val'],
        })
    return evaluate_audit(slug, rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--game', required=True, choices=DEDICATED_10)
    ap.add_argument('--ckpt', type=Path, required=True)
    ap.add_argument('--device', default='cpu', choices=('cpu', 'cuda'))
    ap.add_argument('--max-steps', type=int, default=25000)
    ap.add_argument('--seed', type=int, default=1000)
    ap.add_argument('--out-json', type=Path, default=None)
    args = ap.parse_args()

    report = eval_checkpoint(args.game, args.ckpt, device=args.device, max_steps=args.max_steps, seed=args.seed)
    print_audit(report)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + '\n')
        print(f'Wrote {args.out_json}')


if __name__ == '__main__':
    main()
