"""Unified 9-Game High-Contrast Opposite-Style Registry & Vectorized Reward Engine.

Supports all 9 dedicated NES games:
  kage, smb, finalmission, adventureisland, bomberman,
  chipndale, superc, supertank, tinytoon

Each game defines 8 genuinely opposite, unmistakable play styles (mood 0..7)
backed by witness-verified RAM factors from scripts/reward10/games/<slug>.py
(plus Kage's full-game witness-verified enemy-kill detector).

RAM is used ONLY offline for style reward, search scoring, and diversity auditing —
NEVER fed to the pixel-only neural actor.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import torch

DEDICATED_10 = (
    'kage', 'smb', 'finalmission', 'adventureisland', 'bomberman',
    'chipndale', 'superc', 'supertank', 'tinytoon', 'snowbros',
)
DEDICATED_9 = DEDICATED_10  # backwards-compat alias (now includes snowbros)

# 8 genuinely opposite, high-contrast styles per game (indices 0..7 match mood_n=8 in Policy).
GAME_STYLES: Dict[str, Tuple[str, ...]] = {
    'kage': (
        'fast', 'careful', 'equipped', 'explorer',
        'collector', 'boss', 'attacker', 'low-attacker',
    ),
    'smb': (
        'fast', 'careful', 'equipped', 'explorer',
        'collector', 'attacker', 'low-attacker', 'runner',
    ),
    'finalmission': (
        'fast', 'careful', 'attacker', 'low-attacker',
        'upper', 'lower', 'frontline', 'backline',
    ),
    'adventureisland': (
        'fast', 'careful', 'collector', 'attacker',
        'low-attacker', 'jumper', 'grounded', 'explorer',
    ),
    'bomberman': (
        'fast', 'careful', 'demolition', 'precision',
        'collector', 'multikill', 'brawler', 'explorer',
    ),
    'chipndale': (
        'fast', 'careful', 'climber', 'lowroad',
        'explorer', 'patient', 'rusher', 'boss',
    ),
    'superc': (
        'fast', 'careful', 'equipped', 'default-gun',
        'prone-sniper', 'jumper', 'explorer', 'boss',
    ),
    'supertank': (
        'fast', 'base-guard', 'spawn-hunter', 'collector',
        'heavy-hunter', 'trigger-happy', 'sniper', 'roamer',
    ),
    'tinytoon': (
        'fast', 'collector', 'attacker', 'low-attacker',
        'sprinter', 'jumper', 'helper', 'explorer',
    ),
    'snowbros': (
        'fast', 'careful', 'avalanche', 'methodical',
        'potion-hunter', 'purist', 'high-ground', 'ground-fighter',
    ),
}

# Canonical primary audit metric & direction ('max' or 'min') for each style of each game.
# Used by multigame_diversity_audit.py to gate full-game unmistakable diversity.
STYLE_SIGNATURE: Dict[str, Dict[str, Tuple[str, str]]] = {
    'kage': {
        'fast': ('decisions', 'min'),
        'careful': ('damage', 'min'),
        'equipped': ('gear_mean', 'max'),
        'explorer': ('regions', 'max'),
        'collector': ('pickups', 'max'),
        'boss': ('boss_decisions', 'min'),
        'attacker': ('kills', 'max'),
        'low-attacker': ('kills', 'min'),
    },
    'smb': {
        'fast': ('decisions', 'min'),
        'careful': ('run_frac', 'min'),
        'equipped': ('power_mean', 'max'),
        'explorer': ('regions', 'max'),
        'collector': ('coins', 'max'),
        'attacker': ('kills', 'max'),
        'low-attacker': ('kills', 'min'),
        'runner': ('run_frac', 'max'),
    },
    'finalmission': {
        'fast': ('decisions', 'min'),
        'careful': ('hits_taken', 'min'),
        'attacker': ('kills', 'max'),
        'low-attacker': ('kills', 'min'),
        'upper': ('upper_frac', 'max'),
        'lower': ('upper_frac', 'min'),
        'frontline': ('left_frac', 'min'),
        'backline': ('left_frac', 'max'),
    },
    'adventureisland': {
        'fast': ('decisions', 'min'),
        'careful': ('vitality_mean', 'max'),
        'collector': ('food_eaten', 'max'),
        'attacker': ('axes_thrown', 'max'),
        'low-attacker': ('axes_thrown', 'min'),
        'jumper': ('air_frac', 'max'),
        'grounded': ('air_frac', 'min'),
        'explorer': ('backtrack_px', 'max'),
    },
    'bomberman': {
        'fast': ('decisions', 'min'),
        'careful': ('near_enemy_frac', 'min'),
        'demolition': ('soft_blocks_destroyed', 'max'),
        'precision': ('bombs_placed', 'min'),
        'collector': ('power_ups_collected', 'max'),
        'multikill': ('multi_kills', 'max'),
        'brawler': ('near_enemy_frac', 'max'),
        'explorer': ('tiles_walked', 'max'),
    },
    'chipndale': {
        'fast': ('decisions', 'min'),
        'careful': ('deaths', 'min'),
        'climber': ('climb_px', 'max'),
        'lowroad': ('drop_px', 'max'),
        'explorer': ('backtrack_px', 'max'),
        'patient': ('still_frac', 'max'),
        'rusher': ('still_frac', 'min'),
        'boss': ('boss_decisions', 'min'),
    },
    'superc': {
        'fast': ('decisions', 'min'),
        'careful': ('deaths', 'min'),
        'equipped': ('special_weapon_frac', 'max'),
        'default-gun': ('special_weapon_frac', 'min'),
        'prone-sniper': ('prone_frac', 'max'),
        'jumper': ('jumps', 'max'),
        'explorer': ('backward_px', 'max'),
        'boss': ('score', 'max'),
    },
    'supertank': {
        'fast': ('decisions', 'min'),
        'base-guard': ('near_base_frac', 'max'),
        'spawn-hunter': ('up_field_frac', 'max'),
        'collector': ('items_collected', 'max'),
        'heavy-hunter': ('kills_strong', 'max'),
        'trigger-happy': ('shots_fired', 'max'),
        'sniper': ('shots_per_kill', 'min'),
        'roamer': ('pixels_driven', 'max'),
    },
    'tinytoon': {
        'fast': ('decisions', 'min'),
        'collector': ('carrots', 'max'),
        'attacker': ('stomps', 'max'),
        'low-attacker': ('stomps', 'min'),
        'sprinter': ('run_frac', 'max'),
        'jumper': ('air_frac', 'max'),
        'helper': ('helper_frac', 'max'),
        'explorer': ('backward_pixels', 'max'),
    },
    'snowbros': {
        'fast': ('decisions', 'min'),
        'careful': ('near_enemy_frac', 'min'),
        'avalanche': ('multi_kills', 'max'),
        'methodical': ('multi_kills', 'min'),
        'potion-hunter': ('potion_frac', 'max'),
        'purist': ('potion_frac', 'min'),
        'high-ground': ('upper_frac', 'max'),
        'ground-fighter': ('upper_frac', 'min'),
    },
}

# Opposite pairs explicitly checked by the diversity audit for dramatic contrast.
OPPOSITE_PAIRS: Dict[str, Tuple[Tuple[str, str, str], ...]] = {
    'kage': (('attacker', 'low-attacker', 'kills'), ('explorer', 'fast', 'regions')),
    'smb': (
        ('attacker', 'low-attacker', 'kills'),
        ('collector', 'fast', 'coins'),
        ('explorer', 'fast', 'regions'),
        ('runner', 'careful', 'run_frac'),
        ('equipped', 'fast', 'power_mean'),
    ),
    'finalmission': (
        ('attacker', 'low-attacker', 'kills'),
        ('upper', 'lower', 'upper_frac'),
        ('backline', 'frontline', 'left_frac'),
    ),
    'adventureisland': (
        ('attacker', 'low-attacker', 'axes_thrown'),
        ('jumper', 'grounded', 'air_frac'),
        ('collector', 'fast', 'food_eaten'),
    ),
    'bomberman': (
        ('demolition', 'precision', 'bombs_placed'),
        ('brawler', 'careful', 'near_enemy_frac'),
        ('explorer', 'fast', 'tiles_walked'),
    ),
    'chipndale': (
        ('patient', 'rusher', 'still_frac'),
        ('climber', 'lowroad', 'climb_px'),
        ('explorer', 'fast', 'backtrack_px'),
    ),
    'superc': (
        ('equipped', 'default-gun', 'special_weapon_frac'),
        ('prone-sniper', 'jumper', 'prone_frac'),
        ('explorer', 'fast', 'backward_px'),
    ),
    'supertank': (
        ('base-guard', 'spawn-hunter', 'near_base_frac'),
        ('trigger-happy', 'sniper', 'shots_fired'),
        ('roamer', 'fast', 'pixels_driven'),
    ),
    'tinytoon': (
        ('attacker', 'low-attacker', 'stomps'),
        ('sprinter', 'explorer', 'run_frac'),
        ('jumper', 'fast', 'air_frac'),
    ),
    'snowbros': (
        ('avalanche', 'methodical', 'multi_kills'),
        ('potion-hunter', 'purist', 'potion_frac'),
        ('high-ground', 'ground-fighter', 'upper_frac'),
    ),
}

# Compact RAM addresses needed per game (for env.bind_ram() -> fast zero-bloat GPU/CPU reads).
KAGE_BOSSES = ((0, 0x81, 0x14), (3, 0x80, 0x10), (6, 0x82, 0x1F),
               (9, 0x85, 0x33), (12, 0x84, 0x45), (14, 0x88, 0x4F))


def _game_ram_addrs(slug: str) -> List[int]:
    if slug == 'kage':
        # Full 2048 needed only if indexing 0x540+slot; we include 0x540..0x5FF (192B) + core bytes!
        addrs = [0x02, 0x22, 0x23, 0x24, 0x25, 0x40, 0xD1, 0x610, 0x620, 0x630, 0x640,
                 0x662, 0x671, 0x680, 0x692, 0x6A0, 0x6A1, 0x6F0]
        addrs += list(range(0x540, 0x600))
        addrs += list(range(0x708, 0x710))
        addrs += list(range(0x788, 0x790))
        addrs += list(range(0x798, 0x7A0))
        addrs += list(range(0x7F8, 0x800))
        return sorted(set(addrs))
    if slug == 'smb':
        addrs = [0x0E, 0x1D, 0x57, 0x6D, 0x86, 0xB5, 0xCE, 0x484, 0x6CE, 0x74E, 0x750, 0x756,
                 0x75A, 0x75C, 0x75E, 0x75F, 0x770, 0x772]
        addrs += list(range(0x0F, 0x14)) + list(range(0x1E, 0x23))
        return sorted(set(addrs))
    if slug == 'finalmission':
        return sorted(set([0x02, 0x03, 0x0E, 0x1C, 0x1E, 0x38, 0x4D, 0x4E, 0x4F, 0x6B, 0x85,
                           0x8A, 0x8B, 0x8C, 0x3E6, 0x40A, 0x40E, 0x40F, 0x52E, 0x52F]))
    if slug == 'adventureisland':
        addrs = [0x00, 0x37, 0x38, 0x3A, 0x3B, 0x3F, 0x40, 0x43, 0x44, 0x6D, 0x76, 0x79, 0x584, 0x5C4, 0x671]
        addrs += [0x561, 0x562, 0x563, 0x571, 0x572, 0x573, 0x5E1, 0x5E2, 0x5E3]
        return sorted(set(addrs))
    if slug == 'bomberman':
        addrs = [0x0B, 0x28, 0x2A, 0x58, 0x5C, 0x5D, 0x60, 0x68, 0x93]
        addrs += list(range(0x200, 0x200 + 32 * 13))
        addrs += list(range(0x576, 0x58A)) + list(range(0x594, 0x59E))
        return sorted(set(addrs))
    if slug == 'chipndale':
        return sorted(set([0x2E, 0x54, 0x68, 0x6A, 0x6E, 0xEE, 0x510, 0x520, 0x5B6]))
    if slug == 'superc':
        return sorted(set([0x18, 0x38, 0x50, 0x53, 0x64, 0x65, 0x82, 0xA0, 0xAE, 0xB8, 0xBA, 0xCC, 0xFC,
                           0x7E3, 0x7E4, 0x7E5]))
    if slug == 'supertank':
        return sorted(set([0x15, 0x16, 0x17, 0x18, 0x19, 0x1A, 0x1B, 0x51, 0x68, 0x6B, 0x73, 0x74, 0x75, 0x76,
                           0x80, 0x85, 0x90, 0x98, 0xA0, 0xCC]))
    if slug == 'tinytoon':
        return sorted(set([0x2B, 0x4C, 0x4D, 0x53, 0x61, 0x64, 0x69, 0x70, 0x82, 0xFC, 0xFD,
                           0x7E0, 0x7E1, 0x7F5, 0x7F6, 0x7F7]))
    if slug == 'snowbros':
        addrs = [0x51, 0x6F, 0x70, 0x73, 0x76, 0x78, 0x7A, 0x85, 0x88]
        addrs += list(range(0x450, 0x460))
        addrs += list(range(0x463, 0x473))
        addrs += list(range(0x476, 0x486))
        addrs += list(range(0x50E, 0x51E))
        return sorted(set(addrs))
    raise ValueError(f'Unknown dedicated game: {slug}')


GAME_RAM_ADDRS: Dict[str, List[int]] = {g: _game_ram_addrs(g) for g in DEDICATED_9}


class PerStyleReturnNorm:
    """Running per-style return standardizer for Stage 3 Win-Gated Style-PPO.

    Keeps each of the 8 styles on a matched gradient scale so high-variance styles
    (e.g. exploration) never drown out subtle surgical styles (e.g. low-attacker).
    """

    def __init__(self, n_styles: int = 8, eps: float = 1e-4, clip: float = 5.0, device='cpu'):
        self.n_styles = n_styles
        self.eps = eps
        self.clip = clip
        self.count = torch.full((n_styles,), 1e-2, dtype=torch.float64, device=device)
        self.mean = torch.zeros(n_styles, dtype=torch.float64, device=device)
        self.m2 = torch.full((n_styles,), 1e-2, dtype=torch.float64, device=device)

    @torch.no_grad()
    def update(self, values: torch.Tensor, moods: torch.Tensor):
        v = values.detach().double().reshape(-1)
        m = moods.detach().long().reshape(-1)
        for s in range(self.n_styles):
            mask = m == s
            n = int(mask.sum().item())
            if n == 0:
                continue
            xs = v[mask]
            batch_mean = xs.mean()
            batch_var = xs.var(unbiased=False)
            delta = batch_mean - self.mean[s]
            tot = self.count[s] + n
            self.mean[s] = self.mean[s] + delta * (n / tot)
            self.m2[s] = self.m2[s] + batch_var * n + (delta * delta) * (self.count[s] * n / tot)
            self.count[s] = tot

    def normalize(self, values: torch.Tensor, moods: torch.Tensor) -> torch.Tensor:
        var = (self.m2 / self.count.clamp(min=1e-2)).clamp(min=self.eps)
        std = var.sqrt().to(dtype=values.dtype, device=values.device)
        scale = std[moods.long()]
        return (values / scale).clamp(-self.clip, self.clip)

    def state_dict(self):
        return {'count': self.count.cpu(), 'mean': self.mean.cpu(), 'm2': self.m2.cpu()}

    def load_state_dict(self, sd):
        self.count.copy_(sd['count'].to(self.count.device))
        self.mean.copy_(sd['mean'].to(self.mean.device))
        self.m2.copy_(sd['m2'].to(self.m2.device))


class GameStyleScorer:
    """Vectorized PyTorch per-step style factor extractor & dense/milestone style rewarder.

    Works identically on CPU or CUDA over N parallel environments!
    Call `step(before_ram, after_ram, done, milestone, mood)` where `before_ram` and `after_ram`
    have shape `[N, len(self.ram_addrs)]` (uint8) from `env.bind_ram(scorer.ram_addrs)`.
    """

    def __init__(self, slug: str, count: int, device: torch.device | str = 'cpu', gamma: float = 0.995,
                 style_budget: float = 0.50):
        if slug not in GAME_STYLES:
            raise ValueError(f'Unsupported game {slug!r}; expected one of {DEDICATED_9}')
        self.slug = slug
        self.styles = GAME_STYLES[slug]
        self.n_styles = len(self.styles)
        self.count = int(count)
        self.device = torch.device(device)
        self.gamma = float(gamma)
        self.budget = float(style_budget)
        self.rate = self.budget * (1.0 - self.gamma)

        self.ram_addrs = list(GAME_RAM_ADDRS[slug])
        self.idx = {a: i for i, a in enumerate(self.ram_addrs)}

        # Universal 64x64 bitset visited tracker per stage (up to 32 levels x 64 rows x 64 cols)
        self.visited = torch.zeros(self.count, 32 * 64, dtype=torch.int64, device=self.device)
        # Non-farmable Kage enemy-kill bitset (128 bits = 2 int64 per env, reset on stage change / done)
        self.kage_kill_lo = torch.zeros(self.count, dtype=torch.int64, device=self.device)
        self.kage_kill_hi = torch.zeros(self.count, dtype=torch.int64, device=self.device)
        self.kage_bosses = torch.tensor(KAGE_BOSSES, dtype=torch.long, device=self.device)
        # Bomberman / Snow Bros multi-kill recency counter (decisions since last kill)
        self.bm_since_kill = torch.full((self.count,), 99, dtype=torch.int32, device=self.device)
        # Episode running counters for audit & milestone scoring
        self.ep_steps = torch.zeros(self.count, dtype=torch.float32, device=self.device)
        self.ep_live = torch.zeros(self.count, dtype=torch.float32, device=self.device)
        self.ep_style_acc = torch.zeros(self.count, dtype=torch.float32, device=self.device)

    def reset_envs(self, mask: torch.Tensor):
        if not bool(mask.any()):
            return
        self.visited.masked_fill_(mask[:, None], 0)
        self.kage_kill_lo.masked_fill_(mask, 0)
        self.kage_kill_hi.masked_fill_(mask, 0)
        self.bm_since_kill.masked_fill_(mask, 99)
        self.ep_steps.masked_fill_(mask, 0.0)
        self.ep_live.masked_fill_(mask, 0.0)
        self.ep_style_acc.masked_fill_(mask, 0.0)

    def _b(self, ram: torch.Tensor, addr: int) -> torch.Tensor:
        return ram[:, self.idx[addr]].long()

    def _slice(self, ram: torch.Tensor, start: int, end: int) -> torch.Tensor:
        i0 = self.idx[start]
        # Contiguous slice when all addresses in [start, end) were added in order
        return ram[:, i0:i0 + (end - start)].long()

    def _visit_cell(self, level: torch.Tensor, gx: torch.Tensor, gy: torch.Tensor,
                    live: torch.Tensor, reset: torch.Tensor) -> torch.Tensor:
        self.visited.masked_fill_(reset[:, None], 0)
        col = ((level.clamp(0, 31) * 64) + gy.clamp(0, 63)).unsqueeze(1)
        bit = torch.ones_like(gx, dtype=torch.int64) << gx.clamp(0, 63)
        seen = self.visited.gather(1, col).squeeze(1)
        new = live & ((seen & bit) == 0)
        self.visited.scatter_(1, col, (seen | torch.where(new, bit, 0)).unsqueeze(1))
        return (new & ~reset).float()

    def _bcd3(self, ram: torch.Tensor, a2: int, a1: int, a0: int) -> torch.Tensor:
        b2, b1, b0 = self._b(ram, a2), self._b(ram, a1), self._b(ram, a0)
        d = lambda x: (x >> 4) * 10 + (x & 15)
        return (d(b2) * 10000 + d(b1) * 100 + d(b0)) * 10

    def step(
        self,
        before: torch.Tensor,
        after: torch.Tensor,
        done: torch.Tensor,
        milestone: torch.Tensor,
        mood: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute vectorized dense + milestone style reward [N] and per-step factor deltas."""
        done_b = done.bool()
        mile_b = milestone.bool()
        mood_l = mood.long()
        N = before.shape[0]
        zeros = torch.zeros(N, dtype=torch.float32, device=self.device)
        ones = torch.ones(N, dtype=torch.float32, device=self.device)
        r = self.rate  # ~0.0025 at gamma=0.995, budget=0.50

        self.ep_steps += 1.0
        fac: Dict[str, torch.Tensor] = {'decisions': ones}

        if self.slug == 'kage':
            st0, st1 = self._b(before, 0x40), self._b(after, 0x40)
            live0 = (st0 < 15) & (self._b(before, 0x02) == 0) & (self._b(before, 0x6F0) > 0) & (self._b(before, 0x6F0) <= 16) & (self._b(before, 0xD1) == 0)
            live1 = (st1 < 15) & (self._b(after, 0x02) == 0) & (self._b(after, 0x6F0) > 0) & (self._b(after, 0x6F0) <= 16) & (self._b(after, 0xD1) == 0)
            same = (~done_b) & live0 & live1 & (st0 == st1)

            # Reset per-stage kill dedup bitset on stage change or done
            rst_k = done_b | (st0 != st1)
            self.kage_kill_lo.masked_fill_(rst_k, 0)
            self.kage_kill_hi.masked_fill_(rst_k, 0)

            gx = self._b(after, 0x620) >> 2
            gy = self._b(after, 0x640) >> 2
            new_reg = self._visit_cell(st1, gx, gy, live1 & (self._b(after, 0x6A1) != 8), done_b)

            hp0 = self._b(before, 0x6F0).float()
            hp1 = self._b(after, 0x6F0).float()
            dmg = ((hp0 - hp1).clamp(0.0, 16.0)) * same.float() * (self._b(after, 0x6A1) != 14).float()

            # Witness-verified non-boss enemy kills across all 8 object slots (0x708..0x70F)
            k0 = self._slice(before, 0x708, 0x710)
            k1 = self._slice(after, 0x708, 0x710)
            sel0 = self._slice(before, 0x798, 0x7A0)
            it0 = self._slice(before, 0x788, 0x790)
            ehp0 = self._slice(before, 0x7F8, 0x800)
            ehp1 = self._slice(after, 0x7F8, 0x800)
            is_pickup = (it0 >= 0x80) & (it0 <= 0xB0) & ((it0 & 7) == 0)
            raw_kill = same[:, None] & (k0 > 0) & (k0 < 0x80) & (k1 == k0) & (sel0 != 0x61) & (~is_pickup) & (ehp0 > 0) & (ehp0 <= 64) & (ehp1 == 0)
            # Deduplicate by enemy slot ID k0 (1..127) per stage
            uniq_kills = torch.zeros(N, dtype=torch.float32, device=self.device)
            for s in range(8):
                hit = raw_kill[:, s]
                if bool(hit.any()):
                    eid = k0[:, s].clamp(0, 127)
                    is_hi = eid >= 64
                    bit = torch.ones_like(eid, dtype=torch.int64) << (eid & 63)
                    seen_lo = (self.kage_kill_lo & bit) != 0
                    seen_hi = (self.kage_kill_hi & bit) != 0
                    seen = torch.where(is_hi, seen_hi, seen_lo)
                    fresh = hit & (~seen)
                    uniq_kills += fresh.float()
                    self.kage_kill_lo = torch.where(fresh & (~is_hi), self.kage_kill_lo | bit, self.kage_kill_lo)
                    self.kage_kill_hi = torch.where(fresh & is_hi, self.kage_kill_hi | bit, self.kage_kill_hi)

            # Pickups (verified: $540+k0 0x81->0, k0>0 -> k1==0, item code valid)
            s540_0 = self._slice(before, 0x540, 0x600)
            s540_1 = self._slice(after, 0x540, 0x600)
            k0_idx = k0.clamp(0, 0xBF)
            rev0 = s540_0.gather(1, k0_idx)
            rev1 = s540_1.gather(1, k0_idx)
            pickups = (same[:, None] & (k0 > 0) & (k0 <= 0xBF) & (k1 == 0) & (rev0 == 0x81) & (rev1 == 0)
                       & is_pickup & (ehp0 == it0)).sum(dim=1).float()

            tier = ((self._b(before, 0x680) >> 2) & 3).float() / 3.0
            ammo_cap = torch.where(self._b(before, 0x671) == 0, 20.0, 5.0)
            ammo = (self._b(before, 0x662).float() / ammo_cap).clamp(0.0, 1.0)
            gear = 0.7 * tier + 0.3 * ammo

            ident = torch.stack((st0, self._b(before, 0x708), self._b(before, 0x798)), dim=1)
            in_boss = ((ident[:, None] == self.kage_bosses).all(dim=2).any(dim=1) & live0 & (self._b(before, 0x7F8) > 0)).float()

            # 8 styles: fast, careful, equipped, explorer, collector, boss, attacker, low-attacker
            choices = torch.stack((
                -2.0 * r * ones,                                                                # 0 fast
                -0.06 * dmg + 0.35 * (hp0 / 16.0) * mile_b.float(),                             # 1 careful
                0.015 * gear * live0.float() + 0.45 * gear * mile_b.float(),                    # 2 equipped
                0.025 * new_reg,                                                                # 3 explorer
                0.15 * pickups,                                                                 # 4 collector
                -3.0 * r * in_boss + 0.30 * (in_boss > 0).float() * mile_b.float(),             # 5 boss
                0.12 * uniq_kills,                                                              # 6 attacker
                -0.18 * uniq_kills + 0.25 * mile_b.float(),                                     # 7 low-attacker
            ), dim=0)
            fac.update(live=live0.float(), damage=dmg, regions=new_reg, pickups=pickups,
                       kills=uniq_kills, gear=gear * live0.float(), boss_decisions=in_boss)

        elif self.slug == 'smb':
            m0, t0, r0 = self._b(before, 0x770), self._b(before, 0x772), self._b(before, 0x0E)
            m1, t1, r1 = self._b(after, 0x770), self._b(after, 0x772), self._b(after, 0x0E)
            live0 = (m0 == 1) & (t0 == 3) & (r0 == 8)
            live1 = (m1 == 1) & (t1 == 3) & (r1 == 8)
            lv0 = self._b(before, 0x75F) * 4 + self._b(before, 0x75C)
            lv1 = self._b(after, 0x75F) * 4 + self._b(after, 0x75C)
            same = (~done_b) & live0 & live1 & (lv0 == lv1)

            pg1 = self._b(after, 0x6D)
            x1 = torch.where(pg1 > 127, pg1 - 256, pg1) * 256 + self._b(after, 0x86)
            pg0 = self._b(before, 0x6D)
            x0 = torch.where(pg0 > 127, pg0 - 256, pg0) * 256 + self._b(before, 0x86)
            gx = ((x1 + 512) // 64).clamp(0, 63)
            gy = (self._b(after, 0xCE) // 32).clamp(0, 63)
            new_reg = self._visit_cell(lv1, gx, gy, live1, done_b)

            coins_d = ((self._b(after, 0x75E) - self._b(before, 0x75E)) % 100).float() * same.float()
            coins_d = torch.where(coins_d > 5, zeros, coins_d)
            pwr0, pwr1 = self._b(before, 0x756), self._b(after, 0x756)
            powerups = (pwr1 - pwr0).clamp(min=0).float() * same.float()
            power_val = (pwr0.clamp(0, 2).float() / 2.0) * live0.float()

            spd = self._b(after, 0x57)
            spd_s = torch.where(spd > 127, spd - 256, spd).abs()
            running = ((spd_s > 0x18) & live1).float()
            back_px = (x0 - x1).clamp(0, 48).float() * same.float()

            fb_d = ((self._b(after, 0x6CE) - self._b(before, 0x6CE)) % 256).float() * same.float()
            fb_d = torch.where(fb_d > 4, zeros, fb_d)
            stomps = (self._b(after, 0x484) - self._b(before, 0x484)).clamp(min=0).float() * same.float()
            ef0, ef1 = self._slice(before, 0x0F, 0x14), self._slice(after, 0x0F, 0x14)
            es0, es1 = self._slice(before, 0x1E, 0x23), self._slice(after, 0x1E, 0x23)
            kn0 = (ef0 != 0) & ((es0 & 0x20) != 0)
            kn1 = (ef1 != 0) & ((es1 & 0x20) != 0)
            knocks = (kn1 & (~kn0) & same[:, None]).sum(dim=1).float()
            kills = stomps + knocks
            died = ((m1 == 1) & ((r1 == 6) | (r1 == 0xB) | ((r1 == 8) & (self._b(after, 0xB5) >= 2))) & live0).float()

            # 8 styles: fast, careful, equipped, explorer, collector, attacker, low-attacker, runner
            choices = torch.stack((
                -2.0 * r * ones,                                                                # 0 fast
                -0.60 * died + 0.01 * (pwr0 > 0).float() * live0.float() + 0.35 * mile_b.float(),  # 1 careful
                0.20 * powerups + 0.015 * power_val + 0.40 * power_val * mile_b.float(),        # 2 equipped
                0.03 * new_reg + 0.0005 * back_px,                                              # 3 explorer
                0.06 * coins_d + 0.12 * powerups,                                               # 4 collector
                0.10 * kills + 0.02 * fb_d,                                                     # 5 attacker
                -0.16 * kills + 0.25 * mile_b.float(),                                          # 6 low-attacker
                0.015 * running - 1.0 * r * ones,                                               # 7 runner
            ), dim=0)
            fac.update(live=live0.float(), deaths=died, power=power_val, regions=new_reg,
                       coins=coins_d, kills=kills, run_time=running, fireballs=fb_d, backtrack_px=back_px)

        elif self.slug == 'finalmission':
            g0 = (self._b(before, 0x02) == 4) & (self._b(before, 0x03) == 0)
            g1 = (self._b(after, 0x02) == 4) & (self._b(after, 0x03) == 0)
            live0 = g0 & (self._b(before, 0x38) == 4) & (self._b(before, 0x4F) >= 1) & (self._b(before, 0x85) == 0) & (self._b(before, 0x0E) == 0)
            live1 = g1 & (self._b(after, 0x38) == 4) & (self._b(after, 0x4F) >= 1) & (self._b(after, 0x85) == 0) & (self._b(after, 0x0E) == 0)
            same = (~done_b) & live0 & live1

            sc0 = 10 * (self._b(before, 0x8A) | (self._b(before, 0x8B) << 8) | (self._b(before, 0x8C) << 16))
            sc1 = 10 * (self._b(after, 0x8A) | (self._b(after, 0x8B) << 8) | (self._b(after, 0x8C) << 16))
            kills = (same & ((sc1 - sc0) >= 50)).float()
            hits = ((self._b(before, 0x1C) - self._b(after, 0x1C)).clamp(min=0)).float() * same.float()

            py = self._b(after, 0x3E6)
            px = self._b(after, 0x40A)
            upper = (live1 & (py < 128)).float()
            lower = (live1 & (py >= 128)).float()
            left = (live1 & (px < 128)).float()
            right = (live1 & (px >= 128)).float()

            shot = torch.zeros(N, dtype=torch.bool, device=self.device)
            for i in (0, 1):
                sp = self._b(after, 0x52E + i)
                sx = self._b(after, 0x40E + i)
                shot |= ((sp == 0x0A) | (sp == 0xF6)) & (sx != 0) & ((sx - px).abs() <= 48)
            shots = (live1 & shot).float()

            # 8 styles: fast, careful, attacker, low-attacker, upper, lower, frontline, backline
            choices = torch.stack((
                -2.0 * r * ones,                                        # 0 fast
                -0.25 * hits + 0.35 * mile_b.float(),                   # 1 careful
                0.05 * kills + 0.008 * shots,                           # 2 attacker
                -0.08 * kills - 0.008 * shots + 0.25 * mile_b.float(),  # 3 low-attacker
                0.015 * (upper - lower),                                # 4 upper
                0.015 * (lower - upper),                                # 5 lower
                0.015 * (right - left),                                 # 6 frontline
                0.015 * (left - right),                                 # 7 backline
            ), dim=0)
            fac.update(live=live1.float(), kills=kills, hits_taken=hits, upper_time=upper,
                       left_time=left, shots_fired=shots)

        elif self.slug == 'adventureisland':
            live0 = (self._b(before, 0x3A) >= 1) & ((self._b(before, 0x43) | self._b(before, 0x40)) == 0) & (self._b(before, 0x44) == 0)
            live1 = (self._b(after, 0x3A) >= 1) & ((self._b(after, 0x43) | self._b(after, 0x40)) == 0) & (self._b(after, 0x44) == 0)
            same = (~done_b) & live0 & live1 & (self._b(before, 0x3F) == self._b(after, 0x3F))

            air0, air1 = self._b(before, 0x79) != 0, self._b(after, 0x79) != 0
            jumps = (same & air1 & (~air0)).float()
            air_t = (same & air1).float()
            ground_t = (same & (~air1)).float()
            dx_back = self._b(before, 0x584) - self._b(after, 0x584)
            back_px = torch.where(same & (dx_back > 0) & (dx_back < 40), dx_back.float(), zeros)
            vit0, vit1 = self._b(before, 0x76), self._b(after, 0x76)
            food = (same & ((vit1 - vit0) > 0) & ((vit1 - vit0) < 16)).float()

            axes = torch.zeros(N, dtype=torch.float32, device=self.device)
            for i in (1, 2, 3):
                act0 = (self._b(before, 0x560 + i) != 0) & (self._b(before, 0x570 + i) == 66)
                act1 = (self._b(after, 0x560 + i) != 0) & (self._b(after, 0x570 + i) == 66)
                t0_i, t1_i = self._b(before, 0x5E0 + i), self._b(after, 0x5E0 + i)
                axes += (same & act1 & ((~act0) | (t1_i <= t0_i))).float()

            died = (live0 & (self._b(after, 0x44) == 1)).float()
            vit_norm = (vit1.clamp(0, 16).float() / 16.0) * live1.float()

            # 8 styles: fast, careful, collector, attacker, low-attacker, jumper, grounded, explorer
            choices = torch.stack((
                -2.0 * r * ones,                                        # 0 fast
                -0.50 * died + 0.01 * vit_norm + 0.30 * mile_b.float(), # 1 careful
                0.08 * food,                                            # 2 collector
                0.04 * axes,                                            # 3 attacker
                -0.08 * axes + 0.25 * mile_b.float(),                   # 4 low-attacker
                0.015 * (air_t - ground_t) + 0.01 * jumps,              # 5 jumper
                0.015 * (ground_t - air_t) - 0.015 * jumps,             # 6 grounded
                0.002 * back_px + 0.005 * food,                         # 7 explorer
            ), dim=0)
            fac.update(live=live1.float(), vitality=vit_norm, food_eaten=food, axes_thrown=axes,
                       air_time=air_t, jumps=jumps, backtrack_px=back_px, deaths=died)

        elif self.slug == 'bomberman':
            st0, st1 = self._b(before, 0x58), self._b(after, 0x58)
            dying0 = (self._b(before, 0x5C) == 1) | (self._b(before, 0x5D) == 1)
            dying1 = (self._b(after, 0x5C) == 1) | (self._b(after, 0x5D) == 1)
            ctrl0 = (self._b(before, 0x60) == 1) & (self._b(before, 0x0B) == 1) & (~dying0)
            ctrl1 = (self._b(after, 0x60) == 1) & (self._b(after, 0x0B) == 1) & (~dying1)
            same = (~done_b) & ctrl0 & ctrl1 & (st0 == st1)

            c0 = self._slice(before, 0x200, 0x200 + 416)
            c1 = self._slice(after, 0x200, 0x200 + 416)
            bombs = (((c1 == 3) & (c0 != 3)).sum(dim=1).float()) * same.float()
            ws0 = (c0 == 2) | (c0 == 4) | (c0 == 5)
            ws1 = (c1 == 2) | (c1 == 4) | (c1 == 5)
            soft_dest = ((ws0 & (~ws1)).sum(dim=1).float()) * same.float()

            es0 = self._slice(before, 0x576, 0x580)
            es1 = self._slice(after, 0x576, 0x580)
            ekills = (((es0 >= 1) & (es0 <= 8) & (es1 >= 9)).sum(dim=1).float()) * same.float()

            self.bm_since_kill = torch.where(done_b | (~ctrl1), torch.full_like(self.bm_since_kill, 99), self.bm_since_kill + 1)
            multi = torch.where((ekills > 0) & ((self.bm_since_kill <= 4) | (ekills >= 2)), ekills, zeros)
            self.bm_since_kill = torch.where(ekills > 0, torch.zeros_like(self.bm_since_kill), self.bm_since_kill)

            x0, y0 = self._b(before, 0x28), self._b(before, 0x2A)
            x1, y1 = self._b(after, 0x28), self._b(after, 0x2A)
            cell_idx = (y1.clamp(0, 12) * 32 + x1.clamp(0, 31)).unsqueeze(1)
            pu = (same & (c0.gather(1, cell_idx).squeeze(1) == 6) & (c1.gather(1, cell_idx).squeeze(1) != 6)).float()
            walked = (same & (((x1 - x0).abs() + (y1 - y0).abs()) == 1)).float()

            ex = self._slice(after, 0x580, 0x58A)
            ey = self._slice(after, 0x594, 0x59E)
            live_e = (es1 >= 1) & (es1 <= 8)
            near = (ctrl1 & (live_e & (((ex - x1[:, None]).abs() + (ey - y1[:, None]).abs()) <= 2)).any(dim=1)).float()
            died = (ctrl0 & dying1).float()

            # 8 styles: fast, careful, demolition, precision, collector, multikill, brawler, explorer
            choices = torch.stack((
                -2.0 * r * ones,                                        # 0 fast
                -0.50 * died - 0.015 * near + 0.30 * mile_b.float(),    # 1 careful
                0.03 * soft_dest + 0.01 * bombs,                        # 2 demolition
                -0.04 * bombs - 0.02 * soft_dest + 0.35 * mile_b.float(),  # 3 precision
                0.25 * pu,                                              # 4 collector
                0.25 * multi + 0.03 * ekills,                           # 5 multikill
                0.02 * near + 0.04 * ekills,                            # 6 brawler
                0.015 * walked,                                         # 7 explorer
            ), dim=0)
            fac.update(live=ctrl1.float(), bombs_placed=bombs, soft_blocks_destroyed=soft_dest,
                       enemies_killed=ekills, multi_kills=multi, power_ups_collected=pu,
                       tiles_walked=walked, time_near_enemies=near, deaths=died)

        elif self.slug == 'chipndale':
            m0, m1 = self._b(before, 0x2E), self._b(after, 0x2E)
            live0 = (m0 != 0) & (m0 != 1)
            live1 = (m1 != 0) & (m1 != 1)
            a0, a1 = self._b(before, 0x6E), self._b(after, 0x6E)
            x0 = self._b(before, 0x6A) * 256 + self._b(before, 0x68)
            x1 = self._b(after, 0x6A) * 256 + self._b(after, 0x68)
            y0 = self._b(before, 0x520) * 256 + self._b(before, 0x510)
            y1 = self._b(after, 0x520) * 256 + self._b(after, 0x510)
            same = (~done_b) & live0 & live1 & (a0 == a1) & ((x1 - x0).abs() <= 64) & ((y1 - y0).abs() <= 64)

            back_px = (x0 - x1).clamp(min=0).float() * same.float()
            climb_px = (y0 - y1).clamp(min=0).float() * same.float()
            drop_px = (y1 - y0).clamp(min=0).float() * same.float()
            still = (same & (x1 == x0) & (y1 == y0)).float()
            moving = (same & ((x1 != x0) | (y1 != y0))).float()
            died = (live0 & ((self._b(after, 0x5B6) & 0x7F) < (self._b(before, 0x5B6) & 0x7F))).float()
            in_boss = (live1 & ((a1 == 24) | (a1 == 3) | (a1 == 6) | (a1 == 10) | (a1 == 17) | (a1 == 20) | (a1 == 22))).float()
            boss_hit = (same & (self._b(after, 0xEE) > self._b(before, 0xEE)) & (self._b(after, 0xEE) <= 5)).float()

            # 8 styles: fast, careful, climber, lowroad, explorer, patient, rusher, boss
            choices = torch.stack((
                -2.0 * r * ones,                                        # 0 fast
                -0.60 * died + 0.35 * mile_b.float(),                   # 1 careful
                0.003 * climb_px - 0.001 * drop_px,                     # 2 climber
                0.003 * drop_px - 0.001 * climb_px,                     # 3 lowroad
                0.003 * back_px + 0.001 * (climb_px + drop_px),         # 4 explorer
                0.015 * (still - moving),                               # 5 patient
                0.015 * (moving - still) - 1.0 * r * ones,              # 6 rusher
                0.15 * boss_hit - 3.0 * r * in_boss,                    # 7 boss
            ), dim=0)
            fac.update(live=live1.float(), backtrack_px=back_px, climb_px=climb_px, drop_px=drop_px,
                       still_time=still, deaths=died, boss_decisions=in_boss)

        elif self.slug == 'superc':
            live0 = (self._b(before, 0x18) == 4) & (self._b(before, 0x38) == 3) & (self._b(before, 0xA0) == 2)
            live1 = (self._b(after, 0x18) == 4) & (self._b(after, 0x38) == 3) & (self._b(after, 0xA0) == 2)
            lv1 = self._b(after, 0x50)
            same = (~done_b) & live0 & live1

            air0 = (self._b(before, 0xAE) & 0x80) != 0
            air1 = (self._b(after, 0xAE) & 0x80) != 0
            jumps = (same & air1 & (~air0)).float()
            prone = (live1 & (self._b(after, 0xBA) == 5)).float()
            side = (lv1 == 0) | (lv1 == 2) | (lv1 == 3) | (lv1 == 7)
            back_px = (self._b(before, 0xCC) - self._b(after, 0xCC)).clamp(min=0).float() * (same & side).float()
            w0, w1 = self._b(before, 0xB8), self._b(after, 0xB8)
            wpn_pu = (same & (w1 != 0) & (w1 != w0)).float()
            spec_wpn = (live1 & (w1 != 0)).float()
            def_wpn = (live1 & (w1 == 0)).float()
            died = (live0 & ((self._b(after, 0xA0) == 4) | (self._b(after, 0xA0) == 5))).float()
            sc0 = self._bcd3(before, 0x7E5, 0x7E4, 0x7E3)
            sc1 = self._bcd3(after, 0x7E5, 0x7E4, 0x7E3)
            sc_d = (sc1 - sc0).clamp(0, 5000).float() * same.float()

            # 8 styles: fast, careful, equipped, default-gun, prone-sniper, jumper, explorer, boss
            choices = torch.stack((
                -2.0 * r * ones,                                        # 0 fast
                -0.60 * died + 0.35 * mile_b.float(),                   # 1 careful
                0.20 * wpn_pu + 0.015 * spec_wpn,                       # 2 equipped
                0.015 * def_wpn - 0.25 * wpn_pu,                        # 3 default-gun
                0.02 * prone,                                           # 4 prone-sniper
                0.04 * jumps + 0.01 * (live1 & air1).float(),           # 5 jumper
                0.002 * back_px,                                        # 6 explorer
                0.0002 * sc_d - 1.0 * r * ones + 0.30 * mile_b.float(), # 7 boss
            ), dim=0)
            fac.update(live=live1.float(), jumps=jumps, prone_time=prone, backward_px=back_px,
                       weapon_pickups=wpn_pu, special_weapon_time=spec_wpn, deaths=died, score_d=sc_d)

        elif self.slug == 'supertank':
            live0 = (self._b(before, 0x80) <= 20) & (self._b(before, 0x6B) == 0)
            live1 = (self._b(after, 0x80) <= 20) & (self._b(after, 0x6B) == 0)
            same = (~done_b) & live0 & live1 & (self._b(before, 0x85) == self._b(after, 0x85))

            shots = (same & (self._b(after, 0xCC) != 0) & (self._b(before, 0xCC) == 0)).float()
            k0 = self._slice(before, 0x73, 0x77)
            k1 = self._slice(after, 0x73, 0x77)
            valid_k = (k0 <= 20) & (k1 <= 20)
            dk = torch.where(valid_k, (k1 - k0).clamp(min=0), torch.zeros_like(k0))
            k_basic = dk[:, 0].float() * same.float()
            k_strong = dk[:, 1:].sum(dim=1).float() * same.float()
            k_pts = (dk[:, 0] * 100 + dk[:, 1] * 200 + dk[:, 2] * 300 + dk[:, 3] * 400).float()

            sc0 = torch.zeros(N, dtype=torch.long, device=self.device)
            sc1 = torch.zeros(N, dtype=torch.long, device=self.device)
            for a in range(0x15, 0x1C):
                sc0 = sc0 * 10 + self._b(before, a)
                sc1 = sc1 * 10 + self._b(after, a)
            items = (((sc1 - sc0).float() - k_pts).clamp(min=0.0) / 500.0).floor() * same.float()

            alive0 = (self._b(before, 0xA0) >= 0x80) & (self._b(before, 0xA0) < 0xE0)
            alive1 = (self._b(after, 0xA0) >= 0x80) & (self._b(after, 0xA0) < 0xE0)
            x0, y0 = self._b(before, 0x90), self._b(before, 0x98)
            x1, y1 = self._b(after, 0x90), self._b(after, 0x98)
            dist = (x1 - x0).abs() + (y1 - y0).abs()
            driven = torch.where(same & alive0 & alive1 & (dist <= 24), dist.float(), zeros)
            near_base = (live1 & alive1 & (y1 >= 152)).float()
            up_field = (live1 & alive1 & (y1 < 104)).float()

            # 8 styles: fast, base-guard, spawn-hunter, collector, heavy-hunter, trigger-happy, sniper, roamer
            choices = torch.stack((
                -2.0 * r * ones,                                        # 0 fast
                0.015 * (near_base - up_field),                         # 1 base-guard
                0.015 * (up_field - near_base),                         # 2 spawn-hunter
                0.20 * items,                                           # 3 collector
                0.08 * k_strong,                                        # 4 heavy-hunter
                0.025 * shots,                                          # 5 trigger-happy
                0.06 * (k_basic + k_strong) - 0.02 * shots,             # 6 sniper
                0.002 * driven,                                         # 7 roamer
            ), dim=0)
            fac.update(live=(live1 & alive1).float(), shots_fired=shots, kills_basic=k_basic,
                       kills_strong=k_strong, items_collected=items, pixels_driven=driven,
                       steps_near_base=near_base, steps_up_field=up_field)

        elif self.slug == 'tinytoon':
            live0 = (self._b(before, 0x4C) == 8) & (self._b(before, 0x4D) == 0)
            live1 = (self._b(after, 0x4C) == 8) & (self._b(after, 0x4D) == 0)
            same = (~done_b) & live0 & live1 & (self._b(before, 0x53) == self._b(after, 0x53))

            air0, air1 = self._b(before, 0x70) != 0, self._b(after, 0x70) != 0
            jumps = (same & air1 & (~air0)).float()
            air_s = (live1 & air1).float()
            carrots = (self._b(after, 0x7E1) - self._b(before, 0x7E1)).clamp(0, 10).float() * same.float()
            sc0 = self._bcd3(before, 0x7F7, 0x7F6, 0x7F5)
            sc1 = self._bcd3(after, 0x7F7, 0x7F6, 0x7F5)
            stomps = (same & (sc1 > sc0)).float()
            spd = self._b(after, 0x64)
            spd_s = torch.where(spd > 127, spd - 256, spd).abs()
            run_s = (live1 & (spd_s >= 36)).float()
            x0 = self._b(before, 0x82) * 256 + self._b(before, 0xFD) + self._b(before, 0x61)
            x1 = self._b(after, 0x82) * 256 + self._b(after, 0xFD) + self._b(after, 0x61)
            dx_b = x0 - x1
            back_px = torch.where(same & (dx_b > 0) & (dx_b < 64), dx_b.float(), zeros)
            helper = (live1 & (self._b(after, 0x2B) == 1)).float()

            # 8 styles: fast, collector, attacker, low-attacker, sprinter, jumper, helper, explorer
            choices = torch.stack((
                -2.0 * r * ones,                                        # 0 fast
                0.08 * carrots,                                         # 1 collector
                0.10 * stomps,                                          # 2 attacker
                -0.16 * stomps + 0.25 * mile_b.float(),                 # 3 low-attacker
                0.015 * run_s - 1.0 * r * ones,                         # 4 sprinter
                0.015 * air_s + 0.02 * jumps,                           # 5 jumper
                0.025 * helper,                                         # 6 helper
                0.002 * back_px,                                        # 7 explorer
            ), dim=0)
            fac.update(live=live1.float(), jumps=jumps, air_steps=air_s, carrots=carrots,
                       stomps=stomps, run_steps=run_s, backward_pixels=back_px, helper_steps=helper)

        else:  # snowbros
            p1f0, p1f1 = self._b(before, 0x450), self._b(after, 0x450)
            p1s0, p1s1 = self._b(before, 0x50E), self._b(after, 0x50E)
            dying0 = (self._b(before, 0x70) == 5) & ((p1f0 == 0xFF) | ((p1s0 >= 0x12) & (p1s0 <= 0x15)))
            dying1 = (self._b(after, 0x70) == 5) & ((p1f1 == 0xFF) | ((p1s1 >= 0x12) & (p1s1 <= 0x15)))
            live0 = (self._b(before, 0x70) == 5) & (self._b(before, 0x51) == 0) & (~dying0) & (self._b(before, 0x476) != 0)
            live1 = (self._b(after, 0x70) == 5) & (self._b(after, 0x51) == 0) & (~dying1) & (self._b(after, 0x476) != 0)
            fl0, fl1 = self._b(before, 0x73), self._b(after, 0x73)
            same = (~done_b) & live0 & live1 & (fl0 == fl1)

            en0, en1 = self._b(before, 0x85), self._b(after, 0x85)
            ekills = (en0 - en1).clamp(min=0).float() * same.float()
            self.bm_since_kill = torch.where(done_b | (~live1) | (fl0 != fl1),
                                             torch.full_like(self.bm_since_kill, 99), self.bm_since_kill + 1)
            multi = torch.where((ekills > 0) & ((self.bm_since_kill <= 16) | (ekills >= 2)), ekills, zeros)
            single = torch.where((ekills > 0) & (multi == 0), ekills, zeros)
            self.bm_since_kill = torch.where(ekills > 0, torch.zeros_like(self.bm_since_kill), self.bm_since_kill)

            pot0, pot1 = self._b(before, 0x78) & 0x0F, self._b(after, 0x78) & 0x0F
            new_pot = (pot1 & (~pot0))
            pot_cnt = (((new_pot & 1) != 0).long() + ((new_pot & 2) != 0).long()
                       + ((new_pot & 4) != 0).long() + ((new_pot & 8) != 0).long()).float() * same.float()
            has_pot = (live1 & (pot1 != 0)).float()
            no_pot = (live1 & (pot1 == 0)).float()

            px1, py1 = self._b(after, 0x476), self._b(after, 0x463)
            upper = (live1 & (py1 < 120)).float()
            lower = (live1 & (py1 >= 150)).float()
            jumps = (same & (p1s1 == 0x0A) & (p1s0 != 0x0A)).float()

            ef1 = self._slice(after, 0x450, 0x460)[:, 2:]
            ey1 = self._slice(after, 0x463, 0x473)[:, 2:]
            ex1 = self._slice(after, 0x476, 0x486)[:, 2:]
            ef0 = self._slice(before, 0x450, 0x460)[:, 2:]
            kicked = (((ef1 == 0xD4) & (ef0 != 0xD4)).sum(dim=1).float()) * same.float()
            active_e = (ef1 == 0xC0) | (ef1 == 0xC4)
            near = (live1 & (active_e & (((ex1 - px1[:, None]).abs() + (ey1 - py1[:, None]).abs()) <= 36)).any(dim=1)).float()
            died = (live0 & dying1).float()

            # 8 styles: fast, careful, avalanche, methodical, potion-hunter, purist, high-ground, ground-fighter
            choices = torch.stack((
                -2.0 * r * ones,                                        # 0 fast
                -0.60 * died - 0.015 * near + 0.35 * mile_b.float(),    # 1 careful
                0.22 * multi + 0.04 * kicked,                           # 2 avalanche
                0.08 * single - 0.14 * multi + 0.25 * mile_b.float(),   # 3 methodical
                0.20 * pot_cnt + 0.015 * has_pot,                       # 4 potion-hunter
                0.015 * no_pot - 0.25 * pot_cnt + 0.25 * mile_b.float(),  # 5 purist
                0.015 * (upper - lower) + 0.01 * jumps,                 # 6 high-ground
                0.015 * (lower - upper) - 0.01 * jumps,                 # 7 ground-fighter
            ), dim=0)
            fac.update(live=live1.float(), enemies_killed=ekills, multi_kills=multi,
                       snowballs_kicked=kicked, potions_collected=pot_cnt, potion_time=has_pot,
                       upper_time=upper, jumps=jumps, near_enemy_time=near, deaths=died)

        style_rew = choices.gather(0, mood_l.unsqueeze(0)).squeeze(0)
        self.ep_live += fac.get('live', ones)
        self.ep_style_acc += style_rew
        self.reset_envs(done_b)
        return style_rew, fac
