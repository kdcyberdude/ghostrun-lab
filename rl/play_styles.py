"""Named Kage preferences for the existing episode-conditioned PPO policy."""

import torch

from coverage import kage_block_keys
from rlenv import PART_NAMES

KAGE_STYLES = ('fast', 'careful', 'equipped', 'explorer')
KAGE_STYLES_V2 = (*KAGE_STYLES, 'collector', 'boss', 'attacker', 'low-attacker')
PROGRESS, LEVEL, DEATH, WIN = (PART_NAMES.index(name) for name in ('progress', 'level', 'death', 'win'))
KAGE_FAILURE_COST = 1.1  # failure plus the native 0.1 death cost


def style_names(version):
    return {'kage': KAGE_STYLES, 'kage-v2': KAGE_STYLES_V2}[version]


def style_scorer(version, count, device, gamma):
    return (KageStylesV2 if version == 'kage-v2' else KageStyles)(count, device, gamma)


def kage_task_reward(parts):
    """Keep native clear, win, death and a small progress guide."""
    milestones = torch.stack((parts[..., LEVEL], parts[..., DEATH], parts[..., WIN]), dim=-1)
    return 0.25 * parts[..., PROGRESS] + milestones.sum(dim=-1)


def kage_progress(parts):
    """Native Kage progress is paid only for a new route or boss-damage frontier."""
    return (parts[..., PROGRESS] > 0) | (parts[..., LEVEL] > 0) | (parts[..., WIN] > 0)


def kage_failure_penalty(end, failed):
    """Stall and time-limit endings carry the same cost as a failed run with one death."""
    return failed * (1.0 + (KAGE_FAILURE_COST - 1.0) * ((end == 4) | (end == 8)))


def kage_outcome(done, end, stage_advance):
    success = (end == 2) | (end == 6)
    milestone = (stage_advance & ~done) | (done & success)
    failed = done & ((end == 1) | (end == 4) | (end == 7) | (end == 8))
    return milestone, failed


class KageStyles:
    # The per-decision bonus or cost has discounted magnitude at most 0.35.
    # Equipment is evaluated at actual milestones with a separate 0.35 cap.
    budget = 0.35

    def __init__(self, count, device, gamma):
        self.rate = self.budget * (1 - gamma)
        # Fifteen stages, each with at most 64 x 64 cells of 64 world pixels.
        self.visited = torch.zeros(count, 16 * 64, dtype=torch.int64, device=device)

    def visit(self, ram, reset):
        """Mark each stage-local cell once. An episode's initial cell earns no credit."""
        stage, mode, hp, state = (ram[:, col].long() for col in (0x40, 0x02, 0x6F0, 0x6A1))
        # The high byte of the fixed-point coordinate contains the top eight world-pixel bits.
        x, y = ram[:, 0x620].long() >> 2, ram[:, 0x640].long() >> 2
        column = ((stage & 15) * 64 + y).unsqueeze(1)
        bit = torch.ones_like(x) << x
        self.visited.masked_fill_(reset[:, None], 0)
        seen = self.visited.gather(1, column).squeeze(1)
        live = (stage < 15) & (mode == 0) & (hp > 0) & (hp <= 16) & (state != 8) & (ram[:, 0xD1] == 0)
        new = live & ((seen & bit) == 0)
        self.visited.scatter_(1, column, (seen | torch.where(new, bit, 0)).unsqueeze(1))
        return new & ~reset

    def state_dict(self):
        return {'visited': self.visited}

    def load_state_dict(self, saved):
        self.visited.copy_(saved['visited'])

    def preference(self, before, after, done, milestone, mood):
        explored = self.visit(after, done)
        hp, next_hp = before[:, 0x6F0].float(), after[:, 0x6F0].float()
        damage = (hp - next_hp).clamp(0, 16) / 16
        same_live_stage = (~done & (before[:, 0x40] == after[:, 0x40]) & (before[:, 0x02] == 0)
                           & (after[:, 0x02] == 0) & (after[:, 0x6A1] != 14)
                           & (before[:, 0xD1] == 0) & (after[:, 0xD1] == 0) & (hp <= 16))
        tier = ((before[:, 0x680] >> 2) & 3).float() / 3
        capacity = torch.where(before[:, 0x671] == 0, 20.0, 5.0)
        ammo = (before[:, 0x662].float() / capacity).clamp(max=1)
        gear = 0.7 * tier + 0.3 * ammo
        choices = torch.stack((torch.full_like(hp, -self.rate),
                               self.budget * (hp / 16).clamp(0, 1) * milestone - self.rate * damage * same_live_stage,
                               self.budget * gear * milestone,
                               self.rate * explored))
        return choices.gather(0, mood.unsqueeze(0)).squeeze(0), explored


V2_FACTORS = ('decisions', 'damage', 'regions', 'sampled_pickups', 'boss_decisions', 'optional_seen', 'optional_kill')
KAGE_BOSSES = ((0, 0x81, 0x14), (3, 0x80, 0x10), (6, 0x82, 0x1F),
               (9, 0x85, 0x33), (12, 0x84, 0x45), (14, 0x88, 0x4F))


def live_kage(ram):
    return ((ram[:, 0x40] < 15) & (ram[:, 2] == 0) & (ram[:, 0x6F0] > 0)
            & (ram[:, 0x6F0] <= 16) & (ram[:, 0xD1] == 0))


def active_boss(ram, bosses):
    identity = torch.stack((ram[:, 0x40], ram[:, 0x708], ram[:, 0x798]), dim=1)
    return (identity[:, None] == bosses).all(dim=2).any(dim=1)


def kage_place_keys(ram, bosses):
    # Position plus encounter HP. Search can make progress while the player stays at the same spot.
    cell = kage_block_keys(ram)
    hp = torch.where(active_boss(ram, bosses), ram[:, 0x7F8].long().clamp(max=100) + 1, 0)
    return torch.where(live_kage(ram) & (ram[:, 0x6A1] != 8), (cell << 7) | hp, -1)


def sampled_events(before, after):
    """Conservative sampled events. The optional-foe roster covers the harbor sentinel only."""
    old_slots = before[:, 0x708:0x710]
    new_slots = after[:, 0x708:0x710]
    revealed = before.gather(1, 0x540 + old_slots.long())
    consumed = after.gather(1, 0x540 + old_slots.long())
    item = before[:, 0x788:0x790]
    pickup = ((old_slots > 0) & (new_slots == 0) & (revealed == 0x81) & (consumed == 0)
              & (item >= 0x80) & (item <= 0xB0) & ((item & 7) == 0)
              & (before[:, 0x7F8:0x800] == item))
    selector = before[:, 0x798:0x7A0]
    next_selector = after[:, 0x798:0x7A0]
    sentinel = ((before[:, 0x40:0x41] == 0) & (old_slots == 7) & (selector == 0x0F)
                & (before[:, 0x7F8:0x800] == 1))
    kill = sentinel & (new_slots == old_slots) & (after[:, 0x7F8:0x800] == 0)
    kill &= (next_selector == selector) | ((next_selector == 0) & (after[:, 0x778:0x780] >= 60)
                                           & (after[:, 0x778:0x780] <= 65))
    return pickup.sum(dim=1), sentinel.any(dim=1), kill.any(dim=1)


class KageStylesV2(KageStyles):
    """Clear-gated preferences plus bounded change in potential for credit assignment."""

    def __init__(self, count, device, gamma):
        super().__init__(count, device, gamma)
        self.gamma = gamma
        self.totals = torch.zeros(count, len(V2_FACTORS), device=device)
        self.potential = torch.zeros(count, device=device)
        self.last_factors = torch.zeros_like(self.totals)
        self.last_score = torch.zeros_like(self.potential)
        self.bosses = torch.tensor(KAGE_BOSSES, device=device)

    def state_dict(self):
        return {**super().state_dict(), 'totals': self.totals, 'potential': self.potential}

    def load_state_dict(self, saved):
        super().load_state_dict(saved)
        self.totals.copy_(saved['totals'])
        self.potential.copy_(saved['potential'])

    def preference(self, before, after, done, milestone, mood):
        explored = self.visit(after, done)
        hp, next_hp = before[:, 0x6F0].float(), after[:, 0x6F0].float()
        playable = live_kage(before)
        same_stage = (~done & playable & (after[:, 2] == 0) & (after[:, 0xD1] == 0)
                      & (before[:, 0x40] == after[:, 0x40]))
        pickups, seen, kill = sampled_events(before, after)
        boss = active_boss(before, self.bosses) & playable & (before[:, 0x7F8] > 0)
        damage = (hp - next_hp).clamp(0, 16) * same_stage * (after[:, 0x6A1] != 14)
        self.totals += torch.stack((torch.ones_like(hp), damage, explored & same_stage, pickups * same_stage,
                                    boss, seen & playable, kill & same_stage), dim=1)
        for column in (5, 6):
            self.totals[:, column].clamp_(max=1)
        self.last_factors.copy_(self.totals)
        turns, lost, regions, items, boss_turns, exposed, kills = self.totals.unbind(1)
        health = (hp / 16).clamp(0, 1)
        safe = 1 - (lost / 16).clamp(max=1)
        pace = 1 - (turns / 2048).clamp(max=1)
        range_tier = ((before[:, 0x680] >> 2) & 3).float() / 3
        ammo_cap = torch.where(before[:, 0x671] == 0, 20.0, 5.0)
        ammo = (before[:, 0x662].float() / ammo_cap).clamp(max=1)
        area = (regions / 64).clamp(max=1)
        loot = (items / 4).clamp(max=1)
        boss_pace = (boss_turns > 0) * (1 - (boss_turns / 1024).clamp(max=1))
        scores = torch.stack((0.8 * pace + 0.2 * safe, 0.6 * safe + 0.4 * health,
                              0.7 * range_tier + 0.3 * ammo, 0.8 * area + 0.2 * loot,
                              0.8 * loot + 0.2 * range_tier, 0.75 * boss_pace + 0.25 * health * (boss_turns > 0),
                              0.8 * kills + 0.2 * pace, 0.8 * exposed * (1 - kills) + 0.2 * health))
        score = scores.gather(0, mood.unsqueeze(0)).squeeze(0)
        self.last_score.copy_(score)
        reset = done | milestone
        potential = 0.12 * score * ~reset
        style_reward = self.budget * score * milestone + self.gamma * potential - self.potential
        self.potential.copy_(potential)
        self.totals.masked_fill_(reset[:, None], 0)
        return style_reward, explored
