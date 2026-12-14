"""Opt-in Kage v2 research treatment; install on a fresh trainer before train()."""

import torch

from progress_reward import progress_reward

from play_styles import KAGE_STYLES_V2, KageStylesV2, V2_FACTORS


class EventStyles(KageStylesV2):
    """Pay bounded event credit once per stage using the deployed scorer's verified factors."""

    def preference(self, before, after, done, milestone, mood):
        # The base scorer records the final transition before clearing totals on a boundary.
        previous = torch.stack(
            (self.totals[:, 2], self.totals[:, 3], self.totals[:, 6]), dim=1)
        reward, explored = super().preference(before, after, done, milestone, mood)
        regions, pickups, killed = previous.unbind(1)
        region_gain = self.last_factors[:, 2].clamp(max=64) - regions.clamp(max=64)
        pickup_gain = self.last_factors[:, 3].clamp(max=4) - pickups.clamp(max=4)
        kill = self.last_factors[:, 6] - killed
        self.event_credit = ((mood == KAGE_STYLES_V2.index('explorer')) * (0.25 / 64) * region_gain
                             + (mood == KAGE_STYLES_V2.index('collector')) * (0.25 / 4) * pickup_gain
                             + 0.35 * kill * ((mood == KAGE_STYLES_V2.index('attacker')).float()
                                              - (mood == KAGE_STYLES_V2.index('low-attacker')).float()))
        return reward + self.event_credit, explored


def install(trainer, *, style_lr, all_styles=False):
    """Run after Trainer construction, before train()/load(). Keeps the standard checkpoint schema."""
    if type(trainer.styles) is not KageStylesV2 or trainer.cfg.ram_io or trainer.cfg.moods != 8:
        raise ValueError('Expected a pixel Kage v2 trainer with eight styles')
    if style_lr <= 0 or len(trainer.opt.param_groups) != 1:
        raise ValueError('Expected a positive style learning rate and the standard single Adam group')
    scorer = EventStyles(trainer.N, trainer.dev, trainer.cfg.gamma)
    scorer.load_state_dict(trainer.styles.state_dict())
    trainer.styles = scorer
    weight = trainer.model.inp.weight
    names = KAGE_STYLES_V2 if all_styles else ('explorer', 'collector', 'attacker', 'low-attacker')
    cols = torch.tensor([weight.shape[1] - 8 + KAGE_STYLES_V2.index(s)
                         for s in names], device=weight.device)
    before = torch.empty(weight.shape[0], len(cols), device=weight.device, dtype=weight.dtype)

    @torch.no_grad()
    def save_columns(opt, args, kwargs):
        torch.index_select(weight, 1, cols, out=before)

    @torch.no_grad()
    def apply_style_rate(opt, args, kwargs):
        # Scale the actual Adam displacement; scaling its gradients would cancel in Adam's denominator.
        rate = opt.param_groups[0]['lr']
        if rate <= 0:
            raise ValueError('Expected a positive base learning rate')
        updated = weight.index_select(1, cols)
        weight.index_copy_(1, cols, before + (style_lr / rate) * (updated - before))

    trainer.opt.register_step_pre_hook(save_columns)
    trainer.opt.register_step_post_hook(apply_style_rate)


def opening_rates(totals):
    """Pool [clears, *V2_FACTORS] counts from power-on opening clears before taking ratios."""
    offsets = {name: i + 1 for i, name in enumerate(V2_FACTORS)}
    result = {}
    for style, row in zip(KAGE_STYLES_V2, totals, strict=True):
        clears, seen = row[0], row[offsets['optional_seen']]
        kills = row[offsets['optional_kill']]
        result[style] = dict(clears=clears, seen=seen, kills=kills,
                             kill_per_seen=kills / seen if seen else None,
                             pickups_per_clear=row[offsets['sampled_pickups']] / clears if clears else None,
                             regions_per_clear=row[offsets['regions']] / clears if clears else None,
                             decisions_per_clear=row[offsets['decisions']] / clears if clears else None,
                             damage_per_clear=row[offsets['damage']] / clears if clears else None)
        if len(row) == len(V2_FACTORS) + 5:
            tier, ammo, hp, bosses = row[-4:]
            result[style].update(weapon_tier_at_clear=tier / clears if clears else None,
                                 ammo_fraction_at_clear=ammo / clears if clears else None,
                                 hp_at_clear=hp / clears if clears else None, boss_exposures=bosses,
                                 decisions_per_boss=row[offsets['boss_decisions']] / bosses if bosses else None)
    return result
