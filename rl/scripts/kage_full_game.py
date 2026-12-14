"""Continue eight-style Kage PPO through stage transitions and report power-on outcomes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import tarfile


EXPECTED_HANDOFF = 917504
PRACTICE_STAGE = None  # Set only in the separate stage-curriculum notebook (zero-based).
PARENT_NOTEBOOK = None
PRACTICE_SHARE = .4
PRACTICE_PLACES = False
TRAINING_LR = 1e-6 / 48
FRESH_SEED = None
PROGRESS_ONLY = False
ALL_STAGE_SHARE = 0.0  # share of saved starts spread over every saved stage (rest: the focus stage)
NO_STOP = False  # log research gates instead of stopping the run for a revised recipe
FORCE_RESIZE = False  # treat a same-size resume as a new run (fresh consoles, archive transferred)
FULL_HP_PRACTICE = False  # saved practice starts (entrances, places) begin with full health
FULL_ROUTE = None  # verified power-on route (frontier.npz): imitate every stage instead of the Stage 2 slice
ROUTE_START_SHARE = 0.0  # share of saved starts taken from FULL_ROUTE states inside stages 2-15 (slots 15+)
ROUTE_STARTS_PER_STAGE = 3  # route states per stage, evenly spaced through the stage
ROUTE_STARTS_BY_STAGE = {}  # zero-based stage -> route states for that stage instead (e.g. {1: 8}: Stage 2 crate wall)
TEACHER_FAIL_WEIGHT = 0.0  # route-imitation window weight 1 + K * failure rate of the route start covering it
OUTCOME_REWARD = 0.0  # progress-only mode: + K * (0.5 + style score) per stage clear
OUTCOME_FAILURE = 0.0  # progress-only mode: - this per failed episode end (game over, stall, death, limit)
EVAL_MINUTES = 0  # test plays (rl/evaluate.py) every N minutes; 0 = off


def research_helpers():
    from kage_obstacle_teacher import KageObstacleTeacher
    from kage_practice_monitor import collect_passages, combat_difference, entrance_plateau, opening_regressed, stage_progress_table, stuck_styles, pool_entrance_counts
    from kage_style_signal import install, opening_rates, progress_reward
    return KageObstacleTeacher, collect_passages, combat_difference, entrance_plateau, opening_regressed, install, opening_rates, progress_reward, stage_progress_table, stuck_styles, pool_entrance_counts


def train(args):
    import torch
    from train import Config, Trainer
    if args.practice_stage is not None:
        (obstacle_teacher, collect_passages, combat_difference, entrance_plateau,
         opening_regressed, install_styles, opening_rates, progress_reward, stage_progress_table, stuck_styles, pool_entrance_counts) = research_helpers()
    if PROGRESS_ONLY and args.practice_stage is None:
        raise ValueError('The progress experiment requires curriculum monitoring')

    class FullGameTrainer(Trainer):
        @property
        def logdir(self):
            # Data-parallel ranks each log their own consoles; rank 0 in the run directory.
            d = self.run if self.rank == 0 else self.run / f'rank{self.rank}'
            d.mkdir(exist_ok=True)
            return d

        def request_stop(self):
            if NO_STOP:
                print('[research-gate] logged; run continues (NO_STOP)', flush=True)
            else:
                (self.run / 'STOP').touch()

        def measure_boot_cohort(self, b):
            """Follow the first 64 new power-on episodes per style in a fixed group of consoles."""
            import numpy as np
            n = min(2048, self.N)
            if not hasattr(self, 'cohort_slots'):
                self.cohort_slots = np.full(n, -1)
                self.cohort_started = np.zeros(8, dtype=int)
                self.cohort_depth = np.zeros((8, 64), dtype=int)
                self.cohort_ended = np.zeros((8, 64), dtype=bool)
                self.cohort_number = 1
            new = b.b_start[:-1, :n] & (b.b_route_source[:, :n] == -1)
            done = b.b_done[:, :n]
            info = b.b_info[:, :n]
            level = torch.where(done, info[..., 4].long(), b.b_lnow[:, :n])
            level = torch.where(done & (info[..., 2] == 2), 15, level.clamp(0, 14))
            events = torch.stack((new, b.b_mood[:, :n], done, level), -1).cpu().numpy()
            for row in events:
                for style in np.flatnonzero(self.cohort_started < 64):
                    first = self.cohort_started[style]
                    empty = (self.cohort_slots == -1) & (row[:, 0] == 1) & (row[:, 1] == style)
                    ids = np.flatnonzero(empty)[:64-first]
                    self.cohort_slots[ids] = style * 64 + first + np.arange(len(ids))
                    self.cohort_started[style] += len(ids)
                active = np.flatnonzero(self.cohort_slots >= 0)
                indices = self.cohort_slots[active]
                depth = self.cohort_depth.ravel()
                depth[indices] = np.maximum(depth[indices], row[active, 3])
                finished = active[row[active, 2] == 1]
                self.cohort_ended.ravel()[self.cohort_slots[finished]] = True
                # A small local batch must enroll successive new episodes on the same consoles.
                self.cohort_slots[finished] = -1 if n < self.cohort_depth.size else -2
            counts = (self.cohort_depth[:, :, None] >= np.arange(1, 16)).sum(axis=1)
            record = dict(cohort=self.cohort_number, decisions=self.decisions, seed=self.cfg.seed,
                          fresh_seed=FRESH_SEED, enrolled=self.cohort_started.tolist(),
                          ended=self.cohort_ended.sum(axis=1).tolist(), clears=counts.tolist())
            self.opening_record = record
            print('[boot-cohort]', json.dumps(record), flush=True)
            with (self.logdir / 'cohorts.jsonl').open('a') as log:
                log.write(json.dumps(record) + '\n')
            if self.cohort_started.min() == 64 and counts[:, -1].min() >= 58:
                (self.logdir / 'qualified-cohort.json').write_text(json.dumps(record))
                self.request_stop()
            if self.cohort_ended.all():
                self.cohort_number += 1
                self.cohort_slots.fill(-1)
                self.cohort_started.fill(0)
                self.cohort_depth.fill(0)
                self.cohort_ended.fill(False)

        def explore(self, model, hidden, masks, parts, logp, sl):
            if PROGRESS_ONLY:
                # Mixed-in button experiments belong only to shared midstage saves.
                # Keep boot and exact entrance clear rates attributable to the policy.
                clean = self.env.cur_start[sl] < self.cfg.level_cap
                self.x_hold[sl].masked_fill_(clean, 0)
                self.x_drought[sl].masked_fill_(clean, 0)
            return super().explore(model, hidden, masks, parts, logp, sl)

        def learn(self, b):
            if os.environ.get('KAGE_PROFILE') and getattr(self, 'profiled_learn', 0) == 0 and self.it > 2054:
                self.profiled_learn = 1
                return self.profiled('learn', lambda: super(FullGameTrainer, self).learn(b))
            return super().learn(b)

        def profiled(self, name, fn):
            from torch.profiler import profile, ProfilerActivity
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                out = fn()
                torch.cuda.synchronize()
            table = prof.key_averages()
            text = (table.table(sort_by='cuda_time_total', row_limit=40) + '\n' +
                    table.table(sort_by='cpu_time_total', row_limit=40))
            (self.logdir / f'profile_{name}.txt').write_text(text)
            print(f'[profile] {name} written', flush=True)
            return out

        def collect(self):
            if os.environ.get('KAGE_PROFILE') and getattr(self, 'profiled_collect', 0) == 0 and self.it > 2054:
                self.profiled_collect = 1
                return self.profiled('collect', self.collect_inner)
            return self.collect_inner()

        def collect_inner(self):
            if args.practice_stage is None:
                return super().collect()
            from play_styles import PROGRESS, V2_FACTORS
            import numpy as np
            b = self.bufs[self.nb]
            fields = ['clears', *V2_FACTORS, 'weapon_tier', 'ammo_fraction', 'remaining_hp', 'boss_seen']
            totals = torch.zeros((8, len(fields)), device=self.dev)
            stage_totals = torch.zeros_like(totals)
            preference = self.styles.preference
            steps = iter(range(self.T))
            style_ids = torch.arange(8, device=self.dev)
            if PROGRESS_ONLY:
                # The offline runtime exposes unmodified native parts to its per-step style callback.
                # Capture before the console advances, on the rollout's own stream.
                if len(self.env.games) != 1 or self.cfg.rollout_split != 1:
                    raise ValueError('Native progress capture expects a single unsplit Kage batch')
                native = torch.empty_like(b.b_rew)
                b.stage_gains = native
                tick = iter(range(self.T))
                original_after_step = self.div.after_step
                def capture(sl, parts, done, features):
                    gain = parts[:, PROGRESS]
                    native[next(tick)].copy_(gain)
                    self.x_drought[sl].masked_fill_((gain > 0) & ~done.bool(), 0)
                    original_after_step(sl, parts, done, features)
                self.div.after_step = capture

            def observe(before, after, done, milestone, mood):
                result = preference(before, after, done, milestone, mood)
                t = next(steps)
                if PROGRESS_ONLY:
                    # The runtime adds this callback result to its legacy reward.
                    # Replace the whole amount, including old terminal and waiting charges.
                    b.b_rew[t].zero_()
                    reward = progress_reward(native[t], self.styles.last_score, self.styles.event_credit)
                    if OUTCOME_REWARD:
                        # Progress alone pays a clear the same as dying at the boss and makes death free,
                        # so the goal itself (clear, don't die) must be in the reward; styles shape the clear.
                        end = b.b_info[t, :, 2]
                        failed = done & ((end == 1) | (end == 4) | (end == 7) | (end == 8))
                        reward = (reward + OUTCOME_REWARD * milestone.float() * (0.5 + self.styles.last_score)
                                  - OUTCOME_FAILURE * failed.float())
                    result = reward, result[1]
                clear = milestone & ~done & (b.b_lnow[t] == 1) & (b.b_route_source[t] == -1)
                group = (clear[:, None] & (mood[:, None] == style_ids)).float().T
                totals[:, 0] += group.sum(1)
                cap = torch.where(before[:, 0x671] == 0, 20., 5.)
                extra = torch.stack((((before[:, 0x680] >> 2) & 3).float(),
                                     (before[:, 0x662] / cap).clamp(max=1),
                                     before[:, 0x6F0].float(), self.styles.last_factors[:, 4] > 0), dim=1)
                factors = torch.cat((self.styles.last_factors, extra), dim=1)
                totals[:, 1:] += group @ factors
                if PROGRESS_ONLY:
                    # Use the same exact entrance for all styles. Native end reason 6 is a practice clear.
                    end = b.b_info[t, :, 2]
                    cleared = done & (b.b_slvl[t] == self.focus) & (
                        ((end == 2) & (self.focus == 14)) |
                        ((end == 6) & (b.b_info[t, :, 4] == self.focus + 1)))
                    matched = (cleared[:, None] & (mood[:, None] == style_ids)).float().T
                    stage_totals[:, 0] += matched.sum(1)
                    stage_totals[:, 1:] += matched @ factors
                if t == self.T - 1:
                    counts = totals.tolist()
                    if not hasattr(self, 'factor_window'):
                        self.factor_window = np.zeros_like(counts)
                    self.factor_window += counts
                    if PROGRESS_ONLY:
                        if not hasattr(self, 'stage_factor_window'):
                            self.stage_factor_window = np.zeros_like(counts)
                        self.stage_factor_window += stage_totals.tolist()
                return result

            self.styles.preference = observe
            try:
                rollout = super().collect()
            finally:
                self.styles.preference = preference
                if PROGRESS_ONLY:
                    self.div.after_step = original_after_step
            if PROGRESS_ONLY and (b.b_forced & (b.b_route_source < self.cfg.level_cap)).any():
                raise RuntimeError('A held search action reached a measured boot or entrance attempt')
            counts = totals.tolist()
            print('[opening-factors]', json.dumps(dict(decisions=self.decisions,
                  fields=fields, styles=self.style_names, totals=counts)), flush=True)
            return rollout

        def refill_practice_hp(self):
            """Set health to full (16) in every saved stage entrance and place that is in play.

            The verified entrances come from a search route that reached later stages on 1-7 health, so
            practice there died at the first hit. Power-on games keep their real health."""
            import numpy as np
            import slots
            RAM = 144  # offset of the 2 KB console RAM inside a saved state's mem field
            idx = np.arange(self.cfg.level_cap + self.cfg.places)
            rec = slots.read(self.env, 0, idx)
            ram = rec['mem'][:, RAM:RAM + 0x800]
            fix = (ram[:, 0x40] < 15) & (ram[:, 0x02] == 0) & (ram[:, 0x6F0] >= 1) & (ram[:, 0x6F0] < 16)
            if fix.any():
                rec['mem'][fix, RAM + 0x6F0] = 16
                slots.write(self.env, 0, idx[fix], {k: v[fix] for k, v in rec.items()})
            print(f'[full hp] refilled {int(fix.sum())} saved starts', flush=True)

        def write_route_starts(self):
            """Level slots 15.. := states of the verified route inside stages 2-15 (evenly spaced), so later
            sections (e.g. the Stage 2 crate wall) are practised directly; refill_practice_hp gives them full health."""
            import numpy as np
            import slots
            if not hasattr(self, 'route_slot_stage'):
                with np.load(FULL_ROUTE, allow_pickle=False) as r:
                    levels = r['levels']
                    rows, stage = [], []
                    for lv in range(1, 15):
                        mine = np.flatnonzero(levels == lv)
                        k = ROUTE_STARTS_BY_STAGE.get(lv, ROUTE_STARTS_PER_STAGE)
                        if isinstance(k, list):
                            # explicit route decisions: the last saved route state at or before each
                            picks = [int(mine[max(0, np.searchsorted(r['steps'][mine], d, 'right') - 1)]) for d in k]
                        else:
                            picks = [int(mine[(2 * f + 1) * len(mine) // (2 * k)]) for f in range(k)]
                        rows += picks
                        stage += [lv] * len(picks)
                    self.route_rec = {k: r[f'state_{k}'][rows] for k in slots.FIELDS}
                    self.route_slot_step = r['steps'][rows]
                self.route_slot_stage = np.asarray(stage)
                assert 15 + len(stage) <= self.cfg.level_cap
            slots.write(self.env, 0, 15 + np.arange(len(self.route_slot_stage)), self.route_rec)

        def apply_level_plan(self, initial=False):
            if args.practice_stage is None:
                return super().apply_level_plan(initial)
            import numpy as np
            if FULL_HP_PRACTICE and getattr(self, 'hp_refilled_it', None) != self.it and (
                    not hasattr(self, 'hp_refilled_it') or self.it % 30 == 0):
                if ROUTE_START_SHARE > 0:
                    self.write_route_starts()
                self.refill_practice_hp()
                self.hp_refilled_it = self.it
            if not hasattr(self, 'focus'):
                self.focus = args.practice_stage
                self.blocks_without_gain = 0
                self.best_rate = -1.0
                self.block = []
            if (self.route_teacher is not None and not getattr(self.route_teacher, 'full', False)
                    and self.route_teacher.targets[0]['level'] != self.focus):
                self.route_teacher = None
            if self.focus not in self.env.saved_levels()['kage']:
                raise ValueError(f'Missing practice entrance {self.focus}')
            weights = np.zeros(self.env.level_cap)
            weights[self.focus] = 1.0
            if ALL_STAGE_SHARE > 0:
                # Level shares first; each stage's share is then split over its entrance and its mid-stage
                # places, so every stage is also practised close to its later sections.
                spread = np.zeros_like(weights)
                spread[[s for s in self.env.saved_levels()['kage'] if s < 15]] = 1.0
                weights = (1 - ALL_STAGE_SHARE) * weights + ALL_STAGE_SHARE * spread / spread.sum()
            if ROUTE_START_SHARE > 0:
                n = len(self.route_slot_stage)
                weights = (1 - ROUTE_START_SHARE) * weights
                # Per start: more practice where it still fails (decayed clear rate; a cleared start keeps 0.1).
                tries, wins = getattr(self, 'route_tries', np.zeros(n)), getattr(self, 'route_wins', np.zeros(n))
                fail = 1.1 - (wins + 0.5) / (tries + 1.0)
                weights[15:15 + n] = ROUTE_START_SHARE * fail / fail.sum()
                if TEACHER_FAIL_WEIGHT and getattr(self.route_teacher, 'full', False):
                    # Imitate more where practice fails: each route window weighs 1 + K * fail of the route start
                    # that covers it (the last start at or before it in its stage; the stage's first start before).
                    t = self.route_teacher
                    ww = np.ones(len(t.targets))
                    for i, target in enumerate(t.targets):
                        mine = np.flatnonzero(self.route_slot_stage == target['level'])
                        if len(mine):
                            before = mine[self.route_slot_step[mine] <= target['first_step']]
                            j = before[-1] if len(before) else mine[0]
                            ww[i] += TEACHER_FAIL_WEIGHT * min(1.0, fail[j])
                        if 0 <= target['level'] < 15:
                            # A stage the policy clears from its entrance in its own way: little imitation there
                            # (imitating Stage 4's route undid the policy's own 98% Stage 4 clear).
                            et, ew = getattr(self, 'entr_tries', np.zeros(15)), getattr(self, 'entr_wins', np.zeros(15))
                            ww[i] *= max(0.1, 1.0 - (ew[target['level']] + 0.5) / (et[target['level']] + 1.0))
                    t.window_weights = ww / ww.sum()
            if PRACTICE_PLACES:
                weights = self.places.weights(0, weights[:self.cfg.level_cap], self.level_plan.rate(0))
            self.env.set_level_plan(0, self.cfg.level_starts, weights)

        def practice_progress(self, b, row):
            import numpy as np
            end = b.b_info[..., 2]
            attempts = b.b_done & (b.b_slvl == self.focus)
            success = attempts & ((end == 2) if self.focus == 14 else
                                  ((end == 6) & (b.b_info[..., 4] == self.focus + 1)))
            by_style = lambda mask: b.b_mood[mask].bincount(minlength=8).tolist()
            reached = (row['power_on_wins'] if self.focus == 14 else
                       [v[self.focus + 1] for v in row['power_on_transitions']])
            finished = b.b_done & (b.b_slvl == -1)
            depth = torch.where(end == 2, 15, b.b_info[..., 4].long()).clamp(0, 15)
            depth_counts = (16 * b.b_mood[finished] + depth[finished]).bincount(minlength=128)
            ended = by_style(attempts)
            passed = by_style(success)
            detail = dict(decisions=self.decisions, stage=self.focus + 1, attempts=ended, clears=passed,
                          boot_finished_by_depth=depth_counts.reshape(8, 16).tolist())
            fail = attempts & ~success
            # Position from the observation before the terminal reset. Fixed point /16,
            # then group into 32-pixel tiles so recurring failures are visible.
            def tile(lo, hi):
                ram = b.b_ram[:-1]
                return (ram[..., lo][fail].long() + 256 * ram[..., hi][fail].long()) // 512
            cells = torch.stack((end[fail].long(), tile(0x22, 0x23), tile(0x24, 0x25)), dim=1)
            locations, n = cells.unique(dim=0, return_counts=True)
            hot = n.argsort(descending=True)[:5]
            detail['failure_locations'] = torch.cat((locations[hot], n[hot, None]), dim=1).tolist()
            print('[practice-rollout]', json.dumps(detail), flush=True)
            self.block.append([ended, passed, reached])
            if (PROGRESS_ONLY or self.focus == 1) and self.monitor_obstacle(b, ended, passed, reached):
                self.block.clear()
                return
            if len(self.block) % 32:
                return
            attempts, clears, transfers = np.sum(self.block, axis=0)
            if np.min(attempts) < 64:
                return
            self.block.clear()
            rate = float(min(clears / np.maximum(1, attempts)))
            eligible = bool(min(attempts) >= 64)
            gate = eligible and rate >= .75 and min(transfers) >= 8
            progress = dict(stage=self.focus + 1, decisions=self.decisions, attempts=attempts.tolist(),
                            clears=clears.tolist(), from_boot=transfers.tolist(), min_rate=rate)
            if eligible:
                if rate > self.best_rate + .02:
                    self.best_rate, self.blocks_without_gain = rate, 0
                else:
                    self.blocks_without_gain += 1
            if gate and self.focus < 14:
                self.focus += 1
                self.best_rate, self.blocks_without_gain = -1.0, 0
                self.passage_block, self.passage_windows = [], []
                self.pooled_entrances = None
                progress['next_stage'] = self.focus + 1
            elif eligible and self.blocks_without_gain >= 2 and not gate and (
                    not PROGRESS_ONLY or min(clears + transfers) > 0):
                # With a zero-clear style, the entrance monitor first checks whether
                # that style is advancing inside the stage and can search for a lesson.
                progress['decision'] = 'publish for a revised recipe'
                self.request_stop()
            print('[practice]', json.dumps(progress), flush=True)
            with (self.logdir / 'practice.jsonl').open('a') as log:
                log.write(json.dumps(progress) + '\n')

        def monitor_obstacle(self, b, ended, passed, reached):
            import numpy as np
            if not hasattr(self, 'passage_block'):
                self.passage_block, self.passage_windows = [], []
            counts = stage_progress_table(self, b) if PROGRESS_ONLY else collect_passages(self, b)
            self.passage_block.append((counts, ended, passed, reached))
            if len(self.passage_block) < 16:
                return
            tables, endings, clears, transfers = zip(*self.passage_block)
            table = np.sum(tables, axis=0)
            landmarks = ['25%', '50%', '75%', '95%'] if PROGRESS_ONLY else ['gap exit', 'shaft', 'shaft top']
            passed_by_style = table[:, ::-1].cumsum(axis=1)[:, ::-1][:, 1:]
            window = dict(stage=self.focus + 1, decisions=self.decisions, complete_by_style=table.sum(1).tolist(),
                          attempts=np.sum(endings, axis=0).tolist(), clears=np.sum(clears, axis=0).tolist(),
                          from_boot=np.sum(transfers, axis=0).tolist(), landmarks=landmarks,
                          passed=passed_by_style.sum(0).tolist(), passed_by_style=passed_by_style.tolist())
            self.passage_block.clear()
            stalled = []
            if PROGRESS_ONLY:
                window['stage_clear_factors'] = opening_rates(self.stage_factor_window)
                self.stage_factor_window.fill(0)
                self.pooled_entrances = pool_entrance_counts(getattr(self, 'pooled_entrances', None), window)
                if self.pooled_entrances['complete_by_style'].min() >= 128:
                    self.passage_windows = [*self.passage_windows[-1:], self.pooled_entrances]
                    self.pooled_entrances = None
                    stalled = stuck_styles(self.passage_windows)
            else:
                self.passage_windows = [*self.passage_windows[-1:], window]
            if hasattr(self, 'factor_window'):
                if not hasattr(self, 'style_evidence'):
                    self.style_evidence = np.zeros_like(self.factor_window)
                self.style_evidence += self.factor_window
                rates = opening_rates(self.style_evidence)
                window['opening_factors'] = rates
                window['combat_difference'] = combat_difference(rates)
                self.factor_window.fill(0)
            if opening_regressed(self.opening_record):
                reason = 'opening retention below 50% even if all unfinished boots clear'
            elif stalled:
                window['stuck_styles'] = [self.style_names[i] for i in stalled]
                if getattr(self, 'searched_stage', None) != self.focus:
                    self.searched_stage = self.focus
                    # Aim beyond the point at least one quarter of these struggling attempts already reached.
                    sample = self.passage_windows[-1]
                    common = sample['passed_by_style'][stalled].sum(0) >= .25 * sample['complete_by_style'][stalled].sum()
                    target = (.25, .50, .75, .95, 1.01)[int(common.sum())]
                    candidate, stats = obstacle_teacher.discover(args.seeds, self.T, self.focus, target,
                                                                 self.cfg.seed + self.it)
                    window['search'] = dict(decisions=stats['decisions'], target=target, accepted=candidate is not None)
                    if candidate is not None and FULL_ROUTE:
                        window['search']['kept_full_route_teacher'] = True
                    elif candidate is not None:
                        self.route_teacher = candidate
                        self.blocks_without_gain = 0
                        self.passage_windows.clear()
                        self.block.clear()
                        window['search'].update(gain=candidate.discovery['gain'], clear=candidate.discovery['clear'])
                reason = None if window.get('search', {}).get('accepted') else 'unassisted progress plateau after automatic stage search'
            elif not PROGRESS_ONLY and entrance_plateau(self.passage_windows):
                reason = 'two sampled windows without entrance clears or a 2-point landmark gain'
            elif (window.get('combat_difference') == 'attacker advantage below 10 percentage points'
                  and (not PROGRESS_ONLY or min(window['from_boot']) >= 8)):
                reason = 'matched winning openings exclude the targeted combat style difference'
            else:
                reason = None
            if reason:
                window['decision'] = 'publish for a revised recipe'
                window['reason'] = reason
                self.request_stop()
            print('[obstacle]', json.dumps(window), flush=True)
            if reason:
                print('[practice]', json.dumps(window), flush=True)
            with (self.logdir / 'obstacle.jsonl').open('a') as log:
                log.write(json.dumps(window) + '\n')
            return bool(reason)

        def state(self):
            state = super().state()
            if args.practice_stage is not None:
                state['practice'] = dict(focus=self.focus, best_rate=self.best_rate,
                                         discovery=getattr(self.route_teacher, 'discovery', None),
                                         blocks_without_gain=self.blocks_without_gain, block=self.block)
                for key in ('passage_block', 'passage_windows', 'pooled_entrances'):
                    if hasattr(self, key):
                        state['practice'][key] = getattr(self, key)
            return state

        def load(self):
            resumed = super().load()
            if resumed and args.practice_stage is not None:
                saved = torch.load(self.run / 'ckpt_rank0_latest.pt', map_location='cpu',
                                   mmap=True, weights_only=False).get('practice')
                if saved and PARENT_NOTEBOOK is None:
                    self.focus, self.block = saved['focus'], saved['block']
                    self.best_rate, self.blocks_without_gain = saved['best_rate'], saved['blocks_without_gain']
                    for key in ('passage_block', 'passage_windows', 'pooled_entrances'):
                        if key in saved:
                            setattr(self, key, saved[key])
                self.restore_discovery(saved)
            return resumed

        def restore_discovery(self, saved):
            if not saved or not PROGRESS_ONLY or FULL_ROUTE:
                return
            lesson = saved.get('discovery')
            if lesson and lesson['stage'] == getattr(self, 'focus', args.practice_stage):
                loaded = obstacle_teacher.from_discovery(args.seeds, self.T, lesson['stage'],
                                                         lesson['buttons'], lesson['target'])
                if loaded is None:
                    raise RuntimeError('Saved search lesson failed replay on resume')
                self.route_teacher = loaded
                self.searched_stage = lesson['stage']

        def save(self, tag='latest'):
            latest = self.run / f'ckpt_rank{self.rank}_latest.pt'
            if tag != 'latest':
                return super().save(tag)
            previous = latest.with_name(f'ckpt_rank{self.rank}_previous.pt')
            pending = previous.with_suffix('.pending')
            # Trainer atomically replaces latest. Keep its old inode until the
            # new checkpoint and its receipt have both been written.
            pending.unlink(missing_ok=True)
            if latest.exists():
                os.link(latest, pending)
            try:
                super().save(tag)
                if pending.exists():
                    pending.replace(previous)
            finally:
                pending.unlink(missing_ok=True)
            print(f'[checkpoint] saved in session at {self.decisions} decisions', flush=True)

        def init_from(self):
            super().init_from()
            if not resizing:
                return
            import numpy as np
            import slots
            # Native Kage stores its level and place slots at the tail of the console
            # archive. Transfer durable slots; the buffers for staging candidates
            # during one rollout depend on the number of environments.
            old = torch.load(self.cfg.init_from, map_location='cpu', mmap=True, weights_only=False)
            old_env = old['env']
            layout = self.env.level_layout(0)
            cap = old_env['level_cap']
            keep = self.cfg.level_cap + self.cfg.places
            if old_env['games'] != ['kage'] or tuple(old['places']['shape'][:2]) != (self.cfg.level_cap, self.cfg.places):
                raise ValueError('Incompatible Kage archive')
            size = cap * sum(slots.sizes(layout).values())
            record = slots.parse(old_env['env'][-size:], layout, cap)
            slots.write(self.env, 0, np.arange(keep), {k: record[k][:keep] for k in slots.FIELDS})
            place_state = old['places']
            if torch.device(old['cfg']['device']).type != self.dev.type:
                # The CPU and CUDA place samplers use different random-generator formats.
                place_state = dict(place_state, gen=self.places.gen.get_state())
            self.places.load_state_dict(place_state)
            self.level_plan.load_state_dict(old['level_plan2'])
            self.restore_discovery(old.get('practice'))
            self.t_last_ckpt = 0.  # Publish the first completed update at the new batch size.
            print('[full game] restored shared archive and level statistics; new episodes on resized batch', flush=True)

        def eval_starts(self):
            # Test plays sample moves like training does; greedy play hides the styles and loops in Stage 1.
            return [*super().eval_starts(), '--sample']

        def load_model_opt(self, state):
            super().load_model_opt(state)
            # Adam restores its saved learning rate too. Apply this run's declared rate.
            for group in self.opt.param_groups:
                group['lr'] = self.cfg.lr

        def collect_episodes(self, b):
            super().collect_episodes(b)
            end = b.b_info[..., 2]
            if (b.b_done & (end == 5)).any():
                raise RuntimeError('Emulator fault during training')
            cold = torch.where(b.b_done, b.b_slvl, b.b_route_source) == -1
            win = b.b_done & (end == 2)
            # b_lnow is the destination stage on a nonterminal transition.
            advanced = cold & b.b_lev & ~b.b_done
            index = b.b_mood[advanced] * 15 + b.b_lnow[advanced].long()
            counts = index.bincount(minlength=8 * 15).reshape(8, 15).tolist()
            ends = b.b_mood[cold & b.b_done].bincount(minlength=8).tolist()
            wins = b.b_mood[cold & win].bincount(minlength=8).tolist()
            row = dict(decisions=self.decisions, styles=self.style_names, power_on_transitions=counts,
                       power_on_ends=ends, power_on_wins=wins)
            # Practice from each stage's exact entrance (slot = stage): attempts and clears per style.
            entry = b.b_done & (b.b_slvl >= 0) & (b.b_slvl < 15)
            stage = b.b_slvl.long().clamp(0, 14)
            cleared = entry & (((end == 6) & (b.b_info[..., 4].long() == stage + 1)) | ((end == 2) & (stage == 14)))
            key = b.b_mood.long() * 15 + stage
            row['entrance_attempts'] = key[entry].bincount(minlength=120).reshape(8, 15).tolist()
            row['entrance_clears'] = key[cleared].bincount(minlength=120).reshape(8, 15).tolist()
            self.entr_tries = .97 * getattr(self, 'entr_tries', 0) + stage[entry].bincount(minlength=15).cpu().numpy()
            self.entr_wins = .97 * getattr(self, 'entr_wins', 0) + stage[cleared].bincount(minlength=15).cpu().numpy()
            if ROUTE_START_SHARE > 0:
                # Practice from verified route states inside a stage (slots 15..): attempts and clears per stage.
                import numpy as np
                n = len(self.route_slot_stage)
                rstage = torch.as_tensor(self.route_slot_stage, device=b.b_slvl.device)
                mid = b.b_done & (b.b_slvl >= 15) & (b.b_slvl < 15 + n)
                rs = rstage[(b.b_slvl.long() - 15).clamp(0, n - 1)]
                # info[4] (episode max level) starts at the slot number (20 etc.), so any level-clear end counts.
                rclear = mid & ((end == 6) | ((end == 2) & (rs == 14)))
                row['route_attempts'] = rs[mid].bincount(minlength=15).tolist()
                rkey = b.b_mood.long() * 15 + rs
                row['route_attempts_style'] = rkey[mid].bincount(minlength=120).reshape(8, 15).tolist()
                row['route_clears_style'] = rkey[rclear].bincount(minlength=120).reshape(8, 15).tolist()
                # decisions used by clears, per style (a speed signature: styles should differ here)
                row['route_clear_decisions_style'] = torch.zeros(8, device=rs.device).index_add_(
                    0, b.b_mood.long()[rclear], b.b_info[..., 1][rclear].float()).tolist()
                slot = (b.b_slvl.long() - 15).clamp(0, n - 1)
                tries = slot[mid].bincount(minlength=n).cpu().numpy()
                wins = slot[rclear].bincount(minlength=n).cpu().numpy()
                self.route_tries = .97 * getattr(self, 'route_tries', 0) + tries
                self.route_wins = .97 * getattr(self, 'route_wins', 0) + wins
                row['route_slot_rate'] = np.round((self.route_wins + .5) / (self.route_tries + 1), 2).tolist()
                row['route_clears'] = rs[rclear].bincount(minlength=15).tolist()
            with (self.logdir / 'power-on.jsonl').open('a') as log:
                log.write(json.dumps(row) + '\n')
            print('[power-on]', json.dumps(row), flush=True)
            if args.practice_stage is not None:
                self.measure_boot_cohort(b)
                self.practice_progress(b, row)

    receipt = json.loads((args.handoff / 'handoff.json').read_text())
    ckpt = args.handoff / 'resume.pt'
    with ckpt.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != receipt['sha256']:
            raise RuntimeError('Checkpoint digest differs from handoff')
    args.output.mkdir(parents=True, exist_ok=True)
    resume = receipt['mode'] == 'resume'
    if receipt['mode'] not in ('init', 'resume'):
        raise ValueError(receipt['mode'])
    resizing = False
    if resume:
        saved = torch.load(ckpt, map_location='cpu', mmap=True, weights_only=False)
        if saved['decisions'] != receipt['decisions']:
            raise RuntimeError('The checkpoint counter differs from its receipt')
        saved_cfg = saved['cfg']
        del saved
        resizing = FORCE_RESIZE or FRESH_SEED is not None or args.envs != saved_cfg['envs_per_game'] or args.steps != saved_cfg['steps']
    exact = resume and not resizing
    if exact:
        latest = args.output / 'ckpt_rank0_latest.pt'
        if not latest.exists() or not latest.samefile(ckpt):
            shutil.copyfile(ckpt, latest)
    if args.steps <= 0 or 1024 % args.steps or args.envs % min(args.envs, 1024 // args.steps):
        raise ValueError('A learner minibatch must contain complete recurrent sequences')
    cfg = Config(run=str(args.output), games='kage', play_styles='kage-v2', device=args.device,
                 init_from='' if exact else str(ckpt), core=512, envs_per_game=args.envs,
                 steps=args.steps, epochs=1, minibatch_envs=min(args.envs, 1024 // args.steps), infer_chunk=min(args.envs, 1024),
                 rollout_split=1, compile=0, obs_host=args.packed_host, obs_pack6=args.packed_host, lag=0,
                 seed=271 if FRESH_SEED is None else FRESH_SEED, lr=args.lr, gamma=.999, lam=.99,
                 ret_beta=.98, sticky=0, idle_max=0, dropout=0,
                 explore_eps=.125 if PROGRESS_ONLY else 0., explore_after=32, explore_pay=0.,
                 explore_min=1, explore_max=17,
                 places=256, place_k=min(args.envs, max(6, args.envs * 6 // 4096)), place_per_level=16, place_share=1,
                 entrances='' if resume else str(args.seeds / 'entrances.npy'),
                 place_seeds='' if resume else str(args.seeds / 'places.npz'),
                 level_starts=PRACTICE_SHARE, attempt_limit=2048, episode_level_end=-1,
                 eval_every_minutes=EVAL_MINUTES, ckpt_minutes=10, time_limit=args.seconds, total_iters=args.until_iteration)
    for key, value in json.loads(os.environ.get('KAGE_CFG', '{}')).items():
        if not hasattr(cfg, key):
            raise ValueError(f'Unknown Config field {key}')
        setattr(cfg, key, value)  # local-GPU performance overrides (rl/scripts/kage_local_start.py)
    print('[full game] source decisions', receipt['decisions'], 'mode', receipt['mode'], flush=True)
    trainer = FullGameTrainer(cfg)
    if args.practice_stage is not None:
        install_styles(trainer, style_lr=1e-4, all_styles=PROGRESS_ONLY)
        if PROGRESS_ONLY:
            cfg.teacher_full_stage = 1
            print('[full game] progress and style events only; held-move search on shared practice starts', flush=True)
        if FULL_ROUTE:
            trainer.route_teacher = obstacle_teacher.full_route(FULL_ROUTE, cfg.steps, windows_per_loss=6)
            cfg.teacher_full_stage = 1
        elif args.practice_stage == 1:
            trainer.route_teacher = obstacle_teacher(args.seeds, cfg.steps)
            cfg.teacher_full_stage = 1
            print('[full game] verified 100 Stage 2 obstacle demonstration decisions, eight style inputs', flush=True)
    if trainer.cuda and args.emulation_lanes != 32:
        import ctypes
        select = trainer.env.lib.rlenv_set_emulation_lanes
        select.argtypes = [ctypes.c_void_p, ctypes.c_int]
        select.restype = ctypes.c_int
        if select(trainer.env.h, args.emulation_lanes):
            raise RuntimeError(trainer.env.lib.rlenv_error().decode())
    trainer.train()


def mount(slug):
    base = Path('/kaggle/input')
    paths = [base / slug, *base.glob(f'*/kdcyberdude/{slug}')]
    return next(p for p in paths if p.is_dir())


def unpack(root, marker, archive, scratch):
    file = next(root.rglob(marker), None)
    if file is not None:
        return file.parent
    with tarfile.open(root / archive) as bundle:
        bundle.extractall(scratch, filter='data')
    return next(scratch.rglob(marker)).parent


def kaggle():
    import torch
    gpu = torch.cuda.get_device_properties(0)
    if 'RTX PRO 6000' not in gpu.name or (gpu.major, gpu.minor) != (12, 0):
        raise RuntimeError(f'Unexpected GPU {gpu.name}')
    print('[full game]', gpu.name, flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        rt = unpack(mount('ghostrun-stage-one-research-inputs'), 'stage1-runtime-id',
                    'stage1-runtime.tar.gz', scratch / 'runtime')
        seeds = unpack(mount('ghostrun-kage-style-pilot-inputs'), 'places.npz',
                       'kage-style-pilot.tar.gz', scratch / 'pilot')
        rom = next(mount('ghostrun-kage-offline-runtime').rglob('Kage (Japan).nes'))
        native = mount('ghostrun-kage-emulation-width') / 'librlenv_cuda_sm120.so'
        env = dict(os.environ, RL_ROM_DIR=str(rom.parent), RL_BOOT_DIR=str(rt / 'boot'),
                   RL_CPU_LIB=str(rt / 'librlenv_cpu.so'), RL_CUDA_LIB=str(native),
                   PYTHONPATH=str(rt / 'rl'), OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
        if PARENT_NOTEBOOK is None:
            handoff = mount('ghostrun-kage-full-game-handoff')
        else:
            source = next(mount(PARENT_NOTEBOOK).rglob('full-game/ckpt_rank0_latest.pt'))
            saved = json.loads(source.with_name('ckpt_info.json').read_text())
            handoff = scratch / 'handoff'
            handoff.mkdir()
            (handoff / 'resume.pt').symlink_to(source)
            with source.open('rb') as f:
                digest = hashlib.file_digest(f, 'sha256').hexdigest()
            (handoff / 'handoff.json').write_text(json.dumps(dict(mode='resume', sha256=digest,
                                                                 decisions=saved['decisions'])))
        if json.loads((handoff / 'handoff.json').read_text())['decisions'] != EXPECTED_HANDOFF:
            raise RuntimeError('Unexpected checkpoint version mounted by Kaggle')
        fields = 'timestamp,utilization.gpu,memory.used,memory.total,power.draw,power.limit'
        print('[GPU sample columns]', fields, flush=True)
        sampler = subprocess.Popen(['nvidia-smi', '--query-gpu=' + fields, '--format=csv,noheader', '-l', '15'])
        try:
            subprocess.run([sys.executable, '-u', __file__, '--train', '--seeds', str(seeds),
                            '--handoff', str(handoff), '--envs', '24576', '--steps', '32',
                            '--packed-host', '1', '--emulation-lanes', '8',
                            '--lr', str(TRAINING_LR)], env=env, check=True)
        finally:
            sampler.terminate()
            sampler.wait()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', action='store_true')
    parser.add_argument('--handoff', type=Path)
    parser.add_argument('--seeds', type=Path)
    parser.add_argument('--output', type=Path, default=Path('/kaggle/working/full-game'))
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--lr', type=float, default=TRAINING_LR)
    parser.add_argument('--steps', type=int, default=32)
    parser.add_argument('--practice-stage', type=int, choices=range(15), default=PRACTICE_STAGE)
    parser.add_argument('--emulation-lanes', type=int, choices=(1, 2, 4, 8, 16, 32), default=32)
    parser.add_argument('--packed-host', type=int, choices=(0, 1), default=0)
    parser.add_argument('--until-iteration', type=int, default=0)
    parser.add_argument('--envs', type=int, default=4096)
    parser.add_argument('--seconds', type=float, default=11 * 3600 + 40 * 60)
    args = parser.parse_args()
    if args.train:
        train(args)
    else:
        kaggle()
