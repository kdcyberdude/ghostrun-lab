"""Final Mission (J) [p1][!] (Natsume 1990; S.C.A.T. in the US), 1 player. No prior map: addresses found by
RAM tracing + pokes, verified in audit (reports/reward10/finalmission).

$0002 main mode: 1 title, 2 intro story / attract demo, 4 game      $0003 1 in intro/demo, 0 in a real game
$0038 game routine (12 = ending/credits after the stage-5 boss): 2/3 "STAGE n" card + loading, 4 playing, 5 dead, 7 GAME OVER card, 8 CONTINUE/END
      screen, 9/10 stage-clear tally (SCORE + LIFE), then 1, 0, 2 = next stage card
$001E stage, 0-based (poking 1 / 2 on the STAGE 1 card loads the stage-2 / stage-3 maps)
$001C life: 3 at start, -1 per hit, +1 per kill up to a cap that grows with the score (reached 4 with a poked
      score of 10000, 9 with 100000, 49 with 778810; never above 3 in unpoked random play); the HUD draws
      min(life, 4) pips and the stage tally prints it as LIFE; 0 = death. No lives: one death = GAME OVER
$0085 1 from the frame life reaches 0 (dying), until the GAME OVER card
$000E pause flag (1 while paused, screen frozen; $0049 behaves the same)
$004F/$004E scroll page / 8-px column in the page (32 per page): +1 column per 16 frames, also through the
      vertical-scroll sections; page 0 only while routine 4 draws a new stage (~10 frames); frozen at the boss
$004D scroll mode: 0 = halted (boss fight; also 0 before a stage starts), 1/3/4/5/6 scrolling
$04A0-$04BF object HP table (ordinary enemies 1-3 HP; stage-1 boss 96, stage-2 boss 64, both in slot 10;
      stage 3 has 192/255-HP objects while it still scrolls, not counted because the scroll is not halted)
$006B facing: bits 0-1 = 1 right / 2 left (set by LEFT/RIGHT, kept while moving vertically), bit 2 = firing.
      The stage-3 end boss (ship on the left) only takes damage from left shots.
$040A/$03E6 player X/Y; satellites X $0408/$040B, Y $03E4/$03E7; main shots X $040E/$040F with X speed in
      $052E/$052F (+10 / -10 = $0A / $F6); satellite shots X $0410-$0413, speed $0530-$0533 (+-7/8, +-5/6, 0)
$008A-$008C score / 10 (24-bit little-endian binary; shown only on the tally / GAME OVER / CONTINUE screens)
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reward import Signals  # noqa: E402

ROM = str(Path(os.environ.get('NES_ROM_DIR', '/home/kd/Desktop/roms')) / 'Final Mission (J) [p1][!].nes')
ROM_SHA256 = '3519782dc8b9e665f5cd7ae153fb5f84c7cd8cf98e5acf25fe3058ea4a31e9ff'
_DIRS = [(), ('UP',), ('DOWN',), ('LEFT',), ('RIGHT',), ('UP', 'RIGHT'), ('DOWN', 'RIGHT'),
         ('UP', 'LEFT'), ('DOWN', 'LEFT')]
ACTIONS = [[(d + ('B',), 4), (d, 4)] for d in _DIRS]
SCROLL_UNITS = 676.0   # stage 1 scrolls 676 8-px columns before the boss
BOSS_UNITS = 300.0     # boss damage fills the last part of a stage
PROGRESS_UNIT = SCROLL_UNITS + BOSS_UNITS
SCORE_UNIT = 1000.0    # enemies are 50 points; a search run scored 6090 in stage 1 (~0.12 reward)
HUD_PIPS = 4           # the HUD draws at most 4 health pips
STAGE_TICKS = (640, 608, 798, 1086, 744)   # scroll columns per stage before the end boss (measured)
MID_UNITS = 20.0       # each mid-stage scroll halt with a >= 20 HP object (fraction destroyed)
BOSS_MIN_HP = 20       # ordinary enemies have 1-3 HP, the stage-1 boss 96
DEATH_FROM = 'dying'

STYLE_FACTORS = dict(
    kills='score increases of >= 50 points (one per destroyed enemy, whatever its value)',
    hits_taken='hits taken (life $001C decrements)',
    upper_time='decisions with the player in the upper half of the screen ($03E6 < 128)',
    left_time='decisions with the player in the left half of the screen ($040A < 128)',
    shots_fired='decisions with a fresh main-gun shot (X speed +-10 in $052E/$052F, X $040E/$040F within 48 px of the player: 5 px/frame, so fired during this decision)',
    turns='facing changes ($006B bits 0-1: 1 right, 2 left; the stage-3 end boss must be shot facing left)',
    facing_left_time='decisions facing left ($006B & 3 == 2)',
)

INFO = dict(
    title='Final Mission (S.C.A.T.)',
    genre='shooter (horizontal and vertical scrolling)',
    level='stage 1-5',
    levels=5,
    progress='auto-scroll ticks per stage (scaled to 676) + 300 x end-boss damage + 20 x damage at mid-stage halts',
    death='life reaches 0',
    game_over='the first death (single life: GAME OVER)',
    health='life pips (the HUD shows up to 4)',
    score='game score',
    win='ending sequence (routine 12) after the stage-5 boss is destroyed',
    win_status='verified',
    limits=[
        'progress pays for surviving, not for moving (auto-scroll)',
        'hits are free while life > 4',
        'stage-3 end boss kill not observed (HP poke to 1 left it alive; reward reached 0.98 of its term)',
    ],
)


def boot(n):
    n.step((), 500)
    n.tap('START', 4, 4)
    for _ in range(900):
        r = n.ram()
        if r[0x02] == 4 and r[0x03] == 0 and r[0x38] == 4:
            n.step((), 16)
            return
        n.step((), 1)
    raise RuntimeError('Final Mission boot did not reach player control')


class Reader:
    def reset(self):
        self.lvl = self.pos = self.boss_key = None
        self.ticks = self.still = 0
        self.boss_paid = self.boss_frac = self.boss_w = 0.0
        self.slot_max = None
        self.f = dict.fromkeys(STYLE_FACTORS, 0)
        self.fprev = None

    def factors(self, r, playing, score):
        life, f, p = int(r[0x1C]), self.f, self.fprev
        if playing and p is not None:
            f['kills'] += score - p[0] >= 50
            f['hits_taken'] += max(0, p[1] - life)
        if playing:
            f['upper_time'] += int(r[0x3E6]) < 128
            f['left_time'] += int(r[0x40A]) < 128
            px, face = int(r[0x40A]), int(r[0x6B]) & 3
            f['shots_fired'] += any(r[0x52E + i] in (0x0A, 0xF6) and r[0x40E + i] and abs(int(r[0x40E + i]) - px) <= 48
                                    for i in (0, 1))
            f['facing_left_time'] += face == 2
            if p is not None and face in (1, 2) and p[2] in (1, 2):
                f['turns'] += face != p[2]
        self.fprev = (score, life, int(r[0x6B]) & 3) if playing else None
        return dict(f)

    def observe(self, r):
        game = r[0x02] == 4 and r[0x03] == 0
        routine = int(r[0x38])
        playing = game and routine == 4 and r[0x4F] >= 1 and r[0x85] == 0 and r[0x0E] == 0
        level = int(r[0x1E])
        page, pos, boss = int(r[0x4F]), int(r[0x4F]) * 32 + int(r[0x4E]), None
        if level != self.lvl:
            self.lvl, self.pos, self.boss_key, self.slot_max = level, None, None, None
            self.ticks = self.still = 0
            self.boss_paid = self.boss_frac = self.boss_w = 0.0
        if game and routine == 4 and page >= 1:
            d = None if self.pos is None else pos - self.pos
            if d is not None and 0 < d <= 4:
                self.ticks += d
                self.still = 0
            elif d == 0:
                self.still += 1
            else:
                self.still = 0
            self.pos = pos
            hp = [int(v) for v in r[0x4A0:0x4C0]]
            if r[0x4D] == 0 or self.still >= 4:
                key = (level, self.ticks)
                if self.boss_key != key:
                    self.boss_paid += self.boss_w * self.boss_frac
                    self.boss_key, self.slot_max, self.boss_frac = key, list(hp), 0.0
                    end = self.ticks >= STAGE_TICKS[min(level, len(STAGE_TICKS) - 1)] - 8
                    self.boss_w = BOSS_UNITS if end else MID_UNITS
                self.slot_max = [m if m >= h else h for m, h in zip(self.slot_max, hp)]
                big_sum_max = sum(m for m in self.slot_max if m >= BOSS_MIN_HP)
                if big_sum_max > 0:
                    big_sum_hp = sum(h for m, h in zip(self.slot_max, hp) if m >= BOSS_MIN_HP)
                    boss = 1.0 - big_sum_hp / big_sum_max
                    self.boss_frac = max(self.boss_frac, boss)
        progress = 676.0 * self.ticks / STAGE_TICKS[min(level, len(STAGE_TICKS) - 1)] \
            + self.boss_paid + self.boss_w * self.boss_frac
        score = 10 * (int(r[0x8A]) | int(r[0x8B]) << 8 | int(r[0x8C]) << 16)
        fac = self.factors(r, bool(playing), score)
        return Signals(
            in_play=bool(playing),
            level=level,
            progress=progress,
            progress_valid=bool(playing),
            dying=bool(game and r[0x85] != 0),
            lives=None,
            health=min(int(r[0x1C]), HUD_PIPS) / HUD_PIPS,
            score=score,
            game_over=bool(game and routine in (7, 8)),
            won=bool(game and routine == 12),
            extra=dict(routine=routine, hp=int(r[0x1C]), scroll=int(r[0x4D]), boss=boss, factors=fac),
        )
