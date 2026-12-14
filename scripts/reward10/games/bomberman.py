"""Bomberman (U), 1 player. Addresses found by RAM dumps and a frame trace of two self-bomb deaths;
see reports/reward10/bomberman/summary.json for what is verified and what is not.

$0058 stage number, 1-based (1 on stage 1)
$0060 1 while a stage is running (0 on the "STAGE n" card and between lives)
$000B 1 while the player is under control, 0 during the death animation / transitions
$005C 1 from the frame the player is hit (own flame or enemy touch) until the next life starts; the game freezes
      (TIME stops) on that frame. Verified 2026-12-05 for both causes: $005C rises ~120 frames before $005D.
$005D 1 from ~120 frames after the hit until the next life starts (the old death flag: too late, see below)
$0068 lives left as shown in the HUD "LEFT n" (2 at start; decremented ~145 frames after $005D rises;
      +1 on every stage clear, so deaths use the $005D edge, not lives)
$0093 stage timer in seconds (200 at stage start, matches HUD)
$0028 / $002A player tile x (1..29) / tile y (1..11)
$0061-$0067 score digits, most significant first, in units of 100 (HUD prints two fixed zeros)
$0200-$039F stage map, 32 bytes per row, 13 rows: 0 floor, 1 concrete, 2 soft block,
      4 soft block hiding the exit door (bombed: becomes 8 and the door is drawn, door_C.png),
      5 soft block hiding the power-up (inferred, not bombed), other values: bomb/flame
$0576-$057F enemy slots (10, filled from the end: stage 1 uses $057A-$057F, stage 50 all ten): enemy type
      1 Balloom 2 Oneal 3 Doll 4 Minvo 5 Kondoria 6 Ovapi 7 Pass 8 Pontan; every type goes T -> 9 (100 f)
      -> 10 (50 f) -> 11 (100 f) -> 0 when killed (2026-12-05 kill test of all 8 types, HUD score 100, 200,
      400, 800, 1000, 2000, 4000, 8000). An enemy counts as killed when its slot reaches 0.
$0580-$0589 / $0594-$059D enemy tile x / tile y of the same 10 slots
$0073 flame range (16 per tile), $0074 extra bombs, $0075 speed, $0076 wall-pass, $0077 remote control,
      $0078 bomb-pass, $0079 flame-pass, $007A invincibility timer (250 on pickup): each changes on pickup
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nesram import digits  # noqa: E402
from reward import Signals  # noqa: E402

ROM = str(Path(os.environ.get('NES_ROM_DIR', '/home/kd/Desktop/roms')) / 'Bomberman (U).nes')
ROM_SHA256 = '4e57f08754a2ff7ec788245629fb70f99d4e003f66f86742566bca99c810a244'


def _bomb(d1, d2):
    """Place a bomb, walk away around a corner, wait for the blast (fuse ~160 frames)."""
    return [(('A',), 4), ((d1,), 36), ((d2,), 36), ((), 110)]


ACTIONS = [('UP',), ('DOWN',), ('LEFT',), ('RIGHT',), (), ('A',)] + [
    _bomb(a, b) for a in ('LEFT', 'RIGHT') for b in ('UP', 'DOWN')] + [
    _bomb(a, b) for a in ('UP', 'DOWN') for b in ('LEFT', 'RIGHT')]
SEARCH_ACTIONS = [0, 1, 2, 3, 4] + list(range(6, 14))
PROGRESS_UNIT = 100.0
SCORE_UNIT = 1000.0
DEATH_FROM = 'dying'
SEARCH_BUCKETS = 20

INFO = dict(
    title='Bomberman',
    genre='maze',
    level='stage number - 1 ($0058), 50 stages',
    levels=50,
    progress=('per stage: 60 enemies killed share, 5 soft blocks destroyed share, 15 exit door uncovered, '
              '20 closeness to the door once all enemies are dead'),
    death='player killed (enemy, flame of own bomb, or time-out enemies)',
    game_over='death with no lives left',
    health=None,
    score='game score (enemies, power-ups), units of 100',
    win='clearing stage 50: $0058 becomes 51 and the ending is shown',
    win_status='verified',
    limits=[
        'bonus stages pay no progress; the stage counter already shows the next stage there, so the level '
        'reward for stages 5, 10, ... is paid when the bonus stage starts',
        'win verified only by a poke-assisted stage-50 clear (enemies zeroed, door placed next to the player)',
        'game over is inferred from a death with 0 lives left, not read from a game-state byte',
        'a kill is credited when the enemy death animation ends (about 3 s after the blast)',
    ],
)

STYLE_FACTORS = dict(
    bombs_placed='bombs laid (map cells that become 3)',
    soft_blocks_destroyed='soft blocks blown up (map cells 2/4/5 that stop being a soft block)',
    enemies_killed='enemies whose slot enters the death animation (type 1-8 -> 9, all 8 types verified)',
    multi_kills='enemies killed within 32 frames of another kill (same blast)',
    power_ups_collected='power-up tiles (map value 6) picked up by walking onto them (all 8 kinds verified)',
    tiles_walked='tile-to-tile moves of the player',
    time_near_enemies='decisions spent within 2 tiles (manhattan) of a live enemy',
)

MAP, COLS, ROWS = 0x200, 32, 13
SOFT = (2, 4, 5)


def search_key(s):
    e = s.extra or {}
    return (e.get('x', 0) // 4, e.get('y', 0) // 4)


def boot(n):
    n.step((), 120)
    n.tap('START', 4, 4)
    for _ in range(900):
        r = n.ram()
        if r[0x60] == 1 and r[0x0B] == 1 and r[0x93] == 200:
            return
        n.step((), 1)
    raise RuntimeError('Bomberman boot did not reach player control')


class Reader:
    def reset(self):
        self.stage = None
        self.door = None
        self.need_capture = True
        self.enemies0 = self.soft0 = 0
        self.last_death_final = False
        self.was_dying = False
        self.over = False
        self.factors = dict.fromkeys(STYLE_FACTORS, 0)
        self.prev = None
        self.since_kill = 99

    def __init__(self):
        self.reset()

    def observe(self, r):
        stage, running = int(r[0x58]), r[0x60] == 1
        dying = bool(r[0x5C] == 1 or r[0x5D] == 1)
        lives = int(r[0x68])
        control = bool(running and r[0x0B] == 1 and not dying)
        cells = r[MAP:MAP + COLS * ROWS]
        enemies = int((r[0x576:0x580] != 0).sum())
        soft = int(sum(int((cells == v).sum()) for v in SOFT))
        hidden = [int(i) for i in (cells == 4).nonzero()[0]]
        if not running:
            self.need_capture = True
        if control and (stage != self.stage or self.need_capture) and hidden and enemies:
            self.stage, self.door = stage, hidden[0]
            self.enemies0, self.soft0 = enemies, soft
            self.need_capture = False
        if dying and not self.was_dying:
            self.last_death_final = lives == 0
        elif self.was_dying and not dying and self.last_death_final:
            self.over = True
        if lives == 255:
            self.over = True
        self.was_dying = dying
        x, y = int(r[0x28]), int(r[0x2A])
        self._count_factors(control, stage, cells, r[0x576:0x580], r[0x580:0x58A], r[0x594:0x59E], x, y)
        progress, valid = 0.0, False
        if control and stage == self.stage and self.enemies0:
            valid = True
            killed = max(0, self.enemies0 - enemies)
            progress = 60.0 * killed / self.enemies0
            if self.soft0:
                progress += 5.0 * max(0, self.soft0 - soft) / self.soft0
            open_ = int(cells[self.door]) not in SOFT
            if open_:
                progress += 15.0
                if enemies == 0:
                    dist = abs(x - self.door % COLS) + abs(y - self.door // COLS)
                    progress += 20.0 * max(0.0, 1.0 - dist / 40.0)
        return Signals(
            in_play=bool(running) and not self.over,
            level=min(stage, 50) - 1,
            progress=progress,
            progress_valid=valid,
            dying=dying,
            lives=lives,
            score=digits(r, range(0x61, 0x68)) * 100,
            game_over=self.over,
            won=stage > 50,
            extra=dict(factors=dict(self.factors), x=x, y=y, enemies=enemies, soft=soft, timer=int(r[0x93]), stage=stage,
                       door=self.door, control=int(r[0x0B])),
        )

    def _count_factors(self, control, stage, cells, slots, ex, ey, x, y):
        f, p = self.factors, self.prev
        self.since_kill += 1
        if not control:
            self.prev = None
            return
        if p is not None and p[0] == stage:
            _, pc, ps, px, py = p
            f['bombs_placed'] += int(((cells == 3) & (pc != 3)).sum())
            was_soft = (pc == 2) | (pc == 4) | (pc == 5)
            is_soft = (cells == 2) | (cells == 4) | (cells == 5)
            f['soft_blocks_destroyed'] += int((was_soft & ~is_soft).sum())
            for a, b in zip(ps, slots):
                if 1 <= a <= 8 and b >= 9:
                    f['enemies_killed'] += 1
                    if self.since_kill <= 4:
                        f['multi_kills'] += 1
                    self.since_kill = 0
            if pc[y * COLS + x] == 6 and cells[y * COLS + x] != 6:
                f['power_ups_collected'] += 1
            if abs(x - px) + abs(y - py) == 1:
                f['tiles_walked'] += 1
        if any(1 <= t <= 8 and abs(int(a) - x) + abs(int(b) - y) <= 2 for t, a, b in zip(slots, ex, ey)):
            f['time_near_enemies'] += 1
        self.prev = (stage, cells.copy(), slots.copy(), x, y)
