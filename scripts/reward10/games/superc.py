"""Super C (U). Addresses found by RAM probes (stable-retro SuperC-Nes map gives only lives $53 and score $7E3)."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reward import Signals  # noqa: E402

ROM = str(Path(os.environ.get('NES_ROM_DIR', '/home/kd/Desktop/roms')) / 'Super C (U).nes')
ROM_SHA256 = '1ee5128a4e61a190ec53e7794cab262fa817f53bc1381e3220a0fe2e9bd163ef'
ACTIONS = [('RIGHT', 'B'), ('RIGHT', 'A', 'B'), ('B',), ('UP', 'B'), ('DOWN', 'B'), ('RIGHT', 'UP', 'B'),
           ('RIGHT', 'DOWN', 'B'), ('LEFT', 'B'), ('A', 'B'), ('LEFT', 'A', 'B'), ('UP', 'A', 'B'), ()]
PROGRESS_UNIT = 5000.0
BOSS_UNITS = 1500.0
BOSS_SCREEN = {0: 13}
SEARCH_BUCKETS = 120
SCORE_UNIT = 100.0
DEATH_FROM = 'dying'
STYLE_FACTORS = dict(
    jumps='jumps started (rising edge of the airborne bit $AE & 0x80 under player control)',
    prone_time='decisions lying prone (pose $BA == 5, DOWN held on the ground)',
    backward_px='pixels walked left on screen in side-scrolling areas 1, 3, 4, 8 (decreases of P1 X $CC between controlled decisions)',
    weapon_pickups='weapon changes to a new non-default weapon ($B8 changes to a nonzero value under player control)',
    special_weapon_time='decisions holding a non-default weapon ($B8 != 0 under player control)',
)
SIDE_AREAS = (0, 2, 3, 7)

INFO = dict(
    title='Super C',
    genre='run-and-gun shooter',
    level='area 1-8 in order',
    levels=8,
    progress='scroll pixels: horizontal (32 px steps) plus height climbed above the lowest and depth descended below the highest scroll seen in the area (top-down, climbing and descending areas); Area 1 adds 1500 x helicopter gun-pod damage',
    death='a life lost',
    game_over='all lives lost (GAME OVER)',
    health=None,
    score='game score',
    win='Area 8 boss Kimkoh defeated ($18 == 4 and ($38 == 8 ending cutscene or ($38 == 4 and $50 == 7)))',
    win_status='verified',
    limits=[
        'Area 1 was only cleared with poked lives and enemy HP; later area ends were not reached',
        'Area 4 stops at a locked room (x-screen 4, $61 = 1) that random play does not clear; Area 5 climb stalls at 923',
        'boss damage term only for the Area 1 helicopter gun pods: the reward is flat during other bosses',
        'no win detector; PROGRESS_UNIT 5000 is sized on Area 1, other areas differ',
        'pause flag not located (Start is not passed on to the game)',
    ],
)


def boot(n):
    n.step((), 240)
    n.tap('START', 4, 60)
    n.tap('START', 4, 4)
    fc, still = None, 0
    for _ in range(1200):
        r = n.ram()
        if r[0x18] == 4 and r[0x38] == 3 and r[0xA0] == 2 and r[0xFC] == fc:
            still += 1
            if still == 8:
                return
        else:
            still = 0
        fc = r[0xFC]
        n.step((), 1)
    raise RuntimeError('Super C boot did not reach player control')


class Reader:
    def reset(self):
        self.y_key = None
        self.y_low = self.y_top = self.up = self.down = 0
        self.dy = 0
        self.boss_max = [0] * 14
        self.boss = 0.0
        self.fac = dict.fromkeys(STYLE_FACTORS, 0)
        self.f_prev = None

    def observe(self, r):
        game = r[0x18] == 4
        running = game and r[0x38] == 3
        over = game and r[0x38] in (6, 7)
        level = int(r[0x50])
        valid = bool(running and r[0xA0] == 2)
        y = int(r[0x82]) * 240 + int(r[0xFC])
        if valid:
            if self.y_key != level:
                self.y_key, self.y_low, self.y_top, self.up, self.down = level, y, y, 0, 0
            self.y_low = max(self.y_low, y)
            self.y_top = min(self.y_top, y)
            self.up = max(self.up, self.y_low - y)
            self.down = max(self.down, y - self.y_top)
            self.dy = self.up + self.down
        dy = self.dy if self.y_key == level else 0
        boss = None
        if valid and BOSS_SCREEN.get(level) is not None and r[0x65] >= BOSS_SCREEN[level]:
            hp = [int(v) for v in r[0x676:0x684]]
            self.boss_max = [max(m, h) if 8 <= h <= 16 else m for m, h in zip(self.boss_max, hp)]
            total = sum(self.boss_max)
            if total:
                boss = sum(m - min(m, h) for m, h in zip(self.boss_max, hp) if m) / total
                self.boss = max(self.boss, boss)
        score = int(''.join(f'{int(r[a]):02x}' for a in (0x7E5, 0x7E4, 0x7E3))) * 10
        if valid:
            air, x, wpn = bool(r[0xAE] & 0x80), int(r[0xCC]), int(r[0xB8])
            if self.f_prev is not None:
                self.fac['jumps'] += air and not self.f_prev[0]
                if level in SIDE_AREAS:
                    self.fac['backward_px'] += max(0, self.f_prev[1] - x)
                self.fac['weapon_pickups'] += wpn != 0 and wpn != self.f_prev[2]
            self.fac['prone_time'] += r[0xBA] == 5
            self.fac['special_weapon_time'] += wpn != 0
            self.f_prev = (air, x, wpn, score)
        else:
            self.f_prev = None
        return Signals(
            in_play=bool(running),
            level=level,
            progress=float(int(r[0x65]) * 256 + int(r[0x64]) * 8 + dy
                           + (BOSS_UNITS * self.boss if level in BOSS_SCREEN else 0.0)),
            progress_valid=valid,
            dying=bool(game and r[0xA0] in (4, 5)),
            lives=-1 if over else int(r[0x53]),
            score=score,
            game_over=bool(over),
            won=bool(game and (r[0x38] == 8 or (r[0x38] == 4 and level == 7))),
            extra=dict(routine=int(r[0x38]), pstate=int(r[0xA0]), screen=int(r[0x65]), col=int(r[0x64]), dy=dy, boss=boss,
                       factors={k: int(v) for k, v in self.fac.items()}),
        )
