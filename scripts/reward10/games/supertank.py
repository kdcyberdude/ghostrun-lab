"""Super Tank (Battle City pirate, '1990 NEW POWER'), 1 player."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nesram import digits  # noqa: E402
from reward import Signals  # noqa: E402

ROM = str(Path(os.environ.get('NES_ROM_DIR', '/home/kd/Desktop/roms')) / 'Super Tank (Battle City Pirate) (J) [p1].nes')
ROM_SHA256 = 'b686312e17da727ea4f927d4c2784e727b0115ded8ea632eb08f69964d91194b'
ACTIONS = [('UP',), ('DOWN',), ('LEFT',), ('RIGHT',), ('A',),
           ('UP', 'A'), ('DOWN', 'A'), ('LEFT', 'A'), ('RIGHT', 'A'), ()]
ENEMIES_PER_STAGE = 20
STAGES = 35
PROGRESS_UNIT = float(ENEMIES_PER_STAGE)
SEARCH_BUCKETS = ENEMIES_PER_STAGE
SCORE_UNIT = 1000.0
IDLE_SCALE = 0.25
DEATH_FROM = 'dying'

STYLE_FACTORS = dict(
    shots_fired='shots fired by the player (a shot that ends within one decision can be missed)',
    kills_basic='basic (100-point) enemy tanks destroyed by the player',
    kills_strong='fast, power and armor (200-400 point) enemy tanks destroyed by the player',
    items_collected='bonus items picked up (500 points each)',
    pixels_driven='pixels the player tank moved',
    steps_near_base='decisions spent in the bottom third of the field (y >= 152), guarding the base',
    steps_up_field='decisions spent in the top half of the field (y < 104), hunting at the enemy spawns',
)
KILL_POINTS = (100, 200, 300, 400)

INFO = dict(
    title='Super Tank (Battle City)',
    genre='single-screen shooter',
    level='stage number (1-35 in order)',
    levels=STAGES,
    progress='enemy tanks destroyed in the current stage (20 per stage)',
    death='player tank destroyed; a destroyed eagle base is also charged as one death',
    game_over='all lives lost, or the eagle base destroyed (by an enemy or by the player)',
    health=None,
    score='game score (enemy tanks 100-400, bonus items 500)',
    win='stage 35 cleared (stage 36 loaded; the game itself has no ending and plays on)',
    win_status='provisional',
    limits=[
        'the base-destroyed ending costs exactly one death (-1), the same as losing one tank',
        'win checked only with a RAM poke to stage 35',
    ],
)


def _in_stage(r):
    return r[0x80] <= ENEMIES_PER_STAGE and r[0x6B] == 0


def boot(n):
    """Title -> '1 PLAYER' (default cursor) -> stage select at STAGE 1 -> START -> stage 1 loaded."""
    n.step((), 240)
    n.tap('START', 4, 30)
    n.tap('START', 4, 30)
    n.tap('START', 4, 30)
    for _ in range(600):
        r = n.ram()
        if _in_stage(r) and r[0x68] == 0x80 and r[0x85] == 1:
            return
        n.step((), 1)
    raise RuntimeError('Super Tank boot did not reach stage 1')


class Reader:
    def reset(self):
        self.lives = None
        self.stage = None
        self.loaded = False
        self.f = dict.fromkeys(STYLE_FACTORS, 0)
        self.p = None

    def _factors(self, r, playing, score):
        if not playing:
            self.p = None
            return
        f, p = self.f, self.p
        bullet, kills = int(r[0xCC]), [int(r[a]) for a in range(0x73, 0x77)]
        x, y, alive = int(r[0x90]), int(r[0x98]), 0x80 <= r[0xA0] < 0xE0
        if p is not None:
            f['shots_fired'] += bullet != 0 and p[0] == 0
            new = [max(0, k - q) if k <= ENEMIES_PER_STAGE and q <= ENEMIES_PER_STAGE else 0
                   for k, q in zip(kills, p[1])]
            f['kills_basic'] += new[0]
            f['kills_strong'] += sum(new[1:])
            f['items_collected'] += max(0, score - p[2] - sum(n * v for n, v in zip(new, KILL_POINTS))) // 500
            if alive and p[5] and abs(x - p[3]) + abs(y - p[4]) <= 24:
                f['pixels_driven'] += abs(x - p[3]) + abs(y - p[4])
        if alive:
            f['steps_near_base'] += y >= 152
            f['steps_up_field'] += y < 104
        self.p = (bullet, kills, score, x, y, alive)

    def observe(self, r):
        stage, left = int(r[0x85]), int(r[0x80])
        if stage != self.stage:
            self.stage, self.loaded = stage, False
        if left == ENEMIES_PER_STAGE:
            self.loaded = True
        playing = bool(self.loaded and _in_stage(r))
        lives, base = int(r[0x51]), int(r[0x68])
        base_dead = playing and base not in (0x80, 0xFF)
        lost_tank = playing and self.lives is not None and lives < self.lives
        self.lives = lives
        game_over = bool(base_dead or (playing and lives == 0))
        score = digits(r, range(0x15, 0x1C))
        self._factors(r, playing, score)
        return Signals(
            in_play=playing,
            level=stage - 1,
            progress=float(ENEMIES_PER_STAGE - left) if playing else 0.0,
            progress_valid=playing,
            dying=bool(lost_tank or base_dead),
            lives=lives,
            score=score,
            game_over=game_over,
            won=playing and not game_over and stage > STAGES,
            extra=dict(left=left, base=base, kills=[int(r[a]) for a in range(0x73, 0x77)], base_dead=bool(base_dead),
                       factors={k: int(v) for k, v in self.f.items()}),
        )
