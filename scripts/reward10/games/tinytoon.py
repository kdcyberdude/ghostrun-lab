"""Tiny Toon Adventures (U) (Konami 1991)."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reward import Signals  # noqa: E402

ROM = str(Path(os.environ.get('NES_ROM_DIR', '/home/kd/Desktop/roms')) / 'Tiny Toon Adventures (U).nes')
ROM_SHA256 = '688fe19096d8060decf9581165d52400a6d9b1cab79e7ef4cf9a66a794baf45f'
ACTIONS = [('RIGHT',), ('RIGHT', 'A'), ('RIGHT', 'B'), ('RIGHT', 'A', 'B'), ('A',), ('LEFT',), (), ('LEFT', 'A'),
           ('DOWN',), ('UP',)]
PROGRESS_UNIT = 3000.0
SCORE_UNIT = 1000.0
DEATH_FROM = 'dying'
STYLE_FACTORS = dict(
    jumps='times Buster leaves the ground (A jump, or walking off a ledge): rising edges of $0070 per decision',
    air_steps='decisions spent in the air ($0070 = 1)',
    carrots='carrots picked up (increments of the HUD carrot counter $07E1)',
    stomps='enemies stomped: in-play score increases (100 points each, carrots give no score)',
    run_steps='decisions at B-run speed (|$0064| >= 36; walking is 24)',
    backward_pixels='pixels moved left in the stage (sum of drops in camera x + player x)',
    helper_steps='decisions played as the helper character ($002B = 1, after a star ball swap)',
)

INFO = dict(
    title='Tiny Toon Adventures',
    genre='platformer',
    level='global area index $0053 (0..23: 1-1 = 0, 1-2 = 1, Elmyra room = 2, ...; bosses at 4, 9, 14, 19, 23)',
    levels=24,
    progress='pixels moved right (camera x + player screen x) plus camera height (239 - camera y $00FC); reward pays the high-water only',
    death='Buster loses a life (lives counter drops, or the GAME OVER screen starts on the last life)',
    game_over='GAME OVER screen (mode 15) after the last life',
    health=None,
    score='game score (HUD digits)',
    win='ending cutscene triggered ($004C == 16 after beating Montana Max in area 22 / 0x16; area 23 is Duck Vader bonus)',
    win_status='verified',
    limits=[
        'level = $0053 area index; natural order seen 0 -> 1 -> 2 only, the rest by poked tallies (k -> k+1); a death in '
        'an Elmyra room or boss room drops level to k-1 (or 0 after Elmyra catches Buster) and pays nothing until passed',
        'map (mode 1) and partner pick (mode 2) screens: in_play False; the pick waits for A (Shirley: "press the (A) '
        'button to decide"), the map, STAGE CLEAR tally and stage intro pass with no button',
        'START pauses in play (in_play False while paused)',
        'boss rooms (4, 9, 14, 19, 23) are single screens: no boss damage term (boss HP not found), progress there is '
        'only x; camera y $00FC scrolls in areas 3, 6, 8, 11, 13, 17 (0..239, no page byte seen) and climbing pays up to 239 px; areas whose route goes down pay x only; the ending was not reached, won is never set',
    ],
)


def boot(n):
    n.step((), 120)
    for _ in range(40):
        if int(n.ram()[0x4C]) in (6, 7, 8):
            break
        n.tap('START', 4, 60)
    for _ in range(900):
        r = n.ram()
        if r[0x4C] == 8:
            if r[0x4D]:
                n.tap('START', 4, 30)
            return
        n.step((), 1)
    raise RuntimeError('Tiny Toon boot did not reach stage play')


def _bcd(b):
    return (int(b) >> 4) * 10 + (int(b) & 15)


class Reader:
    def reset(self):
        self.prev_lives = None
        self.dying = False
        self.level = 0
        self.f = dict.fromkeys(STYLE_FACTORS, 0)
        self.last = None

    def observe(self, r):
        mode, lives = int(r[0x4C]), int(r[0x7E0])
        play = mode == 8 and not r[0x4D]
        if mode == 15 or (self.prev_lives is not None and lives < self.prev_lives):
            self.dying = True
        elif mode == 8:
            self.dying = False
        self.prev_lives = lives
        area = int(r[0x53])
        if mode == 8 and area <= 22:
            self.level = area
        score = (_bcd(r[0x7F7]) * 10000 + _bcd(r[0x7F6]) * 100 + _bcd(r[0x7F5])) * 10
        x = int(r[0x82]) * 256 + int(r[0xFD]) + int(r[0x61])
        climb = 239 - int(r[0xFC])
        air, carrots, speed = int(r[0x70]), int(r[0x7E1]), int(r[0x64])
        f = self.f
        if play and not self.dying:
            if self.last is not None:
                f['jumps'] += air and not self.last[0]
                f['carrots'] += max(0, carrots - self.last[1])
                f['stomps'] += score > self.last[2]
                if 0 < self.last[3] - x < 64:
                    f['backward_pixels'] += self.last[3] - x
            f['air_steps'] += air
            f['run_steps'] += abs(speed - 256 if speed > 127 else speed) >= 36
            f['helper_steps'] += int(r[0x2B]) == 1
            self.last = (air, carrots, score, x)
        else:
            self.last = None
        return Signals(
            in_play=play,
            level=self.level,
            progress=float(x + climb),
            progress_valid=play and not self.dying,
            dying=self.dying,
            lives=lives,
            score=score,
            game_over=mode == 15,
            won=(mode == 16 and self.level >= 22),
            extra=dict(mode=mode, stage=int(r[0x53]), factors={k: int(v) for k, v in f.items()}),
        )
