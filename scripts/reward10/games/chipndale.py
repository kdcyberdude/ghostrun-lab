"""Chip 'n Dale Rescue Rangers (U) [!]. PROVISIONAL module: Zone 0 cleared (boss beaten), Zones A/B only entered.
No stable_retro data.json exists for this game; every address below was found by RAM diffing in nesram.
"""
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reward import Signals  # noqa: E402

ROM = str(Path(os.environ.get('NES_ROM_DIR', '/home/kd/Desktop/roms')) / "Chip 'n Dale Rescue Rangers (U) [!].nes")
ROM_SHA256 = 'b44ad2bd58d681e13eaa3b1bb6aa411be7cdf6bd79ab774492264c1a3c3e25a3'
ACTIONS = [('RIGHT',), ('RIGHT', 'A'), ('RIGHT', 'B'), ('RIGHT', 'A', 'B'), ('A',), ('B',), ('LEFT',),
           ('LEFT', 'A'), ('UP',), ('UP', 'A'), ('DOWN',), ('DOWN', 'B'), ()]
ROUTES = {
    0: [(16, 1436), (1504, 1436), (1504, 740), (1400, 870), (50, 880), (50, 330), (1720, 400)],
    1: [(24, 148), (1480, 148)],
    2: [(1480, 180), (1480, 692), (1720, 692)],
}
AREA_ORDER = [0, 1, 2]
BOSS_AREA = 24
BOSS_HITS = 5
BOSS_SHARE = 0.2
AREA_PX = 1024.0
LOOKAHEAD = 400.0
MAX_OFF = 160.0


def _segments(route):
    segs, acc = [], 0.0
    for (x0, y0), (x1, y1) in zip(route, route[1:]):
        L = math.hypot(x1 - x0, y1 - y0)
        segs.append((x0, y0, x1, y1, L, acc))
        acc += L
    return segs, acc


SEGMENTS, AREA_START, _acc = {}, {}, 0.0
for _a in AREA_ORDER:
    SEGMENTS[_a] = _segments(ROUTES[_a])
    AREA_START[_a] = _acc
    _acc += SEGMENTS[_a][1]
ROUTE_LEN = _acc
PROGRESS_UNIT = ROUTE_LEN
SCORE_UNIT = 1.0
DEATH_FROM = 'lives'
START_SELECT = {'START': 'ends the cutscene after each zone clear (A, B and waiting do not); in play it pauses, '
                          'which earns nothing and ends the episode at the stall limit with the death penalty'}
STYLE_FACTORS = dict(
    backtrack_px='pixels moved left (world x) within an area',
    climb_px='pixels moved up (world y decreasing) within an area',
    drop_px='pixels moved down (world y increasing) within an area',
    still_time='decisions in play without moving (waiting, hiding under a crate)',
)

INFO = dict(
    title="Chip 'n Dale Rescue Rangers",
    genre='platformer',
    level='zone clears counted from the boss kill ($00EE 0 -> 5 then mode 1); standard route Zone 0 -> map: '
          'START (cutscene) then DOWN, A -> Zone A (LEFT, A gives Zone B; both count as level 1)',
    levels=11,
    progress='Zone 0: route polyline through areas 0, 1, 2 to the boss room; other zones: 1024 px per new area '
             '+ world x (generic fallback); 80% base + 20% boss hits $00EE/5 (high-water)',
    death='a life is lost (all hearts gone or pit); the zone restarts from its beginning',
    game_over='third death: GAME OVER / CONTINUE screen',
    health=None,
    score=None,
    win='Zone J ($0031 == 10) Fat Cat boss room ($006E == 22) defeated ($00EE 0 -> 5)',
    win_status='verified',
    limits=[
        'zone id not found: level counts clears inside the episode; the ending is not detected',
        'after a clear the cutscene needs START (not in ACTIONS: the policy cannot leave it), then DOWN, A on '
        'the map; in_play is False there',
        'hearts byte not found: no health penalty, only the life loss counts',
        'gameplay mode values seen only for Zones 0/A/B (7/3/8); any $002E other than 0/1 counts as play',
        'route polyline for Zone 0 only; Zones A..J use the generic area/x fallback (wrong for zones that go '
        'left or up, e.g. house interiors); their boss rooms are not known (only $00EE is used)',
    ],
)


def boot(n):
    n.step((), 300)
    for _ in range(3):
        n.tap('START', 4, 60)
    for _ in range(600):
        r = n.ram()
        if r[0x2E] == 7 and r[0x5B6] == 130:
            return
        n.step((), 1)
    raise RuntimeError('boot failed')


def search_key(s):
    return (s.extra['y'] // 48, s.extra['m'])


class Reader:
    def route_arc(self, area, x, y):
        """Arc length along the zone route (None = off route / unknown area)."""
        if area == BOSS_AREA:
            return ROUTE_LEN
        if area not in SEGMENTS:
            return None
        segs, _ = SEGMENTS[area]
        best = None
        for x0, y0, x1, y1, L, acc in segs:
            a = AREA_START[area] + acc
            if a > self.best_arc + LOOKAHEAD:
                break
            t = max(0.0, min(1.0, ((x - x0) * (x1 - x0) + (y - y0) * (y1 - y0)) / (L * L)))
            d = math.hypot(x0 + t * (x1 - x0) - x, y0 + t * (y1 - y0) - y)
            if best is None or d < best[0]:
                best = (d, a + t * L)
        if best is None or best[0] > MAX_OFF:
            return None
        return best[1]

    def reset(self):
        self.best_arc = 0.0
        self.zones = 0
        self.zone_id = -1
        self.ee_low = False
        self.killed = False
        self.cleared = False
        self.areas = []
        self.f = dict.fromkeys(STYLE_FACTORS, 0)
        self.fprev = None
        self.lives = None
        self.respawn = 0

    def observe(self, r):
        mode = int(r[0x2E])
        zone_id = int(r[0x31])
        h = int(r[0x5B6])
        x = int(r[0x6A]) * 256 + int(r[0x68])
        y = int(r[0x520]) * 256 + int(r[0x510])
        ee = int(r[0xEE])
        in_play = mode not in (0, 1)
        if mode == 1 and self.killed:
            self.cleared = True
        if in_play and (self.cleared or (self.zone_id >= 0 and zone_id != self.zone_id)):
            self.zones += 1
            self.killed = self.cleared = self.ee_low = False
            self.areas, self.best_arc = [], 0.0
        if in_play:
            self.zone_id = zone_id
            self.ee_low |= ee < BOSS_HITS
            if self.ee_low and ee >= BOSS_HITS:
                self.killed = True
        game_over = mode == 1 and not self.killed and int(r[0x54]) == 12
        lives = -1 if game_over else h & 0x7F
        if self.lives is not None and lives < self.lives:
            self.respawn = 60
        elif self.respawn and x <= 64:
            self.respawn = 0
        elif self.respawn:
            self.respawn -= 1
        self.lives = lives
        area = int(r[0x6E])
        play = in_play and not self.respawn
        if self.zones == 0:
            arc = self.route_arc(area, x, y) if play else None
            if arc is not None:
                self.best_arc = max(self.best_arc, arc)
        else:
            if play and area not in self.areas:
                self.areas.append(area)
            arc = min(ROUTE_LEN, AREA_PX * self.areas.index(area) + x) if play else None
        if arc is not None:
            boss = min(ee, BOSS_HITS) / BOSS_HITS if self.ee_low else 0.0
            arc = (1 - BOSS_SHARE) * arc + BOSS_SHARE * ROUTE_LEN * boss
        p, f = self.fprev, self.f
        if play and p is not None and p[0] == area and abs(x - p[1]) <= 64 and abs(y - p[2]) <= 64:
            f['backtrack_px'] += max(0, p[1] - x)
            f['climb_px'] += max(0, p[2] - y)
            f['drop_px'] += max(0, y - p[2])
            f['still_time'] += (x, y) == p[1:]
        self.fprev = (area, x, y) if play else None
        won = zone_id == 10 and area == 22 and self.killed
        return Signals(
            in_play=in_play,
            level=self.zones,
            progress=float(arc if arc is not None else 0.0),
            progress_valid=arc is not None,
            lives=lives,
            health=None,
            score=None,
            game_over=game_over,
            won=won,
            extra=dict(m=mode, y=y, x=x, area=area, zone_id=zone_id, boss_hits=ee, zones=self.zones, factors=dict(f)),
        )
