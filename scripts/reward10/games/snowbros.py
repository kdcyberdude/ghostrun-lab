"""Snow Bros (U) (Toaplan / Soft House 1991), 1 player.
Addresses found by 6502 PRG disassembly + live NeSLE RAM probing and Floor 1->2 clear verification:

$0070 game mode: 5 = active game; 1/4 = title/intro/ending
$0051 pause flag: 0 = running, 1 = paused (START toggles; blocked after boot)
$0073 sequential floor index 0..49 (Floor 1 = 0, Floor 50 = 49; 50 when Floor 50 clears)
$0074 floor layout id from table at $DBC9 (0..49, $FF after Floor 50 clears)
$006F end-of-game bitflags: bit 6 ($40) = game won (Floor 50 cleared -> ending); bit 3 ($08) = game over
$0076 P1 spare lives (2 at start; decrements on death; $80 = out of lives)
$0078 P1 potion bitmask (bit 0 = Red Speed, bit 1 = Blue Power, bit 2 = Yellow Range, bit 3 = Green Giant)
$007A P1 S-N-O-W letter bitmask ($0F -> 1UP)
$0085 / $0088 enemies remaining on current floor ($85 decrements immediately on kill, $88 after corpse exits)
$0733-$073A P1 score, 8 decimal digits, least significant digit first (e.g. [0,5,2,2,0,0,0,0] = 2250)
Entity arrays (19 slots, stride 19; slot 0 = P1 Nick, slot 1 = P2 Tom, slots 2..15 = enemies/bosses/items):
  $0450+s flags ($C0/$C4 normal, $C1 snowed, $D4 rolling snowball, $FF dying/hit, $00 inactive)
  $0463+s screen Y (smaller = higher platforms; ~197 bottom floor, ~53 top ledge)
  $0476+s screen X
  $050E+s state (P1: $00 stand, $01-$03 walk, $0A jump, $12-$15 dying, $1C spawn;
                 enemy: $20-$23 snow tiers 1..4 / full snowball, $39 dead)
  $037E+s boss HP on boss floors (Floors 10, 20, 30, 40, 50 -> $73 in {9, 19, 29, 39, 49})
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reward import Signals  # noqa: E402

ROM = str(Path(os.environ.get('NES_ROM_DIR', '/home/kd/Desktop/roms')) / 'Snow Bros (U).nes')
ROM_SHA256 = '5c7ab65f5ed5a00f2c6193e060423f05b5b88c1e937f5514686627a5e9529c58'
ACTIONS = [('RIGHT',), ('RIGHT', 'B'), ('RIGHT', 'A'), ('RIGHT', 'A', 'B'),
           ('LEFT',), ('LEFT', 'B'), ('LEFT', 'A'), ('LEFT', 'A', 'B'),
           ('A',), ('B',), ('A', 'B'), ()]
FLOORS = 50
PROGRESS_UNIT = 100.0
SCORE_UNIT = 1000.0
DEATH_FROM = 'dying'

STYLE_FACTORS = dict(
    enemies_killed='enemies eliminated ($0085 decrements)',
    multi_kills='chain/avalanche kills (2+ kills within 16 decisions from rolling snowballs)',
    snowballs_kicked='full snowballs kicked into rolling state ($0450+s -> $D4)',
    potions_collected='potion power-ups collected (new bits set in $0078)',
    potion_time='decisions spent with at least one potion power-up active ($0078 != 0)',
    upper_time='decisions spent on upper platforms (P1 Y $0463 < 120)',
    jumps='jumps started (P1 state $050E entering $0A)',
    near_enemy_time='decisions spent within 36 px (manhattan) of an active un-snowed enemy',
)

INFO = dict(
    title='Snow Bros.',
    genre='single-screen action platformer',
    level='floor 1-50 in order ($0073, bosses on floors 10, 20, 30, 40, 50)',
    levels=FLOORS,
    progress='per floor: 85 x enemies killed share + 15 x snow-cover progress (or boss HP damage on boss floors)',
    death='Nick hit by enemy/projectile ($0450 == $FF or $050E in $12..$15)',
    game_over='all lives lost ($0076 bit 7 set or $006F bit 3 set)',
    health=None,
    score='game score ($0733-$073A, 8 decimal digits LSB-first)',
    win='clearing Floor 50 ($006F bit 6 set / $0073 >= 50)',
    win_status='provisional',
    limits=[
        'win signature ($006F & $40, $0073 >= 50) verified from 6502 PRG bank 4 (+$0456); Floor 1->2 clear verified live on NeSLE',
        'boss HP ($037E+s) verified from PRG bank 5; boss floors fall back cleanly to $0085 enemy count if boss HP is 0',
        'START pauses ($0051 = 1) and is blocked after boot',
    ],
)


def boot(n):
    """Title -> 1P start -> skip intro cutscene -> Floor 1 first controllable frame."""
    for _ in range(30):
        if n.ram()[0x70] == 5:
            break
        n.tap('START', 4, 26)
    for _ in range(300):
        r = n.ram()
        if r[0x70] == 5 and r[0x76] == 2 and r[0x85] > 0 and r[0x476] != 0:
            break
        n.step((), 1)
    for _ in range(120):
        r = n.ram()
        if r[0x70] == 5 and r[0x50E] == 0 and r[0x476] != 0:
            return
        n.step((), 1)
    raise RuntimeError('Snow Bros boot did not reach Floor 1 player control')


def _score(r):
    v, p10 = 0, 1
    for a in range(0x733, 0x73B):
        d = int(r[a])
        if d <= 9:
            v += d * p10
        p10 *= 10
    return v


class Reader:
    def reset(self):
        self.floor = None
        self.captured = False
        self.enemies0 = 0
        self.boss_hp0 = 0
        self.f = dict.fromkeys(STYLE_FACTORS, 0)
        self.prev = None
        self.since_kill = 99

    def __init__(self):
        self.reset()

    def observe(self, r):
        mode = int(r[0x70])
        paused = False
        floor = int(r[0x73])
        flags = int(r[0x6F])
        lives_raw = int(r[0x76])
        won = bool((flags & 0x40) != 0 or (mode == 5 and floor >= FLOORS))
        game_over = bool((mode == 5 and (lives_raw & 0x80) != 0) or (flags & 0x08) != 0)
        p1_flag = int(r[0x450])
        p1_state = int(r[0x50E])
        dying = bool(mode == 5 and not game_over and not won and (p1_flag == 0xFF or 0x12 <= p1_state <= 0x15))
        in_play = bool(mode == 5 and not paused and not game_over and not won and not dying and int(r[0x476]) != 0)

        sc = _score(r)
        enemies = int(r[0x85])
        is_boss = (floor % 10) == 9
        cur_boss_hp = 0
        if is_boss:
            for s in range(2, 16):
                if r[0x450 + s] != 0 and r[0x37E + s] > 0:
                    cur_boss_hp += int(r[0x37E + s])

        if floor != self.floor:
            self.floor = floor
            self.captured = False
            self.enemies0 = 0
            self.boss_hp0 = 0
        if in_play and not self.captured and (enemies > 0 or cur_boss_hp > 0):
            self.captured = True
            if is_boss and cur_boss_hp == 0:
                self.enemies0 = -1
                self.boss_hp0 = sc // 10
            else:
                self.enemies0 = enemies
                self.boss_hp0 = cur_boss_hp
        if is_boss and self.enemies0 >= 0 and in_play and cur_boss_hp > self.boss_hp0:
            self.boss_hp0 = cur_boss_hp

        progress = 0.0
        valid = False
        if in_play and self.captured:
            if is_boss and self.enemies0 < 0:
                valid = True
                ds10 = (sc // 10) - self.boss_hp0
                progress = ds10 * 0.04 if ds10 > 0 else 0.0
            elif is_boss and self.boss_hp0 > 0:
                valid = True
                dmg = max(0, self.boss_hp0 - cur_boss_hp)
                progress = 100.0 * dmg / self.boss_hp0
            elif self.enemies0 > 0:
                valid = True
                killed = max(0, self.enemies0 - enemies)
                snow_pts = 4 * killed
                for s in range(2, 16):
                    fl = int(r[0x450 + s])
                    st = int(r[0x50E + s])
                    if fl == 0xD4:
                        snow_pts += 4
                    elif fl == 0xC1 and 0x20 <= st <= 0x23:
                        snow_pts += (st - 0x1F)
                snow_frac = min(1.0, snow_pts / (4.0 * self.enemies0))
                progress = 85.0 * killed / self.enemies0 + 15.0 * snow_frac

        # Style factors (judge/audit only, never reward)
        self.since_kill += 1
        px, py, pot = int(r[0x476]), int(r[0x463]), int(r[0x78])
        rolling = tuple(int(r[0x450 + s]) == 0xD4 for s in range(2, 16))
        if in_play:
            if self.prev is not None and self.prev[0] == floor:
                _, p_en, p_pot, p_st, p_roll = self.prev
                dk = max(0, p_en - enemies)
                if dk > 0:
                    self.f['enemies_killed'] += dk
                    if self.since_kill <= 16 or dk >= 2:
                        self.f['multi_kills'] += dk
                    self.since_kill = 0
                new_pot = (pot & ~p_pot) & 0x0F
                if new_pot:
                    self.f['potions_collected'] += bin(new_pot).count('1')
                self.f['jumps'] += int(p1_state == 0x0A and p_st != 0x0A)
                self.f['snowballs_kicked'] += sum(1 for a, b in zip(rolling, p_roll) if a and not b)
            self.f['potion_time'] += int((pot & 0x0F) != 0)
            self.f['upper_time'] += int(py < 120)
            near = any(
                r[0x450 + s] in (0xC0, 0xC4) and abs(int(r[0x476 + s]) - px) + abs(int(r[0x463 + s]) - py) <= 36
                for s in range(2, 16)
            )
            self.f['near_enemy_time'] += int(near)
            self.prev = (floor, enemies, pot, p1_state, rolling)
        else:
            self.prev = None

        lives = -1 if game_over else (lives_raw & 0x7F)
        return Signals(
            in_play=in_play,
            level=min(floor, FLOORS - 1),
            progress=progress,
            progress_valid=valid,
            dying=dying,
            lives=lives,
            health=None,
            score=_score(r),
            game_over=game_over,
            won=won,
            extra=dict(floor=floor, enemies=enemies, boss_hp=cur_boss_hp, potions=pot,
                       px=px, py=py, factors=dict(self.f)),
        )
