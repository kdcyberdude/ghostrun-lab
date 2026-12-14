"""Hudson's Adventure Island (U). Addresses found by RAM diffing/poking in a 15-minute budget (no public map used).

$0037 area 0-7, $0038 round 0-3 (poke +1 changes the AREA / ROUND digits of the intermission screen)
      -> level ordinal = area*4 + round. $38 goes 0 -> 1 during the ROUND BONUS screen after the G sign of 1-1
      (round_clear_1-1.png: level event fires once, $44 stays 0, no death). Other rounds / area change not seen.
$003A screen page of the round (1 at round start, +1 per 256 px; back to the checkpoint page after a death)
$003B half-screen counter (2 at round start, +1 per 128 px) -> progress = $3B * 128 px
$0039 checkpoint number (0, then 1/2/3 at pages 8/16/24 of round 1-1); extra only
$003F lives: 3 at start (HUD shows lives-1), drops ~1 s after the death starts; 1 through GAME OVER
$0044 1 from the moment of death through the AREA/ROUND intermission, and through GAME OVER and the title after
      it; 0 in play. Rising edge = death (6 random episodes: 3 deaths = 3 lives each, sheets agree)
$0040 / $0043 1 in the attract demo
$069B-$06A1 HUD score tiles (245 = '0', 255 = blank), x10 (HUD has a fixed last 0); equals HUD in sheets
Game over = $44 set while the last in-play lives value was 1 (no separate flag found).
Vitality bar is deliberately not `health`: it drains by itself over time and refills from fruit, so paying for
its loss would punish normal play; running out is already a death. $0076 = vitality (10 at start, counts
down; poke 10 refills the HUD bar); extra only.
Style factors (judge only, never reward): $0079 airborne flag (1 for the whole jump), $0584 player screen x,
$05C4 player screen y (152 on the 1-1 ground, smaller = higher), $0000 scroll low byte, $0076 vitality,
$006D axe held (0 -> 1 on pickup), object slots i = 1-3: $0560+i active, $0570+i type (66 = flying axe),
$05E0+i flight timer (counts up from 1).
$007A 1 from the G sign through the ROUND BONUS screen (not used). Round 1-1 ends at page 32 ($3B = 64).
Reward-hacking risks: the ROUND BONUS count is in_play, so its score is paid (capped by the shared reward);
boss 1-4 killed (8 hits on $0671, +5000 score) -> ROUND BONUS -> 2-1, level event once; continue code and bonus
stages (egg -> key -> cloud) not seen.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reward import Signals  # noqa: E402

ROM = str(Path(os.environ.get('NES_ROM_DIR', '/home/kd/Desktop/roms')) / "Hudson's Adventure Island (U).nes")
ROM_SHA256 = 'b5cb5eb40e5926403be364bd151ef98fa433a5aa82b24470e483f2fd90f48956'
ACTIONS = [('RIGHT', 'B'), ('RIGHT', 'B', 'A'), ('RIGHT',), ('RIGHT', 'A'), ('B',), ('A',), ('LEFT',), ()]
PROGRESS_UNIT = 8192.0   # G sign at $3B 64-67 in all 22 normal rounds checked (reports/reward10/adventureisland/levels.json)
SCORE_UNIT = 1000.0
DEATH_FROM = 'dying'
# x-4 boss rounds: $0671 counts axe hits on the boss (0 at boss-room entry, 8 = 1-4 boss dead; reset by the next
# round). Hits needed 8 + 2*area (guide; only 1-4's 8 observed). Paid as a share of one round's progress.
BOSS_SHARE = 0.25
# play-style totals for the mood judge (contract.factors); sampled once per observe() call, in play only
STYLE_FACTORS = dict(
    jumps='jumps started (rising edge of the airborne flag $79)',
    air_time='observations spent airborne ($79 set)',
    backtrack_px='pixels moved left on screen ($584 decreasing; the screen never scrolls back)',
    food_eaten='vitality refills from fruit/milk ($76 rising during play)',
    axes_thrown='axes thrown (an object of type 66 in slots 1-3 appears, or its flight timer restarts)',
    idle_time='observations standing still on the ground (no scroll, no x change)',
)

INFO = dict(
    title="Hudson's Adventure Island",
    genre='platformer',
    level='area-round 1-1 .. 8-4 in order (area*4 + round)',
    levels=32,
    progress='pixels scrolled right in the round, in 128 px steps ($3B * 128)',
    death='Master Higgins loses a life (enemy, fire, pit or vitality running out): rising edge of $44',
    game_over='death with one life left (GAME OVER screen)',
    health=None,
    score='game score from the HUD digits (fruit, enemies, eggs)',
    win='Area 8-4 Evil Witch Doctor defeated & Princess Tina ending triggered ($0046 != 0, set at ROM $9B2F when $0091==6)',
    win_status='verified',
    limits=[
        'boss term: only the 1-4 boss (8 hits) and its area change were verified; hits for later bosses (8+2*area) '
        'come from a guide; 8-4 boss and the ending (win) unverified',
        'PROGRESS_UNIT: G sign at 8192-8576 px in 22 normal rounds (levels.json); boss rounds x-4 have no sign',
        'the ROUND BONUS count after the goal is in_play (its score is paid, within the shared cap)',
        'progress restarts from the checkpoint after a death; the high-water mark means no double pay',
        'vitality bar not used as health on purpose (drains by itself); pause is not detected',
    ],
)


def boot(n):
    n.step((), 300)
    n.step(('START',), 10)
    for _ in range(900):
        r = n.ram()
        if r[0x44] == 0 and r[0x43] == 0 and r[0x40] == 0 and r[0x3A] == 1 and r[0x3F] == 3:
            n.step((), 30)
            return
        n.step((), 1)
    raise RuntimeError('Adventure Island boot did not reach player control')


class Reader:
    def reset(self):
        self.lives_in_play = None
        self.f = dict.fromkeys(STYLE_FACTORS, 0)
        self.p = None   # previous in-play (air, x, scroll, vitality, lives, axe timers of slots 1-3)

    @staticmethod
    def _score(r):
        v = 0
        for a in range(0x69B, 0x6A2):   # HUD tile digits, 245 = '0', 255 = blank
            t = int(r[a])
            v = v * 10 + (t - 245 if 245 <= t <= 254 else 0)
        return v * 10

    @staticmethod
    def _boss(r):
        if int(r[0x38]) != 3:
            return 0.0
        need = 8 + 2 * int(r[0x37])
        return BOSS_SHARE * PROGRESS_UNIT * min(int(r[0x671]), need) / need

    def observe(self, r):
        started, busy, demo = int(r[0x3A]) >= 1, int(r[0x44]), int(r[0x43]) | int(r[0x40])
        lives = int(r[0x3F])
        play = started and demo == 0 and busy == 0
        if play or self.lives_in_play is None:
            self.lives_in_play = lives
        shot = tuple(int(r[0x5E0 + i]) if r[0x560 + i] and r[0x570 + i] == 66 else None for i in (1, 2, 3))
        cur = (int(r[0x79]), int(r[0x584]), int(r[0x00]), int(r[0x76]), lives, shot) if play else None
        if cur and self.p and cur[4] == self.p[4]:
            f, (air, x, scroll, vit, _, _), (pair, px, pscroll, pvit, _, pshot) = self.f, cur, self.p
            f['jumps'] += air and not pair
            f['air_time'] += air
            if 0 < px - x < 40:
                f['backtrack_px'] += px - x
            f['food_eaten'] += 0 < vit - pvit < 16
            f['axes_thrown'] += sum(a is not None and (b is None or a <= b) for a, b in zip(shot, pshot))
            f['idle_time'] += (not air) and x == px and scroll == pscroll
        self.p = cur
        won = started and demo == 0 and int(r[0x46]) != 0
        dying = started and demo == 0 and (not won) and busy == 1
        return Signals(
            in_play=play,
            level=int(r[0x37]) * 4 + int(r[0x38]),
            progress=float(int(r[0x3B]) * 128) + self._boss(r),
            progress_valid=play,
            dying=dying,
            lives=lives,
            score=self._score(r),
            game_over=dying and (self.lives_in_play <= 1 or lives == 0),
            won=won,
            extra=dict(page=int(r[0x3A]), boss_hits=int(r[0x671]), busy=busy, checkpoint=int(r[0x39]), vitality=int(r[0x76]), factors=dict(self.f)),
        )
