"""Read Kage objective metrics without calling the reward tracker or writing RAM."""

from dataclasses import dataclass, field, replace

from games.kage import BOSSES, ROUTES, Reader, _fix

PICKUP_TYPES = {
    0x80: 'full_heal', 0x88: 'small_heal', 0x90: 'shuriken', 0x98: 'kusarigama',
    0xA0: 'katana_power', 0xA8: 'bomb', 0xB0: 'full_range_scroll',
}
MELEE_TYPES = {0: 'katana', 3: 'kusarigama'}


@dataclass
class Factors:
    game_cleared: bool = False
    stages_cleared: int = 0
    highest_stage_reached: int = 0  # 1-based, 0 before play
    current_stage_route_frontier: float | None = None
    bosses_defeated: int = 0
    boss_health: int | None = None
    player_health: int | None = None
    melee_weapon: str | None = None
    melee_range_tier: int | None = None
    ammunition: int | None = None
    ammunition_weapon: str | None = None
    ammunition_spent: int = 0
    item_pickups: dict[str, int] = field(default_factory=dict)
    deaths: int = 0
    continues_used: int = 0
    involuntary_health_lost: int = 0
    pit_falls: int = 0
    thunder_health_spent: int = 0
    health_restored_in_play: int = 0
    completion_frames: int | None = None


class FactorReader:
    """Call once per consecutive emulated frame from a fresh one-player boot.

    Use a new reader for each run. When branching a savestate, restore a copy of
    this reader with it. Frame skips can miss the one-frame ending and event edges.
    """

    def __init__(self):
        self._factors = Factors()
        self._route = Reader()
        self._route.reset()
        self._bosses_defeated = set()
        self._previous_boss_hp = None
        self._previous = None
        self._elapsed_frames = None
        self._continue_pending = False

    def observe(self, ram):
        result = self._factors
        if result.game_cleared:
            return replace(result, item_pickups=result.item_pickups.copy())

        mode, stage, continues = (int(ram[i]) for i in (0x02, 0x40, 0x44))
        hp, player_state = int(ram[0x6F0]), int(ram[0x6A1])
        running = mode == 0 and stage < 15 and hp <= 16 and ram[0xD1] == 0
        live = running and hp > 0
        if live and self._elapsed_frames is None:
            self._elapsed_frames = 0
        elif self._elapsed_frames is not None:
            self._elapsed_frames += 1

        result.player_health = hp if running else None
        ammo = int(ram[0x662])
        ammo_weapon = 'bomb' if ram[0x671] else 'shuriken'
        if live and result.ammunition == ammo + 1 and result.ammunition_weapon == ammo_weapon:
            result.ammunition_spent += 1
        melee_type = int(ram[0x6B2]) & 3
        result.melee_weapon = MELEE_TYPES.get(melee_type) if live else None
        result.melee_range_tier = (int(ram[0x680]) & 0x0C) >> 2 if live else None
        result.ammunition = ammo if live else None
        result.ammunition_weapon = ammo_weapon if live and ammo else None
        if live:
            result.highest_stage_reached = max(result.highest_stage_reached, stage + 1)
        if self._previous is not None:
            previous, previous_live = self._previous
            previous_stage, previous_hp = previous[0x40], previous[0x6F0]
            if previous_live and stage == previous_stage + 1 and hp > 0:
                # Both seamless entries and stage title transitions mark a clear.
                result.stages_cleared = max(result.stages_cleared, stage)
            if previous_live and stage == previous_stage:
                if hp == 0:
                    result.deaths += 1
                    self._continue_pending = True
                if running and player_state == 8 and previous[0x6A1] != 8:
                    result.pit_falls += 1
                if running or hp == 0:
                    if hp < previous_hp:
                        if player_state == 14:
                            result.thunder_health_spent += previous_hp - hp
                        else:
                            result.involuntary_health_lost += previous_hp - hp
                    elif hp > previous_hp:
                        result.health_restored_in_play += hp - previous_hp
                if live and ram[0x601] == 0x21:
                    # The pickup routine removes the revealed object and consumes its stage item record.
                    for slot in range(8, 16):
                        item = previous[0x700 + slot]
                        kind = PICKUP_TYPES.get(previous[0x780 + slot])
                        if (kind and item and ram[0x700 + slot] == 0
                                and previous[0x540 + item] == 0x81 and ram[0x540 + item] == 0):
                            result.item_pickups[kind] = result.item_pickups.get(kind, 0) + 1
            if self._continue_pending and continues < previous[0x44]:
                result.continues_used += previous[0x44] - continues
                self._continue_pending = False

        if stage != self._route.stage:
            self._route.stage, self._route.best_arc = stage, 0.0
            result.current_stage_route_frontier = None
        if live and stage in ROUTES and player_state != 8:
            cx, cy = _fix(ram, 0x22, 0x23), _fix(ram, 0x24, 0x25)
            fraction = self._route.route_frac(stage, cx, cy)
            if fraction is not None:
                result.current_stage_route_frontier = max(result.current_stage_route_frontier or 0.0, fraction)

        boss = BOSSES.get(stage)
        boss_hp = int(ram[0x7F8])
        result.boss_health = None
        if live and boss and (ram[0x708], ram[0x798]) == boss[:2] and boss_hp <= boss[2]:
            result.boss_health = boss_hp
            # Require an observed live positive HP before counting zero.
            if self._previous_boss_hp is not None and self._previous_boss_hp > 0 and boss_hp == 0:
                self._bosses_defeated.add(stage)
        self._previous_boss_hp = result.boss_health
        result.bosses_defeated = len(self._bosses_defeated)

        if (result.highest_stage_reached == 15 and result.stages_cleared == 14 and stage == 0
                and mode == 0x6B and ram[0xAE] == 0xFF and (ram[0x708], ram[0x798]) == BOSSES[14][:2]
                and boss_hp == 0 and ram[0x758] == 0x10 and hp > 0):
            result.game_cleared, result.stages_cleared = True, 15
            result.boss_health, result.player_health = 0, hp
            self._bosses_defeated.add(14)
            result.bosses_defeated = len(self._bosses_defeated)
            result.completion_frames = self._elapsed_frames

        self._previous = bytes(ram), live
        return replace(result, item_pickups=result.item_pickups.copy())
