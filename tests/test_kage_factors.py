"""Kage objective checks on real, unmodified emulator RAM.

The optional replay fixture is TASVideos movie 3153M on FCEUX 2.6.5. Set
KAGE_ENDING_RAM to its consecutive 2048-byte RAM frames from power-on, including
at least 1,000 neutral frames after movie input ends. Dump before each frame
advance with FCEUX Lua's memory.readbyterange(0, 2048).
KAGE_WEAPON_RAM is the same dump for 948M after FCEUX FCM-to-FM2 conversion.
"""

import hashlib
import json
import os
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts' / directory) for directory in ('reward10', 'nesle_check')]
from games import kage  # noqa: E402
from kage_factors import FactorReader, Factors  # noqa: E402


@pytest.fixture
def console():
    from neslenes import LIB, NesleNes

    rom = Path(os.environ.get('NES_ROM_DIR', ROOT / 'roms')) / 'Kage (Japan).nes'
    if not rom.is_file() or not LIB.is_file():
        pytest.skip('requires the Japan ROM (NES_ROM_DIR) and NeSLE host build (NESLE_HOST_LIB)')
    assert hashlib.sha256(rom.read_bytes()).hexdigest() == kage.ROM_SHA256
    return NesleNes(rom)


def play(console, reader, buttons, count):
    for _ in range(count):
        console.step(buttons)
        factors = reader.observe(console.ram())
    return factors


def test_manifest_matches_reader():
    profile = json.loads((ROOT / 'rl' / 'games_manifest.json').read_text())['kage']['factors']
    assert {entry['id'] for entry in profile['measured']} == set(Factors.__dataclass_fields__)


def test_input_branches_separate_progress_damage_and_thunder(console):
    kage.boot(console)
    start = console.save()
    reader = FactorReader()
    first = reader.observe(console.ram())
    idle = play(console, reader, (), 420)
    assert idle == first
    assert (idle.highest_stage_reached, idle.stages_cleared, idle.player_health) == (1, 0, 16)
    assert idle.boss_health is None and idle.completion_frames is None

    console.load(start)
    reader = FactorReader()
    reader.observe(console.ram())
    thunder = play(console, reader, ('B',), 420)
    assert (thunder.player_health, thunder.thunder_health_spent, thunder.involuntary_health_lost) == (8, 8, 0)

    console.load(start)
    reader = FactorReader()
    reader.observe(console.ram())
    hit = play(console, reader, ('RIGHT',), 155)
    assert hit.current_stage_route_frontier > idle.current_stage_route_frontier
    assert (hit.player_health, hit.thunder_health_spent, hit.involuntary_health_lost) == (15, 0, 1)
    paused = play(console, reader, ('START',), 1)
    assert paused.player_health is None
    assert play(console, reader, (), 20) == paused


def test_death_and_continue_are_distinct(console):
    kage.boot(console)
    reader = FactorReader()
    reader.observe(console.ram())
    game_over = play(console, reader, ('RIGHT',), 4200)
    assert console.ram()[0x02] == 0x5A and console.ram()[0x44] == 5
    assert (game_over.deaths, game_over.continues_used, game_over.involuntary_health_lost) == (1, 0, 16)
    play(console, reader, ('START',), 1)
    continued = play(console, reader, (), 400)
    assert (continued.deaths, continued.continues_used, continued.player_health) == (1, 1, 16)
    assert continued.health_restored_in_play == 0
    assert continued.stages_cleared == 0 and not continued.game_cleared


def test_full_replay():
    path = os.environ.get('KAGE_ENDING_RAM')
    if not path:
        pytest.skip('set KAGE_ENDING_RAM to the FCEUX 3153M RAM trace')
    reader = FactorReader()
    reward_reader = kage.Reader()
    reward_reader.reset()
    clears, boss_spawns, pit_frames, frontiers = [], {}, [], {}
    reward_win_offsets = set()
    previous = Factors()
    with open(path, 'rb') as trace:
        for frame, ram in enumerate(iter(lambda: trace.read(2048), b'')):
            assert len(ram) == 2048
            result = reader.observe(ram)
            if reward_reader.observe(ram).won:
                assert 35181 <= frame < 35500
                reward_win_offsets.add(frame % 4)
            if previous.stages_cleared < result.stages_cleared:
                clears.append(result.stages_cleared)
            if result.boss_health is not None and not result.game_cleared:
                boss_spawns.setdefault(ram[0x40], result.boss_health)
            if result.current_stage_route_frontier is not None:
                frontiers[ram[0x40]] = result.current_stage_route_frontier
            if previous.pit_falls < result.pit_falls:
                pit_frames.append(frame)
                assert result.deaths == previous.deaths
                assert result.involuntary_health_lost - previous.involuntary_health_lost == 4
                assert result.current_stage_route_frontier == previous.current_stage_route_frontier
            if result.game_cleared and not previous.game_cleared:
                assert frame == 35181 and result.completion_frames == 34549
            if frame in (3648, 8820):  # revealing a box and post-boss healing
                assert result.item_pickups == previous.item_pickups
            if frame == 11703:  # a scroll collected at its cap
                assert result.melee_range_tier == previous.melee_range_tier == 2
                assert result.item_pickups['katana_power'] == previous.item_pickups['katana_power'] + 1
            if frame == 31899:
                assert previous.melee_range_tier == 0 and result.melee_range_tier == 3
            previous = result

    assert clears == list(range(1, 16))
    assert reward_win_offsets == set(range(4))
    assert boss_spawns == {0: 16, 3: 16, 6: 16, 9: 32, 12: 27, 14: 100}
    assert pit_frames == [22750]
    assert frontiers.keys() == kage.ROUTES.keys() and min(frontiers.values()) > 0.97
    assert (result.game_cleared, result.highest_stage_reached, result.bosses_defeated, result.boss_health) == (True, 15, 6, 0)
    assert (result.player_health, result.deaths, result.continues_used) == (16, 0, 0)
    assert (result.involuntary_health_lost, result.thunder_health_spent, result.health_restored_in_play) == (14, 24, 38)
    assert result.item_pickups == {
        'katana_power': 9, 'bomb': 4, 'full_heal': 3, 'shuriken': 5,
        'small_heal': 1, 'kusarigama': 1, 'full_range_scroll': 1,
    }


def test_weapon_replay():
    path = os.environ.get('KAGE_WEAPON_RAM')
    if not path:
        pytest.skip('set KAGE_WEAPON_RAM to the FCEUX 948M RAM trace')
    expected = {
        6963: (0, None, 0, 2),
        6964: (20, 'shuriken', 0, 2),
        7037: (19, 'shuriken', 1, 2),
        7409: (0, None, 20, 2),
        9460: (5, 'bomb', 20, 2),
        10123: (4, 'bomb', 21, 2),
    }
    reader = FactorReader()
    observed, melee = {}, {}
    with open(path, 'rb') as trace:
        for frame, ram in enumerate(iter(lambda: trace.read(2048), b'')):
            result = reader.observe(ram)
            if frame in expected:
                observed[frame] = (result.ammunition, result.ammunition_weapon, result.ammunition_spent,
                                   result.melee_range_tier)
            if frame in (28798, 28799):
                melee[frame] = result.melee_weapon
    assert observed == expected
    assert melee == {28798: 'katana', 28799: 'kusarigama'}
    assert result.game_cleared and result.completion_frames == 35569
