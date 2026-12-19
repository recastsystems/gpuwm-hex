# SPDX-License-Identifier: Apache-2.0
"""Before each dynamics reverse the gfs_v17 window gives back what the physics left warm on the card until the room
the door's price gives the dynamics is free (hexcore.ad.gfs_v17_window physics_trim_floor, Window.ad_dynamics_bytes;
hexcore.ad.gfs_v17_door dynamics_free_bytes). The card price holds the larger of the two phases, never both.

THE BREAKAGE THIS PREVENTS (rc/0.7.12, ``param-grad --suite gfs_v17``, 120 km x1.40962, 55 levels, 2 steps, physics
chunks of 2,048 columns, the tape on a 32 GB card, 18 Dec 2026): the door priced 30,556 MiB of 32,149 free and the
window's floor before a dynamics reverse was 16 GiB, below the 19,397 MiB the price gives the dynamics' reverse, so
what the physics' reverse of the window's second step left warm could stay into the first step's dynamics reverse,
which ran out of card memory seeding its gradients (CuPy: 180,233,216 bytes asked with 28,197,745,152 held)."""
from __future__ import annotations

import inspect
import math
from types import SimpleNamespace

import pytest

from hexcore.ad import gfs_v17_door as g
from hexcore.ad import gfs_v17_window as W

KM120 = (40962, 122880, 55)
KM60 = (163842, 491520, 55)
MIB, GIB = 2**20, 2**30
THREADS = 261_120          # THREAD_STACK's card, the card of the failed run


def test_the_price_of_the_failed_run_and_the_room_it_gives_the_dynamics():
    """The door's own numbers for the run: 30,556 MiB with the tape on the card, 18,473 MiB of it the dynamics."""
    plan = g.plan_card(*KM120, 32_149, None, threads=THREADS)
    assert plan["chunk_cols"] == 2048 and not plan["offload"] and plan["need_mib"] == 30_556
    assert g.dynamics_card_mib(*KM120) == pytest.approx(0.00205 * (40962 + 122880) * 55)
    room = g.dynamics_free_bytes(*KM120)
    assert room == math.ceil(g.dynamics_card_mib(*KM120) * g.MEMORY["margin"]) * MIB == 19_397 * MIB
    # need_card_mib is the suite's tables, the stacks and the larger phase: the dynamics' room is its own term
    stacks = g.thread_stack_mib(THREADS)
    assert plan["need_mib"] == math.ceil((g.MEMORY["fixed_mib"] + stacks + g.dynamics_card_mib(*KM120))
                                         * g.MEMORY["margin"])
    # a batched reverse keeps its extra lanes' gradients beside the dynamics; a tangent door's phase is its own
    assert g.dynamics_free_bytes(*KM120, lanes_mib=416) == (19_397 + 416) * MIB
    assert g.dynamics_free_bytes(*KM120, offload=True) < room


@pytest.mark.parametrize("total_mib, mesh, offload", [(32_149, KM120, False), (32_607, KM120, False),
                                                       (97_312, KM60, False)])
def test_the_floor_before_a_dynamics_reverse_is_at_least_the_room_the_price_gives_it(total_mib, mesh, offload):
    """The window's own floor (half the card, 16 GiB at least) was below the dynamics' room on the failed run's
    32 GB card (16,384 against 19,397 MiB) and on the 96 GB card of the 60 km runs (97,312 MiB free there; half
    of it against 77,587 MiB)."""
    total = total_mib * MIB
    room = g.dynamics_free_bytes(*mesh, offload)
    own = W.physics_trim_floor(total)
    assert own < room                                      # the floor the window had
    assert W.physics_trim_floor(total, room) == room
    assert W.physics_trim_floor(total, None) == own
    assert W.physics_trim_floor(total, 1 * GIB) == own     # a smaller room keeps the window's own floor


def _window(monkeypatch, free_bytes):
    """A window with only what the trim reads: the physics' radii twin slabs, a shared-twin cache, a fake card."""
    w = W.Window.__new__(W.Window)
    w.physics_op = SimpleNamespace(_shared_twins={"twin": SimpleNamespace(_twin_cache={})},
                                   _bindings_cache={"b": 1},
                                   _radii_tw=SimpleNamespace(_work="warm slab", _work_cap=7))
    freed = []
    pool = SimpleNamespace(free_all_blocks=lambda: freed.append(True))
    monkeypatch.setattr(W, "_cp", lambda: SimpleNamespace(get_default_memory_pool=lambda: pool))
    monkeypatch.setattr(W, "_device_free_bytes", lambda: free_bytes)
    return w, freed


def test_below_the_room_the_window_gives_back_the_physics_warm_card_memory(monkeypatch):
    """17 GiB free, between the window's own floor and the dynamics' room on the failed run's card: the old floor
    left the physics' warm memory in place; the room gives it back, and with less than the room still free after
    that, the physics' twins and bindings too."""
    total, room = 32_149 * MIB, g.dynamics_free_bytes(*KM120)
    w, freed = _window(monkeypatch, 17 * GIB)
    assert not w._trim_physics_card(W.physics_trim_floor(total))
    assert w.physics_op._radii_tw._work == "warm slab" and not freed
    floor = W.physics_trim_floor(total, w.ad_dynamics_bytes)          # a window the door did not price
    assert not w._trim_physics_card(floor)
    w.ad_dynamics_bytes = room
    floor = W.physics_trim_floor(total, w.ad_dynamics_bytes)
    assert w._trim_physics_card(floor, emergency_bytes=floor)
    assert w.physics_op._radii_tw._work is None and w.physics_op._radii_tw._work_cap == 0 and freed
    assert w.physics_op._shared_twins == {} and w.physics_op._bindings_cache == {}


def test_the_emergency_clear_keeps_its_own_threshold_for_the_other_trims(monkeypatch):
    w, freed = _window(monkeypatch, 17 * GIB)
    assert w._trim_physics_card(20 * GIB)                # trims, and 17 GiB free is above the 4 GiB emergency line
    assert w.physics_op._radii_tw._work is None and freed
    assert "twin" in w.physics_op._shared_twins and w.physics_op._bindings_cache == {"b": 1}


def test_every_dynamics_reverse_and_the_door_use_the_room():
    """run_ad and the batched reverse trim to the room right before each step's dynamics reverse, and the door hands
    the window the room of its price."""
    ad = inspect.getsource(W.Window.run_ad)
    assert "physics_trim_floor(_total_vram, self.ad_dynamics_bytes)" in ad
    assert ad.index("_trim_physics_vram(floor=_dyn_floor)") < ad.index('memlog(f"step {k}: before the dynamics reverse")')
    many = inspect.getsource(W.Window._run_ad_batch)
    assert "physics_trim_floor(int(cp.cuda.runtime.memGetInfo()[1]), self.ad_dynamics_bytes)" in many
    assert (many.index("self._trim_physics_card(dyn_floor, emergency_bytes=dyn_floor)")
            < many.index('memlog(f"step {k}: before the dynamics multi-seed reverse'))
    build = inspect.getsource(g.Run.build)
    assert "self.window.ad_dynamics_bytes = dynamics_free_bytes(" in build
