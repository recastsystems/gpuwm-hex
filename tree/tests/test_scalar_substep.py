"""hexcore.scalar_substep: the scalar transport takes N sub-steps when its vertical Courant number passes 1.

CPU: the plan's window (density from the step's start to its end, a 1/N schedule), the switch and the cases that keep
one transport step. GPU (marked): the Courant count against a hand computation, and a step at or under 1 asks for 1.
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from hexcore import scalar_substep as S
from hexcore.integration import RKSchedule


def test_one_substep_hands_back_the_steps_own_arrays():
    rho0, rho1 = np.ones((3, 4), np.float32), np.full((3, 4), 2.0, np.float32)
    sched = RKSchedule.from_mpas(360.0, order=3, acoustic_substeps=6, dynamics_splits=1)
    a, b, s = S.SubstepPlan().window(0, rho0, rho1, sched)
    assert a is rho0 and b is rho1 and s is sched


def test_n_substeps_walk_the_density_and_split_the_step():
    rho0, rho1 = np.ones((3, 4), np.float32), np.full((3, 4), 4.0, np.float32)
    sched = RKSchedule.from_mpas(360.0, order=3, acoustic_substeps=6, dynamics_splits=1)
    plan = S.SubstepPlan(count=3, needed=3)
    windows = [plan.window(i, rho0, rho1, sched) for i in range(3)]
    assert windows[0][0] is rho0 and windows[-1][1] is rho1
    np.testing.assert_allclose(windows[0][1], 2.0)
    np.testing.assert_allclose(windows[1][0], 2.0)
    np.testing.assert_allclose(windows[1][1], 3.0)
    np.testing.assert_allclose(windows[2][0], 3.0)
    for _, _, s in windows:
        assert s.full_timestep == pytest.approx(120.0)
        assert [st.large_timestep for st in s.stages] == pytest.approx([t.large_timestep / 3 for t in sched.stages])
        assert [st.stage for st in s.stages] == [1, 2, 3]
    assert sum(w[2].full_timestep for w in windows) == pytest.approx(360.0)


def test_the_switch_and_the_cases_that_keep_one_step(monkeypatch):
    sched = RKSchedule.from_mpas(360.0, order=3, acoustic_substeps=6, dynamics_splits=1)
    monkeypatch.delenv(S.ENV, raising=False)
    assert S.enabled()
    regional = SimpleNamespace(regional_v841=object(), halo_exchanger_v841=None)
    assert S.plan(regional, None, None, None, sched).count == 1
    ranks = SimpleNamespace(regional_v841=None, halo_exchanger_v841=object())
    assert S.plan(ranks, None, None, None, sched).count == 1
    monkeypatch.setenv(S.ENV, "0")
    assert not S.enabled()
    assert S.plan(SimpleNamespace(regional_v841=None, halo_exchanger_v841=None), None, None, None, sched).count == 1
    monkeypatch.setenv(S.ENV, "sometimes")
    with pytest.raises(ValueError, match=S.ENV):
        S.enabled()


@pytest.mark.gpu
def test_the_courant_count_matches_the_formula():
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception:
        pytest.skip("no card")
    nlev, nc, dt = 4, 5, 360.0
    rdzw = np.array([1 / 100.0, 1 / 200.0, 1 / 300.0, 1 / 400.0])
    rho0 = np.full((nlev, nc), 1.0, np.float32)
    rho1 = np.full((nlev, nc), 1.1, np.float32)
    ww = np.zeros((nlev + 1, nc), np.float32)
    assert S.substeps_needed(cp, cp.asarray(ww), cp.asarray(rho0), cp.asarray(rho1), rdzw, dt) == 1
    ww[2, 3] = 0.5        # layer 1 (dz 200 m) and layer 2 (dz 300 m) of cell 3
    want = math.ceil(dt * (1 / 200.0) * 0.5 / 1.0)   # 0.9 -> 1
    assert S.substeps_needed(cp, cp.asarray(ww), cp.asarray(rho0), cp.asarray(rho1), rdzw, dt) == max(1, want)
    ww[1, 0] = -2.09      # layer 0 (dz 100 m): 360 * 2.09 / 100 = 7.52 -> 8
    assert S.substeps_needed(cp, cp.asarray(ww), cp.asarray(rho0), cp.asarray(rho1), rdzw, dt) == 8
    ww[1, 0] = np.nan
    assert S.substeps_needed(cp, cp.asarray(ww), cp.asarray(rho0), cp.asarray(rho1), rdzw, dt) == S.MAX_SUBSTEPS + 1


def test_a_watched_forward_keeps_one_step(monkeypatch):
    from gpuwm.core import launch_observer
    monkeypatch.delenv(S.ENV, raising=False)
    monkeypatch.setattr(launch_observer, "OBSERVER", lambda *a, **k: None)
    sched = RKSchedule.from_mpas(360.0, order=3, acoustic_substeps=6, dynamics_splits=1)
    plan = S.plan(SimpleNamespace(regional_v841=None, halo_exchanger_v841=None), None, None, None, sched)
    assert plan.count == 1 and "observer" in plan.reason


# The default step's sub-stepping transport (hexcore.scalar_substep.substep_transport), with a stand-in transport.

class _Out:
    def __init__(self, scalars):
        self.scalars = scalars


def _recording_native(log):
    def native(*args, **kwargs):
        log.append((args, dict(kwargs)))
        old, stage, r0, r1, dt = args[2], args[3], args[4], args[5], args[8]
        return _Out(stage + dt * (r1 - r0).sum() + kwargs["rk_step"] + 0.001 * old)
    return native


def _driver_calls(transport, n_stage_args):
    """Drive ``transport`` the way cuda_driver.py's global loop does: stage 1 gets a copy of the start scalars,
    each later stage gets the previous stage's ``.scalars``."""
    outer, rho0, rho1, uh, ww = n_stage_args
    stage = outer.copy()
    out = None
    for rk, dt in ((1, 120.0), (2, 180.0), (3, 360.0)):
        out = transport(None, None, outer, stage, rho0, rho1, uh, ww, dt, rk_step=rk,
                        config_split_dynamics_transport=True, rdzw=np.ones(2), halo_exchange=None)
        stage = out.scalars
    return out


def _arrays():
    outer = np.arange(6, dtype=np.float32).reshape(2, 3)
    rho0 = np.ones((2, 3), np.float32)
    rho1 = np.full((2, 3), 1.5, np.float32)
    return outer, rho0, rho1, np.zeros(4), np.zeros((3, 3), np.float32)


def test_at_or_under_one_the_three_calls_are_the_drivers_own(monkeypatch):
    monkeypatch.delenv(S.ENV, raising=False)
    direct, held = [], []
    args = _arrays()
    want = _driver_calls(_recording_native(direct), args)
    got = _driver_calls(S.substep_transport(_recording_native(held), SimpleNamespace(), need_fn=lambda *a: 1,
                                            copy=np.copy), args)
    np.testing.assert_array_equal(got.scalars, want.scalars)
    assert len(held) == len(direct) == 3
    for (a, k), (b, j) in zip(direct, held):
        assert k.keys() == j.keys() and all(k[x] is j[x] or k[x] == j[x] for x in k if x != "rdzw")
        assert a[8] == b[8] and a[2] is b[2] and a[4] is b[4] and a[5] is b[5]
        np.testing.assert_array_equal(a[3], b[3])


def test_past_one_the_three_calls_run_n_times_on_the_density_window(monkeypatch):
    monkeypatch.delenv(S.ENV, raising=False)
    log = []
    counter = SimpleNamespace()
    outer, rho0, rho1, uh, ww = _arrays()
    _driver_calls(S.substep_transport(_recording_native(log), counter, need_fn=lambda *a: 3, copy=np.copy),
                  (outer, rho0, rho1, uh, ww))
    assert len(log) == 9
    assert [k["rk_step"] for _, k in log] == [1, 2, 3] * 3
    assert [a[8] for a, _ in log] == pytest.approx([40.0, 60.0, 120.0] * 3)
    starts = [a[4] for a, _ in log[::3]]
    ends = [a[5] for a, _ in log[::3]]
    assert starts[0] is rho0 and ends[-1] is rho1
    np.testing.assert_allclose(ends[0], 1 + 0.5 / 3, rtol=1e-6)
    np.testing.assert_allclose(starts[1], ends[0], rtol=1e-6)
    assert log[0][0][2] is outer
    for i in (1, 2):       # each round starts from the last round's result
        prev = log[3 * i - 1]
        np.testing.assert_array_equal(log[3 * i][0][2], log[3 * i][0][3])
        assert log[3 * i][0][2] is not outer
    assert counter._scalar_substep_steps == 1 and counter._scalar_substep_max == 3


def test_regional_ranks_switch_off_and_a_watched_forward_go_straight_through(monkeypatch):
    from gpuwm.core import launch_observer
    monkeypatch.delenv(S.ENV, raising=False)
    log = []
    t = S.substep_transport(_recording_native(log), SimpleNamespace(), need_fn=lambda *a: 4, copy=np.copy)
    outer, rho0, rho1, uh, ww = _arrays()
    base = dict(config_split_dynamics_transport=True, rdzw=np.ones(2))
    t(None, None, outer, outer, rho0, rho1, uh, ww, 360.0, rk_step=3, config_apply_lbcs=True, halo_exchange=None, **base)
    t(None, None, outer, outer, rho0, rho1, uh, ww, 120.0, rk_step=1, halo_exchange=object(), **base)
    monkeypatch.setenv(S.ENV, "0")
    t(None, None, outer, outer, rho0, rho1, uh, ww, 120.0, rk_step=1, halo_exchange=None, **base)
    monkeypatch.delenv(S.ENV)
    monkeypatch.setattr(launch_observer, "OBSERVER", lambda *a, **k: None)
    t(None, None, outer, outer, rho0, rho1, uh, ww, 120.0, rk_step=1, halo_exchange=None, **base)
    assert len(log) == 4


def test_a_stage_out_of_order_is_refused(monkeypatch):
    monkeypatch.delenv(S.ENV, raising=False)
    t = S.substep_transport(_recording_native([]), SimpleNamespace(), need_fn=lambda *a: 1, copy=np.copy)
    outer, rho0, rho1, uh, ww = _arrays()
    base = dict(config_split_dynamics_transport=True, rdzw=np.ones(2), halo_exchange=None)
    with pytest.raises(RuntimeError, match="earlier stages"):
        t(None, None, outer, outer, rho0, rho1, uh, ww, 360.0, rk_step=3, **base)
    t(None, None, outer, outer, rho0, rho1, uh, ww, 120.0, rk_step=1, **base)
    with pytest.raises(RuntimeError, match="not its next stage"):
        t(None, None, outer, outer, rho0, rho1, uh, ww, 360.0, rk_step=3, config_apply_lbcs=True, **base)


def test_install_refuses_regional_ranks_and_the_switch(monkeypatch):
    monkeypatch.delenv(S.ENV, raising=False)
    assert "regional" in S.install(SimpleNamespace(regional_v841=object(), halo_exchanger_v841=None))
    assert "several cards" in S.install(SimpleNamespace(regional_v841=None, halo_exchanger_v841=object()))
    monkeypatch.setenv(S.ENV, "0")
    assert "not installed" in S.install(SimpleNamespace(regional_v841=None, halo_exchanger_v841=None))


def test_the_pinned_driver_file_is_the_071_file():
    """cuda_driver.py stays byte-identical to 0.7.1: gpuwm pins it for the gfs_v17 derivative and the full-step shadow
    audits it (hexcore.cuda_fullstep_lts_shadow.NATIVE_DRIVER_SHA256)."""
    import hashlib
    from pathlib import Path
    import hexcore
    from hexcore.cuda_fullstep_lts_shadow import NATIVE_DRIVER_SHA256
    path = Path(hexcore.__file__).resolve().parent / "cuda_driver.py"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == NATIVE_DRIVER_SHA256
