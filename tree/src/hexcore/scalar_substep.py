"""Scalar transport sub-steps when the vertical Courant number of the transport step passes 1 (on by default).

MPAS-A's split transport (``config_split_dynamics_transport``, the only schedule hex's v8.4.1 drivers run) moves every
scalar once per model step with the step's time-averaged mass fluxes: a three-stage Runge-Kutta over the whole step,
the last stage with the monotonic flux-corrected limiter. The dynamics take three sub-steps of a third of that step,
but the scalars take the whole step at once, so their vertical Courant number is ``|ww| dt rdzw / rho_zz`` with the
FULL step. Its low-order upwind flux, the base of the limiter, is monotone only while that number stays at or under 1.

THE BREAKAGE THIS PREVENTS (60 km, GFS 2024-05-21 00Z, ``--vertical-spec gfs-v17-l127``, 360 s): the 127-level grid has
layers of 75-130 m between 1 and 2 km and of 230-330 m in the upper troposphere, about half the 55-level grid's.
In the first hours of that run the scalar step's vertical Courant number passed 2 in single columns (2.36 at 9 km over
the East Pacific ITCZ at +1 h, w 2.09 m/s across a 318 m layer), and some 40-80 columns passed 1 in every hourly
frame. The run stopped at step 415 (+41.5 h) with a negative hydrometeor and non-finite density.

With this on, a step whose largest vertical Courant number C (over every cell and layer, read once on the device as a
whole number) passes 1 moves its scalars in N = ceil(C) sub-steps of dt/N with the same averaged fluxes, the density
taken linearly from the step's start to its end (the continuity the averaged fluxes satisfy), each sub-step the same
three stages and limiter. A step at or under 1 runs exactly as before: same launches, same words.

Scope: one card, the global route. A regional run, a run over several cards (the sub-step count would have to agree
across ranks; it says so once) and a forward watched by a derivative recorder keep one transport step.
``GPUWM_HEX_SCALAR_SUBSTEP=0`` turns it off.

Where it acts. The default (binary64) step is ``CudaDryDycoreDriver._step_device_v841`` in ``cuda_driver.py``, whose
bytes are pinned (gpuwm's gfs_v17 derivative pins, the full-step local-time-step shadow's audit, the x4 driver), so
that file is not edited: :func:`install` gives one driver a copy of that step method whose name
``advance_scalar_transport_cuda_v841`` points at a sub-stepping transport (the method the full-step shadow uses to
observe the same call). Its three stage calls are held and run at the third: at or under 1 as the same three calls
with the same arguments, past 1 as N rounds of three with the density window and dt/N. The fast step
(``GPUWM_FWD_SPEED=1``, ``cuda_driver_fast_v841.py``) calls :func:`plan` itself.
"""
from __future__ import annotations

import dataclasses
import math
import os
from typing import Any

ENV = "GPUWM_HEX_SCALAR_SUBSTEP"
COURANT_LIMIT = 1.0
MAX_SUBSTEPS = 8

_KERNEL: dict = {}
_COURANT_SRC = r"""
extern "C" __global__ void hex_scalar_vertical_courant_ceil(
    const float* __restrict__ ww, const float* __restrict__ rho0, const float* __restrict__ rho1,
    const double* __restrict__ rdzw, const double dt, const double limit, const int nlev, const long long ncells,
    const int cap, int* __restrict__ out)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long n = (long long)nlev * ncells;
    if (i >= n) return;
    int k = (int)(i / ncells);
    long long c = i - (long long)k * ncells;
    double fbot = fabs((double)ww[(long long)k * ncells + c]);
    double ftop = fabs((double)ww[(long long)(k + 1) * ncells + c]);
    double r = fmin((double)rho0[i], (double)rho1[i]);
    if (isnan(fbot) || isnan(ftop) || isnan(r)) { out[i] = cap; return; }   /* fmax/fmin would drop a NaN */
    int need = 1;
    if (r > 0.0) {
        double courant = dt * rdzw[k] * fmax(fbot, ftop) / r;
        if (!(courant <= limit)) {                 /* NaN or past the limit */
            double q = ceil(courant / limit);
            need = (q != q || q > (double)cap) ? cap : (int)q;
        }
    }
    out[i] = need;
}
"""


def enabled() -> bool:
    raw = os.environ.get(ENV, "").strip().lower()
    if raw in ("", "1", "on", "true", "yes"):
        return True
    if raw in ("0", "off", "false", "no"):
        return False
    raise ValueError(f"{ENV} must be 0 or 1, got {raw!r}")


@dataclasses.dataclass
class SubstepPlan:
    count: int = 1
    needed: int = 1
    reason: str = "at or under the limit"

    def window(self, index: int, rho_old: Any, rho_new: Any, schedule: Any):
        """(density at the sub-step's start, at its end, the schedule of a 1/count step); the step itself when 1."""
        if self.count == 1:
            return rho_old, rho_new, schedule
        start, end = density_window(index, self.count, rho_old, rho_new)
        return start, end, scaled_schedule(schedule, self.count)


def density_window(index: int, n: int, rho_old: Any, rho_new: Any):
    """The density at the start and end of sub-step ``index`` of ``n``, linear across the step (the step's own arrays
    at its two ends)."""
    if n == 1:
        return rho_old, rho_new
    a, b = index / n, (index + 1) / n
    start = rho_old if index == 0 else rho_old + (rho_new - rho_old) * rho_old.dtype.type(a)
    end = rho_new if index == n - 1 else rho_old + (rho_new - rho_old) * rho_old.dtype.type(b)
    return start, end


def scaled_schedule(schedule: Any, n: int):
    stages = tuple(dataclasses.replace(s, large_timestep=s.large_timestep / n, acoustic_timestep=s.acoustic_timestep / n)
                   for s in schedule.stages)
    return dataclasses.replace(schedule, full_timestep=schedule.full_timestep / n, stages=stages)


def substeps_needed(cp: Any, ww: Any, rho_old: Any, rho_new: Any, rdzw: Any, dt: float, *,
                    limit: float = COURANT_LIMIT, cap: int = MAX_SUBSTEPS + 1) -> int:
    """The whole number of sub-steps that keeps every layer's scalar vertical Courant number at or under ``limit``.

    One launch writes one int32 per (layer, cell); one integer maximum is read back. No float array is written."""
    nlev, ncells = int(rho_old.shape[0]), int(rho_old.shape[-1])
    if tuple(ww.shape) != (nlev + 1, ncells) or tuple(rho_new.shape) != (nlev, ncells):
        raise ValueError(f"scalar sub-step: mass flux {tuple(ww.shape)} and density {tuple(rho_old.shape)} "
                         f"are not (levels + 1, cells) and (levels, cells)")
    for name, a in (("ww", ww), ("rho_old", rho_old), ("rho_new", rho_new)):
        if a.dtype != cp.float32 or not a.flags.c_contiguous:
            raise ValueError(f"scalar sub-step: {name} must be C-contiguous float32")
    dev = int(cp.cuda.runtime.getDevice())
    kern = _KERNEL.get(dev)
    if kern is None:
        kern = cp.RawModule(code=_COURANT_SRC).get_function("hex_scalar_vertical_courant_ceil")
        _KERNEL[dev] = kern
    rd = cp.asarray(rdzw, dtype=cp.float64).reshape(-1)
    if int(rd.size) != nlev:
        raise ValueError(f"scalar sub-step: rdzw has {int(rd.size)} levels, density {nlev}")
    out = cp.empty((nlev, ncells), dtype=cp.int32)
    total = nlev * ncells
    kern(((total + 255) // 256,), (256,),
         (ww, rho_old, rho_new, rd, float(dt), float(limit), int(nlev), int(ncells), int(cap), out))
    return int(out.max().get())


def plan(driver: Any, ww: Any, rho_old: Any, rho_new: Any, schedule: Any) -> SubstepPlan:
    """The sub-step plan of one transport step on ``driver`` (a hex v8.4.1 CUDA driver)."""
    if getattr(driver, "regional_v841", None) is not None:
        return SubstepPlan(reason="regional route: unchanged")
    if not enabled():
        return SubstepPlan(reason=f"{ENV}=0")
    try:
        from gpuwm.core import launch_observer as _lo
        observed = _lo.OBSERVER is not None
    except ImportError:
        observed = False
    if observed:
        # A derivative recorder watches this forward (gpuwm.core.launch_observer): it is told about one transport
        # step per model step, as the forward it differentiates was run; the sub-steps are a forecast's own.
        return SubstepPlan(reason="a launch observer is attached: unchanged")
    if getattr(driver, "halo_exchanger_v841", None) is not None:
        if not getattr(driver, "_scalar_substep_multirank_said", False):
            print(f"hex scalar transport: sub-steps are not taken on several cards (the count would have to agree "
                  f"across ranks); one transport step per model step ({ENV})", flush=True)
            driver._scalar_substep_multirank_said = True
        return SubstepPlan(reason="several cards: unchanged")
    import cupy as cp
    rdzw = getattr(driver, "_scalar_substep_rdzw", None)
    if rdzw is None:
        rdzw = cp.asarray(driver.atmosphere.vertical.rdzw, dtype=cp.float64)
        driver._scalar_substep_rdzw = rdzw
    try:
        need = substeps_needed(cp, ww, rho_old, rho_new, rdzw, float(schedule.full_timestep))
    except ValueError as error:
        if not getattr(driver, "_scalar_substep_layout_said", False):
            print(f"hex scalar transport: sub-steps not taken on this layout ({error}); one transport step per "
                  f"model step", flush=True)
            driver._scalar_substep_layout_said = True
        return SubstepPlan(reason=f"layout: {error}")
    if need <= 1:
        return SubstepPlan()
    count = min(need, MAX_SUBSTEPS)
    seen = int(getattr(driver, "_scalar_substep_steps", 0)) + 1
    driver._scalar_substep_steps = seen
    driver._scalar_substep_max = max(int(getattr(driver, "_scalar_substep_max", 1)), need)
    if seen <= 5 or seen % 100 == 0:
        print(f"hex scalar transport: vertical Courant number past {COURANT_LIMIT:g} at this step "
              f"(sub-steps needed {need}{', capped' if need > MAX_SUBSTEPS else ''}): scalars moved in {count} "
              f"sub-steps of {float(schedule.full_timestep) / count:g} s (steps so far {seen}, most needed "
              f"{driver._scalar_substep_max})", flush=True)
    return SubstepPlan(count=count, needed=need, reason="vertical Courant number past the limit")


def _observed() -> bool:
    try:
        from gpuwm.core import launch_observer as _lo
    except ImportError:
        return False
    return _lo.OBSERVER is not None


def _say(counter: Any, need: int, count: int, dt: float) -> None:
    seen = int(getattr(counter, "_scalar_substep_steps", 0)) + 1
    counter._scalar_substep_steps = seen
    counter._scalar_substep_max = max(int(getattr(counter, "_scalar_substep_max", 1)), need)
    if seen <= 5 or seen % 100 == 0:
        print(f"hex scalar transport: vertical Courant number past {COURANT_LIMIT:g} at this step "
              f"(sub-steps needed {need}{', capped' if need > MAX_SUBSTEPS else ''}): scalars moved in {count} "
              f"sub-steps of {dt / count:g} s (steps so far {seen}, most needed {counter._scalar_substep_max})",
              flush=True)


class _Held:
    """What a held first or second stage call hands back: the driver reads only ``.scalars`` (it passes it to the
    next stage call, which is held too, and checks it is finite: it is the copy of the step's start scalars)."""
    __slots__ = ("scalars",)

    def __init__(self, scalars: Any):
        self.scalars = scalars


def substep_transport(native: Any, counter: Any, *, need_fn: Any = None, copy: Any = None) -> Any:
    """The sub-stepping stand-in for ``advance_scalar_transport_cuda_v841`` in one driver's default step.

    ``native`` is the real function; ``counter`` keeps the count of sub-stepped steps (the driver). The stage 1 and 2
    calls of a global split transport are held; at stage 3 the number of sub-steps N is read (``need_fn(ww, rho_old,
    rho_new, rdzw, dt)``, the card count by default) and the three calls run N times. With N = 1 they run once with
    exactly the arguments the driver gave (the second call's input is the first call's output, as in the driver).
    A regional call (``config_apply_lbcs``), a call that exchanges halos, a call under a derivative recorder or with
    the switch off goes straight to ``native``."""
    held: dict = {}

    def _count(ww, rho_old, rho_new, rdzw, dt):
        import cupy as cp
        r = getattr(counter, "_scalar_substep_rdzw", None)
        if r is None:
            r = cp.asarray(rdzw, dtype=cp.float64)
            counter._scalar_substep_rdzw = r
        return substeps_needed(cp, ww, rho_old, rho_new, r, dt)

    def _copy(a):
        import cupy as cp
        return cp.array(a, copy=True)

    need_of = need_fn or _count
    copy_of = copy or _copy

    def run(calls):
        a3, k3 = calls[2]
        dt = float(a3[8])
        try:
            need = int(need_of(a3[7], a3[4], a3[5], k3.get("rdzw"), dt))
        except ValueError as error:
            if not getattr(counter, "_scalar_substep_layout_said", False):
                print(f"hex scalar transport: sub-steps not taken on this layout ({error}); one transport step per "
                      f"model step", flush=True)
                counter._scalar_substep_layout_said = True
            need = 1
        n = 1 if need <= 1 else min(need, MAX_SUBSTEPS)
        if n > 1:
            _say(counter, need, n, dt)
        start = calls[0][0][2]
        rho_old, rho_new = calls[0][0][4], calls[0][0][5]
        old = start
        result = None
        for i in range(n):
            r0, r1 = density_window(i, n, rho_old, rho_new)
            stage = calls[0][0][3] if i == 0 else copy_of(old)
            for a, k in calls:
                b = list(a)
                b[2], b[3], b[4], b[5] = old, stage, r0, r1
                if n > 1:
                    b[8] = a[8] / n
                result = native(*b, **k)
                stage = result.scalars
            old = stage
        return result

    def transport(*args, **kwargs):
        plain = (len(args) >= 9 and not kwargs.get("config_apply_lbcs") and kwargs.get("halo_exchange") is None
                 and bool(kwargs.get("config_split_dynamics_transport")) and enabled() and not _observed())
        rk = kwargs.get("rk_step")
        if not plain or rk not in (1, 2, 3):
            if held:
                raise RuntimeError("hex scalar sub-steps: a held transport stage was followed by a call that is not "
                                   f"its next stage (rk_step={rk}); {ENV}=0 runs the transport unheld")
            return native(*args, **kwargs)
        if rk == 1:
            held.clear()
            held["start"] = args[2]
            held["calls"] = [(args, kwargs)]
            return _Held(args[3])
        calls = held.get("calls")
        if calls is None or held.get("start") is not args[2] or len(calls) != rk - 1:
            held.clear()
            raise RuntimeError(f"hex scalar sub-steps: transport stage {rk} came without its earlier stages of the "
                               f"same step; {ENV}=0 runs the transport unheld")
        calls.append((args, kwargs))
        if rk == 2:
            return _Held(args[3])
        held.clear()
        return run(calls)

    transport.native = native
    return transport


def install(driver: Any) -> str:
    """Give ``driver`` (a hex v8.4.1 CUDA driver) its sub-stepping default step; returns what was done, in words.

    Nothing is installed when the switch is off, on a regional driver, on a driver with a halo exchanger (several
    cards), or when the driver's step is not ``cuda_driver.py``'s own (the fast step plans its sub-steps itself)."""
    if not enabled():
        return f"{ENV}=0: not installed"
    if getattr(driver, "regional_v841", None) is not None:
        return "regional route: not installed"
    if getattr(driver, "halo_exchanger_v841", None) is not None:
        print(f"hex scalar transport: sub-steps are not taken on several cards (the count would have to agree "
              f"across ranks); one transport step per model step ({ENV})", flush=True)
        return "several cards: not installed"
    import types
    from . import cuda_driver as _cd
    bound = getattr(driver, "_step_device_v841", None)
    func = getattr(bound, "__func__", None)
    if func is None or func.__code__ is not _cd.CudaDryDycoreDriver._step_device_v841.__code__:
        return "the driver's step is not cuda_driver's own: not installed"
    native = func.__globals__["advance_scalar_transport_cuda_v841"]
    if getattr(native, "native", None) is not None:
        return "already installed"
    private = dict(func.__globals__)
    private["advance_scalar_transport_cuda_v841"] = substep_transport(native, driver)
    stepped = types.FunctionType(func.__code__, private, func.__name__, func.__defaults__, func.__closure__)
    stepped.__kwdefaults__ = func.__kwdefaults__
    driver._step_device_v841 = types.MethodType(stepped, driver)
    return "installed"
