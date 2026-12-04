"""gpuwm-hex coupled to the dynamic ocean (experimental, opt-in: ``--ocean-mode coupled``).

The atmosphere is hex on its MPAS mesh; the ocean is gpuwm-global's dynamic ocean
(``arwen_global.ocean_dyn``: the 1440 x 1080 x 75 Murray tripolar grid at the GFSv17 class's
900 s step, or the 1 degree grid), reached through ``pip install "gpuwm-hex[ocean]"``. The
exchange between them is the shared one in ``arwen_global.ocean_dyn.exchange`` (conservative
weights between any atmosphere mesh and the ocean grid, made by our own code; the remap on the
card both ways; the books). Nothing here is a second coupler: hex is the ``mpas_voronoi`` row of
that exchange.

This module is the hex side: a third ocean object on the ArWen-physics route's surface service
(beside ``prognostic`` and ``pwp``), stepped from the hex Noah-MP sea-ice hook after every
physics step. It

* adds up, on the card in float64, the surface fluxes the atmosphere's own surface step took over
  each owned cell's open water (net shortwave, net non-solar heat, wind stress, precipitation
  minus evaporation) and the sea-ice cover;
* every coupling window (900 s; the physics step must divide it), hands their window means to
  the ocean through the exchange (heat and water with the coastline spread, so the ocean takes all
  that hex lost on its own cells), steps the ocean once, prints and asserts the window's books
  (heat and water the atmosphere handed over on its own cell areas against what the ocean took),
  and writes the ocean's top-level temperature back as the SST and skin of the owned cells;
* keeps sea ice as hex keeps it (the MPAS Noah sea-ice energy balance on the analysis's ice
  cover): the ocean takes the leads' fluxes under ice. That is the supported ice treatment;
  coupled multi-category ice on the tripolar grid is refused, as it is for ArWen Global.

With ``--ocean-mode`` anything but ``coupled`` nothing in this module is imported.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from typing import Any, Sequence

import numpy as np

MODE = "coupled"
ENV = "GPUWM_HEX_COUPLED_OCEAN"
PREFIX = "coupled_"
#: the window integrals on the atmosphere's cells (J m-2, N m-2 s, kg m-2, s), carried in the
#: surface service's words, so a step rollback and a restart carry them
ACCUMULATORS = ("acc_q_sw", "acc_q_ns", "acc_taux", "acc_tauy", "acc_fw", "acc_ice", "acc_ice_heat",
                "acc_ice_water")
SIGMA = 5.670374419e-8
WATER_ALBEDO = 0.08
WATER_EMISSIVITY = 0.98
RD = 287.04
INSTALL = 'pip install "gpuwm-hex[ocean]"'
#: what each option means; the door writes them as one JSON object in ENV
OPTION_KEYS = ("grid", "init", "coupling_seconds", "device", "sst_match", "subcells", "cache_dir", "books", "out")
#: what a run with an ``out`` folder writes there, every this many seconds of model time
FLUX_EVERY_S = 21600.0
STATE_EVERY_S = 86400.0
#: the options a restart must agree on (the files by content, not path; where it runs and where it
#: writes may change between segments)
IDENTITY_KEYS = ("coupling_seconds", "sst_match", "subcells")
#: the most of the ocean's wet area that may take its forcing from the nearest owned atmosphere cell
#: (where the atmosphere calls all of an ocean cell land). A global mesh feeds well under 1 % this way
#: (60 km hex on the 1 degree tripolar grid: 0.02 %); a mesh that does not cover the ocean feeds most of it
MAX_NEAREST_FED_SHARE = 0.05


def coverage_refusal(stats: dict) -> str | None:
    """Why the atmosphere cannot drive this ocean, or None.

    THE BREAKAGE THIS PREVENTS: on a mesh that covers only part of the globe (a regional or moving
    region), every ocean cell outside it takes the forcing of the nearest edge cell, so the whole
    ocean would be driven by a few boundary columns and the run would look coupled."""
    wet = float(stats.get("wet_area_m2", 0.0))
    fed = float(stats.get("ocean_cells_fed_from_nearest_owned_area_m2", 0.0))
    share = fed / wet if wet > 0.0 else 1.0
    if share > MAX_NEAREST_FED_SHARE:
        return (f"--ocean-mode coupled needs an atmosphere that covers the ocean: {100.0 * share:.1f} % of the "
                f"ocean's wet area lies under no open-sea cell of this mesh (allowed {100.0 * MAX_NEAREST_FED_SHARE:g} %); "
                "a regional mesh cannot drive the global ocean")
    return None


def own_area_m2(area_cell, ocean_radius_m: float) -> np.ndarray:
    """The atmosphere's own cell areas on the ocean's sphere (a global mesh: its areas sum to the sphere)."""
    a = np.asarray(area_cell, dtype=np.float64).ravel()
    return a * (4.0 * math.pi * float(ocean_radius_m) ** 2 / a.sum())


#: the exchanges whose global total is conserved: remapped with the spread (stress and ice cover are not)
SPREAD = ("acc_q_sw", "acc_q_ns", "acc_fw")


def coastline_terms(book: dict, exchange_heat_j: float, exchange_water_kg: float) -> dict:
    """The coastline term of one window. An all-sea hex cell takes its surface fluxes over its whole
    area A_a; the exchange's weights carry only its wet overlap S_a with the ocean. The books are kept
    on hex's own areas (what the atmosphere lost), and the heat and water remaps spread the global
    difference evenly over the wet ocean, so the ocean takes all of it. This is what the spread moved:
    the hand-over on the exchange's areas against the books' (printed, not asserted)."""
    rel = lambda a, b: (a - b) / max(abs(b), 1.0e-300)
    return {"heat_atm_exchange_area_j": float(exchange_heat_j), "water_atm_exchange_area_kg": float(exchange_water_kg),
            "coastline_heat_rel": rel(float(book["heat_atm_j"]), float(exchange_heat_j)),
            "coastline_water_rel": rel(float(book["water_atm_kg"]), float(exchange_water_kg))}


class CoupledOceanRefusal(ValueError):
    """The coupled ocean was asked for in a configuration it does not run."""


def options(environ=os.environ) -> dict:
    raw = environ.get(ENV)
    if not raw:
        raise CoupledOceanRefusal(
            "--ocean-mode coupled needs the ocean: --coupled-ocean-grid GRID.npz and --coupled-ocean-init INIT.npz "
            "(gpuwm-global ocean build-grid / build-init)")
    value = json.loads(raw)
    if not isinstance(value, dict) or set(value) - set(OPTION_KEYS):
        raise CoupledOceanRefusal(f"{ENV} must be an object of {', '.join(OPTION_KEYS)}")
    out = {"coupling_seconds": 900.0, "device": None, "sst_match": False, "subcells": 6, "cache_dir": None,
           "books": None, "out": None, **value}
    if out["out"] and not out["books"]:
        out["books"] = os.path.join(out["out"], "books.jsonl")
    for key in ("grid", "init"):
        if not out.get(key) or not os.path.isfile(out[key]):
            raise CoupledOceanRefusal(f"--coupled-ocean-{key} {out.get(key)!r} is not a file")
    return out


def _exchange_module():
    try:
        from arwen_global.ocean_dyn import exchange
    except ImportError as error:
        raise CoupledOceanRefusal(
            f"--ocean-mode coupled steps gpuwm-global's dynamic ocean, which is not installed ({error}); "
            f"install it with: {INSTALL}") from error
    return exchange


class CoupledOcean:
    """The dynamic ocean on the ArWen-route surface service (``service.ocean``)."""

    #: hex's own sea-ice model keeps the ice (its MPAS Noah energy balance): the sea-ice hook takes
    #: the ice skin from it, not from this object
    owns_ice = False

    def __init__(self, service, options_=None, *, restoring=False):
        import cupy as cp

        self.service = service
        self.run_options = dict(options_ or options())
        X = _exchange_module()
        self.X = X
        self.n = service.n
        self.steps = 0
        self.couplings = 0
        self.acc_s = 0.0
        self.window_s = float(self.run_options["coupling_seconds"])
        driver = service.backend._seam._driver
        if service.noahmp is None:
            raise CoupledOceanRefusal("--ocean-mode coupled runs with Noah-MP's sea-ice hook (the ArWen-physics "
                                      "route with sf_noahmp, e.g. --physics-suite tempo_edmf)")
        if not getattr(type(driver), "hex_seaice_hook", False):
            raise CoupledOceanRefusal("--ocean-mode coupled needs the hex Noah-MP sea-ice hook on this physics route; "
                                      "without it the ocean would never be stepped")
        if service.order is not None and service.n != service.reader.n_cells:
            # THE BREAKAGE THIS PREVENTS: the ocean is one global field; a rank holding part of the mesh
            # would couple its part to the whole ocean and hand the rest of the ocean nothing.
            raise CoupledOceanRefusal("--ocean-mode coupled runs the whole mesh on one rank (one card for the "
                                      f"atmosphere); this rank holds {service.n} of {service.reader.n_cells} cells")
        f = driver.fields
        self.threshold = float(service.threshold)
        dev = None if self.run_options["device"] is None else int(self.run_options["device"])
        self.atm_device = int(cp.cuda.Device().id)
        self.ocean_device = self.atm_device if dev is None else dev
        t0 = time.perf_counter()
        self.ocean = X.OceanStepper(self.run_options["grid"], self.run_options["init"], dt_s=self.window_s, xp=cp,
                                    device=self.ocean_device)
        self.grid = self.ocean.grid
        # what a restart must agree on: the windows and the two files by their content
        self.options = {**{k: self.run_options.get(k) for k in IDENTITY_KEYS},
                        "grid_sha256": self.grid.sha256, "init_sha256": self.ocean.init.sha256}
        lat = cp.asnumpy(service._read_initial("latCell", dtype=np.float64)).astype(np.float64)
        lon = cp.asnumpy(service._read_initial("lonCell", dtype=np.float64)).astype(np.float64)
        if np.abs(lat).max() <= math.pi / 2 + 1e-6:
            lat, lon = np.degrees(lat), np.degrees(lon)
        sea = cp.asnumpy(service.owned["landmask"].reshape(-1) == 0)
        if "lakemask" in f:
            sea &= cp.asnumpy(f["lakemask"].reshape(-1) <= 0)
        gen = X.unit_xyz(lat, lon)
        cache = self.run_options.get("cache_dir") or os.path.join(
            os.path.dirname(os.path.abspath(self.run_options["grid"])), "exchange-cache")
        self.weights = X.build_weights(self.grid, gen, sea, kind="mpas_voronoi",
                                       ns=int(self.run_options["subcells"]), cache_dir=cache, log=_log)
        refusal = coverage_refusal(self.weights.stats)
        if refusal:
            raise CoupledOceanRefusal(refusal)
        from arwen_global.ocean_dyn.grid import RADIUS
        own_area = own_area_m2(cp.asnumpy(service._read_initial("areaCell")), RADIUS)
        owned_host = np.asarray(self.weights.owned, dtype=bool)
        self.coastline = {"owned_own_area_m2": float(own_area[owned_host].sum()),
                          "exchange_area_m2": float(np.asarray(self.weights.s_area).sum())}
        self.coastline["own_over_exchange"] = self.coastline["owned_own_area_m2"] / self.coastline["exchange_area_m2"]
        import inspect
        if "atm_area_m2" not in inspect.signature(X.Exchange).parameters:
            # THE BREAKAGE THIS PREVENTS: an exchange without the spread closes its books on its own areas
            # and loses the coastline term (hex's own sea area along coasts) without a word
            raise CoupledOceanRefusal("--ocean-mode coupled needs gpuwm-global's ocean exchange with the coastline "
                                      f"spread (Exchange(atm_area_m2=)); install it with: {INSTALL}")
        with cp.cuda.Device(self.atm_device):
            self.ex_atm = X.Exchange(self.weights, cp, atm_area_m2=own_area)
        if self.ocean_device != self.atm_device:
            with cp.cuda.Device(self.ocean_device):
                self.ex_ocn = X.Exchange(self.weights, cp, atm_area_m2=own_area)
        else:
            self.ex_ocn = self.ex_atm
        self.owned = cp.asarray(self.weights.owned)
        self.setup_seconds = time.perf_counter() - t0
        for name in ACCUMULATORS:
            service.owned[PREFIX + name] = cp.zeros(self.n, dtype=cp.float64)
        service.owned[PREFIX + "acc_seconds"] = cp.zeros(1, dtype=cp.float64)
        service.owned[PREFIX + "sst_atm"] = cp.zeros(self.n, dtype=cp.float64)
        service.owned[PREFIX + "initial_sst"] = service.owned["sst"].astype(cp.float32).copy()
        self.books: list[dict] = []
        self.ocean_seconds = 0.0
        self.stepped_in_transaction = False
        self.sst_match = None
        _log(f"coupled ocean (experimental): {self.grid.ny} x {self.grid.nx} x {self.grid.nz} "
             f"{'tripolar' if getattr(self.grid, 'tripolar', False) else 'regular'} ocean on card "
             f"{self.ocean_device}, the atmosphere on card {self.atm_device}; {int(self.weights.owned.sum())} of "
             f"{self.n} hex cells exchange with it every {self.window_s:g} s; setup {self.setup_seconds:.1f} s")
        if not restoring:
            self._start_ocean()
            self._sst_from_ocean()
            self.publish(convert=False)
            self._write_out(0.0, {})

    # -- the ocean's start --------------------------------------------------------------
    def _start_ocean(self):
        import cupy as cp

        delta = None
        if self.run_options.get("sst_match", False):
            # opt-in: the atmosphere's analysis SST on its owned open sea, matched into the ocean's mixed
            # layer, so the coupled run starts from the SST the atmosphere was started on. Off by default
            # (measured 30 Nov, 60 km hex + the 1 degree tripolar ocean from RTOFS: the GFS SST hex starts on
            # was 0.6 K colder than OISST on the area mean; the match cost 0.29 K at day 0 and 0.17 K at day 5)
            s = self.service
            f = s.backend._seam._driver.fields
            ice = f["xice"].reshape(-1) >= np.float32(self.threshold)
            open_owned = self.owned & ~ice
            sst = s.owned["sst"].reshape(-1).astype(cp.float64)
            num = self.ex_atm.to_ocean(cp.where(open_owned, sst - 273.15, 0.0))
            den = self.ex_atm.to_ocean(cp.where(open_owned, 1.0, 0.0))
            theta0 = np.asarray(self.ocean.init.arrays["theta"][0], dtype=np.float64)
            num, den = cp.asnumpy(num), cp.asnumpy(den)
            ok = np.asarray(self.grid.wet) & (den > 0.5)
            delta = np.where(ok, num / np.where(ok, den, 1.0) - theta0, 0.0)
            area = np.broadcast_to(np.asarray(self.grid.area), ok.shape)
            self.sst_match = {"cells": int(ok.sum()),
                              "mean_k": float((delta * area * ok).sum() / max((area * ok).sum(), 1.0)),
                              "rms_k": float(np.sqrt((delta ** 2 * area * ok).sum() / max((area * ok).sum(), 1.0)))}
        self.ocean.start(theta_delta_top=delta)

    # -- every physics step -----------------------------------------------------------------
    def step(self, driver, atmosphere, dt, rain):
        """One physics step: hex's sea-ice energy balance (held cover), then the window sums."""
        import cupy as cp
        from .arwen_seaice import _PREFIX, _energy_balance

        dt = float(dt)
        if self.steps == 0:
            ratio = self.window_s / dt
            if abs(ratio - round(ratio)) > 1e-9 or ratio < 1:
                # THE BREAKAGE THIS PREVENTS: a window that ends inside a physics step hands the ocean a
                # mean over the wrong length (the ocean's books would not close).
                raise CoupledOceanRefusal(f"--ocean-mode coupled: the physics step {dt:g} s does not divide the "
                                          f"coupling window {self.window_s:g} s")
        _energy_balance(driver, atmosphere, None, rain)
        s = self.service
        f = driver.fields
        flat = lambda x: x.reshape(-1).astype(cp.float64)
        owned = self.owned
        cover = cp.clip(flat(f["xice"]), 0.0, 1.0)
        iced = cover >= self.threshold
        open_frac = cp.where(owned, cp.where(iced, 1.0 - cover, 1.0), 0.0)
        swdown, glw = flat(f["swdown"]), flat(f["glw"])
        sst = flat(s.owned["sstsk"])
        # open sea: the cell's own fluxes (the ones its column took); leads: the water tile at the SST
        q_sw = cp.where(iced, swdown * (1.0 - WATER_ALBEDO), swdown * (1.0 - flat(f["albedo"])))
        lw_open = flat(f["emiss"]) * (glw - SIGMA * flat(f["tsk"]) ** 4)
        lw_lead = WATER_EMISSIVITY * (glw - SIGMA * sst ** 4)
        q_ns = cp.where(iced, lw_lead - flat(f[_PREFIX + "hfx"]) - flat(f[_PREFIX + "lh"]),
                        lw_open - flat(f["hfx"]) - flat(f["lh"]))
        ust = cp.where(iced, flat(f[_PREFIX + "ust"]), flat(f["ust"]))
        evap = cp.where(iced, flat(f[_PREFIX + "qfx"]), flat(f["qfx"]))
        t1 = flat(atmosphere["temperature"][0])
        q1 = flat(atmosphere["qv"][0])
        p1 = flat(atmosphere["pressure"][0])
        rho = p1 / (RD * t1 * (1.0 + 0.608 * q1))
        u10, v10 = flat(f["u10"]), flat(f["v10"])
        speed = cp.maximum(cp.sqrt(u10 * u10 + v10 * v10), 1.0e-3)
        tau = rho * ust * ust
        precip = cp.maximum(flat(rain), 0.0)           # kg m-2 over the step
        acc = {
            "acc_q_sw": open_frac * q_sw * dt,
            "acc_q_ns": open_frac * q_ns * dt,
            "acc_taux": open_frac * tau * u10 / speed * dt,
            "acc_tauy": open_frac * tau * v10 / speed * dt,
            "acc_fw": open_frac * (precip - evap * dt),
            "acc_ice": cp.where(owned, cover, 0.0) * dt,
            # what the atmosphere exchanged over the ice share of owned cells: hex's held ice keeps it
            "acc_ice_heat": cp.where(owned & iced, cover * (swdown - flat(f["hfx"]) - flat(f["lh"])), 0.0) * dt,
            "acc_ice_water": cp.where(owned & iced, cover * precip, 0.0),
        }
        for name, inc in acc.items():
            s.owned[PREFIX + name] += inc
        s.owned[PREFIX + "acc_seconds"] += dt
        self.steps += 1
        # the window's clock on the host too (no device read per step); resync() re-reads it after a
        # restore or a rollback
        self.acc_s += dt
        if self.acc_s >= self.window_s - 1.0e-6:
            self._couple(self.acc_s)

    def resync(self):
        """After the service's words were restored (a restart or a rolled-back step)."""
        self.acc_s = float(self.service.owned[PREFIX + "acc_seconds"].get()[0])

    def _to_ocean_card(self, v):
        import cupy as cp

        if self.ocean_device == self.atm_device or not hasattr(v, "shape"):
            return v
        host = cp.asnumpy(v)
        with cp.cuda.Device(self.ocean_device):
            return cp.asarray(host)

    def _sst_from_ocean(self):
        """The ocean's top level, on the owned cells (K), into the service's words."""
        import cupy as cp

        with cp.cuda.Device(self.ocean_device):
            top_k = self.ocean.top_c() + 273.15
            host = cp.asnumpy(top_k) if self.ocean_device != self.atm_device else None
        if host is not None:
            top_k = cp.asarray(host)
        self.service.owned[PREFIX + "sst_atm"][...] = self.ex_atm.to_atmosphere(top_k)

    # -- one coupling window -------------------------------------------------------------------
    def _couple(self, acc_s: float):
        import cupy as cp

        t0 = time.perf_counter()
        s = self.service
        X = self.X
        if abs(acc_s - self.window_s) > 1.0e-6:
            raise CoupledOceanRefusal(f"coupled ocean: the window summed {acc_s:g} s for a {self.window_s:g} s step")
        mean = {k: s.owned[PREFIX + k] / acc_s for k in ("acc_q_sw", "acc_q_ns", "acc_taux", "acc_tauy", "acc_fw",
                                                          "acc_ice")}
        # heat and water: the ocean takes all hex handed over on its own cells (the coastline difference
        # spread evenly over the wet ocean); stress and ice cover: the plain overlap mean
        on_ocean = {k: self.ex_atm.to_ocean(v, spread=k in SPREAD) for k, v in mean.items()}
        fc_atm = {"q_sw": on_ocean["acc_q_sw"], "q_ns": on_ocean["acc_q_ns"], "taux": on_ocean["acc_taux"],
                  "tauy": on_ocean["acc_tauy"], "fw": on_ocean["acc_fw"],
                  "ice": cp.clip(on_ocean["acc_ice"], 0.0, 1.0),
                  "time_s": float(self.couplings + 0.5) * self.window_s}
        heat_atm = s.owned[PREFIX + "acc_q_sw"] + s.owned[PREFIX + "acc_q_ns"]
        water_atm = s.owned[PREFIX + "acc_fw"]
        fc = {k: self._to_ocean_card(v) for k, v in fc_atm.items()}
        with cp.cuda.Device(self.ocean_device):
            books0 = cp.asnumpy(self.ocean.state["books"])
        diag = self.ocean.step(fc)
        t_end = float(self.couplings + 1) * self.window_s
        extreme = self.ocean.check(t_end)
        with cp.cuda.Device(self.ocean_device):
            books1 = cp.asnumpy(self.ocean.state["books"])
        book = X.coupling_books(self.ex_atm, heat_atm_j_m2=heat_atm, water_atm_kg_m2=water_atm, fc=fc_atm,
                                window_s=acc_s, ocean_books_before=books0, ocean_books_after=books1, own_area=True)
        book.update(time_s=t_end, window_s=acc_s, **extreme,
                    over_ice_heat_atm_j=self.ex_atm.integral_atm(s.owned[PREFIX + "acc_ice_heat"], own_area=True),
                    over_ice_water_atm_kg=self.ex_atm.integral_atm(s.owned[PREFIX + "acc_ice_water"], own_area=True),
                    ocean_step_s=self.ocean.seconds)
        book.update(coastline_terms(book, self.ex_atm.integral_atm(heat_atm), self.ex_atm.integral_atm(water_atm)))
        self.books.append(book)
        line = (f"coupled ocean window {self.couplings + 1} (t={t_end:.0f} s): heat atm {book['heat_atm_j']:.6e} J "
                f"ocean {book['heat_ocean_j']:.6e} J rel {book['heat_rel']:.2e}; water atm {book['water_atm_kg']:.6e} kg "
                f"ocean {book['water_ocean_kg']:.6e} kg rel {book['water_rel']:.2e}; ocean surface heat in its own "
                f"books rel {book.get('ocean_surface_vs_atm_rel', float('nan')):.2e}; frazil "
                f"{book.get('ocean_frazil_j', 0.0):.3e} J; SST {book['sst_min_c']:.2f}..{book['sst_max_c']:.2f} C; "
                f"coastline spread (hex's own areas against the overlap) heat {book['coastline_heat_rel']:+.2e} "
                f"water {book['coastline_water_rel']:+.2e}")
        _log(line)
        path = self.run_options.get("books")
        if path:
            # a run resumed from a checkpoint never passed the start's own write: its folder may not exist yet
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            with open(path, "a", encoding="utf-8") as stream:
                stream.write(json.dumps(book, sort_keys=True) + "\n")
        for key in ("heat_rel", "water_rel"):
            if not book[key] <= X.BOOKS_REL_TOL:
                raise FloatingPointError(f"coupled ocean books did not close: {key} = {book[key]:.3e} "
                                         f"(allowed {X.BOOKS_REL_TOL:g}) in the window ending at {t_end:.0f} s")
        self._sst_from_ocean()
        self._write_out(t_end, fc_atm)
        for name in ACCUMULATORS:
            s.owned[PREFIX + name][...] = 0.0
        s.owned[PREFIX + "acc_seconds"][...] = 0.0
        self.acc_s = 0.0
        self.couplings += 1
        self.stepped_in_transaction = True
        self.publish(convert=True)
        self.ocean_seconds += time.perf_counter() - t0
        del diag

    def _write_out(self, t_end: float, fc_atm: dict) -> None:
        """With an ``out`` folder: the window's forcing on the ocean grid every 6 h of model time
        (``flux-<valid>.npz``) and the ocean's state once a day (``state-<valid>.npz``: theta, the
        top level's u and v, eta, hbl, float32), each written whole then renamed into place."""
        import cupy as cp
        from datetime import timedelta

        out = self.run_options.get("out")
        if not out:
            return
        os.makedirs(out, exist_ok=True)
        valid = (self.service.start + timedelta(seconds=float(t_end))).strftime("%Y-%m-%dT%H:%MZ")
        stamp = valid.replace(":", "")

        def save(name, arrays):
            final = os.path.join(out, f"{name}-{stamp}.npz")
            tmp = final + ".part.npz"
            np.savez(tmp, **arrays, meta_json=np.asarray(json.dumps(
                {"valid_utc": valid, "time_s": float(t_end), "window_s": self.window_s,
                 "ocean": self.ocean.identity()}, sort_keys=True)))
            os.replace(tmp, final)

        if fc_atm and abs(math.remainder(t_end, FLUX_EVERY_S)) < 1e-6:
            save("flux", {k: cp.asnumpy(v).astype(np.float32) for k, v in fc_atm.items() if hasattr(v, "shape")})
        if abs(math.remainder(t_end, STATE_EVERY_S)) < 1e-6:
            with cp.cuda.Device(self.ocean_device):
                st = self.ocean.state
                save("state", {k: cp.asnumpy(st[k]).astype(np.float32) for k in ("theta", "u", "v", "eta", "hbl")})

    # -- back to the atmosphere ------------------------------------------------------------------
    def publish(self, *, convert):
        """The ocean's top level as SST and skin on the owned cells (open sea: the skin too)."""
        import cupy as cp

        s = self.service
        f = s.backend._seam._driver.fields
        sst = s.owned[PREFIX + "sst_atm"]
        owned = self.owned
        for key in ("sst", "sstsk"):
            s.owned[key][...] = cp.where(owned, sst, s.owned[key]).astype(s.owned[key].dtype)
        if convert:
            s.convert_surface()
        ice = f["xice"].reshape(-1) >= np.float32(self.threshold)
        tsk = f["tsk"].reshape(-1)
        tsk[...] = cp.where(owned & ~ice, sst, tsk).astype(tsk.dtype)
        s.refresh_classification()

    def array(self, key):
        return self.service.owned[PREFIX + key]

    def history(self) -> dict:
        return {"ocean_initial_sst": self.service.owned[PREFIX + "initial_sst"].copy()}

    def commit(self):
        self.stepped_in_transaction = False

    def rollback(self):
        if self.stepped_in_transaction:
            # THE BREAKAGE THIS PREVENTS: the ocean state is not in the per-step device snapshot (it is
            # gigabytes); replaying a step that ran a coupling would step the ocean twice.
            raise CoupledOceanRefusal("coupled ocean: a step that ran a coupling window was rolled back; the ocean "
                                      "state is not in the step snapshot, so the run stops here")

    # -- restart ---------------------------------------------------------------------------------
    def restart_arrays(self) -> dict:
        import cupy as cp

        with cp.cuda.Device(self.ocean_device):
            return {k: cp.asnumpy(v) for k, v in self.ocean.flat_state().items()}

    def restore_arrays(self, arrays: dict, saved: dict | None = None) -> None:
        self.ocean.restore(arrays)
        if saved:
            self.couplings = int(saved.get("couplings", 0))

    def receipt(self) -> dict:
        w = self.weights
        return dict(
            mode=MODE, experimental=True, options=dict(self.options),
            run_options={k: self.run_options.get(k) for k in OPTION_KEYS},
            steps=self.steps, couplings=self.couplings, ocean=self.ocean.identity(),
            exchange={**w.stats, "atmosphere": "mpas_voronoi"}, coastline=dict(self.coastline),
            sst_match=self.sst_match,
            ocean_seconds=self.ocean_seconds, setup_seconds=self.setup_seconds,
            ocean_device=self.ocean_device, atmosphere_device=self.atm_device,
            books_last=self.books[-1] if self.books else None,
            books_worst={k: max((b[k] for b in self.books), default=None) for k in ("heat_rel", "water_rel")},
            sea_ice="hex's own (MPAS Noah sea-ice energy balance on the analysis cover, held); the ocean takes "
                    "the leads' fluxes under ice; coupled multi-category ice is not offered",
            scope="experimental: hex on its MPAS mesh coupled every window to gpuwm-global's dynamic ocean; "
                  "runoff not handed over; restoring off in the ocean",
        )


def _log(text: str) -> None:
    print(f"gpuwm-hex: {text}", file=sys.stderr, flush=True)


# -- the front door (Python) -------------------------------------------------------------------
def forecast(forecast_args: Sequence[str], *, ocean_grid, ocean_init, coupling_seconds: float = 900.0,
             ocean_device: int | None = None, sst_match: bool = False, books=None) -> int:
    """Run ``gpuwm-hex forecast FORECAST_ARGS`` coupled to the dynamic ocean.

    ``forecast_args`` are the forecast door's own arguments (mesh, init, suite, hours, out ...);
    the run must be on the ArWen-physics route (``--physics-suite tempo_edmf``). Returns the
    door's exit code. The same as::

        gpuwm-hex forecast ... --ocean-mode coupled --coupled-ocean-grid GRID --coupled-ocean-init INIT
    """
    from .cli import main

    argv = ["forecast", *[str(a) for a in forecast_args], "--ocean-mode", MODE,
            "--coupled-ocean-grid", str(ocean_grid), "--coupled-ocean-init", str(ocean_init),
            "--coupled-ocean-seconds", f"{float(coupling_seconds):g}"]
    if ocean_device is not None:
        argv += ["--coupled-ocean-device", str(int(ocean_device))]
    if sst_match:
        argv += ["--coupled-ocean-sst-match"]
    if books is not None:
        argv += ["--coupled-ocean-books", str(books)]
    return int(main(argv) or 0)


__all__ = ["ACCUMULATORS", "CoupledOcean", "CoupledOceanRefusal", "ENV", "MAX_NEAREST_FED_SHARE", "MODE", "SPREAD",
           "coastline_terms", "coverage_refusal", "forecast", "options", "own_area_m2"]
