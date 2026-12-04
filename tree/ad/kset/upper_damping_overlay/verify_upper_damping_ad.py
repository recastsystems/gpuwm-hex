#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Numerical FD and <TL(dx), y> == <dx, AD(y)> verification for upper_cam_f32 and upper_rayleigh_f32.

Runs in CPU float32/float64 mirror mode by default, and with --gpu loads the compiled .fatbin
binaries directly via CUDA Driver API (CuPy) to verify the real GPU kernels!
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np


def _cam_floor_f32(nl: int, levels: int, length: float, coefficient: float) -> np.ndarray:
    k = np.arange(nl, dtype=np.int32)
    base = np.float32(np.float32(np.float32(np.float32(4.0) * np.float32(2.0833)) * np.float32(length)) * np.float32(coefficient))
    frac = np.float32(1.0) - np.float32(nl - 1 - k) / np.float32(levels)
    return (base * frac).astype(np.float32)


def cam_forward_cpu(values: np.ndarray, solved: int, levels: int, length: float, coefficient: float) -> np.ndarray:
    nl, nc = values.shape
    out = values.astype(np.float32, copy=True)
    fl = _cam_floor_f32(nl, levels, length, coefficient)
    sl = slice(nl - levels, nl)
    sub = out[sl, :solved]
    f = fl[sl, None]
    out[sl, :solved] = np.where(sub >= f, sub, f)
    return out


def cam_tl_ad_cpu(pre_values: np.ndarray, d_or_b: np.ndarray, solved: int, levels: int, length: float, coefficient: float) -> np.ndarray:
    nl, nc = pre_values.shape
    out = d_or_b.astype(np.float32, copy=True)
    fl = _cam_floor_f32(nl, levels, length, coefficient)
    sl = slice(nl - levels, nl)
    mask = pre_values[sl, :solved] >= fl[sl, None]
    out[sl, :solved] = np.where(mask, out[sl, :solved], np.float32(0.0))
    return out


def _rayleigh_coeff_f64(nl: int, levels: int, days: float) -> np.ndarray:
    k = np.arange(nl, dtype=np.int32)
    inv = np.float32(1.0) / np.float32(np.float32(levels) * np.float32(np.float32(days) * np.float32(86400.0)))
    c = (np.float32(k - (nl - levels) + 1) * inv).astype(np.float32)
    return c.astype(np.float64)


def rayleigh_forward_cpu(tendency: np.ndarray, rho: np.ndarray, vel: np.ndarray, solved: int, levels: int, days: float) -> np.ndarray:
    nl, ne = tendency.shape
    out = tendency.astype(np.float32, copy=True)
    c = _rayleigh_coeff_f64(nl, levels, days).astype(np.float32)
    sl = slice(nl - levels, nl)
    out[sl, :solved] = (out[sl, :solved] - (rho[sl, :solved] * vel[sl, :solved]) * c[sl, None]).astype(np.float32)
    return out


def rayleigh_tl_cpu(rho: np.ndarray, vel: np.ndarray, d_tend: np.ndarray, d_rho: np.ndarray, d_vel: np.ndarray,
                    solved: int, levels: int, days: float) -> np.ndarray:
    nl, ne = rho.shape
    out = d_tend.astype(np.float64, copy=True)
    c = _rayleigh_coeff_f64(nl, levels, days)
    sl = slice(nl - levels, nl)
    out[sl, :solved] -= c[sl, None] * (rho[sl, :solved].astype(np.float64) * d_vel[sl, :solved].astype(np.float64)
                                       + vel[sl, :solved].astype(np.float64) * d_rho[sl, :solved].astype(np.float64))
    return out.astype(np.float32)


def rayleigh_ad_cpu(rho: np.ndarray, vel: np.ndarray, b_tend: np.ndarray, b_rho: np.ndarray, b_vel: np.ndarray,
                    solved: int, levels: int, days: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    nl, ne = rho.shape
    bt = b_tend.astype(np.float32, copy=True)
    br = b_rho.astype(np.float64, copy=True)
    bv = b_vel.astype(np.float64, copy=True)
    c = _rayleigh_coeff_f64(nl, levels, days)
    sl = slice(nl - levels, nl)
    tb = bt[sl, :solved].astype(np.float64)
    br[sl, :solved] -= c[sl, None] * vel[sl, :solved].astype(np.float64) * tb
    bv[sl, :solved] -= c[sl, None] * rho[sl, :solved].astype(np.float64) * tb
    return bt, br.astype(np.float32), bv.astype(np.float32)


def verify_cpu(seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    nl, nc, solved, levels = 12, 37, 31, 4
    length, coef = 30000.0, 2.0
    fl = _cam_floor_f32(nl, levels, length, coef)

    vals = (fl[:, None] + rng.uniform(-5e4, 5e4, size=(nl, nc))).astype(np.float32)
    near = np.abs(vals - fl[:, None]) < 4000.0
    vals[near] += 8000.0
    dx = rng.standard_normal((nl, nc)).astype(np.float32)
    y = rng.standard_normal((nl, nc)).astype(np.float32)

    tl = cam_tl_ad_cpu(vals, dx, solved, levels, length, coef)
    ad = cam_tl_ad_cpu(vals, y, solved, levels, length, coef)
    lhs = float(np.sum(tl.astype(np.float64) * y.astype(np.float64)))
    rhs = float(np.sum(dx.astype(np.float64) * ad.astype(np.float64)))
    cam_dot_rel = abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-30)

    eps = np.float32(512.0)
    fp = cam_forward_cpu(vals + eps * dx, solved, levels, length, coef)
    fm = cam_forward_cpu(vals - eps * dx, solved, levels, length, coef)
    fd = (fp.astype(np.float64) - fm.astype(np.float64)) / (2.0 * float(eps))
    cam_fd_rel = float(np.linalg.norm(fd - tl.astype(np.float64)) / max(np.linalg.norm(tl.astype(np.float64)), 1e-30))

    tie_vals = vals.copy()
    tie_vals[nl - 1, 0] = fl[nl - 1]
    tie_tl = cam_tl_ad_cpu(tie_vals, dx, solved, levels, length, coef)
    assert tie_tl[nl - 1, 0] == dx[nl - 1, 0], "Exact tie must keep tangent"

    ne, solved_e, levels_r, days = 43, 35, 6, 5.0
    tend = rng.standard_normal((nl, ne)).astype(np.float32)
    rho = (1.0 + 0.1 * rng.standard_normal((nl, ne))).astype(np.float32)
    vel = (10.0 * rng.standard_normal((nl, ne))).astype(np.float32)
    d_t = rng.standard_normal((nl, ne)).astype(np.float32)
    d_r = rng.standard_normal((nl, ne)).astype(np.float32)
    d_v = rng.standard_normal((nl, ne)).astype(np.float32)
    b_t = rng.standard_normal((nl, ne)).astype(np.float32)
    b_r0 = rng.standard_normal((nl, ne)).astype(np.float32)
    b_v0 = rng.standard_normal((nl, ne)).astype(np.float32)

    tl_t = rayleigh_tl_cpu(rho, vel, d_t, d_r, d_v, solved_e, levels_r, days)
    bt_out, br_out, bv_out = rayleigh_ad_cpu(rho, vel, b_t, b_r0, b_v0, solved_e, levels_r, days)
    d_br = br_out.astype(np.float64) - b_r0.astype(np.float64)
    d_bv = bv_out.astype(np.float64) - b_v0.astype(np.float64)
    r_lhs = float(np.sum(tl_t.astype(np.float64) * b_t.astype(np.float64)))
    r_rhs = float(
        np.sum(d_t.astype(np.float64) * bt_out.astype(np.float64))
        + np.sum(d_r.astype(np.float64) * d_br)
        + np.sum(d_v.astype(np.float64) * d_bv)
    )
    ray_dot_rel = abs(r_lhs - r_rhs) / max(abs(r_lhs), abs(r_rhs), 1e-30)

    eps_r = 1e-2
    c64 = _rayleigh_coeff_f64(nl, levels_r, days)
    sl_r = slice(nl - levels_r, nl)

    def _f64(t_, r_, v_):
        o = t_.astype(np.float64, copy=True)
        o[sl_r, :solved_e] -= r_[sl_r, :solved_e].astype(np.float64) * v_[sl_r, :solved_e].astype(np.float64) * c64[sl_r, None]
        return o

    r_fd = (_f64(tend + eps_r * d_t, rho + eps_r * d_r, vel + eps_r * d_v)
            - _f64(tend - eps_r * d_t, rho - eps_r * d_r, vel - eps_r * d_v)) / (2.0 * eps_r)
    ray_fd_rel = float(np.linalg.norm(r_fd - tl_t.astype(np.float64)) / max(np.linalg.norm(tl_t.astype(np.float64)), 1e-30))

    return {
        "mode": "cpu",
        "upper_cam_f32": {"dot_rel": cam_dot_rel, "fd_rel": cam_fd_rel, "pass": cam_dot_rel < 1e-6 and cam_fd_rel < 1e-4},
        "upper_rayleigh_f32": {"dot_rel": ray_dot_rel, "fd_rel": ray_fd_rel, "pass": ray_dot_rel < 1e-6 and ray_fd_rel < 1e-5},
    }


def verify_gpu(overlay_dir: Path, seed: int = 0) -> dict:
    import cupy as cp
    from hexcore.cuda_upper_damping_v841 import apply_cam_floor_cuda, apply_rayleigh_u_cuda
    from hexcore.cuda_backend import KernelCache

    rng = np.random.default_rng(seed)
    cache = KernelCache()
    cam_mod = cp.RawModule(path=str(overlay_dir / "cubins" / "upper_cam_f32.fatbin"))
    ray_mod = cp.RawModule(path=str(overlay_dir / "cubins" / "upper_rayleigh_f32.fatbin"))
    cam_tl = cam_mod.get_function("upper_cam_f32__tl")
    cam_ad = cam_mod.get_function("upper_cam_f32__ad")
    ray_tl = ray_mod.get_function("upper_rayleigh_f32__tl")
    ray_ad = ray_mod.get_function("upper_rayleigh_f32__ad")

    nl, nc, solved, levels = 59, 512, 480, 8
    length, coef = 30000.0, 2.0
    fl = _cam_floor_f32(nl, levels, length, coef)
    vals = (fl[:, None] + rng.uniform(-5e4, 5e4, size=(nl, nc))).astype(np.float32)
    near = np.abs(vals - fl[:, None]) < 4000.0
    vals[near] += 8000.0
    dx = rng.standard_normal((nl, nc)).astype(np.float32)
    y = rng.standard_normal((nl, nc)).astype(np.float32)

    g_vals = cp.asarray(vals)
    g_dx = cp.asarray(dx)
    g_y = cp.asarray(y)
    grid_c = ((nl * nc + 127) // 128,)
    cam_tl(grid_c, (128,), (np.int32(nl), np.int32(nc), np.int32(solved), np.int32(levels),
                            np.float32(length), np.float32(coef), g_vals, g_dx))
    cam_ad(grid_c, (128,), (np.int32(nl), np.int32(nc), np.int32(solved), np.int32(levels),
                            np.float32(length), np.float32(coef), g_vals, g_y))
    tl_h, ad_h = cp.asnumpy(g_dx), cp.asnumpy(g_y)
    lhs = float(np.sum(tl_h.astype(np.float64) * y.astype(np.float64)))
    rhs = float(np.sum(dx.astype(np.float64) * ad_h.astype(np.float64)))
    cam_dot_rel = abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-30)

    eps = np.float32(512.0)
    gp = apply_cam_floor_cuda(cp.asarray(vals + eps * dx), length=length, coefficient=coef, levels=levels, solved=solved, cache=cache)
    gm = apply_cam_floor_cuda(cp.asarray(vals - eps * dx), length=length, coefficient=coef, levels=levels, solved=solved, cache=cache)
    fd = (cp.asnumpy(gp).astype(np.float64) - cp.asnumpy(gm).astype(np.float64)) / (2.0 * float(eps))
    cam_fd_rel = float(np.linalg.norm(fd - tl_h.astype(np.float64)) / max(np.linalg.norm(tl_h.astype(np.float64)), 1e-30))

    ne, solved_e, levels_r, days = 768, 700, 6, 5.0
    tend = rng.standard_normal((nl, ne)).astype(np.float32)
    rho = (1.0 + 0.1 * rng.standard_normal((nl, ne))).astype(np.float32)
    vel = (10.0 * rng.standard_normal((nl, ne))).astype(np.float32)
    d_t = rng.standard_normal((nl, ne)).astype(np.float32)
    d_r = rng.standard_normal((nl, ne)).astype(np.float32)
    d_v = rng.standard_normal((nl, ne)).astype(np.float32)
    b_t = rng.standard_normal((nl, ne)).astype(np.float32)
    b_r0 = rng.standard_normal((nl, ne)).astype(np.float32)
    b_v0 = rng.standard_normal((nl, ne)).astype(np.float32)

    g_tend, g_rho, g_vel = cp.asarray(tend), cp.asarray(rho), cp.asarray(vel)
    g_dt, g_dr, g_dv = cp.asarray(d_t), cp.asarray(d_r), cp.asarray(d_v)
    g_bt, g_br, g_bv = cp.asarray(b_t), cp.asarray(b_r0), cp.asarray(b_v0)
    grid_e = ((nl * ne + 127) // 128,)
    ray_tl(grid_e, (128,), (np.int32(nl), np.int32(ne), np.int32(solved_e), np.int32(levels_r),
                            np.float32(days), g_tend, g_rho, g_vel, g_dt, g_dr, g_dv))
    ray_ad(grid_e, (128,), (np.int32(nl), np.int32(ne), np.int32(solved_e), np.int32(levels_r),
                            np.float32(days), g_tend, g_rho, g_vel, g_bt, g_br, g_bv))
    tl_t_h = cp.asnumpy(g_dt)
    bt_h, br_h, bv_h = cp.asnumpy(g_bt), cp.asnumpy(g_br), cp.asnumpy(g_bv)
    r_lhs = float(np.sum(tl_t_h.astype(np.float64) * b_t.astype(np.float64)))
    r_rhs = float(
        np.sum(d_t.astype(np.float64) * bt_h.astype(np.float64))
        + np.sum(d_r.astype(np.float64) * (br_h.astype(np.float64) - b_r0.astype(np.float64)))
        + np.sum(d_v.astype(np.float64) * (bv_h.astype(np.float64) - b_v0.astype(np.float64)))
    )
    ray_dot_rel = abs(r_lhs - r_rhs) / max(abs(r_lhs), abs(r_rhs), 1e-30)

    eps_r = np.float32(1e-2)
    rp = apply_rayleigh_u_cuda(cp.asarray(tend + eps_r * d_t), cp.asarray(rho + eps_r * d_r),
                               cp.asarray(vel + eps_r * d_v), levels=levels_r, days=days, solved=solved_e, cache=cache)
    rm = apply_rayleigh_u_cuda(cp.asarray(tend - eps_r * d_t), cp.asarray(rho - eps_r * d_r),
                               cp.asarray(vel - eps_r * d_v), levels=levels_r, days=days, solved=solved_e, cache=cache)
    r_fd = (cp.asnumpy(rp).astype(np.float64) - cp.asnumpy(rm).astype(np.float64)) / (2.0 * float(eps_r))
    ray_fd_rel = float(np.linalg.norm(r_fd - tl_t_h.astype(np.float64)) / max(np.linalg.norm(tl_t_h.astype(np.float64)), 1e-30))

    return {
        "mode": "gpu",
        "upper_cam_f32": {"dot_rel": cam_dot_rel, "fd_rel": cam_fd_rel, "pass": cam_dot_rel < 1e-5 and cam_fd_rel < 1e-4},
        "upper_rayleigh_f32": {"dot_rel": ray_dot_rel, "fd_rel": ray_fd_rel, "pass": ray_dot_rel < 1e-5 and ray_fd_rel < 1e-3},
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gpu", action="store_true", help="Run real GPU fatbin verification via CuPy")
    ap.add_argument("--overlay", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    res = verify_gpu(Path(args.overlay), seed=args.seed) if args.gpu else verify_cpu(seed=args.seed)
    print(json.dumps(res, indent=2))
    ok = res["upper_cam_f32"]["pass"] and res["upper_rayleigh_f32"]["pass"]
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
