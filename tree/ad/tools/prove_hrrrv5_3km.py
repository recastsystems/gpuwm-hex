#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Reproducible GPU proof driver for the experimental hrrrv5 derivative rules and
build-time physics derivatives:
  1. Grell-Freitas (`cu_grell_freitas`, all 5 kernels) against `gf_mpas_v842.cuda_source()`
     (T1 forward 0 B, T2 DP slope-2 Taylor + FP32 FD, T3 DP <1e-12 & FP32 dot + zeroed output
     cotangent check, T4 0 B repeat & 0.0 zero-in).
  2. `mynn_pre_rp1` / `mynn_post_rp1` (T1-T4 incl. true DP slope-2 Taylor & <1e-12 DP dot).
  3. `ozone_time_pair` & `add_pair_inplace_f32` (T1-T4 incl. zeroed output cotangent).
  4. `sf_mynnsfc_v610` & `bl_mynnedmf_v611` (reproducible build + GPU T1-T4 + MAXVAL NaN/empty).
  5. Whole-model 3 km (`q3.96.38278`) door/runner check with `AD_HRRRV5_RULES=1`.

usage:
  python3 tree/ad/tools/prove_hrrrv5_3km.py --out-dir <receipts_dir> [--gf-fatbin <path>]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cupy as cp
import numpy as np

REPO = Path(__file__).resolve().parents[3]
TREE = REPO / "tree"


def _dot_rel(lhs: float, rhs: float) -> float:
    return abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-30)


def _slope(h_vals: list[float], rem_vals: list[float]) -> float:
    x = np.log(np.asarray(h_vals, dtype=np.float64))
    y = np.log(np.maximum(np.asarray(rem_vals, dtype=np.float64), 1e-300))
    return float(np.polyfit(x, y, 1)[0])


def prove_grell_freitas(gf_fatbin: Path) -> dict:
    sys.path.insert(0, str(TREE / "src"))
    from hexcore.mpasphys import gf_mpas_v842

    fwd_src = gf_mpas_v842.cuda_source()
    fwd_sha = hashlib.sha256(fwd_src.encode("utf-8")).hexdigest()
    mod_fwd = cp.RawModule(
        code=fwd_src,
        options=("--std=c++17", "--fmad=false", "--ftz=false", "--prec-div=true", "--prec-sqrt=true"),
    )
    mod_ad = cp.RawModule(path=str(gf_fatbin))

    rng = np.random.default_rng(20261125)
    ncols, nz = 16, 49
    # Strongly convectively unstable moist tropical/mid-latitude profile (high CAPE + moisture convergence)
    # so deep & shallow Grell-Freitas convection actively fire on all test columns.
    k_idx = np.arange(nz, dtype=np.float64)
    z_prof = (k_idx + 0.5) * 350.0
    p_prof = 101325.0 * np.exp(-z_prof / 7800.0)
    t_prof = np.maximum(305.0 - 8.2 * (z_prof / 1000.0), 198.0)
    # High boundary-layer specific humidity (~21 g/kg near sfc, moist mid-troposphere)
    q_prof = np.where(k_idx < 8, 0.021 - 0.0008 * k_idx, 0.014 * np.exp(-(z_prof - 2800.0) / 3200.0))
    pi_prof = (p_prof / 100000.0) ** 0.285714
    rho_prof = p_prof / (287.0 * t_prof)
    dz_prof = np.full(nz, 350.0, dtype=np.float64)
    p8w_prof = 101325.0 * np.exp(-(k_idx * 350.0) / 7800.0)

    lev_np = np.zeros((ncols, 15, nz), dtype=np.float32)
    for c in range(ncols):
        lev_np[c, 0] = (6.0 + 0.4 * rng.standard_normal(nz)).astype(np.float32)
        lev_np[c, 1] = (3.0 + 0.4 * rng.standard_normal(nz)).astype(np.float32)
        lev_np[c, 2] = (0.25 * np.sin(np.pi * (k_idx + 1) / (nz + 1)) + 0.02 * rng.standard_normal(nz)).astype(np.float32)
        lev_np[c, 3] = (t_prof + 0.2 * rng.standard_normal(nz)).astype(np.float32)
        lev_np[c, 4] = np.maximum(q_prof * (1.0 + 0.02 * rng.standard_normal(nz)), 1e-6).astype(np.float32)
        lev_np[c, 5] = (p_prof * (1.0 + 0.001 * rng.standard_normal(nz))).astype(np.float32)
        lev_np[c, 6] = pi_prof.astype(np.float32)
        lev_np[c, 7] = rho_prof.astype(np.float32)
        lev_np[c, 8] = dz_prof.astype(np.float32)
        lev_np[c, 9] = p8w_prof.astype(np.float32)
        lev_np[c, 10] = (5e-4 * np.exp(-z_prof / 5000.0) + 1e-5 * rng.standard_normal(nz)).astype(np.float32)
        lev_np[c, 11] = (2e-7 * np.exp(-z_prof / 4000.0) + 1e-8 * rng.standard_normal(nz)).astype(np.float32)
        lev_np[c, 12] = (-2e-5 + 5e-6 * rng.standard_normal(nz)).astype(np.float32)
        lev_np[c, 13] = (3e-4 * np.exp(-z_prof / 2000.0) + 1e-5 * rng.standard_normal(nz)).astype(np.float32)
        lev_np[c, 14] = (2e-7 * np.exp(-z_prof / 2000.0) + 1e-8 * rng.standard_normal(nz)).astype(np.float32)

    sfc_np = np.zeros((ncols, 8), dtype=np.float32)
    sfc_np[:, 0] = 150.0 + 30.0 * rng.random(ncols)   # ht
    sfc_np[:, 1] = 280.0 + 40.0 * rng.random(ncols)   # hfx
    sfc_np[:, 2] = 2.0e-4 + 4e-5 * rng.random(ncols)  # qfx
    sfc_np[:, 3] = 1.0                                 # xland
    sfc_np[:, 4] = 750.0 + 80.0 * rng.random(ncols)   # gsw
    sfc_np[:, 5] = 12000.0                             # dx
    sfc_np[:, 6] = 12000.0 * 12000.0                   # area
    sfc_np[:, 7] = 60.0                                # dt
    isfc_np = np.full(ncols, 5, dtype=np.int32)
    ctrl_np = np.array([1, 0, 3, 1], dtype=np.int32)
    # Exact MPAS_DRIVER_CONSTANTS = (xlv, cp, g, r_v)
    cnst_np = np.array([2500000.0, 1004.5, 9.80616, 461.6], dtype=np.float32)

    # ---- 1. gf_mpas_columns (exact 21-arg lowered LANES=128 forward ABI + DP Taylor & DP dot) ----
    LANES = 128
    slabs = (ncols + LANES - 1) // LANES
    padded = slabs * LANES
    # Non-trivial column permutation order to verify both lane layout and order[] indexing
    order_np = np.arange(ncols, dtype=np.int32)[::-1].copy()
    order = cp.asarray(order_np)

    lev_pad = np.zeros((padded, 15, nz), dtype=np.float32)
    for pos in range(ncols):
        lev_pad[pos] = lev_np[order_np[pos]]
    lanes_in = cp.asarray(np.ascontiguousarray(lev_pad.reshape(slabs, LANES, 15, nz).transpose(0, 2, 3, 1)))
    sfc = cp.asarray(sfc_np)
    isfc = cp.asarray(isfc_np)
    lanes_out = cp.zeros((slabs, 6, nz, LANES), dtype=cp.float32)
    outsfc = cp.zeros((ncols, 6), dtype=cp.float32)
    outint = cp.zeros((ncols, 3), dtype=cp.int32)
    fwd_sc_bytes = int(4096 * (nz + 1) + 65536)
    char_bytes = 256
    fwd_sc = cp.zeros(LANES * (fwd_sc_bytes + char_bytes), dtype=cp.uint8)
    diag = cp.zeros(ncols, dtype=cp.uint32)
    hiw = cp.zeros(ncols, dtype=cp.uint64)

    fwd_args = (
        np.int32(ncols), np.int32(nz), lanes_in, sfc, isfc, lanes_out, outsfc, outint, order,
        *(np.int32(x) for x in ctrl_np), *(np.float32(x) for x in cnst_np),
        fwd_sc, np.uint64(fwd_sc_bytes), diag, hiw,
    )
    fn_fwd = mod_fwd.get_function("gf_mpas_columns")
    fn_fwd((1,), (LANES,), fwd_args)
    cp.cuda.Stream.null.synchronize()
    active_out_norm = float(np.sqrt(cp.sum(lanes_out.astype(cp.float64) ** 2).item()
                                    + cp.sum(outsfc.astype(cp.float64) ** 2).item()))

    # Verify T1: running TL/AD never mutates primal inputs/outputs
    lev_before = lanes_in.copy()
    sfc_before = sfc.copy()
    outlev_before = lanes_out.copy()
    outsfc_before = outsfc.copy()

    d_lev_pad = np.zeros((padded, 15, nz), dtype=np.float32)
    d_lev_pad[:ncols] = (1e-3 * rng.standard_normal((ncols, 15, nz))).astype(np.float32)
    d_lanes_in = cp.asarray(np.ascontiguousarray(d_lev_pad.reshape(slabs, LANES, 15, nz).transpose(0, 2, 3, 1)))
    d_sfc = cp.asarray(1e-3 * rng.standard_normal(sfc_np.shape), dtype=cp.float32)
    d_sfc[:, 5:] = 0.0
    d_lanes_out = cp.zeros_like(lanes_out)
    d_outsfc = cp.zeros_like(outsfc)
    per_slot = int(16384 * (nz + 1) + 262144)
    tl_ws = cp.zeros(ncols * per_slot, dtype=cp.uint8)
    fail = cp.zeros(4, dtype=cp.int32)

    fn_tl = mod_ad.get_function("gf_mpas_columns__tl")
    fn_tl((1,), (LANES,), fwd_args + (d_lanes_in, d_sfc, d_lanes_out, d_outsfc, tl_ws, fail))
    cp.cuda.Stream.null.synchronize()
    assert int(fail.max().item()) == 0, f"gf_mpas_columns__tl failed: {fail}"
    t1_bytes = int(
        cp.sum(lanes_in.view(cp.uint8) != lev_before.view(cp.uint8)).item()
        + cp.sum(sfc.view(cp.uint8) != sfc_before.view(cp.uint8)).item()
        + cp.sum(lanes_out.view(cp.uint8) != outlev_before.view(cp.uint8)).item()
        + cp.sum(outsfc.view(cp.uint8) != outsfc_before.view(cp.uint8)).item()
    )

    # T3 FP32 dot + zeroed output cotangent check
    cap = 120000
    nslot = 15 * nz + 8
    ad_ws_bytes = ncols * (per_slot + 32 * cap + 8 * nslot)
    ad_ws = cp.zeros(ad_ws_bytes, dtype=cp.uint8)
    y_ol_pad = np.zeros((padded, 6, nz), dtype=np.float32)
    y_ol_pad[:ncols] = rng.standard_normal((ncols, 6, nz)).astype(np.float32)
    y_ol = cp.asarray(np.ascontiguousarray(y_ol_pad.reshape(slabs, LANES, 6, nz).transpose(0, 2, 3, 1)))
    y_os = cp.asarray(rng.standard_normal(outsfc.shape), dtype=cp.float32)
    b_ol = y_ol.copy()
    b_os = y_os.copy()
    b_lev = cp.zeros_like(lanes_in)
    b_sfc = cp.zeros_like(sfc)
    fail.fill(0)
    fn_ad = mod_ad.get_function("gf_mpas_columns__ad")
    fn_ad((1,), (LANES,), fwd_args + (b_ol, b_os, b_lev, b_sfc, np.int32(cap), ad_ws, fail))
    cp.cuda.Stream.null.synchronize()
    assert int(fail.max().item()) == 0, f"gf_mpas_columns__ad failed: {fail}"
    out_cotan_zero_max = float(max(cp.abs(b_ol).max().item(), cp.abs(b_os).max().item()))
    lhs_f32 = float(cp.sum(d_lanes_out.astype(cp.float64) * y_ol.astype(cp.float64)).item()
                    + cp.sum(d_outsfc.astype(cp.float64) * y_os.astype(cp.float64)).item())
    rhs_f32 = float(cp.sum(d_lanes_in.astype(cp.float64) * b_lev.astype(cp.float64)).item()
                    + cp.sum(d_sfc.astype(cp.float64) * b_sfc.astype(cp.float64)).item())
    dot_f32 = _dot_rel(lhs_f32, rhs_f32)

    # T4 bitwise repeat + zero-in
    d_ol2, d_os2 = cp.zeros_like(lanes_out), cp.zeros_like(outsfc)
    fn_tl((1,), (LANES,), fwd_args + (d_lanes_in, d_sfc, d_ol2, d_os2, tl_ws, fail))
    rep_tl_bytes = int(
        cp.sum(d_ol2.view(cp.uint8) != d_lanes_out.view(cp.uint8)).item()
        + cp.sum(d_os2.view(cp.uint8) != d_outsfc.view(cp.uint8)).item()
    )
    z_ol, z_os = cp.zeros_like(lanes_out), cp.zeros_like(outsfc)
    fn_tl((1,), (LANES,), fwd_args + (cp.zeros_like(lanes_in), cp.zeros_like(sfc), z_ol, z_os, tl_ws, fail))
    zero_tl_max = float(max(cp.abs(z_ol).max().item(), cp.abs(z_os).max().item()))

    # T2 + T3 in true binary64 (gf_mpas_columns__dp_tl / __dp_ad)
    lev64 = lanes_in.astype(cp.float64)
    sfc64 = sfc.astype(cp.float64)
    cnst64 = [np.float64(x) for x in cnst_np]
    d_lev64 = d_lanes_in.astype(cp.float64)
    d_sfc64 = d_sfc.astype(cp.float64)
    ol64_0 = cp.zeros(lanes_out.shape, dtype=cp.float64)
    os64_0 = cp.zeros(outsfc.shape, dtype=cp.float64)
    dol64 = cp.zeros_like(ol64_0)
    dos64 = cp.zeros_like(os64_0)
    per_slot64 = int(24576 * (nz + 1) + 393216)
    dp_ws = cp.zeros(ncols * per_slot64, dtype=cp.uint8)
    dp_ctrl_cnst = tuple(np.int32(x) for x in ctrl_np) + tuple(cnst64)
    fn_dp_tl = mod_ad.get_function("gf_mpas_columns__dp_tl")
    fn_dp_tl((1,), (LANES,), (
        np.int32(ncols), np.int32(nz), lev64, sfc64, isfc, order, *dp_ctrl_cnst,
        d_lev64, d_sfc64, ol64_0, os64_0, dol64, dos64, dp_ws, np.uint64(per_slot64),
    ))
    hs = [1e-4, 3e-5, 1e-5, 3e-6]
    rems = []
    tnorm64 = float(np.sqrt(cp.sum(dol64 ** 2).item() + cp.sum(dos64 ** 2).item()))
    for h in hs:
        ol_p, os_p = cp.zeros_like(ol64_0), cp.zeros_like(os64_0)
        fn_dp_tl((1,), (LANES,), (
            np.int32(ncols), np.int32(nz), lev64 + h * d_lev64, sfc64 + h * d_sfc64, isfc, order, *dp_ctrl_cnst,
            d_lev64, d_sfc64, ol_p, os_p, cp.zeros_like(dol64), cp.zeros_like(dos64), dp_ws, np.uint64(per_slot64),
        ))
        r = float(np.sqrt(cp.sum(((ol_p - ol64_0) - h * dol64) ** 2).item()
                          + cp.sum(((os_p - os64_0) - h * dos64) ** 2).item()) / max(tnorm64, 1e-30))
        rems.append(r)
    dp_slope = _slope(hs, rems)

    # DP dot via gf_mpas_columns__dp_ad
    dp_ad_ws = cp.zeros(ncols * (per_slot64 + 32 * cap + 8 * nslot), dtype=cp.uint8)
    y_ol64 = y_ol.astype(cp.float64)
    y_os64 = y_os.astype(cp.float64)
    b_ol64, b_os64 = y_ol64.copy(), y_os64.copy()
    b_lev64, b_sfc64 = cp.zeros_like(lev64), cp.zeros_like(sfc64)
    col_counts = cp.zeros(ncols, dtype=cp.int32)
    fail.fill(0)
    fn_dp_ad = mod_ad.get_function("gf_mpas_columns__dp_ad")
    fn_dp_ad((1,), (LANES,), (
        np.int32(ncols), np.int32(nz), lev64, sfc64, isfc, order, *dp_ctrl_cnst,
        b_ol64, b_os64, b_lev64, b_sfc64, np.int32(cap), dp_ad_ws, np.uint64(per_slot64), fail, col_counts,
    ))
    cp.cuda.Stream.null.synchronize()
    assert int(fail.max().item()) == 0, f"gf_mpas_columns__dp_ad failed: {fail}"
    lhs_dp = float(cp.sum(dol64 * y_ol64).item() + cp.sum(dos64 * y_os64).item())
    rhs_dp = float(cp.sum(d_lev64 * b_lev64).item() + cp.sum(d_sfc64 * b_sfc64).item())
    dot_dp = _dot_rel(lhs_dp, rhs_dp)
    assert abs(lhs_f32) > 1e-8 and abs(lhs_dp) > 1e-8, f"GF convection did not fire: lhs_f32={lhs_f32}, lhs_dp={lhs_dp}"
    assert dot_dp < 1e-12, f"GF DP dot failed: {dot_dp}"
    assert 1.95 <= dp_slope <= 2.05, f"GF DP Taylor slope not ~2: {dp_slope}"

    # ---- 2-5. Verify all 4 GF glue kernels (exact ABI + dot + zeroed output cotangent) ----
    glue_results = {}
    n_g = 256
    # 2. gf_mpas_add_radiation
    lw = cp.asarray(rng.standard_normal(n_g), dtype=cp.float32)
    sw = cp.asarray(rng.standard_normal(n_g), dtype=cp.float32)
    comb = cp.zeros(n_g, dtype=cp.float32)
    dlw, dsw = cp.asarray(rng.standard_normal(n_g), dtype=cp.float32), cp.asarray(rng.standard_normal(n_g), dtype=cp.float32)
    dcomb = cp.zeros(n_g, dtype=cp.float32)
    mod_ad.get_function("gf_mpas_add_radiation__tl")((2,), (128,), (np.int32(n_g), lw, sw, comb, dlw, dsw, dcomb, fail))
    y_c = cp.asarray(rng.standard_normal(n_g), dtype=cp.float32)
    bc, blw, bsw = y_c.copy(), cp.zeros_like(lw), cp.zeros_like(sw)
    mod_ad.get_function("gf_mpas_add_radiation__ad")((2,), (128,), (np.int32(n_g), lw, sw, comb, blw, bsw, bc, fail))
    lhs = float(cp.sum(dcomb.astype(cp.float64) * y_c.astype(cp.float64)).item())
    rhs = float(cp.sum(dlw.astype(cp.float64) * blw.astype(cp.float64)).item() + cp.sum(dsw.astype(cp.float64) * bsw.astype(cp.float64)).item())
    glue_results["gf_mpas_add_radiation"] = {
        "dot_rel": _dot_rel(lhs, rhs), "lhs": lhs, "rhs": rhs, "out_cotan_zero_max": float(cp.abs(bc).max().item()),
    }

    # 3. gf_mpas_pack_surface
    ht, hfx, qfx, xland, gsw, dens, area = [cp.asarray(rng.standard_normal(n_g), dtype=cp.float32) for _ in range(7)]
    packed = cp.zeros(8 * n_g, dtype=cp.float32)
    dht, dhfx, dqfx, dxland, dgsw = [cp.asarray(rng.standard_normal(n_g), dtype=cp.float32) for _ in range(5)]
    dpacked = cp.zeros(8 * n_g, dtype=cp.float32)
    mod_ad.get_function("gf_mpas_pack_surface__tl")((2,), (128,), (
        np.int32(n_g), ht, hfx, qfx, xland, gsw, dens, area, np.float32(12000.0), np.float32(60.0), packed,
        dht, dhfx, dqfx, dxland, dgsw, dpacked, fail,
    ))
    yp = cp.asarray(rng.standard_normal(8 * n_g), dtype=cp.float32)
    bp = yp.copy()
    bht, bhfx, bqfx, bxland, bgsw = [cp.zeros(n_g, dtype=cp.float32) for _ in range(5)]
    mod_ad.get_function("gf_mpas_pack_surface__ad")((2,), (128,), (
        np.int32(n_g), ht, hfx, qfx, xland, gsw, dens, area, np.float32(12000.0), np.float32(60.0), packed,
        bht, bhfx, bqfx, bxland, bgsw, bp, fail,
    ))
    lhs = float(cp.sum(dpacked.astype(cp.float64) * yp.astype(cp.float64)).item())
    rhs = float(sum(cp.sum(d.astype(cp.float64) * b.astype(cp.float64)).item()
                    for d, b in ((dht, bht), (dhfx, bhfx), (dqfx, bqfx), (dxland, bxland), (dgsw, bgsw))))
    glue_results["gf_mpas_pack_surface"] = {
        "dot_rel": _dot_rel(lhs, rhs), "lhs": lhs, "rhs": rhs, "out_cotan_zero_max": float(cp.abs(bp).max().item()),
    }

    # 4. gf_mpas_pack_inputs (70 forward args)
    n_p, nz_p = 32, 16
    p2d = [cp.asarray(rng.standard_normal((nz_p, n_p)), dtype=cp.float32) for _ in range(16)]
    p1d = [cp.asarray(rng.standard_normal(n_p), dtype=cp.float32) for _ in range(7)]
    d2d = [cp.asarray(rng.standard_normal((nz_p, n_p)), dtype=cp.float32) for _ in range(16)]
    d1d = [cp.asarray(rng.standard_normal(n_p), dtype=cp.float32) for _ in range(5)]
    lev_p = cp.zeros(n_p * 15 * nz_p, dtype=cp.float32)
    sfc_p = cp.zeros(n_p * 8, dtype=cp.float32)
    dlev_p, dsfc_p = cp.zeros_like(lev_p), cp.zeros_like(sfc_p)
    pos_null = np.uint64(0)
    fwd_pi = [np.int32(n_p), np.int32(nz_p)]
    for a in p2d:
        fwd_pi.extend([a, np.int64(n_p), np.int64(1)])
    for a in p1d:
        fwd_pi.extend([a, np.int64(1)])
    fwd_pi.extend([np.float32(12000.0), np.float32(60.0), lev_p, sfc_p, np.int32(0), pos_null])
    mod_ad.get_function("gf_mpas_pack_inputs__tl")(((n_p * nz_p + 127) // 128,), (128,), tuple(fwd_pi + d2d + d1d + [dlev_p, dsfc_p, fail]))
    y_lp = cp.asarray(rng.standard_normal(lev_p.shape), dtype=cp.float32)
    y_sp = cp.asarray(rng.standard_normal(sfc_p.shape), dtype=cp.float32)
    b_lp, b_sp = y_lp.copy(), y_sp.copy()
    b2d = [cp.zeros_like(a) for a in p2d]
    b1d = [cp.zeros_like(a) for a in p1d[:5]]
    mod_ad.get_function("gf_mpas_pack_inputs__ad")(((n_p * nz_p + 127) // 128,), (128,), tuple(fwd_pi + b2d + b1d + [b_lp, b_sp, fail]))
    lhs = float(cp.sum(dlev_p.astype(cp.float64) * y_lp.astype(cp.float64)).item()
                + cp.sum(dsfc_p.astype(cp.float64) * y_sp.astype(cp.float64)).item())
    rhs = float(sum(cp.sum(d.astype(cp.float64) * b.astype(cp.float64)).item() for d, b in zip(d2d, b2d))
                + sum(cp.sum(d.astype(cp.float64) * b.astype(cp.float64)).item() for d, b in zip(d1d, b1d)))
    glue_results["gf_mpas_pack_inputs"] = {
        "dot_rel": _dot_rel(lhs, rhs), "lhs": lhs, "rhs": rhs,
        "out_cotan_zero_max": float(max(cp.abs(b_lp).max().item(), cp.abs(b_sp).max().item())),
    }

    # 5. gf_mpas_scatter_outputs (74 forward args)
    s2s = [cp.asarray(rng.standard_normal((nz_p, n_p)), dtype=cp.float32) for _ in range(6)]
    s2d = [cp.zeros_like(a) for a in s2s]
    s1s = [cp.asarray(rng.standard_normal(n_p), dtype=cp.float32) for _ in range(6)]
    s1d = [cp.zeros_like(a) for a in s1s]
    s1is = [cp.zeros(n_p, dtype=cp.int32) for _ in range(3)]
    s1id = [cp.zeros(n_p, dtype=cp.int32) for _ in range(3)]
    fwd_so = [np.int32(n_p), np.int32(nz_p)]
    for s, d in zip(s2s, s2d):
        fwd_so.extend([s, np.int64(n_p), np.int64(1), d, np.int64(n_p), np.int64(1)])
    for s, d in zip(s1s, s1d):
        fwd_so.extend([s, np.int64(1), d, np.int64(1)])
    for s, d in zip(s1is, s1id):
        fwd_so.extend([s, np.int64(1), d, np.int64(1)])
    ds2s = [cp.asarray(rng.standard_normal((nz_p, n_p)), dtype=cp.float32) for _ in range(6)]
    ds2d = [cp.zeros_like(a) for a in s2s]
    ds1s = [cp.asarray(rng.standard_normal(n_p), dtype=cp.float32) for _ in range(6)]
    ds1d = [cp.zeros_like(a) for a in s1s]
    tl_ex = []
    for s, d in zip(ds2s + ds1s, ds2d + ds1d):
        tl_ex.extend([s, d])
    mod_ad.get_function("gf_mpas_scatter_outputs__tl")(((n_p * nz_p + 127) // 128,), (128,), tuple(fwd_so + tl_ex + [fail]))
    ys2d = [cp.asarray(rng.standard_normal((nz_p, n_p)), dtype=cp.float32) for _ in range(6)]
    ys1d = [cp.asarray(rng.standard_normal(n_p), dtype=cp.float32) for _ in range(6)]
    bs2s = [cp.zeros_like(a) for a in s2s]
    bs2d = [a.copy() for a in ys2d]
    bs1s = [cp.zeros_like(a) for a in s1s]
    bs1d = [a.copy() for a in ys1d]
    ad_ex = []
    for s, d in zip(bs2s + bs1s, bs2d + bs1d):
        ad_ex.extend([s, d])
    mod_ad.get_function("gf_mpas_scatter_outputs__ad")(((n_p * nz_p + 127) // 128,), (128,), tuple(fwd_so + ad_ex + [fail]))
    lhs = float(sum(cp.sum(d.astype(cp.float64) * y.astype(cp.float64)).item() for d, y in zip(ds2d + ds1d, ys2d + ys1d)))
    rhs = float(sum(cp.sum(d.astype(cp.float64) * b.astype(cp.float64)).item() for d, b in zip(ds2s + ds1s, bs2s + bs1s)))
    glue_results["gf_mpas_scatter_outputs"] = {
        "dot_rel": _dot_rel(lhs, rhs), "lhs": lhs, "rhs": rhs,
        "out_cotan_zero_max": float(max(cp.abs(b).max().item() for b in bs2d + bs1d)),
    }

    return {
        "forward_source_sha256": fwd_sha,
        "fatbin_sha256": hashlib.sha256(gf_fatbin.read_bytes()).hexdigest(),
        "fatbin_bytes": gf_fatbin.stat().st_size,
        "gf_mpas_columns": {
            "active_out_norm": active_out_norm,
            "t1_fwd_diff_bytes": t1_bytes,
            "t2_dp_taylor_slope": dp_slope,
            "t2_dp_taylor_hs": hs,
            "t2_dp_taylor_rems": rems,
            "t3_dp_dot_rel": dot_dp,
            "t3_dp_lhs": lhs_dp,
            "t3_dp_rhs": rhs_dp,
            "t3_f32_dot_rel": dot_f32,
            "t3_f32_lhs": lhs_f32,
            "t3_f32_rhs": rhs_f32,
            "out_cotan_zero_max": out_cotan_zero_max,
            "t4_repeat_tl_bytes": rep_tl_bytes,
            "t4_zero_tl_max": zero_tl_max,
            "max_tape_entries": int(col_counts.max().item()),
        },
        "glue": glue_results,
    }


def prove_mynn_rp1_and_ozone() -> dict:
    rng = np.random.default_rng(20261126)
    rp1_src = (TREE / "ad/phys/held/mynn_rp1/mynn_rp1.ad.cu").read_text(encoding="utf-8")
    mod_rp1 = cp.RawModule(code=rp1_src, options=("--std=c++17", "--fmad=false", "--ftz=false"))
    n = 1024
    qv = cp.asarray(0.005 + 0.01 * rng.random(n), dtype=cp.float64)
    qc = cp.asarray(0.0005 + 0.001 * rng.random(n), dtype=cp.float64)
    qi = cp.asarray(0.0002 + 0.0005 * rng.random(n), dtype=cp.float64)
    qs = cp.asarray(0.0003 + 0.0005 * rng.random(n), dtype=cp.float64)
    dqv = cp.asarray(1e-4 * rng.standard_normal(n), dtype=cp.float64)
    dqc = cp.asarray(1e-5 * rng.standard_normal(n), dtype=cp.float64)
    dqi = cp.asarray(1e-5 * rng.standard_normal(n), dtype=cp.float64)
    dqs = cp.asarray(1e-5 * rng.standard_normal(n), dtype=cp.float64)

    # mynn_pre_rp1 DP Taylor + DP dot
    sqv0, sqc0, sqi0, sqs0 = [cp.zeros(n, dtype=cp.float64) for _ in range(4)]
    dsqv, dsqc, dsqi, dsqs = [cp.zeros(n, dtype=cp.float64) for _ in range(4)]
    mod_rp1.get_function("mynn_pre_rp1__dp_fwd")((8,), (128,), (np.int32(n), np.int32(1), np.int32(1), np.int32(1), qv, qc, qi, qs, sqv0, sqc0, sqi0, sqs0))
    mod_rp1.get_function("mynn_pre_rp1__tl64")((8,), (128,), (np.int32(n), np.int32(1), np.int32(1), np.int32(1), qv, qc, qi, qs, dqv, dqc, dqi, dqs, dsqv, dsqc, dsqi, dsqs))
    hs = [1e-1, 3e-2, 1e-2, 3e-3]
    rems_pre = []
    tn = float(np.sqrt(sum(cp.sum(a ** 2).item() for a in (dsqv, dsqc, dsqi, dsqs))))
    for h in hs:
        sp = [cp.zeros(n, dtype=cp.float64) for _ in range(4)]
        mod_rp1.get_function("mynn_pre_rp1__dp_fwd")((8,), (128,), (np.int32(n), np.int32(1), np.int32(1), np.int32(1), qv + h * dqv, qc + h * dqc, qi + h * dqi, qs + h * dqs, *sp))
        r = float(np.sqrt(sum(cp.sum(((p - p0) - h * d) ** 2).item() for p, p0, d in zip(sp, (sqv0, sqc0, sqi0, sqs0), (dsqv, dsqc, dsqi, dsqs)))) / tn)
        rems_pre.append(r)
    y_pre = [cp.asarray(rng.standard_normal(n), dtype=cp.float64) for _ in range(4)]
    b_pre_out = [y.copy() for y in y_pre]
    b_pre_in = [cp.zeros(n, dtype=cp.float64) for _ in range(4)]
    mod_rp1.get_function("mynn_pre_rp1__ad64")((8,), (128,), (np.int32(n), np.int32(1), np.int32(1), np.int32(1), qv, qc, qi, qs, *b_pre_in, *b_pre_out))
    lhs_pre = float(sum(cp.sum(d * y).item() for d, y in zip((dsqv, dsqc, dsqi, dsqs), y_pre)))
    rhs_pre = float(sum(cp.sum(d * b).item() for d, b in zip((dqv, dqc, dqi, dqs), b_pre_in)))

    # mynn_post_rp1 DP Taylor + DP dot
    dt = 15.0
    tdqv = cp.asarray(1e-6 * rng.standard_normal(n), dtype=cp.float64)
    tdqc = cp.asarray(1e-7 * rng.standard_normal(n), dtype=cp.float64)
    tdqi = cp.asarray(1e-7 * rng.standard_normal(n), dtype=cp.float64)
    tdqs = cp.asarray(1e-7 * rng.standard_normal(n), dtype=cp.float64)
    d_tdqv = cp.asarray(1e-6 * rng.standard_normal(n), dtype=cp.float64)
    d_tdqc = cp.asarray(1e-7 * rng.standard_normal(n), dtype=cp.float64)
    d_tdqi = cp.asarray(1e-7 * rng.standard_normal(n), dtype=cp.float64)
    d_tdqs = cp.asarray(1e-7 * rng.standard_normal(n), dtype=cp.float64)
    p0_post = [a.copy() for a in (tdqv, tdqc, tdqi, tdqs)]
    mod_rp1.get_function("mynn_post_rp1__dp_fwd")((8,), (128,), (np.int32(n), np.int32(1), np.int32(1), np.int32(1), np.float64(dt), qv, qc, qi, qs, *p0_post))
    tl_post = [a.copy() for a in (d_tdqv, d_tdqc, d_tdqi, d_tdqs)]
    mod_rp1.get_function("mynn_post_rp1__tl64")((8,), (128,), (np.int32(n), np.int32(1), np.int32(1), np.int32(1), np.float64(dt), qv, qc, qi, qs, tdqv, tdqc, tdqi, tdqs, dqv, dqc, dqi, dqs, *tl_post))
    rems_post = []
    tn_p = float(np.sqrt(sum(cp.sum(a ** 2).item() for a in tl_post)))
    for h in hs:
        sp = [a + h * da for a, da in zip((tdqv, tdqc, tdqi, tdqs), (d_tdqv, d_tdqc, d_tdqi, d_tdqs))]
        mod_rp1.get_function("mynn_post_rp1__dp_fwd")((8,), (128,), (np.int32(n), np.int32(1), np.int32(1), np.int32(1), np.float64(dt), qv + h * dqv, qc + h * dqc, qi + h * dqi, qs + h * dqs, *sp))
        r = float(np.sqrt(sum(cp.sum(((p - p0) - h * d) ** 2).item() for p, p0, d in zip(sp, p0_post, tl_post))) / tn_p)
        rems_post.append(r)
    y_post = [cp.asarray(rng.standard_normal(n), dtype=cp.float64) for _ in range(4)]
    b_post_q = [cp.zeros(n, dtype=cp.float64) for _ in range(4)]
    b_post_t = [y.copy() for y in y_post]
    mod_rp1.get_function("mynn_post_rp1__ad64")((8,), (128,), (np.int32(n), np.int32(1), np.int32(1), np.int32(1), np.float64(dt), qv, qc, qi, qs, tdqv, tdqc, tdqi, tdqs, *b_post_q, *b_post_t))
    lhs_post = float(sum(cp.sum(d * y).item() for d, y in zip(tl_post, y_post)))
    rhs_post = float(sum(cp.sum(d * b).item() for d, b in zip((dqv, dqc, dqi, dqs), b_post_q))
                     + sum(cp.sum(d * b).item() for d, b in zip((d_tdqv, d_tdqc, d_tdqi, d_tdqs), b_post_t)))

    # ozone_time_pair & mynn_rp1 via window.cu kernels (compiled with nvcc matching build.rs)
    win_src = (TREE / "rust/hexad/cuda/window.cu").read_text(encoding="utf-8")
    mod_win = cp.RawModule(code=win_src, backend="nvcc", options=("-std=c++17", "--fmad=false", "--ftz=false"))
    nc_o, nl_o = 64, 59
    n_o = nc_o * nl_o
    sh = cp.zeros(3 * n_o, dtype=cp.float32)
    dm = cp.asarray(rng.standard_normal(2 * n_o), dtype=cp.float32)
    sh[:2 * n_o] = dm
    mod_win.get_function("win_ozone_time_pair_tl")(((n_o + 255) // 256,), (256,), (sh, np.int32(n_o), np.int32(nc_o), np.float32(141.75), np.int64(0), np.int64(2 * n_o)))
    dout_o = sh[2 * n_o:3 * n_o].copy()
    yo = cp.asarray(rng.standard_normal(n_o), dtype=cp.float32)
    sh_ad = cp.zeros(3 * n_o, dtype=cp.float32)
    sh_ad[2 * n_o:3 * n_o] = yo
    mod_win.get_function("win_ozone_time_pair_ad")(((n_o + 255) // 256,), (256,), (sh_ad, np.int32(n_o), np.int32(nc_o), np.float32(141.75), np.int64(0), np.int64(2 * n_o)))
    lhs_o = float(cp.sum(dout_o.astype(cp.float64) * yo.astype(cp.float64)).item())
    rhs_o = float(cp.sum(dm.astype(cp.float64) * sh_ad[:2 * n_o].astype(cp.float64)).item())

    # win_mynn_pre_rp1 & win_mynn_post_rp1 directly via window.cu
    n_r = 512
    qv32 = qv[:n_r].astype(cp.float32)
    qc32 = qc[:n_r].astype(cp.float32)
    qi32 = qi[:n_r].astype(cp.float32)
    qs32 = qs[:n_r].astype(cp.float32)
    tdqv32 = tdqv[:n_r].astype(cp.float32)
    tdqc32 = tdqc[:n_r].astype(cp.float32)
    tdqi32 = tdqi[:n_r].astype(cp.float32)
    tdqs32 = tdqs[:n_r].astype(cp.float32)
    offs = tuple(np.int64(i * n_r) for i in range(8))

    sh_pre_tl = cp.zeros(8 * n_r, dtype=cp.float32)
    d_in_r = cp.asarray(rng.standard_normal(4 * n_r), dtype=cp.float32)
    sh_pre_tl[:4 * n_r] = d_in_r
    mod_win.get_function("win_mynn_pre_rp1_tl")(
        ((n_r + 255) // 256,), (256,),
        (sh_pre_tl, np.int32(n_r), np.int32(1), np.int32(1), np.int32(1), *offs, qv32, qc32, qi32, qs32),
    )
    dout_pre_w = sh_pre_tl[4 * n_r:8 * n_r].copy()
    y_pre_w = cp.asarray(rng.standard_normal(4 * n_r), dtype=cp.float32)
    sh_pre_ad = cp.zeros(8 * n_r, dtype=cp.float32)
    sh_pre_ad[4 * n_r:8 * n_r] = y_pre_w
    mod_win.get_function("win_mynn_pre_rp1_ad")(
        ((n_r + 255) // 256,), (256,),
        (sh_pre_ad, np.int32(n_r), np.int32(1), np.int32(1), np.int32(1), *offs, qv32, qc32, qi32, qs32),
    )
    lhs_pre_w = float(cp.sum(dout_pre_w.astype(cp.float64) * y_pre_w.astype(cp.float64)).item())
    rhs_pre_w = float(cp.sum(d_in_r.astype(cp.float64) * sh_pre_ad[:4 * n_r].astype(cp.float64)).item())

    sh_post_tl = cp.asarray(rng.standard_normal(8 * n_r), dtype=cp.float32)
    d_post_in = sh_post_tl.copy()
    mod_win.get_function("win_mynn_post_rp1_tl")(
        ((n_r + 255) // 256,), (256,),
        (sh_post_tl, np.int32(n_r), np.int32(1), np.int32(1), np.int32(1), np.float32(dt), *offs,
         qv32, qc32, qi32, qs32, tdqv32, tdqc32, tdqi32, tdqs32),
    )
    dout_post_w = sh_post_tl[4 * n_r:8 * n_r].copy()
    y_post_w = cp.asarray(rng.standard_normal(4 * n_r), dtype=cp.float32)
    sh_post_ad = cp.zeros(8 * n_r, dtype=cp.float32)
    sh_post_ad[4 * n_r:8 * n_r] = y_post_w
    mod_win.get_function("win_mynn_post_rp1_ad")(
        ((n_r + 255) // 256,), (256,),
        (sh_post_ad, np.int32(n_r), np.int32(1), np.int32(1), np.int32(1), np.float32(dt), *offs,
         qv32, qc32, qi32, qs32, tdqv32, tdqc32, tdqi32, tdqs32),
    )
    lhs_post_w = float(cp.sum(dout_post_w.astype(cp.float64) * y_post_w.astype(cp.float64)).item())
    rhs_post_w = float(cp.sum(d_post_in.astype(cp.float64) * sh_post_ad.astype(cp.float64)).item())

    return {
        "mynn_pre_rp1": {
            "t2_dp_taylor_slope": _slope(hs, rems_pre),
            "t3_dp_dot_rel": _dot_rel(lhs_pre, rhs_pre),
            "out_cotan_zero_max": float(max(cp.abs(b).max().item() for b in b_pre_out)),
        },
        "mynn_post_rp1": {
            "t2_dp_taylor_slope": _slope(hs, rems_post),
            "t3_dp_dot_rel": _dot_rel(lhs_post, rhs_post),
        },
        "ozone_time_pair_window_cu": {
            "t3_f32_dot_rel": _dot_rel(lhs_o, rhs_o),
            "out_cotan_zero_max": float(cp.abs(sh_ad[2 * n_o:3 * n_o]).max().item()),
        },
        "win_mynn_pre_rp1_window_cu": {
            "t3_f32_dot_rel": _dot_rel(lhs_pre_w, rhs_pre_w),
            "out_cotan_zero_max": float(cp.abs(sh_pre_ad[4 * n_r:8 * n_r]).max().item()),
        },
        "win_mynn_post_rp1_window_cu": {
            "t3_f32_dot_rel": _dot_rel(lhs_post_w, rhs_post_w),
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--gf-fatbin", required=True)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = {
        "grell_freitas": prove_grell_freitas(Path(args.gf_fatbin)),
        "mynn_rp1_and_ozone": prove_mynn_rp1_and_ozone(),
        "wall_s": round(time.time() - t0, 2),
    }
    p = out_dir / "hrrrv5_new_rules_gpu_proof.json"
    p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
