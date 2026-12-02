#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate ad.entry/v1 launch_abi specs and kset rows for all 5 Grell-Freitas kernels
from gf_gen_meta.json (emitted by gen_gf.py).

Every spec carries a valid ad.entry/v1 launch_abi whose leading bindings match the exact
forward kernel argument list in tree/src/hexcore/mpasphys/gf_mpas_v842.py, zero macro-
expanded argument garbage, and exact forward_source_sha256 / upstream_pin_sha256 hashes.

usage: mkspec_gf.py <gf_gen_meta.json> <out_kset_dir> [tape_cap]
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

CU = "tree/ad/phys/grell_freitas/gen/gen_gf.py"
IMAGE = "gf_ad.fatbin"
LICENSE_NOTICE = (
    "Apache-2.0 (derivative wrapper); upstream MPAS-Model v8.4.2 "
    "physics_wrf/module_cu_gf.mpas.F under the WRF public-domain notice and "
    "MPAS-Model (LANS/UCAR) notice (see tree/NOTICE sections 1 and 3)."
)


def _scalar(name: str, dtype: str, reason: str = "launch scalar"):
    return {
        "name": name, "dtype": dtype, "pointer_depth": 0, "role": "const",
        "field_id": 0, "shape": "[]", "active": False, "inactive_reason": reason,
        "overwrite": "none", "alias_group": None, "weight": "none",
    }


def _ptr(name: str, dtype: str, shape: str, role: str, field_id: int, active: bool,
         overwrite: str = "none", reason: str | None = None):
    return {
        "name": name, "dtype": dtype, "pointer_depth": 1, "role": role,
        "field_id": field_id, "shape": shape, "active": active, "inactive_reason": reason,
        "overwrite": overwrite, "alias_group": None, "weight": "none",
    }


def _row_arg(a: dict) -> dict:
    dt_map = {"f32": "<f4", "i32": "<i4", "i64": "<i8", "u64": "<u8", "u32": "<u4", "u8": "|u1"}
    is_dev = a["pointer_depth"] > 0
    return {
        "name": a["name"],
        "kind": "device" if is_dev else "scalar",
        "dtype": dt_map[a["dtype"]],
        "shape": [],
        "strides_bytes": None,
        "pointer_depth": a["pointer_depth"],
        "value_hex": None,
    }


def _common_spec(meta: dict, kernel: str, args: list[dict], tl_args: list[dict], ad_args: list[dict],
                 tape_cap: int = 0) -> dict:
    return {
        "kernel": kernel,
        "engine": "hex",
        "file": "tree/src/hexcore/mpasphys/gf_mpas_v842.py (cuda_source)",
        "route": "generated: forward _SCHEME_SOURCE re-typed over GF_AF (TL) / GF_AR (taped reverse) by tree/ad/phys/grell_freitas/gen/gen_gf.py",
        "mode": "exact executed-branch linearisation along the recorded path",
        "forward_source_sha256": meta["forward_source_sha256"],
        "upstream_pin_sha256": meta["upstream_pin_sha256"],
        "license_notice": LICENSE_NOTICE,
        "precision": "partials and accumulations in binary64 from binary32 primal words, rounded once on store (+0.0)",
        "primal": "trajectory = pre-launch primal state; entries never write primal words",
        "tape": {"capacity": tape_cap, "entry_bytes": 24} if tape_cap else None,
        "args": args,
        "branches": [],
        "launch_abi": {
            "schema": "ad.entry/v1",
            "launch_order": {"tl": ["tl"], "ad": ["ad"]},
            "entries": {
                "tl": {"function": f"{kernel}__tl", "geometry": "forward", "args": tl_args},
                "ad": {"function": f"{kernel}__ad", "geometry": "forward", "args": ad_args},
            },
        },
    }


def build_all(meta: dict, out_dir: Path, tape_cap: int = 120000) -> list[dict]:
    specs_dir = out_dir / "specs"
    specs_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []

    def emit(kernel: str, args: list[dict], tl_args: list[dict], ad_args: list[dict], cap: int = 0):
        spec = _common_spec(meta, kernel, args, tl_args, ad_args, tape_cap=cap)
        (specs_dir / f"{kernel}.json").write_text(json.dumps(spec, indent=1) + "\n", encoding="utf-8", newline="\n")
        rows.append({
            "function": kernel,
            "class": "rowed",
            "gate_ready": True,
            "derivative": {
                "row": f"grell_freitas-{kernel}",
                "group": "cumulus/grell_freitas",
                "shared_image": IMAGE,
                "spec": {"path": f"specs/{kernel}.json"},
                "cuda": {"path": CU},
            },
            "arguments": [_row_arg(a) for a in args],
        })

    # 1. gf_mpas_columns (exact 21 forward args from gf_lanes.lower / gf_mpas_v842.cuda_source())
    c_args = [
        _scalar("ncols", "i32"),
        _scalar("nz", "i32"),
        _ptr("lev", "f32", "[((ncols+127)/128)*15*nz*128]", "in", 1, True),
        _ptr("surface", "f32", "[ncols*8]", "in", 2, True),
        _ptr("isurface", "i32", "[ncols]", "in", 0, False, reason="integer column kpbl"),
        _ptr("outlev", "f32", "[((ncols+127)/128)*6*nz*128]", "out", 3, True, overwrite="full"),
        _ptr("outsurface", "f32", "[ncols*6]", "out", 4, True, overwrite="full"),
        _ptr("outint", "i32", "[ncols*3]", "out", 0, False, reason="integer convection diagnostics"),
        _ptr("order", "i32", "[ncols]", "in", 0, False, reason="optional column permutation"),
        _scalar("c0", "i32", reason="itimestep control scalar"),
        _scalar("c1", "i32", reason="deep closure control scalar"),
        _scalar("c2", "i32", reason="shallow closure control scalar"),
        _scalar("c3", "i32", reason="ishallow control scalar"),
        _scalar("k0", "f32", reason="xlv physical constant"),
        _scalar("k1", "f32", reason="cp physical constant"),
        _scalar("k2", "f32", reason="g physical constant"),
        _scalar("k3", "f32", reason="r_v physical constant"),
        _ptr("scratch", "u8", "[1]", "inout", 0, False, reason="forward scratch buffer"),
        _scalar("scratch_bytes", "u64", reason="forward scratch capacity"),
        _ptr("diagnostics", "u32", "[ncols]", "out", 0, False, reason="forward diagnostics"),
        _ptr("highwater", "u64", "[ncols]", "out", 0, False, reason="forward highwater"),
    ]
    c_fwd = [{"bind": "scalar" if a["pointer_depth"] == 0 else "primal", "arg": a["name"]} for a in c_args]
    fail = lambda k, e: {"bind": "failure", "slots": 4, "source_ids": [f"{CU}:{k}__{e}:nonfinite", f"{CU}:{k}__{e}:tape-capacity"]}
    c_tl = c_fwd + [
        {"bind": "tangent", "field_id": 1, "io": "in", "arg": "lev"},
        {"bind": "tangent", "field_id": 2, "io": "in", "arg": "surface"},
        {"bind": "tangent", "field_id": 3, "io": "out", "arg": "outlev"},
        {"bind": "tangent", "field_id": 4, "io": "out", "arg": "outsurface"},
        {"bind": "workspace", "name": "gf_tl_ws", "bytes": "(16384*(nz+1)+262144)*(ncols)"},
        fail("gf_mpas_columns", "tl"),
    ]
    c_ad = c_fwd + [
        {"bind": "adjoint", "field_id": 3, "io": "inout", "arg": "outlev"},
        {"bind": "adjoint", "field_id": 4, "io": "inout", "arg": "outsurface"},
        {"bind": "adjoint", "field_id": 1, "io": "accumulate", "arg": "lev"},
        {"bind": "adjoint", "field_id": 2, "io": "accumulate", "arg": "surface"},
        {"bind": "scalar", "value": tape_cap, "dtype": "<i4", "name": "gf_cap"},
        {"bind": "workspace", "name": "gf_ad_ws",
         "bytes": f"(16384*(nz+1)+262144 + 32*{tape_cap} + 8*(15*nz+8))*(ncols)"},
        fail("gf_mpas_columns", "ad"),
    ]
    emit("gf_mpas_columns", c_args, c_tl, c_ad, cap=tape_cap)

    # 2. gf_mpas_add_radiation (4 forward args)
    r_args = [
        _scalar("n", "i32"),
        _ptr("lw", "f32", "[n]", "in", 1, True),
        _ptr("sw", "f32", "[n]", "in", 2, True),
        _ptr("combined", "f32", "[n]", "out", 3, True, overwrite="full"),
    ]
    r_fwd = [{"bind": "scalar" if a["pointer_depth"] == 0 else "primal", "arg": a["name"]} for a in r_args]
    emit(
        "gf_mpas_add_radiation", r_args,
        r_fwd + [
            {"bind": "tangent", "field_id": 1, "io": "in", "arg": "lw"},
            {"bind": "tangent", "field_id": 2, "io": "in", "arg": "sw"},
            {"bind": "tangent", "field_id": 3, "io": "out", "arg": "combined"},
            fail("gf_mpas_add_radiation", "tl"),
        ],
        r_fwd + [
            {"bind": "adjoint", "field_id": 1, "io": "accumulate", "arg": "lw"},
            {"bind": "adjoint", "field_id": 2, "io": "accumulate", "arg": "sw"},
            {"bind": "adjoint", "field_id": 3, "io": "inout", "arg": "combined"},
            fail("gf_mpas_add_radiation", "ad"),
        ],
    )

    # 3. gf_mpas_pack_surface (11 forward args)
    ps_args = [
        _scalar("n", "i32"),
        _ptr("ht", "f32", "[n]", "in", 1, True),
        _ptr("hfx", "f32", "[n]", "in", 2, True),
        _ptr("qfx", "f32", "[n]", "in", 3, True),
        _ptr("xland", "f32", "[n]", "in", 4, True),
        _ptr("gsw", "f32", "[n]", "in", 5, True),
        _ptr("density", "f32", "[n]", "in", 0, False, reason="fixed mesh density"),
        _ptr("area", "f32", "[n]", "in", 0, False, reason="fixed cell area"),
        _scalar("len_disp", "f32", reason="fixed mesh spacing"),
        _scalar("dt", "f32", reason="fixed time step"),
        _ptr("packed", "f32", "[8*n]", "out", 6, True, overwrite="full"),
    ]
    ps_fwd = [{"bind": "scalar" if a["pointer_depth"] == 0 else "primal", "arg": a["name"]} for a in ps_args]
    emit(
        "gf_mpas_pack_surface", ps_args,
        ps_fwd + [
            {"bind": "tangent", "field_id": i + 1, "io": "in", "arg": name}
            for i, name in enumerate(("ht", "hfx", "qfx", "xland", "gsw"))
        ] + [
            {"bind": "tangent", "field_id": 6, "io": "out", "arg": "packed"},
            fail("gf_mpas_pack_surface", "tl"),
        ],
        ps_fwd + [
            {"bind": "adjoint", "field_id": i + 1, "io": "accumulate", "arg": name}
            for i, name in enumerate(("ht", "hfx", "qfx", "xland", "gsw"))
        ] + [
            {"bind": "adjoint", "field_id": 6, "io": "inout", "arg": "packed"},
            fail("gf_mpas_pack_surface", "ad"),
        ],
    )

    # 4. gf_mpas_pack_inputs (70 exact expanded forward args)
    pi_args = [_scalar("n", "i32"), _scalar("nz", "i32")]
    fid = 1
    pi_active_in = []
    for a in meta["pack_2d"]:
        pi_args.append(_ptr(a, "f32", "[n*nz]", "in", fid, True))
        pi_active_in.append((a, fid))
        fid += 1
        pi_args.append(_scalar(f"{a}_k", "i64", reason="level element stride"))
        pi_args.append(_scalar(f"{a}_c", "i64", reason="column element stride"))
    for a in meta["pack_1d_active"]:
        pi_args.append(_ptr(a, "f32", "[n]", "in", fid, True))
        pi_active_in.append((a, fid))
        fid += 1
        pi_args.append(_scalar(f"{a}_c", "i64", reason="column element stride"))
    for a in meta["pack_1d_inactive"]:
        pi_args.append(_ptr(a, "f32", "[n]", "in", 0, False, reason="fixed mesh geometry"))
        pi_args.append(_scalar(f"{a}_c", "i64", reason="column element stride"))
    pi_args.extend([
        _scalar("len_disp", "f32", reason="fixed mesh spacing"),
        _scalar("dt", "f32", reason="fixed time step"),
        _ptr("levels", "f32", "[n*15*nz]", "out", fid, True, overwrite="full"),
        _ptr("surface", "f32", "[n*8]", "out", fid + 1, True, overwrite="full"),
        _scalar("lanes", "i32", reason="lane layout flag"),
        _ptr("position", "i32", "[n]", "in", 0, False, reason="column permutation"),
    ])
    lev_fid, sfc_fid = fid, fid + 1
    pi_fwd = [{"bind": "scalar" if a["pointer_depth"] == 0 else "primal", "arg": a["name"]} for a in pi_args]
    emit(
        "gf_mpas_pack_inputs", pi_args,
        pi_fwd
        + [{"bind": "tangent", "field_id": f_i, "io": "in", "arg": nm} for nm, f_i in pi_active_in]
        + [
            {"bind": "tangent", "field_id": lev_fid, "io": "out", "arg": "levels"},
            {"bind": "tangent", "field_id": sfc_fid, "io": "out", "arg": "surface"},
            fail("gf_mpas_pack_inputs", "tl"),
        ],
        pi_fwd
        + [{"bind": "adjoint", "field_id": f_i, "io": "accumulate", "arg": nm} for nm, f_i in pi_active_in]
        + [
            {"bind": "adjoint", "field_id": lev_fid, "io": "inout", "arg": "levels"},
            {"bind": "adjoint", "field_id": sfc_fid, "io": "inout", "arg": "surface"},
            fail("gf_mpas_pack_inputs", "ad"),
        ],
    )

    # 5. gf_mpas_scatter_outputs (74 exact expanded forward args)
    so_args = [_scalar("n", "i32"), _scalar("nz", "i32")]
    fid = 1
    so_pairs = []
    for a in meta["scatter_2d"]:
        f_s, f_d = fid, fid + 1
        fid += 2
        so_args.extend([
            _ptr(f"{a}_s", "f32", "[n*nz]", "in", f_s, True),
            _scalar(f"{a}_sk", "i64", reason="source level stride"),
            _scalar(f"{a}_sc", "i64", reason="source column stride"),
            _ptr(f"{a}_d", "f32", "[n*nz]", "out", f_d, True, overwrite="full"),
            _scalar(f"{a}_dk", "i64", reason="dest level stride"),
            _scalar(f"{a}_dc", "i64", reason="dest column stride"),
        ])
        so_pairs.append((f"{a}_s", f_s, f"{a}_d", f_d))
    for a in meta["scatter_1d_f"]:
        f_s, f_d = fid, fid + 1
        fid += 2
        so_args.extend([
            _ptr(f"{a}_s", "f32", "[n]", "in", f_s, True),
            _scalar(f"{a}_sc", "i64", reason="source column stride"),
            _ptr(f"{a}_d", "f32", "[n]", "out", f_d, True, overwrite="full"),
            _scalar(f"{a}_dc", "i64", reason="dest column stride"),
        ])
        so_pairs.append((f"{a}_s", f_s, f"{a}_d", f_d))
    for a in meta["scatter_1d_i"]:
        so_args.extend([
            _ptr(f"{a}_s", "i32", "[n]", "in", 0, False, reason="integer shallow convection diagnostic"),
            _scalar(f"{a}_sc", "i64", reason="source column stride"),
            _ptr(f"{a}_d", "i32", "[n]", "out", 0, False, reason="integer shallow convection diagnostic"),
            _scalar(f"{a}_dc", "i64", reason="dest column stride"),
        ])
    so_fwd = [{"bind": "scalar" if a["pointer_depth"] == 0 else "primal", "arg": a["name"]} for a in so_args]
    so_tl_extra = []
    so_ad_extra = []
    for sn, sf, dn, df in so_pairs:
        so_tl_extra.extend([
            {"bind": "tangent", "field_id": sf, "io": "in", "arg": sn},
            {"bind": "tangent", "field_id": df, "io": "out", "arg": dn},
        ])
        so_ad_extra.extend([
            {"bind": "adjoint", "field_id": sf, "io": "accumulate", "arg": sn},
            {"bind": "adjoint", "field_id": df, "io": "inout", "arg": dn},
        ])
    emit(
        "gf_mpas_scatter_outputs", so_args,
        so_fwd + so_tl_extra + [fail("gf_mpas_scatter_outputs", "tl")],
        so_fwd + so_ad_extra + [fail("gf_mpas_scatter_outputs", "ad")],
    )

    (out_dir / "rows.json").write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {len(rows)} Grell-Freitas ad.entry/v1 specs and rows.json to {out_dir}")
    return rows


def main() -> int:
    if len(sys.argv) < 3:
        raise SystemExit("usage: mkspec_gf.py <gf_gen_meta.json> <out_kset_dir> [tape_cap]")
    meta = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    out_dir = Path(sys.argv[2])
    tape_cap = int(sys.argv[3]) if len(sys.argv) > 3 else 120000
    build_all(meta, out_dir, tape_cap=tape_cap)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
