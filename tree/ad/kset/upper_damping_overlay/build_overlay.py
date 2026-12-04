#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build or merge the upper_cam_f32 + upper_rayleigh_f32 derivative kernel-set overlay onto any stock kernels.json."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

FUNCTIONS = ("upper_cam_f32", "upper_rayleigh_f32")
NVCC_FLAGS = [
    "--fatbin", "-O3", "--fmad=false", "--prec-div=true", "--prec-sqrt=true", "--ftz=false",
    "-gencode", "arch=compute_89,code=sm_89",
    "-gencode", "arch=compute_120,code=sm_120",
    "-gencode", "arch=compute_80,code=compute_80",
]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _arg_rows(fn: str) -> list[dict]:
    if fn == "upper_cam_f32":
        return [
            {"name": "nl", "kind": "scalar", "dtype": "<i4", "shape": [], "strides_bytes": None, "pointer_depth": 0, "value_hex": None},
            {"name": "nc", "kind": "scalar", "dtype": "<i4", "shape": [], "strides_bytes": None, "pointer_depth": 0, "value_hex": None},
            {"name": "solved", "kind": "scalar", "dtype": "<i4", "shape": [], "strides_bytes": None, "pointer_depth": 0, "value_hex": None},
            {"name": "levels", "kind": "scalar", "dtype": "<i4", "shape": [], "strides_bytes": None, "pointer_depth": 0, "value_hex": None},
            {"name": "length", "kind": "scalar", "dtype": "<f4", "shape": [], "strides_bytes": None, "pointer_depth": 0, "value_hex": None},
            {"name": "coefficient", "kind": "scalar", "dtype": "<f4", "shape": [], "strides_bytes": None, "pointer_depth": 0, "value_hex": None},
            {"name": "values", "kind": "device", "dtype": "<f4", "shape": [], "strides_bytes": None, "pointer_depth": 1, "value_hex": None},
        ]
    if fn == "upper_rayleigh_f32":
        return [
            {"name": "nl", "kind": "scalar", "dtype": "<i4", "shape": [], "strides_bytes": None, "pointer_depth": 0, "value_hex": None},
            {"name": "ne", "kind": "scalar", "dtype": "<i4", "shape": [], "strides_bytes": None, "pointer_depth": 0, "value_hex": None},
            {"name": "solved", "kind": "scalar", "dtype": "<i4", "shape": [], "strides_bytes": None, "pointer_depth": 0, "value_hex": None},
            {"name": "levels", "kind": "scalar", "dtype": "<i4", "shape": [], "strides_bytes": None, "pointer_depth": 0, "value_hex": None},
            {"name": "days", "kind": "scalar", "dtype": "<f4", "shape": [], "strides_bytes": None, "pointer_depth": 0, "value_hex": None},
            {"name": "tendency", "kind": "device", "dtype": "<f4", "shape": [], "strides_bytes": None, "pointer_depth": 1, "value_hex": None},
            {"name": "rho", "kind": "device", "dtype": "<f4", "shape": [], "strides_bytes": None, "pointer_depth": 1, "value_hex": None},
            {"name": "velocity", "kind": "device", "dtype": "<f4", "shape": [], "strides_bytes": None, "pointer_depth": 1, "value_hex": None},
        ]
    raise ValueError(f"Unknown overlay function: {fn}")


def make_overlay_manifest(overlay_dir: Path) -> Path:
    """Write overlay_dir/kernels.json describing upper_cam_f32 and upper_rayleigh_f32."""
    overlay_dir = Path(overlay_dir)
    rows = []
    for fn in FUNCTIONS:
        spec_p = overlay_dir / "specs" / f"{fn}.json"
        cu_p = overlay_dir / "src" / f"{fn}_ad.cu"
        fb_p = overlay_dir / "cubins" / f"{fn}.fatbin"
        if not spec_p.is_file():
            raise FileNotFoundError(f"Missing spec: {spec_p}")
        deriv = {
            "row": f"overlay-{fn}",
            "group": "overlay-upper-damping",
            "group_status": "DONE",
            "spec": {"path": f"specs/{fn}.json", "sha256": _sha256(spec_p)},
            "nvcc": NVCC_FLAGS,
            "clean_binding": True,
        }
        if cu_p.is_file():
            deriv["cuda"] = {"path": f"src/{fn}_ad.cu", "sha256": _sha256(cu_p)}
        if fb_p.is_file():
            deriv["fatbin_sha256"] = _sha256(fb_p)
        rows.append({
            "function": fn,
            "class": "rowed",
            "gate_ready": True,
            "derivative": deriv,
            "arguments": _arg_rows(fn),
        })
    out_doc = {"schema": "ad.e2e.kernel-set/v1", "overlay": "upper-damping", "kernels": rows}
    target = overlay_dir / "kernels.json"
    target.write_text(json.dumps(out_doc, indent=1) + "\n", encoding="utf-8")
    return target


def compile_fatbins(overlay_dir: Path, nvcc: str) -> dict[str, str]:
    """Compile src/{fn}_ad.cu -> cubins/{fn}.fatbin using nvcc."""
    overlay_dir = Path(overlay_dir)
    (overlay_dir / "cubins").mkdir(parents=True, exist_ok=True)
    hashes = {}
    for fn in FUNCTIONS:
        src = overlay_dir / "src" / f"{fn}_ad.cu"
        out = overlay_dir / "cubins" / f"{fn}.fatbin"
        subprocess.run([nvcc, *NVCC_FLAGS, str(src), "-o", str(out)], check=True)
        hashes[fn] = _sha256(out)
    make_overlay_manifest(overlay_dir)
    return hashes


def merge_overlay(base_kernels: Path, overlay_dir: Path, out_dir: Path, cubins: Path | None = None) -> dict:
    """Merge upper_cam_f32 and upper_rayleigh_f32 rows from overlay_dir onto any stock kernels.json into out_dir."""
    base_kernels = Path(base_kernels)
    base_dir = base_kernels.parent
    overlay_dir = Path(overlay_dir)
    out_dir = Path(out_dir)
    base_cubins = Path(cubins) if cubins is not None else base_dir / "cubins"

    if not (overlay_dir / "kernels.json").is_file():
        make_overlay_manifest(overlay_dir)
    ov_doc = json.loads((overlay_dir / "kernels.json").read_text(encoding="utf-8"))
    ov_rows = {r["function"]: r for r in ov_doc["kernels"] if r.get("function") in FUNCTIONS}
    if set(ov_rows) != set(FUNCTIONS):
        raise ValueError(f"Overlay missing expected functions: got {sorted(ov_rows)}, want {sorted(FUNCTIONS)}")

    (out_dir / "specs").mkdir(parents=True, exist_ok=True)
    (out_dir / "cubins").mkdir(parents=True, exist_ok=True)

    base_doc = json.loads(base_kernels.read_text(encoding="utf-8"))
    before_count = len(base_doc["kernels"])
    kept = [r for r in base_doc["kernels"] if r.get("function") not in FUNCTIONS]

    payload_sha256 = {}
    added_rows = []
    for fn in FUNCTIONS:
        row = json.loads(json.dumps(ov_rows[fn]))
        src_spec = overlay_dir / "specs" / f"{fn}.json"
        dst_spec = out_dir / "specs" / f"{fn}.json"
        shutil.copyfile(src_spec, dst_spec)
        spec_sha = _sha256(dst_spec)
        row["derivative"]["spec"] = {"path": f"specs/{fn}.json", "sha256": spec_sha}
        payload_sha256[f"specs/{fn}.json"] = spec_sha

        src_fb = overlay_dir / "cubins" / f"{fn}.fatbin"
        if src_fb.is_file():
            dst_fb = out_dir / "cubins" / f"{fn}.fatbin"
            shutil.copyfile(src_fb, dst_fb)
            fb_sha = _sha256(dst_fb)
            row["derivative"]["fatbin_sha256"] = fb_sha
            payload_sha256[f"cubins/{fn}.fatbin"] = fb_sha

        kept.append(row)
        added_rows.append(fn)

    for sub, src_root in (("cubins", base_cubins), ("specs", base_dir / "specs")):
        if not src_root.is_dir():
            continue
        for entry in os.listdir(src_root):
            if any(entry.startswith(f"{fn}.") for fn in FUNCTIONS):
                continue
            dst = out_dir / sub / entry
            if not os.path.lexists(dst):
                os.symlink(os.path.realpath(src_root / entry), dst)

    for entry in os.listdir(base_dir):
        if entry in ("kernels.json", "cubins", "specs"):
            continue
        dst = out_dir / entry
        if not os.path.lexists(dst):
            os.symlink(os.path.realpath(base_dir / entry), dst)

    base_doc["kernels"] = kept
    receipt = {
        "stock_kernel_registry": str(base_kernels.resolve()),
        "stock_sha256": _sha256(base_kernels),
        "overlay_dir": str(overlay_dir.resolve()),
        "registry_rows_before": before_count,
        "registry_rows_after": len(kept),
        "added_rows": added_rows,
        "payload_sha256": payload_sha256,
    }
    base_doc["overlay_upper_damping"] = receipt
    out_kernels = out_dir / "kernels.json"
    out_kernels.write_text(json.dumps(base_doc, indent=1) + "\n", encoding="utf-8")
    receipt["overlay_kernels"] = str(out_kernels.resolve())
    receipt["overlay_sha256"] = _sha256(out_kernels)
    return receipt


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--overlay", default=str(Path(__file__).resolve().parent), help="Overlay source directory")
    ap.add_argument("--base", default=None, help="Path to stock kernels.json to merge onto")
    ap.add_argument("--out", default=None, help="Output merged kernel-set directory")
    ap.add_argument("--cubins", default=None, help="Optional separate cubins dir for stock base")
    ap.add_argument("--compile-nvcc", default=None, help="Optional nvcc path to compile fatbins first")
    args = ap.parse_args(argv)
    ov = Path(args.overlay)
    if args.compile_nvcc:
        compile_fatbins(ov, args.compile_nvcc)
    else:
        make_overlay_manifest(ov)
    if args.base:
        if not args.out:
            raise SystemExit("--out is required when --base is given")
        rec = merge_overlay(Path(args.base), ov, Path(args.out), Path(args.cubins) if args.cubins else None)
        print(json.dumps(rec, indent=2))
    else:
        print(json.dumps({"manifest": str(ov / "kernels.json"), "sha256": _sha256(ov / "kernels.json")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
