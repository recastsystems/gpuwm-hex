"""Run one native reverse and read the adjoint at each external wind addition."""

import argparse
import ctypes as C
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np


WIND = ("u", "v")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def terminal_and_owners(plan_dir, step, ncells, nedges):
    """Resolve terminal normal wind and the owned global edge/cell order."""
    rank_map = plan_dir / "rank-gather.json"
    if rank_map.exists():
        mapping = json.loads(rank_map.read_bytes())
        copies = [c for c in mapping["fields"]["normal_velocity"]["local"] if c["step"] == step]
        unique = {(c["alloc"], c["offset"], tuple(c["shape"])) for c in copies}
        if len(unique) != 1:
            raise ValueError(f"expected one terminal normal-wind target at {step}, got {copies}")
        alloc, offset, shape = unique.pop()
        owners = {}
        for name, size in (("cell", ncells), ("edge", nedges)):
            row = mapping["entities"][name]
            ids = np.fromfile(plan_dir / row["l2g"], "<i4")[:row["owned"]]
            if len(ids) != row["owned"] or ids.min() < 0 or ids.max() >= size:
                raise ValueError(f"invalid {name} owner map")
            owners[name] = ids
        return int(alloc), int(offset), shape, owners
    mapping = json.loads((plan_dir / "alloc-map.json").read_bytes())
    info = mapping["fields"]["normal_velocity"]
    c = mapping["boundaries"][str(step + 1)]["normal_velocity"]
    return int(c["allocation"]), int(c["offset"]), tuple(info["shape"]), {
        "cell": np.arange(ncells), "edge": np.arange(nedges)}


def wind_launches(plan_dir, steps, nwords, table_fields):
    """The table source arguments in the forward slot's defined u, v order."""
    plan = json.loads((plan_dir / "plan.json").read_bytes())
    by_step = {}
    for step in range(1, steps + 1):
        launches = [op for block in plan["cadence"][step-1]
                    for op in plan["blocks"][block] if op.get("function") == "external_tendency_f32"]
        if len(launches) != len(table_fields):
            raise ValueError(f"step {step} expected {table_fields}, found {len(launches)} launches")
        sources = {}
        for field, launch in zip(table_fields, launches):
            if field not in WIND:
                continue
            count_arg, source, _dest = launch["arguments"]
            count = int.from_bytes(bytes.fromhex(count_arg["bytes_hex"]), "little")
            if count != nwords:
                raise ValueError(f"{field} step {step}: plan has {count} words, expected {nwords}")
            sources[field] = (int(source["target"]["allocation"]), int(source["target"].get("offset", 0)))
        if sources["u"] == sources["v"]:
            raise ValueError("wind addition inputs overlap")
        by_step[step] = sources
    return by_step


class AllocRow(C.Structure):
    _fields_ = [("id", C.c_uint64), ("bytes", C.c_uint64), ("primal", C.c_uint64),
                ("shadow", C.c_uint64), ("flags", C.c_uint32), ("scale_exp", C.c_int32)]


def start_allocations(plan_dir):
    """Every allocation holding a start field at boundary 0: the rank map's step-0 copies on a rank plan; on a
    one-rank plan the alloc-map's fields, their copies and the physics' start cell winds, which the one-rank plan
    keeps as start words of their own (a rank plan rebuilds them from u in step 1). Read the dumps as one gradient per
    field with python -m hexcore.ad.start_gradient compare: every copy summed and the cell winds folded into
    dJ/du; the field's own allocation alone is not its gradient on one rank."""
    rank_map = plan_dir / "rank-gather.json"
    if rank_map.exists():
        doc = json.loads(rank_map.read_bytes())
        return sorted({int(c["alloc"]) for f in doc["fields"].values() for c in f["local"]
                       if int(c.get("step", 0)) == 0})
    from hexcore.ad import startwinds
    doc = json.loads((plan_dir / "alloc-map.json").read_bytes())
    return sorted({int(f["allocation"]) for f in doc["fields"].values()}
                  | {int(c) for f in doc["fields"].values() for c in f.get("copies", [])}
                  | set(startwinds.dump_allocations(startwinds.plan_info(plan_dir))))


def dump_start(lib, session, cp, plan_dir, out):
    """After the reverse: each start allocation's whole shadow (its cotangent at boundary 0) as grad-<alloc>.f32,
    the words the door's --dump-grad writes, so a split's start gradient gathers back and compares field by field."""
    table = lib.hexad_alloc_table
    table.argtypes = [C.c_void_p, C.POINTER(AllocRow), C.c_size_t, C.POINTER(C.c_size_t)]
    table.restype = C.c_int
    count = C.c_size_t()
    if table(session, None, 0, C.byref(count)):
        raise RuntimeError(f"allocation table size: {lib.hexad_last_error()}")
    rows = (AllocRow * count.value)()
    if table(session, rows, count.value, C.byref(count)):
        raise RuntimeError(f"allocation table: {lib.hexad_last_error()}")
    by_id = {int(r.id): r for r in rows}
    out.mkdir(parents=True, exist_ok=True)
    kept, missing = [], []
    for a in start_allocations(plan_dir):
        row = by_id.get(a)
        if row is None or not row.shadow:
            missing.append(a)
            continue
        host = np.empty(int(row.bytes) // 4, "<f4")
        cp.cuda.runtime.memcpy(host.ctypes.data, row.shadow, host.nbytes, cp.cuda.runtime.memcpyDeviceToHost)
        host.tofile(out / f"grad-{a}.f32")
        kept.append({"alloc": a, "bytes": int(row.bytes), "scale_exp": int(row.scale_exp),
                     "norm": float(np.linalg.norm(host.astype(np.float64)))})
    (out / "start.json").write_text(json.dumps({"kept": kept, "missing": missing}, indent=1))
    return kept, missing


def verify_primal(lib, session, cp, allocation, offset, shape, ids, endpoint, indices):
    table = lib.hexad_alloc_table
    table.argtypes = [C.c_void_p, C.POINTER(AllocRow), C.c_size_t, C.POINTER(C.c_size_t)]
    table.restype = C.c_int
    count = C.c_size_t()
    if table(session, None, 0, C.byref(count)):
        raise RuntimeError(f"allocation table size: {lib.hexad_last_error()}")
    rows = (AllocRow * count.value)()
    if table(session, rows, count.value, C.byref(count)):
        raise RuntimeError(f"allocation table: {lib.hexad_last_error()}")
    row = next(r for r in rows if r.id == allocation)
    nbytes = int(np.prod(shape)) * 4
    if not row.primal or offset + nbytes > row.bytes:
        raise RuntimeError(f"terminal allocation {allocation} has no live wind span at byte {offset}")
    host = np.empty(shape, dtype="<f4")
    cp.cuda.runtime.memcpy(host.ctypes.data, row.primal + offset, nbytes, cp.cuda.runtime.memcpyDeviceToHost)
    with np.load(endpoint, allow_pickle=False) as data:
        actual = data["u"][ids, :].T.astype("<f4")
    raw = host[:, :len(ids)].copy()
    with np.load(indices, allow_pickle=False) as pick:
        owned_sample = np.flatnonzero(np.isin(ids, pick["edge"]))
        chosen = np.ix_(pick["level"], owned_sample)
    def stats(x, y):
        d = x.astype(np.float64) - y
        return dict(values=x.size, bit_differences=int(np.count_nonzero(x.view("<u4") != y.view("<u4"))),
                    max_abs=float(np.max(np.abs(d), initial=0)), finite=bool(np.isfinite(d).all()))
    return {"terminal_owned":stats(raw, actual), "terminal_scored":stats(raw[chosen], actual[chosen])}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("plan", "features", "seed", "out", "lib", "table", "kernels", "bundle", "manifest",
              "endpoint", "indices"):
        p.add_argument("--" + n, type=Path, required=True)
    p.add_argument("--steps", type=int, default=2)
    p.add_argument("--rank", type=int, required=True)
    p.add_argument("--device", type=int, required=True)
    p.add_argument("--dump-start", action="store_true",
                   help="also write every start allocation's cotangent (OUT/start/grad-<alloc>.f32)")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    global_seed = np.load(args.seed, allow_pickle=False)
    with np.load(args.features, allow_pickle=False) as arrays:
        basis = {name: np.asarray(arrays[name], dtype=np.float32) for name in WIND}
    if global_seed.ndim != 2 or basis["u"].shape != basis["v"].shape:
        raise ValueError("invalid global wind seed or features")
    nz, nedge = global_seed.shape
    nf, ncells = basis["u"].shape
    if nf != nz:
        raise ValueError("wind seed/feature levels differ")
    alloc, offset, shape, ids = terminal_and_owners(args.plan, args.steps, ncells, nedge)
    seed = np.zeros(shape, dtype=np.float32)
    seed[:, :len(ids["edge"])] = global_seed[:, ids["edge"]]
    local_basis = {k: np.ascontiguousarray(a[:, ids["cell"]], dtype=np.float64) for k, a in basis.items()}
    nwords = nz * len(ids["cell"])
    with np.load(args.table, allow_pickle=False) as recorded:
        table_fields = [name for name in ("theta", "qv", "u", "v") if name in recorded]
    sources = wind_launches(args.plan, args.steps, nwords, table_fields)
    os.environ["AD_SLOT_ALLOCS"] = ",".join(map(str, sorted({a for s in sources.values() for a, _ in s.values()})))
    from hexcore.ad.torch_reverse import Reverse, _lib
    # Open globally before importing CuPy so its CU extension sees the runner allocator.
    lib = _lib(args.lib)
    import cupy as cp
    cp.cuda.Device(args.device).use()
    cp.cuda.runtime.deviceSynchronize()
    lib.hexad_open.argtypes = [C.c_char_p] * 5
    lib.hexad_open.restype = C.c_void_p
    lib.hexad_close.argtypes = [C.c_void_p]
    lib.hexad_close.restype = None
    lib.hexad_forward_check.argtypes = [C.c_void_p, C.POINTER(C.c_uint64), C.POINTER(C.c_uint64)]
    lib.hexad_forward_check.restype = C.c_int
    for name in ("bstore", "empty-am"):
        (args.out / name).mkdir(exist_ok=True)
    opts = dict(steps=args.steps, bstore=str(args.out / "bstore"), context="primary", device=args.device,
                alloc_map_dir=str(args.out / "empty-am"), boundary_ram_gib=4.0,
                device_anchors=False, local_topology=True, mesh_constants=True)
    started = time.monotonic()
    session = lib.hexad_open(*(os.fsencode(s) for s in (args.plan, args.kernels, args.bundle, args.manifest)),
                             json.dumps(opts).encode())
    if not session:
        raise RuntimeError((lib.hexad_last_error() or b"hexad_open failed").decode())
    try:
        rev = Reverse(session, lib=lib)
        eq, diff = C.c_uint64(), C.c_uint64()
        rc = lib.hexad_forward_check(session, C.byref(eq), C.byref(diff))
        if rc or eq.value != args.steps or diff.value:
            raise RuntimeError(f"replay {eq.value}/{args.steps}, differing words {diff.value}: {lib.hexad_last_error()}")
        primal = verify_primal(lib, session, cp, alloc, offset, shape, ids["edge"], args.endpoint, args.indices)
        (args.out / "primal.json").write_text(json.dumps(primal, indent=2))
        if primal["terminal_scored"]["max_abs"] != 0 or not primal["terminal_scored"]["finite"]:
            raise ValueError(f"terminal forecast at the seeded pointer differs from the scored physical arm: {primal}")
        rev.init(None)
        view = rev.shadow(alloc, offset, seed.nbytes).reshape(shape)
        view += cp.asarray(seed)
        cp.cuda.runtime.deviceSynchronize()
        terms = []
        for step in range(args.steps, 0, -1):
            tap_dir = args.out / f"slots-{step}"
            tap_dir.mkdir()
            os.environ["AD_SLOT_DIR"] = str(tap_dir)
            rev.step()
            for field, (src, byte) in sources[step].items():
                path = tap_dir / f"slot-{src}-{byte}.f32"
                raw = np.fromfile(path, "<f4")
                if raw.size != nwords or not np.isfinite(raw).all():
                    raise ValueError(f"invalid slot tap {path}, got {raw.size} of {nwords} expected")
                bar = raw.reshape(nz, -1).astype(np.float64)
                terms.append(dict(step=step, field=field, allocation=src, offset=byte,
                                  words=bar.size, nonzero=int(np.count_nonzero(bar)), norm=float(np.linalg.norm(bar)),
                                  contribution=float(np.sum(bar * local_basis[field], dtype=np.float64)),
                                  file=str(path), sha256=sha(path)))
        if not all(math.isfinite(t["contribution"]) for t in terms):
            raise ValueError("nonfinite slot derivative")
        if args.dump_start:
            dump_start(lib, session, cp, args.plan, args.out / "start")
        receipt = dict(rank=args.rank, device_ordinal=args.device, steps=args.steps, plan=str(args.plan),
                       plan_sha256=sha(args.plan / "plan.json"), feature_sha256=sha(args.features),
                       seed_sha256=sha(args.seed), seed_norm=float(np.linalg.norm(seed.astype(np.float64))),
                       seed_allocation=alloc, seed_offset=offset, owned_edges=len(ids["edge"]),
                       owned_cells=len(ids["cell"]), replay_equal=eq.value, replay_differences=diff.value,
                       primal=primal, contributions=terms, gradient=math.fsum(t["contribution"] for t in terms),
                       elapsed_s=time.monotonic()-started)
        (args.out / "result.json").write_text(json.dumps(receipt, indent=2))
        print(json.dumps({k:receipt[k] for k in ("rank", "device_ordinal", "replay_equal", "gradient", "elapsed_s")}))
    finally:
        lib.hexad_close(session)


if __name__ == "__main__":
    main()
