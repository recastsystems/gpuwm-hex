"""Evaluate the nonlinear wind loss in forward and its recorded native adjoint in backward."""

import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import numpy as np
import torch


HERE = Path(__file__).resolve().parent


def physical(w, name, ranks, forecast_dir, table=None):
    env = os.environ.copy()
    env["SEAM_WORK_ROOT"] = str(forecast_dir)
    if table is not None:
        env["PHYSICAL_SLOT_TABLE"] = str(table)
    subprocess.run(["bash", str(HERE / "forward/run_forward.sh"), format(w, ".17g"), name, str(ranks)],
                   cwd=forecast_dir.parent, check=True, env=env)
    arm = forecast_dir / "arms" / name
    rec = json.loads((arm / "objective.json").read_bytes())
    if float(rec["weight"]) != w or not math.isfinite(rec["loss"]):
        raise ValueError(f"invalid physical loss receipt {rec}")
    return arm, float(rec["loss"])


def verify_table(arm, recdir, baseline, features, nsteps):
    with (np.load(arm / "table.npz", allow_pickle=False) as live,
          np.load(recdir / "table.npz", allow_pickle=False) as taped,
          np.load(features, allow_pickle=False) as direction):
        if set(live.files) != set(taped.files):
            raise ValueError("record and physical forward have different slot fields")
        digests = {}
        for name in live.files:
            x, y = live[name][:nsteps], taped[name][:nsteps]
            expected = np.float32(baseline) * direction[name] if name in ("u", "v") else np.zeros(x.shape[1:], "<f4")
            if (x.shape != y.shape or x.shape[0] != nsteps or x.dtype != np.float32 or y.dtype != x.dtype
                    or not np.array_equal(x.view("<u4"), y.view("<u4"))):
                raise ValueError(f"live and recorded tendencies differ for {name}")
            if not all(np.array_equal(z.view("<u4"), expected.view("<u4")) for z in x):
                raise ValueError(f"recorded {name} differs from w times its physical basis")
            digests[name] = sha256(y.tobytes()).hexdigest()
        return digests


def share_card():
    """SEAM_SHARE_CARD=1: both ranks on the one card (the forward's rank threads and the reverse ranks)."""
    return os.environ.get("SEAM_SHARE_CARD", "0") == "1"


def stop_child(child):
    if child.poll() is None:
        child.terminate()
        try:
            child.wait(timeout=4)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()


def child_env(lib, cfg):
    env = os.environ.copy()
    env.update(AD_P3_AD_BUDGET_GIB=os.environ.get("SEAM_P3_BUDGET_GIB", "15.75"), AD_P3_ARENA_X="7", AD_P3_TILE_MAX="8192",
               AD_P3_HOLD_OUT="rncblten,rniblten,rnifablten,rnwfablten", AD_TAPE_PACK="1",
               AD_TEMPO_BLOCK_CUBIN=str(cfg["tempo_block_cubin"]),
               AD_WIN_TEMPO_TLF_CUBIN=str(cfg["tempo_tlf_cubin"]),
               AD_PORTABLE_NATIVE_LIBS="1", CUDA_MODULE_LOADING="EAGER",
               OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2",
               RAYON_NUM_THREADS="4", PYTHONDONTWRITEBYTECODE="1")
    import sysconfig
    libs = Path(sysconfig.get_paths()["purelib"]) / "nvidia"
    paths = [str(sub) for sub in sorted(libs.glob("*/lib"))]
    env["AD_NATIVE_LIB_DIRS"] = ":".join(paths + ["/usr/local/cuda/lib64"])
    env["LD_PRELOAD"] = str(lib) + (":" + env["LD_PRELOAD"] if env.get("LD_PRELOAD") else "")
    return env


def reverse(seed_path, endpoint, record, out, ranks, features, nsteps, lib, binder, cfg):
    with ExitStack() as cleanup:
        addresses, listeners = [], []
        if ranks == 2:
            for r in range(ranks):
                mailbox = out / f"tcp-mailbox-r{r}"
                log = cleanup.enter_context((out / f"listener-r{r}.log").open("w"))
                proc = subprocess.Popen([str(binder), "peer-listen", "--addr", "127.0.0.1:0",
                                         "--dir", str(mailbox), "--watch-pid", str(os.getpid())],
                                        stdout=subprocess.PIPE, stderr=log, text=True)
                cleanup.callback(stop_child, proc)
                ready = proc.stdout.readline().strip()
                log.write(ready + "\n")
                log.flush()
                if not re.fullmatch(r"listening 127\.0\.0\.1:[1-9][0-9]*", ready):
                    raise RuntimeError(f"peer listener failed: {ready!r}")
                addresses.append(ready.split()[1])
                listeners.append(proc)
        children = []
        for r in range(ranks):
            env = child_env(lib, cfg)
            if ranks == 2:
                env.update(AD_PEER_RANK=str(r), AD_PEER_RANKS="2", AD_PEER_SHM="0",
                           AD_PEER_DIR=str(out / f"tcp-mailbox-r{r}"), AD_PEER_SEND=addresses[1-r],
                           AD_PEER_TIMEOUT_S="120")
            plan = record / ("plan" if ranks == 1 else f"plan-r{r}")
            log = cleanup.enter_context((out / f"rank{r}.log").open("w"))
            cmd = [sys.executable, str(HERE / "rank_adjoint.py"), "--plan", str(plan), "--features",
                   str(features), "--seed", str(seed_path), "--out", str(out / f"rank{r}"),
                   "--rank", str(r), "--device", str(0 if share_card() else r), "--steps", str(nsteps),
                   "--lib", str(lib), "--table", str(record / "table.npz"),
                   "--kernels", str(cfg["kernel_set"]), "--bundle", str(cfg["bundle"]),
                   "--manifest", str(cfg["manifest"]), "--endpoint", str(endpoint),
                   "--indices", str(cfg["objective_indices"])]
            if os.environ.get("SEAM_DUMP_START") == "1":   # every start field's cotangent, for a split compare
                cmd.append("--dump-start")
            child = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
            cleanup.callback(stop_child, child)
            children.append(child)
        start = time.monotonic()
        while any(c.poll() is None for c in children):
            errors = [(i, c.returncode) for i, c in enumerate(children) if c.returncode not in (0, None)]
            if errors or time.monotonic() - start > 420 or any(p.poll() is not None for p in listeners):
                raise RuntimeError(f"reverse stopped; rank exit codes {[c.poll() for c in children]}; logs in {out}")
            time.sleep(0.25)
        if any(c.returncode for c in children):
            raise RuntimeError(f"reverse failed: {[c.returncode for c in children]}; logs in {out}")
        recs = [json.loads((out / f"rank{r}" / "result.json").read_bytes()) for r in range(ranks)]
    with np.load(features, allow_pickle=False) as f:
        if sum(r["owned_cells"] for r in recs) != f["u"].shape[1]:
            raise ValueError("rank ownership does not cover all forcing cells")
    seed = np.load(seed_path, allow_pickle=False)
    if sum(r["owned_edges"] for r in recs) != seed.shape[1]:
        raise ValueError("rank ownership does not cover all verifying edges")
    total = math.fsum(r["gradient"] for r in recs)
    if not math.isfinite(total) or total == 0:
        raise ValueError("the wind fit produced a zero or nonfinite gradient")
    return total, addresses, recs


class ScalarWind(torch.nn.Module):
    """One wind coefficient multiplies fixed zonal and meridional spatial tendencies."""
    input_fields = ()
    slot_fields = ("u", "v")

    def __init__(self, value, feature_file):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(value, dtype=torch.float64))
        with np.load(feature_file, allow_pickle=False) as f:
            for name in self.slot_fields:
                self.register_buffer(name, torch.from_numpy(f[name].copy()))

    def forward(self, inputs):
        return {name: self.weight.float() * getattr(self, name) for name in self.slot_fields}


class DistributedWind:
    """Bridge adapter for the rank-sharded physical forecast and its recorded native reverse."""

    def __init__(self, args, out, model, features, record, base):
        import cupy as cp
        self.xp = cp
        self.args, self.out, self.model = args, out, model
        self.features, self.record, self.base = features, record, base
        self.ncol = model.u.shape[-1]

    def run_forward(self, window, callback, record=True):
        weight = self.model.weight.detach().item()
        # The correction has no state inputs. Its per-step DLPack outputs supply the
        # physical model table directly. The extra two identical slices belong to
        # the recorder's longer run, beyond the two-step differentiating window.
        generated = [callback(k, {}) for k in range(window.length)]
        arrays = {}
        with np.load(self.record / "table.npz", allow_pickle=False) as recorded_table:
            tape_steps = recorded_table["u"].shape[0]
        if tape_steps < window.length:
            raise ValueError("the recorded window is shorter than the forecast loss window")
        for name in self.model.slot_fields:
            rows = [self.xp.asnumpy(row[name]) for row in generated]
            arrays[name] = np.stack(rows + [rows[-1]] * (tape_steps - window.length))
        zeros = np.zeros_like(arrays["u"])
        table = self.out / ("torch-table.npz" if record else "updated-torch-table.npz")
        np.savez(table, theta=zeros, qv=zeros, u=arrays["u"], v=arrays["v"])
        suffix = "-base" if record else "-updated"
        self.arm, self.score = physical(weight, self.args.name + suffix, self.args.ranks,
                                        self.args.cfg["forecast_dir"], table)
        with (np.load(table, allow_pickle=False) as sent,
              np.load(self.arm / "table.npz", allow_pickle=False) as read):
            if not all(np.array_equal(sent[n].view("<u4"), read[n].view("<u4")) for n in sent.files):
                raise ValueError("physical forecast changed callback-produced tendency words")
        self.y = np.load(self.arm / "scored_wind.npy", allow_pickle=False).astype(np.float64)
        self.target = np.load(self.arm / "scored_target.npy", allow_pickle=False).astype(np.float64)
        if self.y.shape != self.target.shape:
            raise ValueError("forecast and verification shapes differ")
        if record:
            self.base.update(arm=str(self.arm), loss=self.score, table_hashes=verify_table(
                self.arm, self.record, weight, self.features, self.args.steps))

    def state(self):
        return {"scored_wind": self.xp.asarray(self.y)}

    def reverse_window(self, boundary):
        g = self.xp.asnumpy(boundary[self.args.steps]["scored_wind"])
        reference = np.load(self.arm / "seed.npy", allow_pickle=False)
        seed = np.zeros_like(reference)
        with np.load(self.args.cfg["objective_indices"], allow_pickle=False) as indices:
            seed[np.ix_(indices["level"], indices["edge"])] = g
        if not np.array_equal(seed, reference):
            raise ValueError("physical loss verifier and PyTorch differentiated different wind samples")
        seed_path = self.out / "torch-loss-cotangent.npy"
        np.save(seed_path, seed)
        gradient, addresses, ranks = reverse(seed_path, self.arm / "endpoint.npz", self.record, self.out, self.args.ranks,
                                            self.features, self.args.steps, self.args.lib, self.args.binder, self.args.cfg)
        self.base.update(independent_double_dot=gradient, loopback_endpoints=addresses, rank_results=ranks)
        by_step = [{k: np.zeros(tuple(self.model.u.shape), np.float32) for k in self.model.slot_fields}
                   for _ in range(self.args.steps)]
        coverage = np.zeros(self.ncol, dtype=bool)
        for rank in ranks:
            if self.args.ranks == 1:
                ids = np.arange(self.ncol)
            else:
                p = Path(rank["plan"])
                cells = json.loads((p / "rank-gather.json").read_bytes())["entities"]["cell"]
                ids = np.fromfile(p / cells["l2g"], "<i4")[:cells["owned"]]
            if coverage[ids].any() or np.unique(ids).size != ids.size:
                raise ValueError("overlapping global wind-slot owners")
            coverage[ids] = True
            for term in rank["contributions"]:
                bar = np.fromfile(term["file"], "<f4").reshape(self.model.u.shape[0], len(ids))
                by_step[term["step"]-1][term["field"]][:, ids] = bar
        if not coverage.all():
            raise ValueError("incomplete global wind-slot ownership")
        return [{k: self.xp.asarray(v) for k, v in s.items()} for s in by_step]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ranks", type=int, choices=(1, 2), required=True)
    p.add_argument("--name", required=True, help="unique prefix for the live arm and result files")
    p.add_argument("--weight", type=float, default=0.2)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--steps", type=int)
    p.add_argument("--lib", type=Path)
    p.add_argument("--binder", type=Path)
    p.add_argument("--max-update", type=float, default=0.05, help="positive size of a downhill trial, m/s")
    args = p.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.name):
        raise ValueError("invalid arm name")
    cfg = json.loads(args.config.read_bytes())
    for key in cfg.keys() - {"case", "start", "steps"}:
        cfg[key] = (args.config.resolve().parent / cfg[key]).resolve()
    args.cfg = cfg
    args.steps = args.steps or cfg["steps"]
    args.lib, args.binder = args.lib or cfg["library"], args.binder or cfg["binder"]
    out = cfg["output_root"] / args.name
    out.mkdir(parents=True, exist_ok=False)
    feat = cfg["feature_file"]
    record = cfg["record_root"] / f"r{args.ranks}"
    base = {"case":cfg["case"], "start":cfg["start"], "config":str(args.config.resolve())}

    from hexcore.torch_bridge import WindowSpec
    from hexcore.torch_bridge.autograd import forward_only, run_window
    window = WindowSpec(cfg["case"], cfg["start"], args.steps)
    torch.cuda.set_device(0)
    model = ScalarWind(args.weight, feat).to("cuda:0")
    engine = DistributedWind(args, out, model, feat, record, base)
    w = model.weight
    result = run_window(engine, model, window, boundaries=[args.steps],
                        out_fields=["scored_wind"], form="v0", keep="graph")
    y = result.states[args.steps]["scored_wind"]
    loss = 0.5 * (y - torch.as_tensor(engine.target, device=w.device)).square().mean()
    if not math.isclose(loss.item(), engine.score, rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError(f"Torch loss {loss.item()} differs from actual arm's {engine.score}")
    loss.backward()
    if not math.isclose(base["independent_double_dot"], w.grad.item(), rel_tol=3e-5, abs_tol=1e-12):
        raise ValueError(f"native slot contraction differs from torch gradient: {base['independent_double_dot']} vs {w.grad.item()}")
    base.update(weight=float(w.detach()), rank_count=args.ranks, torch_gradient=float(w.grad),
                bridge_entry="hexcore.torch_bridge.autograd.run_window", bridge_form="v0",
                transport=("loopback TCP, one physical host" + (", both ranks on one card" if share_card() else "")
                           if args.ranks == 2 else "one rank"),
                gradient_source="native external_tendency_f32 reverse slot for each input, step and rank")
    (out / "adjoint.json").write_text(json.dumps(base, indent=2))
    if args.ranks == 1:
        (out / "result.json").write_text(json.dumps(base, indent=2))
        print(json.dumps({k:base[k] for k in ("rank_count", "weight", "loss", "torch_gradient")}))
        return
    move = min(args.max_update, abs(w.grad.item()))
    lr = move / abs(w.grad.item())
    optimizer = torch.optim.SGD([w], lr=lr)
    optimizer.step()
    new_weight = w.detach().item()
    predicted = forward_only(engine, model, window, out_fields=["scored_wind"], boundaries=[args.steps])
    next_loss = 0.5 * (predicted[args.steps]["scored_wind"] - torch.as_tensor(engine.target, device=w.device)).square().mean().item()
    next_arm = engine.arm
    base.update(updated_weight=new_weight, updated_loss=next_loss, updated_arm=str(next_arm),
                step_size=move, loss_decreased=next_loss < loss.item())
    (out / "result.json").write_text(json.dumps(base, indent=2))
    print(json.dumps({k:base[k] for k in ("rank_count", "weight", "loss", "torch_gradient",
                                          "updated_weight", "updated_loss", "loss_decreased")}))


if __name__ == "__main__":
    main()
