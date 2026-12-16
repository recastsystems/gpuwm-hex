"""Bind this example to one local installation of the native runner and physics assets."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "kernel-set", "bundle", "aux", "images", "library", "binder"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--tape-gib", type=float, default=6.0, help="reverse tape per rank (default: a 96 GB card's)")
    p.add_argument("--scratch-gib", type=float, default=24.0, help="reverse scratch per rank")
    p.add_argument("--tempo-arena-gib", type=float, default=8.0, help="TEMPO derivative arena per rank")
    args = p.parse_args()
    root, kernels, bundle, aux, images, lib, binder = (
        x.resolve() for x in (args.run, args.kernel_set, args.bundle, args.aux,
                              args.images, args.library, args.binder))
    work = root / "forward-work"
    reverse = root / "reverse-work"
    reverse.mkdir(exist_ok=True, parents=True)
    operator = reverse / "operator-manifest.json"
    config = reverse / "wind-fit-config.json"
    rows = aux / "schemes18.json"
    split = aux / "split2.cubin"
    serial = aux / "tempo_ad_serial_sm120.cubin"
    block = images / "c2chain_120.cubin"
    tlf = images / "tlfd-fp32.cubin"
    for f in (lib, binder, rows, split, serial, block, tlf):
        if not f.is_file():
            raise FileNotFoundError(f)
    manifest = {
        "schema": "hexad.operator-manifest/v1", "name": "seam-wind",
        "kernel_set": {"name": "kset-own", "kernels_sha256": digest(kernels / "kernels.json")},
        "bundle": {"name": "gen-B9-bl-guarded", "schemes_sha256": digest(bundle / "schemes.json")},
        "fct_frozen": False,
        "schemes": {"rows": str(rows), "rows_sha256": digest(rows), "native": True},
        "tempo": {"mode": "all", "cubin": str(split), "cubin_sha256": digest(split),
                  "serial_cubin": str(serial), "serial_cubin_sha256": digest(serial), "arena_gib": args.tempo_arena_gib},
        "radiation": {"state": "live"}, "runner": {"tape_gib": args.tape_gib, "scratch_gib": args.scratch_gib, "anchors": 2}
    }
    operator.write_text(json.dumps(manifest, indent=2) + "\n")
    settings = dict(case="q30 Iowa", start="2024-05-21T14:00Z", steps=2, forecast_dir=str(work),
                    feature_file=str(work/"input/features.npz"), objective_indices=str(work/"input/objective.npz"),
                    record_root=str(work/"records"), output_root=str(reverse/"runs"),
                    library=str(lib), binder=str(binder), kernel_set=str(kernels), bundle=str(bundle),
                    manifest=str(operator), tempo_block_cubin=str(block), tempo_tlf_cubin=str(tlf))
    config.write_text(json.dumps(settings, indent=2) + "\n")
    print(config)


if __name__ == "__main__":
    main()
