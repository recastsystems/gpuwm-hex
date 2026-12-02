#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Assemble a kernel set = BASE + the 5 Grell-Freitas rows (specs, rows, and cubins/gf_ad.fatbin).

Mirrors tree/ad/phys/cumulus/gen/add_rows_nt.py.
usage: add_rows_gf.py [--copy] BASE_KSET OUT_KSET BUILD_DIR SPEC_DIR
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys


def sha(path: str) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main() -> int:
    argv = sys.argv[1:]
    copy = "--copy" in argv
    if copy:
        argv.remove("--copy")
    if len(argv) < 4:
        raise SystemExit("usage: add_rows_gf.py [--copy] BASE_KSET OUT_KSET BUILD_DIR SPEC_DIR")
    base, out, build, specd = argv[:4]

    def put(src: str, dst: str) -> None:
        if os.path.lexists(dst):
            os.remove(dst)
        if copy:
            shutil.copyfile(os.path.realpath(src), dst)
        else:
            os.symlink(os.path.realpath(src), dst)

    os.makedirs(os.path.join(out, "cubins"), exist_ok=True)
    os.makedirs(os.path.join(out, "specs"), exist_ok=True)
    for top in sorted(os.listdir(base)):
        if top in ("cubins", "specs", "kernels.json"):
            continue
        s, d = os.path.join(base, top), os.path.join(out, top)
        if os.path.lexists(d):
            continue
        if not copy:
            os.symlink(os.path.realpath(s), d)
        elif os.path.isdir(s):
            shutil.copytree(os.path.realpath(s), d)
        else:
            shutil.copyfile(os.path.realpath(s), d)
    for sub in ("cubins", "specs"):
        for f in sorted(os.listdir(os.path.join(base, sub))):
            d = os.path.join(out, sub, f)
            if not os.path.lexists(d):
                put(os.path.join(base, sub, f), d)

    kj = json.load(open(os.path.join(base, "kernels.json"), encoding="utf-8"))
    have = {k["function"] for k in kj["kernels"]}
    rows = json.load(open(os.path.join(specd, "rows.json"), encoding="utf-8"))
    img = os.path.realpath(os.path.join(build, "gf_ad.fatbin"))
    img_sha = sha(img)
    names = {r["derivative"].get("shared_image") for r in rows}
    if len(names) != 1 or None in names:
        raise SystemExit(f"rows do not name one image: {sorted(map(str, names))}")
    image = names.pop()
    put(img, os.path.join(out, "cubins", image))
    added = {}
    for r in rows:
        fn = r["function"]
        if fn in have:
            raise SystemExit(f"{fn} already has a row in {base}")
        sp_src = os.path.join(specd, "specs", fn + ".json")
        sp_dst = os.path.join(out, "specs", fn + ".json")
        put(sp_src, sp_dst)
        r["derivative"]["spec"]["sha256"] = sha(sp_dst)
        r["derivative"]["fatbin_sha256"] = img_sha
        kj["kernels"].append(r)
        added[fn] = r["class"]
    kj["cumulus_grell_freitas"] = {"image": image, "image_sha256": img_sha, "rows": added}
    with open(os.path.join(out, "kernels.json"), "w", encoding="utf-8", newline="\n") as fp:
        json.dump(kj, fp, indent=1)
    print("kset", out, "rows", len(kj["kernels"]), "added", len(added), image, img_sha[:16])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
