#!/bin/bash
# gpuwm-hex ask, from a clean single-card Linux machine to the first evidence report, with each stage timed.
#
#   bash quickstart.sh DIR ["QUESTION"]
#
# DIR gets the virtual environment, the session and quickstart-times.log. Nothing outside DIR is written except the
# engine's own caches (~/.cache/gpuwm-hex, ~/.local/share/gpuwm/WPS_GEOG). Needs Python 3.12 or newer, a CUDA
# driver, about 45 GB of disk and one card of 32 GB or more (a 60 km gfs_v17 forecast holds about 28.3 GB).
# Optional words: HEX_PYTHON (default python3), HEX_INSTALL (default "gpuwm-hex[gpu]"), HEX_PIP_EXTRA (more pip
# arguments, e.g. a constraint), GPUWM_HEX_INVESTIGATE_CARD_RUNNER (a queue the card steps go through),
# HEX_SOURCE_OVERLAY (a gpuwm-hex source tree's src/hexcore to run over the install: a pre-release; its built files,
# the kernels and bridges, are taken from the install).
set -u
D=${1:?usage: quickstart.sh DIR [QUESTION]}
Q=${2:-"how deep is the deepest low over the North Atlantic at day 3?"}
mkdir -p "$D"; D=$(cd "$D" && pwd)
LOG="$D/quickstart-times.log"
now() { date -u +%s; }
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
say "start: $(hostname) $(nvidia-smi --query-gpu=memory.total --format=csv,noheader 2>/dev/null | head -1) card memory"
t=$(now)
"${HEX_PYTHON:-python3}" -m venv "$D/venv" || exit 2
. "$D/venv/bin/activate"
pip install -q --upgrade pip >/dev/null
pip install -q ${HEX_PIP_EXTRA:-} "${HEX_INSTALL:-gpuwm-hex[gpu]}" || { say "install FAILED"; exit 2; }
say "install: $(( $(now) - t )) s ($(pip show gpuwm-hex 2>/dev/null | grep ^Version) $(pip show gpuwm 2>/dev/null | grep ^Version | sed 's/Version/gpuwm/'))"
if [ -n "${HEX_SOURCE_OVERLAY:-}" ]; then
  I=$(python -c "import hexcore, os; print(os.path.dirname(hexcore.__file__))")
  mkdir -p "$D/overlay/hexcore"
  rsync -a --delete --exclude __pycache__ --exclude /libexec --exclude /include --exclude /kernel-set.json \
    --exclude /data/native_dry_reference --exclude "/data/compiler-recipes*.json.xz" "$HEX_SOURCE_OVERLAY/" "$D/overlay/hexcore/"
  for n in libexec include kernel-set.json data/native_dry_reference data/compiler-recipes.json.xz \
           data/compiler-recipes-cuda12.json.xz; do [ -e "$I/$n" ] && ln -sfn "$I/$n" "$D/overlay/hexcore/$n"; done
  export PYTHONPATH="$D/overlay${PYTHONPATH:+:$PYTHONPATH}"
  say "source overlay: $HEX_SOURCE_OVERLAY over the install"
fi
t=$(now)
gpuwm-hex doctor > "$D/doctor.txt" 2>&1; say "doctor: rc $? in $(( $(now) - t )) s"
t=$(now)
gpuwm fetch-geog > "$D/fetch-geog.log" 2>&1 || { say "fetch-geog FAILED (see fetch-geog.log)"; exit 2; }
say "fetch-geog: $(( $(now) - t )) s"
t=$(now)
gpuwm-hex ask "$Q" --session "$D/session" > "$D/first-report.log" 2>&1
rc=$?
say "first report: rc $rc in $(( $(now) - t )) s (the run's own stage times are in session/q/*/events.jsonl)"
ls "$D"/session/q/*/report.md 2>/dev/null | head -1 | sed 's/^/report: /' | tee -a "$LOG"
exit $rc
