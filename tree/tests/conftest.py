"""Tier gates for the gpuwm-hex test battery.

Three things in this tree cannot run everywhere, and each one used to fail in
a way that told the reader nothing:

* **CUDA tests** compiled and ran kernels on whatever card was present, even
  on a box whose owner had asked that no GPU work happen there.
* **The x4.163842 full-physics tier** needs the re-derived free-memory
  floor (about 20.5 GiB: the measured x4 peak plus headroom).  On a
  smaller card it does not print "this card is too small"; it dies inside a
  CuPy allocation with an out-of-memory traceback several frames below
  anything a reader recognises.
* **The byte-pinned authority tier** (mesh, static, init, native history)
  needs about 6.9 GiB of files that ship with no fetch path and live on
  the reference node.  Without them four tests raise ``FileNotFoundError`` naming
  a path inside this checkout that has never existed on this machine, which
  reads as a broken checkout rather than a missing asset.

So each tier gets a gate that names the concrete breakage, and each gate
fails closed.  The marker discipline is gpuwm's, deliberately: a convention
that depends on every author remembering a decorator fails open, and gpuwm
measured what that costs -- 34 CUDA gates once compiled and ran on a machine
that had been declared off limits, because an unmarked test is not excluded
by ``-m "not gpu"``.  Detection here is by AST, and an explicit marker is
additive rather than the only route in.
"""

from __future__ import annotations

import ast
import os
from pathlib import Path
import re
from typing import Iterable

import pytest

# Kernel numerics for the battery (fast is the door default, strict is the opt-in).
# The battery's compile-option, oracle and replay tests pin the strict route, the one that is bitwise to
# native MPAS, so the battery names strict, and so does every subprocess it starts.  Tests of the fast
# default select it themselves (test_numerics.py).
os.environ["GPUWM_HEX_NUMERICS"] = "strict"
os.environ["GPUWM_NUMERICS"] = "strict"
# The mesh cache (hexcore.mesh_cache, on by default under the cache root) is off for the battery: a test's stand-in
# for the mesh stage must never store an entry in the runner's own cache. Its tests name a folder of their own.
os.environ["GPUWM_HEX_MESH_CACHE"] = "off"


ROOT = Path(__file__).resolve().parents[1]

import importlib.util
import sys

# This tree's own src comes first, in this process and in every subprocess a test starts.
# THE BREAKAGE THIS PREVENTS: an installed gpuwm-hex (0.4.x in a shared venv) shadowed the tree's hexcore, and
# tests that start `python -m hexcore.ad.record` (or any `-m hexcore...`) in a subprocess could not find the
# package at all, because sys.path does not travel to a child; test_ad_record_cpu.py failed 5 times on that alone.
_SRC = str(ROOT / "src")
while _SRC in sys.path:
    sys.path.remove(_SRC)
sys.path.insert(0, _SRC)
_inherited = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p and p != _SRC]
os.environ["PYTHONPATH"] = os.pathsep.join([_SRC, *_inherited])

# The engine this tree declares must be the one installed.
# THE BREAKAGE THIS PREVENTS: run on an interpreter with no gpuwm, or an older gpuwm 2.9.12 build without
# gpuwm.backend / gpuwm.hip_backend / gpuwm.gpu_smi, 308 door tests failed on ModuleNotFoundError and hid the
# failures that are real.  One refusal that names the fix replaces those hundreds of tracebacks.
_MISSING_ENGINE = [name for name in ("gpuwm", "gpuwm.backend", "gpuwm.hip_backend", "gpuwm.gpu_smi")
                   if importlib.util.find_spec(name.split(".")[0]) is None
                   or importlib.util.find_spec(name) is None]
if _MISSING_ENGINE:
    raise pytest.UsageError(
        f"this interpreter ({sys.executable}) lacks {', '.join(_MISSING_ENGINE)}: it does not carry the gpuwm "
        "engine this tree declares in pyproject.toml.  Build the test environment with "
        "`sh tools/battery/test_env.sh <venv-dir>` and run pytest with <venv-dir>/bin/python")

# The x4 runner in the layout this tree runs in (tests/_layout.py).
from _layout import RUNNER_PATH  # noqa: E402

import hexcore  # noqa: E402

if Path(hexcore.__file__).resolve().parent != (ROOT / "src" / "hexcore").resolve():
    raise pytest.UsageError(
        f"hexcore resolves to {Path(hexcore.__file__).resolve().parent}, not this tree's src/hexcore: an "
        "installed gpuwm-hex is shadowing the code under test")

from hexcore.device_admission import native_device_floor_bytes  # noqa: E402

#: Free device memory the x4.163842 full-physics tier requires: the same
#: measured floor the driver admits on (the merged-tip x4 peak plus the
#: shared headroom), read from the one admission
#: surface so this gate cannot drift from the gate the run itself applies.
X4_FULL_PHYSICS_BYTES = native_device_floor_bytes()

#: Honoured under both spellings.  A box configured for the engine sets
#: GPUWM_NO_LOCAL_GPU; the port must not quietly ignore that and light up the
#: same card from a different distribution.
_GPU_BAN_VARIABLES = ("GPUWM_HEX_NO_LOCAL_GPU", "GPUWM_NO_LOCAL_GPU")

NO_LOCAL_GPU = any(
    os.environ.get(name, "") not in ("", "0") for name in _GPU_BAN_VARIABLES
)

if NO_LOCAL_GPU:
    # Planted where every route converges.  The marker automation cannot see
    # transitive device contact -- a helper three imports deep that allocates
    # -- and the CUDA runtime can.  An import-level ban was considered and
    # rejected: importing cupy is not the crime, opening the device is.
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"


# The host-preparation cache (hexcore.prep_cache) is off for the battery unless
# a test turns it on for itself.  THE BREAKAGE THIS PREVENTS: a test that
# monkeypatches a helper inside a cached function to provoke a refusal would
# be served the earlier test's stored result for the same mesh, and the
# battery would also write cache entries into the runner's home directory.
# tests/test_prep_cache.py enables it explicitly against a temporary root.
os.environ.setdefault("GPUWM_HEX_PREP_CACHE", "off")
# Kernel caching has its own switch. Keep test compiles out of the user's
# cache as well; cache tests opt in with an isolated directory.
os.environ.setdefault("GPUWM_HEX_KERNEL_PREWARM", "off")
# The host-memory budget keeps its holders host-wide (first_look.budget_holders, /dev/shm): a test session
# keeps its own, so its steps neither wait for nor count another session's.
if "GPUWM_HEX_HOST_BUDGET_DIR" not in os.environ:   # removed at the end: every run left one in the temporary folder
    os.environ["GPUWM_HEX_HOST_BUDGET_DIR"] = __import__("tempfile").mkdtemp(prefix="gpuwm-hex-budget-")
    __import__("atexit").register(__import__("shutil").rmtree, os.environ["GPUWM_HEX_HOST_BUDGET_DIR"], True)

# The MPAS route's first-use physics-resources build is off for the battery.
# THE BREAKAGE THIS PREVENTS: a test that registers hex-cuda slots without a
# packet would fetch upstream tables and run gfortran for minutes, writing into
# the runner's home cache.  Tests that exercise first use replace
# hexcore.mpasphys.resources_build.ensure_packet themselves.
os.environ.setdefault("GPUWM_HEX_PHYSICS_RESOURCES_FIRST_USE", "off")

# A copied checkout can carry another host's queue settings. Tests that
# exercise site configuration supply their own file explicitly.
os.environ.setdefault("HEX_SITE_FILE", os.devnull)


# Process-wide state a door or the physics resolver sets for the rest of ITS process is put back after every test.
# A door sets its run knobs in os.environ for the drivers and rank processes it starts (the forecast door's
# GPUWM_HEX_STORE_HISTORY, a joined host's GPUWM_HEX_PROCESS_TRANSPORT=nccl), and the resolver registers the species
# rows it derives from the engine's plan (hexcore.species_row._ENGINE_ROWS, mp_tempo@900 for tempo_edmf): right for one
# forecast per process, a leak in a battery that runs fourteen thousand tests in one.
# THE BREAKAGE THIS PREVENTS (hex 0.7.0 rehearsal, the installed pair's G0 in one serial process, 27 Nov 2026): seven
# tests that pass alone failed after earlier ones. test_forecast_door left the store-history knob on, so the plain
# default output stream carried swdnb and the ArWen history snapshot asked its stub for a cloud selection;
# test_engine_route_multihost left the halo transport on nccl, so a shared-memory rank test took the NCCL bootstrap;
# test_derived_species_row left mp_tempo@900 registered, so the selector lookup and the frame labels met a row their
# tests never made. tests/test_run_state_restored.py pins the restore.
# The compiles' memory budget is the same kind of state (20 Dec 2026): a gfs_v17 door test left its run's price in
# hexcore.compile_memory, and the compile pool's default read 2 workers where 8 were due.
_RUN_KNOB_PREFIXES = ("GPUWM_", "NCCL_", "BINDER_", "HEX_")
_RUN_KNOB_NAMES = ("CUDA_VISIBLE_DEVICES",)
_DOOR_HISTORY_KNOBS = ("GPUWM_HEX_STORE_HISTORY", "GPUWM_HEX_HISTORY_FIELDS")


def _run_knobs() -> dict[str, str]:
    return {name: value for name, value in os.environ.items()
            if name.startswith(_RUN_KNOB_PREFIXES) or name in _RUN_KNOB_NAMES}


@pytest.fixture(autouse=True)
def _process_run_state_restored():
    knobs = _run_knobs()
    # Each test also starts without the history knobs the forecast door writes for its route (hexcore.store_history),
    # whatever the runner's environment holds; they come back after it with the rest.
    for name in _DOOR_HISTORY_KNOBS:
        os.environ.pop(name, None)
    from hexcore import species_row
    engine_rows = dict(species_row._ENGINE_ROWS)
    from hexcore import compile_memory
    compile_state = [(held, dict(held)) for held in (compile_memory._held_for_run, compile_memory._shared_by)]
    numerics_state = _numerics_state()
    yield
    for held, before in compile_state:
        held.update(before)
    for name in set(_run_knobs()) - set(knobs):
        os.environ.pop(name, None)
    for name, value in knobs.items():
        if os.environ.get(name) != value:
            os.environ[name] = value
    if species_row._ENGINE_ROWS != engine_rows:
        species_row._ENGINE_ROWS.clear()
        species_row._ENGINE_ROWS.update(engine_rows)
    _restore_numerics_state(numerics_state)


# The process numerics mode of hexcore.numerics and of the engine (gpuwm.numerics) is module state, not environment:
# THE BREAKAGE THIS PREVENTS (hex 0.7.7 fold, G0 on the installed pair): since hex asks the engine to agree on one
# mode per process (numerics._check_engine -> gpuwm.numerics.select), the engine mode bound strict by the battery's
# first compile (GPUWM_NUMERICS=strict above) refused every later fast test in the same worker with "process numerics
# is already strict; requested fast needs a fresh process" (shortwave dispatch, GF compile cache, FCT replay, the fast
# front door), and the global door priced a gfs_v17 card under the wrong mode, depending only on test order. Each
# test starts with the engine mode unbound, as in a fresh process (it is read from the environment at the first
# compile), and ends with the numerics state it found.
def _numerics_state():
    from hexcore import numerics as hex_numerics
    try:
        from gpuwm import numerics as engine_numerics
    except ModuleNotFoundError:
        engine_numerics = None
    state = (hex_numerics._mode, hex_numerics._bound,
             engine_numerics, None if engine_numerics is None else getattr(engine_numerics, "_mode", None))
    if engine_numerics is not None and hasattr(engine_numerics, "_mode"):
        engine_numerics._mode = None
    return state


def _restore_numerics_state(state):
    from hexcore import numerics as hex_numerics
    hex_numerics._mode, hex_numerics._bound = state[0], state[1]
    if state[2] is not None and hasattr(state[2], "_mode"):
        state[2]._mode = state[3]


@pytest.fixture
def cpu_physics_phase_release(monkeypatch):
    """Keep CPU transaction fakes independent of CuPy device allocation.

    The phase allocator has its own stand-in-device tests. These callers
    exercise the physics transaction with NumPy arrays and no device.
    """
    from contextlib import nullcontext
    from hexcore import device_memory_release

    monkeypatch.setattr(device_memory_release, "phase_release", lambda name: nullcontext())


def pytest_configure(config: pytest.Config) -> None:
    for line in (
        "gpu: needs a CUDA device and cupy; auto-applied to any test whose "
        "module or function imports cupy",
        "bigcard: needs the x4.163842 full-physics free-memory floor "
        f"({X4_FULL_PHYSICS_BYTES / 1024**3:.1f} GiB, the re-derived "
        "measured requirement)",
        "assets: needs the byte-pinned mesh/static/init/native-authority "
        "files, which ship with no fetch path",
        "slow: minutes rather than seconds",
    ):
        config.addinivalue_line("markers", line)


# ---------------------------------------------------------------------------
# tier 1: the GPU marker, detected rather than declared
# ---------------------------------------------------------------------------
def _cupy_scope(source: str) -> tuple[bool, frozenset[str]]:
    """Return ``(whole_module, {function names})`` that reach cupy.

    Per-function rather than per-file because one file in gpuwm carried a
    single cupy import at line 1548 while its other two hundred tests
    deliberately stubbed cupy out; marking the whole module would have
    excluded them all from every CPU run.
    """

    try:
        tree = ast.parse(source)
    except SyntaxError:  # pragma: no cover - a broken test file fails louder
        return False, frozenset()

    def _touches(node: ast.AST) -> bool:
        for child in ast.walk(node):
            if isinstance(child, ast.Import):
                if any(alias.name.split(".")[0] == "cupy" for alias in child.names):
                    return True
            elif isinstance(child, ast.ImportFrom):
                if (child.module or "").split(".")[0] == "cupy":
                    return True
            elif isinstance(child, ast.Call):
                function = child.func
                name = getattr(function, "attr", None) or getattr(function, "id", None)
                if name == "importorskip" and child.args:
                    first = child.args[0]
                    if isinstance(first, ast.Constant) and first.value == "cupy":
                        return True
        return False

    module_level: list[ast.AST] = [
        node
        for node in tree.body
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    ]
    whole_module = any(_touches(node) for node in module_level)

    functions: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            # Some device tests reach CUDA through a helper. Their explicit
            # ownership check must still put them on the gpu selector.
            owned = any(isinstance(part, ast.Constant) and part.value == "HEX_TEST_CUDA"
                        for decorator in node.decorator_list for part in ast.walk(decorator))
            if owned or _touches(node):
                functions.add(node.name)
    return whole_module, frozenset(functions)


# ---------------------------------------------------------------------------
# tier 4: the measurement receipts under evidence/
#
# A shipped number in this tree is checked against the receipt that produced
# it -- the ledger a footprint row was fitted from, the contract run an
# admission anchor was earned by.  Those receipts live under `evidence/`, and
# `evidence/` is deliberately HELD OUT of every published surface: it carries
# home-directory paths and node labels.  The assembled public tree drops it,
# and the sdist packs exactly one member of it.
#
# THE BREAKAGE THIS GATE PREVENTS, measured 2026-08-27 on two independent
# surfaces: 30 of these tests failed on an assembled public tree
# (evidence/assembly-rehearsal-20260827/) and about 28 in a fresh-venv run of
# the sdist a user unpacks (evidence/xmachine-20260827/).  `ci.yml` runs on
# push, so the first public act would have gone red on the release commit --
# every one of them raising FileNotFoundError on a path inside the checkout
# that never existed on the reader's machine, which reads as a broken
# distribution rather than a record that does not travel.
#
# THE DISCRIMINATOR IS THE DISTRIBUTION, NOT THE FILE, and that is the whole
# design.  "This tree does not carry its receipts" is a skip.  "This tree
# carries its receipts and the one this row names is not among them" is a
# FAILURE, and it is exactly the defect the anchor gates were written to
# catch: a row citing a measurement nobody can check.  A per-file existence
# test would collapse the two into one answer and retire a real gate while
# looking like it fixed a packaging problem.
# ---------------------------------------------------------------------------
RECEIPTS = ROOT / "evidence"

#: The one member of `evidence/` that travels.  MANIFEST.in packs it by name
#: because README.md and docs/source-matrix.md link it: it is what tells a
#: reader that an `evidence/...` reference names the IDENTITY of a
#: measurement rather than a file they are missing.  Its presence therefore
#: says nothing about whether the receipts themselves are here, which is why
#: it is excluded from the question below rather than answering it.
RECEIPT_POINTER = "EVIDENCE.md"


def receipts_carried() -> bool:
    """Does THIS tree carry the measurement receipts at all?"""

    if not RECEIPTS.is_dir():
        return False
    return any(entry.name != RECEIPT_POINTER for entry in RECEIPTS.iterdir())


RECEIPTS_ABSENT_REASON = (
    "this tree does not carry the measurement receipts under evidence/.  "
    "They are held out of every published surface on purpose -- the receipts "
    "carry home-directory paths and node labels -- so the assembled public "
    "tree drops the directory and the sdist packs only "
    f"evidence/{RECEIPT_POINTER}, the pointer that explains the convention.  "
    "This test reads a receipt to check a shipped number against the "
    "measurement that produced it, and with the receipt absent there is "
    "nothing to check.  A HELD-OUT RECORD, NOT A BROKEN CHECKOUT: in a tree "
    "that does carry its receipts this same test fails rather than skips "
    "when the one it names is missing"
)


@pytest.fixture
def receipts() -> Path:
    """The receipt tree, or a skip that says why it is not here.

    Requesting this fixture is how a test declares "I read a receipt".  It is
    a fixture rather than a marker so that the gate travels with the test
    function that needs it and cannot be applied to a whole module by
    accident -- three of the six files involved have members that must keep
    running on a published tree, including the negative controls that assert
    the anchor gates refuse a receipt path which does not exist.
    """

    if not receipts_carried():
        pytest.skip(RECEIPTS_ABSENT_REASON)
    return RECEIPTS


# ---------------------------------------------------------------------------
# tier 2: the byte-pinned authority assets
# ---------------------------------------------------------------------------
_AUTHORITY_LITERAL = re.compile(
    r"^AUTHORITY_PINS[^=]*=\s*(?P<body>\{.*?^\})", re.DOTALL | re.MULTILINE
)


def _authority_relative_paths() -> tuple[str, ...]:
    """The pinned authority paths, read without importing the runner.

    The runner is 163 KB and pulls numpy and netCDF4 at import; paying that
    on every collection to learn nine filenames is not a trade worth making,
    and a conftest that imports the module under test is its own hazard.
    """

    try:
        source = RUNNER_PATH.read_text(encoding="utf-8")
    except OSError:  # pragma: no cover - only outside a checkout
        return ()
    match = _AUTHORITY_LITERAL.search(source)
    if match is None:  # pragma: no cover - the literal moved; fail open loudly
        return ()
    try:
        pins = ast.literal_eval(match.group("body"))
    except (ValueError, SyntaxError):  # pragma: no cover
        return ()
    return tuple(
        str(pin["relative_path"])
        for pin in pins.values()
        if isinstance(pin, dict) and "relative_path" in pin
    )


def _missing_authorities() -> tuple[str, ...]:
    return tuple(
        relative
        for relative in _authority_relative_paths()
        if not (ROOT / relative).is_file()
    )


def _authority_touching_functions(source: str) -> frozenset[str]:
    """Test functions that open a byte-pinned authority file.

    Detected on ``default_authority_paths``, the one accessor that turns a
    pin into a path on disk.  Reading ``AUTHORITY_PINS`` itself is not
    detected and must not be: several tests assert on the pin metadata --
    byte counts, digest shapes -- and those are exactly the tests that should
    keep running on a box with no assets, because they are what proves the
    pins are well formed before anyone spends 6.9 GiB fetching files.
    """

    try:
        tree = ast.parse(source)
    except SyntaxError:  # pragma: no cover
        return frozenset()
    functions: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for child in ast.walk(node):
            if (
                isinstance(child, ast.Attribute)
                and child.attr == "default_authority_paths"
            ) or (isinstance(child, ast.Name) and child.id == "default_authority_paths"):
                functions.add(node.name)
                break
    return frozenset(functions)


# ---------------------------------------------------------------------------
# tier 3: device capacity
# ---------------------------------------------------------------------------
def free_device_bytes() -> int | None:
    """Free memory on device 0, or ``None`` when there is no usable device.

    Answers ``None`` under the ban WITHOUT importing cupy, because importing
    it and asking for a device count is itself device contact and used to
    happen on every pytest invocation on this box.
    """

    if NO_LOCAL_GPU:
        return None
    try:
        import cupy
    except Exception:
        return None
    try:
        if cupy.cuda.runtime.getDeviceCount() < 1:
            return None
        free, _total = cupy.cuda.runtime.memGetInfo()
        return int(free)
    except Exception:  # pragma: no cover - driver present but unusable
        return None


def _bigcard_reason() -> str | None:
    if NO_LOCAL_GPU:
        return (
            "GPU work is banned on this box by "
            f"{'/'.join(_GPU_BAN_VARIABLES)}; the x4.163842 full-physics tier "
            "belongs on the dedicated device"
        )
    free = free_device_bytes()
    if free is None:
        return (
            "no CUDA device with a working cupy is reachable, and the "
            "x4.163842 full-physics tier needs "
            f"{X4_FULL_PHYSICS_BYTES / 1024**3:.1f} GiB of free device "
            "memory (the re-derived measured floor) -- there is nothing "
            "here to hold it"
        )
    if free < X4_FULL_PHYSICS_BYTES:
        return (
            "this card has "
            f"{free / 1024**3:.1f} GiB free and the x4.163842 full-physics "
            "tier needs "
            f"{X4_FULL_PHYSICS_BYTES / 1024**3:.1f} GiB (the measured "
            "floor: the x4 peak plus shared headroom).  It "
            "would not fail a check, it would die inside a CuPy allocation "
            "part-way through a run.  In practice that is a 32 GiB device"
        )
    return None


def pytest_collection_modifyitems(
    config: pytest.Config, items: Iterable[pytest.Item]
) -> None:
    missing = _missing_authorities()
    assets_skip = pytest.mark.skip(
        reason=(
            "byte-pinned authority assets are absent from this checkout "
            f"({len(missing)} of {len(_authority_relative_paths())} missing, "
            f"first: {missing[0] if missing else '-'}).  They are about "
            "6.9 GiB of mesh, static, init and native-history files that "
            "gpuwm-hex ships with no fetch path; they live on the dedicated "
            "node.  This is a missing asset, not a broken checkout"
        )
    )
    gpu_ban_skip = pytest.mark.skip(
        reason=(
            f"{'/'.join(_GPU_BAN_VARIABLES)} is set: GPU work belongs on the "
            "dedicated device"
        )
    )
    bigcard_reason = _bigcard_reason()
    bigcard_skip = (
        pytest.mark.skip(reason=bigcard_reason) if bigcard_reason else None
    )

    # Parametrized tests share source. Parse each module once per collection,
    # rather than once per item in every xdist worker. Keep this cache local:
    # another pytest.main() call may collect edited sources in the same process.
    scopes: dict[Path, tuple[bool, frozenset[str], frozenset[str]]] = {}
    for item in items:
        path = Path(str(getattr(item, "fspath", "")))
        if path not in scopes:
            try:
                source = path.read_text(encoding="utf-8")
            except OSError:  # pragma: no cover
                source = ""
            whole_module, cupy_functions = _cupy_scope(source)
            scopes[path] = (whole_module, cupy_functions,
                            _authority_touching_functions(source))
        whole_module, cupy_functions, authority_functions = scopes[path]
        if whole_module or item.name.split("[")[0] in cupy_functions:
            item.add_marker(pytest.mark.gpu)

        if item.name.split("[")[0] in authority_functions:
            item.add_marker(pytest.mark.assets)

        if NO_LOCAL_GPU and item.get_closest_marker("gpu") is not None:
            item.add_marker(gpu_ban_skip)
        if missing and item.get_closest_marker("assets") is not None:
            item.add_marker(assets_skip)
        if bigcard_skip is not None and item.get_closest_marker("bigcard") is not None:
            item.add_marker(bigcard_skip)


@pytest.fixture(scope="module")
def cpu_adjoint_imports():
    """Permit the CPU adjoint doubles to load before replacing the array backend.

    The gather and tape modules import CuPy even on the CPU leg. Do not
    let this import (or modules retaining it) survive into another test.
    """
    import importlib.util
    import sys
    import numpy as np

    if importlib.util.find_spec("cupy") is not None:
        yield
        return

    before = set(sys.modules)
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, "cupy", np)
        try:
            yield
        finally:
            for name in sorted(set(sys.modules) - before, reverse=True):
                if not name.startswith("hexcore."):
                    continue
                module = sys.modules.pop(name)
                parent, _, key = name.rpartition(".")
                package = sys.modules.get(parent)
                if package and vars(package).get(key) is module:
                    delattr(package, key)
