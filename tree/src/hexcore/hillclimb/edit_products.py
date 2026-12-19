# SPDX-License-Identifier: Apache-2.0
"""Products of ``gpuwm-hex hillclimb edit``: difference maps against the control, a numbers table and tracks.

Maps: each member's and the control's history frames go through ``rw_mpas_convert`` onto one lattice (the products
door's own converter and windows) and each pair of frames through the Rust renderer's run difference
(``rw_wrfbatch --diff-against``, :func:`gpuwm.rustwx.run_renderer_difference`): member minus control, every map on a
zero-centred bar.  Numbers: the same differences read from the native histories (area-weighted over the globe and over
each member's edit window), with the MSLP minimum inside the window, so an agent can read the result without a
picture.  Tracks: the MSLP minimum followed from each vortex edit's centre through the run, member and control.
Experimental, off by default.
"""
from __future__ import annotations

import csv
import datetime as _dt
import json
import math
import re
import shutil
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

#: The maps an edit set can ask for: the renderer's product slug and the native history field its number reads.
#: THE BREAKAGE THE PRODUCT CHOICE PREVENTS (18 Dec 2026, rw_wrfbatch of gpuwm 3.0.16/3.0.17): the renderer's run
#: difference of a composite product with a wind layer (mslp_10m_winds, 500mb_height_winds) differences the 10 m or
#: 500 hPa wind in kt, not the product's fill: a frame with its surface pressure raised 300 Pa gave 0 differing cells
#: under mslp_10m_winds and 2,204 under var:mslp.  So the MSLP and 500 hPa height maps are the renderer's own stored
#: fields (var:mslp in Pa, var:geopotential_height_500hpa in gpm), until it differences a composite product's fill.
#: Fixed in rw_wrfbatch on gpuwm fix/3018-render-fixes (796ae3ac0e; its --abi line names the word
#: difference-composite-fill since 299a9c1579): a renderer whose --abi carries that word draws mslp_10m_winds and
#: 500mb_height_winds (FIXED_COMPOSITES), in hPa and gpm with their own titles; one without it draws the rows below.
MAPS = {
    "mslp": {"product": "var:mslp", "field": "mslp", "units": "hPa", "scale": 0.01},
    "z500": {"product": "var:geopotential_height_500hpa", "field": "height_500hPa", "units": "m", "scale": 1.0},
    "precip": {"product": "total_qpf", "field": "precip_total", "units": "mm", "scale": 1.0},
    "t2m": {"product": "2m_temperature", "field": "t2m", "units": "K", "scale": 1.0},
}
FIXED_COMPOSITES = {"mslp": "mslp_10m_winds", "z500": "500mb_height_winds"}
COMPOSITE_FILL_WORD = "difference-composite-fill"


def map_products(renderer: Path) -> dict[str, dict[str, Any]]:
    """MAPS with the composite products where the renderer differences their fill (its --abi names the word)."""
    import subprocess
    try:
        words = set(subprocess.run([str(renderer), "--abi"], capture_output=True, text=True, timeout=60).stdout.split())
    except (OSError, subprocess.SubprocessError):
        words = set()
    if COMPOSITE_FILL_WORD not in words:
        return MAPS
    return {name: ({**row, "product": FIXED_COMPOSITES[name]} if name in FIXED_COMPOSITES else row)
            for name, row in MAPS.items()}


#: Native names each number may be read from, in order (the history stream's own diagnostics); mslp and
#: height_500hPa are derived when the stream carries neither (:func:`read_numbers`).
FIELD_NAMES = {"mslp": ("mslp", "pmsl", "sea_level_pressure"), "height_500hPa": ("height_500hPa", "z500"),
               "t2m": ("t2m", "t2", "T2"), "precip_total": (("rainnc", "rainc"),)}
LAPSE = 0.0065
NUMBER_METHODS = {
    "mslp": "the history's own MSLP, else the surface pressure reduced to sea level hypsometrically with a 6.5 K/km "
            "lapse from the lowest model level's temperature (the maps draw the renderer's own reduction)",
    "height_500hPa": "the history's own 500 hPa height, else the model-level heights interpolated linearly in log "
                     "pressure to 500 hPa",
    "t2m": "the history's 2 m temperature", "precip_total": "rainc + rainnc since the start"}
#: How far around a member's edits its window reaches (km beyond the edits' own extent).
WINDOW_MARGIN_KM = 1500.0
TRACK_SEARCH_KM = 600.0
#: Members whose maps are drawn at once.
MAP_JOBS = 3
_STAMP = re.compile(r"(\d{4})-(\d{2})-(\d{2})_(\d{2})[.:_](\d{2})[.:_](\d{2})")


# ------------------------------------------------------------------------------------------------ histories
def _start_time(folder: Path) -> _dt.datetime | None:
    start = Path(folder) / "forecast-start.json"
    try:
        text = json.loads(start.read_text(encoding="utf-8"))["start_time"]
        return _dt.datetime.strptime(text, "%Y-%m-%d_%H:%M:%S")
    except (OSError, ValueError, KeyError):
        return None


def history_frames(folder: Path) -> list[tuple[float, Path]]:
    """(lead hours from the run's start, path) of every history frame in a forecast folder, in time order."""
    folder = Path(folder)
    start = _start_time(folder)
    found = []
    for path in sorted(folder.glob("*.nc")):
        if "history" not in path.name:
            continue
        match = _STAMP.search(path.name)
        if not match:
            continue
        valid = _dt.datetime(*map(int, match.groups()))
        found.append((valid, path))
    if not found:
        return []
    start = start or found[0][0]
    return sorted(((v - start).total_seconds() / 3600.0, p) for v, p in found)


def _read(dataset, names) -> np.ndarray | None:
    for name in names:
        if isinstance(name, tuple):
            if all(n in dataset.variables for n in name):
                return sum(_read(dataset, (n,)) for n in name)
            continue
        if name in dataset.variables:
            v = dataset[name]
            v.set_auto_maskandscale(False)
            a = np.asarray(v[...], np.float64)
            return a[0] if v.dimensions and v.dimensions[0] == "Time" else a
    return None


def read_numbers(path: Path, fields: Sequence[str], heights: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """The named fields from one history frame (cells), deriving mslp and the 500 hPa height from the model levels
    when the stream does not carry them (``heights``: the run's model-level mid heights, cells x levels)."""
    from netCDF4 import Dataset
    from ..init_balance import CP, G, P0, RD
    from ..netcdf_lock import NETCDF
    out = {}
    with NETCDF, Dataset(path) as ds:
        for field in fields:
            value = _read(ds, FIELD_NAMES[field])
            if value is None and field in ("mslp", "height_500hPa") and heights is not None:
                pressure = _read(ds, ("pressure",))
                if pressure is None:
                    continue
                if field == "mslp":
                    ps = _read(ds, ("surface_pressure", "psfc"))
                    theta = _read(ds, ("theta",))
                    t_low = theta[:, 0] * (pressure[:, 0] / P0) ** (RD / CP)
                    ground = heights[:, 0] - 0.5 * (heights[:, 1] - heights[:, 0])
                    t_surface = t_low + LAPSE * (heights[:, 0] - ground)
                    value = ps * (1.0 + LAPSE * ground / t_surface) ** (G / (RD * LAPSE))
                else:
                    value = _height_at(pressure, heights, 50000.0)
            if value is not None:
                out[field] = value
    return out


def _height_at(pressure: np.ndarray, heights: np.ndarray, level: float) -> np.ndarray:
    """Heights (cells) where each column's pressure crosses ``level``, linear in log pressure."""
    lnp = np.log(pressure)
    target = math.log(level)
    above = np.argmax(lnp < target, axis=1)              # first level with pressure below the level
    k = np.clip(above, 1, pressure.shape[1] - 1)
    rows = np.arange(pressure.shape[0])
    l0, l1 = lnp[rows, k - 1], lnp[rows, k]
    z0, z1 = heights[rows, k - 1], heights[rows, k]
    t = (target - l0) / np.where(l1 != l0, l1 - l0, 1.0)
    return z0 + t * (z1 - z0)


# ------------------------------------------------------------------------------------------------ geometry
class Lattice:
    """Cell positions and areas of the run's mesh, for windows, weights and minima."""

    def __init__(self, init: Path):
        from netCDF4 import Dataset
        from ..netcdf_lock import NETCDF
        from .edit_geometry import unit_vectors
        with NETCDF, Dataset(init) as ds:
            lat = np.asarray(ds["latCell"][:], np.float64)
            lon = np.asarray(ds["lonCell"][:], np.float64)
            self.area = np.asarray(ds["areaCell"][:], np.float64)
            self.radius = float(getattr(ds, "sphere_radius", 6371229.0))
            zgrid = np.asarray(ds["zgrid"][:], np.float64)
            self.heights = 0.5 * (zgrid[:, 1:] + zgrid[:, :-1])
        self.xyz = unit_vectors(lat, lon)
        self.lat, self.lon = np.degrees(lat), (np.degrees(lon) + 180.0) % 360.0 - 180.0

    def distance_km(self, lat: float, lon: float) -> np.ndarray:
        from .edit_geometry import great_circle, unit_vectors
        c = unit_vectors(math.radians(lat), math.radians(lon))
        return great_circle(self.xyz, np.broadcast_to(c, self.xyz.shape)) * self.radius / 1000.0


def member_window(lattice: Lattice, footprint: np.ndarray) -> dict[str, Any] | None:
    """The member's edit window: the edits' cells' centre and their extent plus WINDOW_MARGIN_KM."""
    if footprint.size == 0:
        return None
    centre = lattice.xyz[footprint].sum(axis=0)
    centre /= np.linalg.norm(centre)
    lat = math.degrees(math.asin(centre[2]))
    lon = math.degrees(math.atan2(centre[1], centre[0]))
    reach = float(lattice.distance_km(lat, lon)[footprint].max()) + WINDOW_MARGIN_KM
    return {"lat": lat, "lon": lon, "radius_km": reach}


def _stats(diff: np.ndarray, area: np.ndarray, mask: np.ndarray | None) -> dict[str, float]:
    if mask is not None:
        diff, area = diff[mask], area[mask]
    if diff.size == 0:
        return {}
    return {"min": float(diff.min()), "max": float(diff.max()),
            "rms": float(np.sqrt(np.sum(area * diff * diff) / np.sum(area))),
            "mean": float(np.sum(area * diff) / np.sum(area)), "max_abs": float(np.abs(diff).max())}


def _minimum(values: np.ndarray, lattice: Lattice, mask: np.ndarray, scale: float) -> dict[str, float] | None:
    if not np.any(mask):
        return None
    cells = np.flatnonzero(mask)
    best = cells[int(np.argmin(values[cells]))]
    return {"value": float(values[best] * scale), "lat": float(lattice.lat[best]), "lon": float(lattice.lon[best])}


# ------------------------------------------------------------------------------------------------ tracks
#: A low is followed while its minimum lies at least this far (hPa) under the mean MSLP of the ring
#: TRACK_RING_KM around it; past that there is no low left to follow and the track ends (it would otherwise wander to
#: whatever minimum the search circle holds: the 5-day set's inserted vortex filled within 12 h and its "track" then
#: jumped 500 km between frames).
TRACK_DEPTH_HPA = 1.0
TRACK_RING_KM = (500.0, 1000.0)


def follow_minimum(frames: Sequence[tuple[float, Path]], lattice: Lattice, lat: float, lon: float,
                   search_km: float = TRACK_SEARCH_KM) -> list[dict[str, float]]:
    """The MSLP minimum followed from (lat, lon): at each frame the lowest MSLP within search_km of the last point,
    while it is a low (TRACK_DEPTH_HPA under its ring)."""
    track = []
    for lead, path in frames:
        values = read_numbers(path, ["mslp"], lattice.heights).get("mslp")
        if values is None:
            break
        near = lattice.distance_km(lat, lon) <= search_km
        found = _minimum(values, lattice, near, 0.01)
        if found is None:
            break
        d = lattice.distance_km(found["lat"], found["lon"])
        ring = (d >= TRACK_RING_KM[0]) & (d <= TRACK_RING_KM[1])
        depth = float(values[ring].mean() * 0.01 - found["value"]) if np.any(ring) else 0.0
        if depth < TRACK_DEPTH_HPA:
            break
        lat, lon = found["lat"], found["lon"]
        track.append({"lead_hours": lead, "lat": lat, "lon": lon, "mslp_hpa": found["value"],
                      "depth_hpa": round(depth, 2)})
    return track


def vortex_starts(row: Mapping[str, Any]) -> list[dict[str, Any]]:
    out = []
    for edit in row.get("edits") or []:
        if edit.get("kind") == "vortex":
            centre = edit.get("centre") or {"lat": edit["edit"]["lat"], "lon": edit["edit"]["lon"]}
            out.append({"action": edit["edit"]["action"], **centre})
    return out


# ------------------------------------------------------------------------------------------------ maps
def _renderer() -> Path:
    from ..render_door import resolve_renderer_exe
    return resolve_renderer_exe(None)


def _converter() -> Path:
    from ..render_door import resolve_convert_exe
    return resolve_convert_exe(None)


def convert(histories: Sequence[Path], *, grid: Path, init: Path, window: str, scratch: Path,
            start: str) -> list[Path]:
    """The converter's frames for ``histories`` on ``window`` (rw_mpas_convert through the render door)."""
    from ..render_door import DEFAULT_MODEL_LABEL, convert_frames
    scratch.mkdir(parents=True, exist_ok=True)
    # The products door's own model label, so a map's header names the model, not the frame format (WRF).
    report, _ = convert_frames(_converter(), histories=list(histories), mesh=grid, scratch=scratch, window=window,
                               field_set="full", simulation_start=start, nc_format="cdf5", init=init,
                               model_label=DEFAULT_MODEL_LABEL, remap="product", jobs=4, explicit_jobs=True)
    frames = sorted((scratch / "frames").glob("wrfout_*"))
    if len(frames) != len(histories):
        names = [f.name for f in frames]
        raise RuntimeError(f"the converter wrote {len(frames)} frames for {len(histories)} histories: {names[:4]}")
    return frames


def _track_overlays(tracks: Mapping[str, list], path: Path) -> Path | None:
    lines, labels = [], []
    colours = {"member": "#d62728", "control": "#1f1f1f"}
    for who, track in tracks.items():
        if len(track) < 2:
            continue
        lines.append({"points": [(p["lat"], p["lon"]) for p in track], "color": colours.get(who, "#1f77b4"),
                      "width": 3})
        last = track[-1]
        labels.append({"lat": last["lat"], "lon": last["lon"],
                       "text": f"{who} {last['mslp_hpa']:.0f} hPa"})
    if not lines:
        return None
    path.write_text(json.dumps({"lines": lines, "labels": labels}) + "\n", encoding="utf-8")
    return path


def draw_differences(member: str, member_frames: Sequence[Path], control_frames: Sequence[Path],
                     leads: Sequence[float], maps: Sequence[str], out: Path, store: Path,
                     overlays: Path | None = None, view: str = "globe") -> list[dict[str, Any]]:
    """Member minus control for each map and lead, filed maps/<member>/<map>/<member>-minus-control_<map>_f<HHH>."""
    from gpuwm.rustwx import run_renderer_difference
    renderer = _renderer()
    table = map_products(renderer)
    drawn = []
    products = ",".join(table[m]["product"] for m in maps if m in table)
    for index, lead in enumerate(leads):
        raw = store / f"raw-{view}-{index:03d}"
        raw.mkdir(parents=True, exist_ok=True)
        pictures, failures, skipped, ranges = run_renderer_difference(
            renderer, list(member_frames), list(control_frames), store_root=store / f"store-{view}",
            out_dir=raw, products=products, labels=(member, "control"), timeidx=index,
            overlays=overlays)
        by_product = {}
        for row in ranges:
            for name in maps:
                slug = table.get(name, {}).get("product", "").replace(":", "_")
                if slug and str(row.get("key", "")).endswith(slug):
                    by_product[table[name]["product"]] = row
        for picture in pictures:
            picture = Path(picture)
            for name in maps:
                if name in table and table[name]["product"].replace(":", "_") in picture.name:
                    suffix = "" if view == "globe" else f"_{view}"
                    target = out / member / name / f"{member}-minus-control_{name}{suffix}_f{int(round(lead)):03d}.png"
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(picture), target)
                    drawn.append({"member": member, "map": name, "view": view, "lead_hours": lead,
                                  "path": str(target), "product": table[name]["product"],
                                  "difference": by_product.get(table[name]["product"])})
                    break
        for failure in failures:
            drawn.append({"member": member, "view": view, "lead_hours": lead, "failed": failure})
        for skip in skipped:
            drawn.append({"member": member, "view": view, "lead_hours": lead, "skipped": list(skip)})
        shutil.rmtree(raw, ignore_errors=True)
    return drawn


# ------------------------------------------------------------------------------------------------ the stage
def product_leads(spec: Mapping[str, Any], available: Sequence[float], restart: float) -> list[float]:
    """Every products.every_hours after the start (after restart_at, where the members' histories begin) and the
    last hour, where the control has a frame."""
    every = float(spec["products"]["every_hours"])
    hours = float(spec["base"]["hours"])
    wanted = set(np.arange(every, hours + 1e-6, every).round(6)) | {round(hours, 6)}
    have = {round(a, 6) for a in available}
    return sorted(h for h in wanted if h in have and h > restart + 1e-6)


def _noise_context(run, ran: Sequence[str], leads: Sequence[float], fields: Sequence[str], lattice: "Lattice",
                   control_cache: Mapping[float, Mapping[str, np.ndarray]]) -> dict[str, Any] | None:
    """The twin's |difference| from the control and its envelope, by map and hour (None when the twin did not run)."""
    from . import edit_noise
    from .edit_spec import NOISE
    if NOISE not in ran:
        return None
    frames = {round(lead, 6): path for lead, path in history_frames(Path(run.rows[NOISE]["paths"]["forecast"]))}
    rings = int((run.spec.get("noise") or {}).get("rings", 2))
    near = edit_noise.neighbours(Path(run.base["init"]), run.base.get("grid") and Path(run.base["grid"]))
    context: dict[str, Any] = {"rings": rings, "twin_abs": {}, "envelope": {}, "masks": {}}
    for lead in leads:
        path = frames.get(round(lead, 6))
        if path is None:
            continue
        twin = read_numbers(path, fields, lattice.heights)
        for key, info in MAPS.items():
            field = info["field"]
            if field in twin and field in control_cache[lead]:
                d = np.abs(twin[field] - control_cache[lead][field]) * info["scale"]
                context["twin_abs"][(key, lead)] = d
                context["envelope"][(key, lead)] = edit_noise.envelope(d, near, rings)
    return context


def _noise_files(run, name: str, lead: float, beyond: Mapping[str, tuple], control: Mapping[str, tuple],
                 context: Mapping[str, Any]) -> None:
    """The native-mesh fields the beyond-noise and envelope maps are drawn from (products-scratch/noise)."""
    from . import edit_noise
    folder = run.out / "products-scratch" / "noise"
    start = _dt.datetime.strptime(run.base["start_time"], "%Y-%m-%d_%H:%M:%S")
    valid = start + _dt.timedelta(hours=float(lead))
    tag = f"f{int(round(lead)):03d}.nc"
    edit_noise.write_mesh_fields(folder / name / tag, beyond, valid, run.base["start_time"])
    if not (folder / "control" / tag).is_file():
        edit_noise.write_mesh_fields(folder / "control" / tag, control, valid, run.base["start_time"])
        # The variable's name is the map's title (the renderer's mesh products read no long_name).
        envelope = {f"{key}_noise_envelope": (context["envelope"][(key, lead)], units)
                    for key, (_, units) in control.items() if (key, lead) in context["envelope"]}
        if envelope:
            edit_noise.write_mesh_fields(folder / "envelope" / tag, envelope, valid, run.base["start_time"])


def make_products(run, ran: Sequence[str]) -> dict[str, Any]:
    """Numbers, tracks and maps for every member that ran, against the control."""
    from . import edit_noise
    from .edit_spec import CONTROL, NOISE
    out = run.out / "products"
    out.mkdir(parents=True, exist_ok=True)
    spec, base = run.spec, run.base
    lattice = Lattice(Path(base["init"]))
    regions = {}
    try:
        with np.load(run.out / "balance-regions.npz") as held:
            regions = {k: np.asarray(held[k]) for k in held.files}
    except OSError:
        pass
    control_frames = history_frames(Path(run.rows[CONTROL]["paths"]["forecast"])) if CONTROL in ran else []
    if not control_frames:
        return {"refused": "the control has no history, so there is nothing to difference against"}
    control_by_lead = {round(lead, 6): path for lead, path in control_frames}
    leads = product_leads(spec, list(control_by_lead), run.restart)
    fields = sorted({MAPS[m]["field"] for m in spec["products"]["maps"] if m in MAPS} | {"mslp"})
    receipt: dict[str, Any] = {"leads_hours": leads, "numbers": [], "tracks": {}, "maps": [], "windows": {}}
    started = time.monotonic()
    control_cache = {lead: read_numbers(control_by_lead[round(lead, 6)], fields, lattice.heights) for lead in leads}
    receipt["number_methods"] = {k: v for k, v in NUMBER_METHODS.items() if k in fields}
    noise = _noise_context(run, ran, leads, fields, lattice, control_cache)
    drawn_keys = [m for m in spec["products"]["maps"] if m in MAPS]
    union = (np.unique(np.concatenate([np.asarray(c, np.int64) for c in regions.values()])) if regions
             else np.zeros(0, np.int64))
    for name in ran:
        if name == CONTROL:
            continue
        row = run.rows[name]
        frames = {round(lead, 6): path for lead, path in history_frames(Path(row["paths"]["forecast"]))}
        # The twin's window is every member's: its maps are read beside theirs.
        footprint = union if name == NOISE else regions.get(name, np.zeros(0, np.int64))
        window = member_window(lattice, footprint)
        receipt["windows"][name] = window
        mask = lattice.distance_km(window["lat"], window["lon"]) <= window["radius_km"] if window else None
        marked: dict[str, np.ndarray] = {}
        for lead in leads:
            path = frames.get(round(lead, 6))
            if path is None:
                continue
            mine = read_numbers(path, fields, lattice.heights)
            theirs = control_cache[lead]
            entry: dict[str, Any] = {"member": name, "lead_hours": lead}
            beyond, control = {}, {}
            for key, info in MAPS.items():
                field = info["field"]
                if field not in mine or field not in theirs:
                    continue
                diff = (mine[field] - theirs[field]) * info["scale"]
                entry[f"{key}_diff_{info['units']}"] = {"globe": _stats(diff, lattice.area, None),
                                                        **({"window": _stats(diff, lattice.area, mask)}
                                                           if mask is not None else {})}
                if noise is not None and name != NOISE and (key, lead) in noise["envelope"]:
                    within, numbers = edit_noise.marks(diff, noise["envelope"][(key, lead)],
                                                       noise["twin_abs"][(key, lead)], lattice.area, mask)
                    entry.setdefault("noise", {"rings": noise["rings"]})[key] = numbers
                    marked[f"{key}_f{int(round(lead)):03d}"] = within
                    if key in drawn_keys:
                        held = theirs[field] * info["scale"]
                        beyond[key] = (np.where(within, held, mine[field] * info["scale"]), info["units"])
                        control[key] = (held, info["units"])
            if beyond:
                _noise_files(run, name, lead, beyond, control, noise)
            if "mslp" in mine and mask is not None:
                entry["window_mslp_minimum_hpa"] = {"member": _minimum(mine["mslp"], lattice, mask, 0.01),
                                                    "control": _minimum(theirs["mslp"], lattice, mask, 0.01)}
            receipt["numbers"].append(entry)
        if marked:
            (out / "noise").mkdir(exist_ok=True)
            np.savez_compressed(out / "noise" / f"{name}-within-noise.npz", **marked)
            receipt.setdefault("noise", {}).setdefault("within_noise_files", {})[name] = str(
                out / "noise" / f"{name}-within-noise.npz")
        starts = vortex_starts(row)
        if starts:
            member_frames = sorted((lead, p) for lead, p in frames.items() if lead >= run.restart - 1e-6)
            control_track_frames = [(lead, p) for lead, p in control_frames if lead >= run.restart - 1e-6]
            receipt["tracks"][name] = [
                {**s, "member": follow_minimum(member_frames, lattice, s["lat"], s["lon"]),
                 "control": follow_minimum(control_track_frames, lattice, s["lat"], s["lon"])} for s in starts]
    if noise is not None:
        (out / "noise").mkdir(exist_ok=True)
        np.savez_compressed(out / "noise" / "envelope.npz",
                            **{f"{key}_f{int(round(lead)):03d}": value.astype(np.float32)
                               for (key, lead), value in noise["envelope"].items()})
        summary = receipt.setdefault("noise", {})
        summary.update({
            "rings": noise["rings"], "envelope_file": str(out / "noise" / "envelope.npz"),
            "method": (f"a cell is within noise where the member's |difference| from the control is at or under the "
                       f"noise twin's largest |difference| over the cell and its neighbours {noise['rings']} rings out; "
                       "within_noise_cell_by_cell_area_fraction compares with the twin's own |difference| at the cell"),
            "twin": (run.receipt.get("noise") or {}).get("site")})
        twin_frames = history_frames(Path(run.rows[NOISE]["paths"]["forecast"]))
        if twin_frames and control_frames and abs(twin_frames[0][0] - control_frames[0][0]) < 1e-6:
            try:
                summary["start_frame"] = edit_noise.start_frame_difference(control_frames[0][1], twin_frames[0][1])
            except (OSError, ValueError) as error:
                summary["start_frame"] = {"failed": f"{type(error).__name__}: {error}"}
    receipt["numbers_seconds"] = round(time.monotonic() - started, 1)
    (out / "numbers.json").write_text(json.dumps(receipt["numbers"], indent=2) + "\n", encoding="utf-8")
    _numbers_csv(receipt["numbers"], out / "numbers.csv")
    (out / "tracks.json").write_text(json.dumps(receipt["tracks"], indent=2) + "\n", encoding="utf-8")
    receipt["table"], receipt["tracks_file"] = str(out / "numbers.csv"), str(out / "tracks.json")
    started = time.monotonic()
    try:
        receipt["maps"] = _maps(run, ran, leads, control_by_lead, out, lattice, receipt)
    except Exception as error:  # noqa: BLE001 - the numbers and tracks stand; the maps' failure is named
        receipt["maps_failed"] = f"{type(error).__name__}: {error}"
    receipt["maps_seconds"] = round(time.monotonic() - started, 1)
    return receipt


def _maps(run, ran, leads, control_by_lead, out: Path, lattice: Lattice, receipt) -> list[dict[str, Any]]:
    """Every member's difference maps, members side by side (MAP_JOBS at once; each conversion and render is a Rust
    process of its own)."""
    from concurrent.futures import ThreadPoolExecutor
    from .edit_spec import CONTROL
    spec, base = run.spec, run.base
    maps = [m for m in spec["products"]["maps"] if m in MAPS]
    if not maps or not leads:
        return []
    view = spec["products"]["view"]
    scratch = run.out / "products-scratch"
    start = base["start_time"]
    grid, init = Path(base["grid"]), Path(base["init"])
    control_histories = [control_by_lead[round(lead, 6)] for lead in leads]
    control_globe = (convert(control_histories, grid=grid, init=init, window="global-mesh",
                             scratch=scratch / "globe" / CONTROL, start=start) if view in ("globe", "both") else None)

    def member_maps(name: str) -> list[dict[str, Any]]:
        drawn: list[dict[str, Any]] = []
        frames = {round(lead, 6): path for lead, path in history_frames(Path(run.rows[name]["paths"]["forecast"]))}
        histories = [frames[round(lead, 6)] for lead in leads if round(lead, 6) in frames]
        if len(histories) != len(leads):
            return [{"member": name, "failed": "the member's history lacks a product hour"}]
        views: list[tuple[str, list[Path], list[Path]]] = []
        if control_globe is not None:
            views.append(("globe", convert(histories, grid=grid, init=init, window="global-mesh",
                                           scratch=scratch / "globe" / name, start=start), control_globe))
        window = receipt["windows"].get(name)
        if view in ("edits", "both") and window:
            width = int(min(2.0 * window["radius_km"], 9000.0))
            spec_window = (f"region-latlon:{window['lat']:.3f},{window['lon']:.3f},{width},{int(width * 0.7)}")
            views.append(("edits",
                          convert(histories, grid=grid, init=init, window=spec_window,
                                  scratch=scratch / f"edits-{name}" / name, start=start),
                          convert(control_histories, grid=grid, init=init, window=spec_window,
                                  scratch=scratch / f"edits-{name}" / CONTROL, start=start)))
        tracks = receipt["tracks"].get(name) or []
        for tag, mine, control in views:
            drawn += draw_differences(name, mine, control, leads, maps, out / "maps", scratch / "render" / f"{name}-{tag}",
                                      view=tag)
            if tracks and "track" in spec["products"]["maps"]:
                overlay = _track_overlays({"member": tracks[0]["member"], "control": tracks[0]["control"]},
                                          scratch / f"track-{name}-{tag}.json")
                if overlay is None:
                    continue
                for item in draw_differences(name, mine[-1:], control[-1:], leads[-1:], ["mslp"],
                                             scratch / f"track-maps-{name}", scratch / "render" / f"{name}-{tag}-track",
                                             overlays=overlay, view=tag):
                    if item.get("path"):
                        suffix = "" if tag == "globe" else f"_{tag}"
                        target = out / "maps" / name / "track" / f"{name}-minus-control_track{suffix}.png"
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.move(item["path"], target)
                        drawn.append({**item, "map": "track", "path": str(target), "lead_hours": None})
        for folder in (scratch / f"edits-{name}", scratch / "globe" / name, scratch / "render" / f"{name}-globe",
                       scratch / "render" / f"{name}-edits"):
            if folder.name != CONTROL:
                shutil.rmtree(folder, ignore_errors=True)
        return drawn

    members = [name for name in ran if name != CONTROL]
    drawn: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=MAP_JOBS, thread_name_prefix="edit-maps") as pool:
        for result in pool.map(member_maps, members):
            drawn += result
        drawn += _noise_maps(run, members, leads, maps, view, out / "maps", scratch, receipt, pool)
    shutil.rmtree(scratch, ignore_errors=True)
    return drawn


def _noise_maps(run, members: Sequence[str], leads: Sequence[float], maps: Sequence[str], view: str, out: Path,
                scratch: Path, receipt: Mapping[str, Any], pool) -> list[dict[str, Any]]:
    """Each member's difference beyond noise (meshdiff against the control, cells within noise drawn as zero) and the
    noise envelope (mesh), on the native mesh, filed beside the members' maps."""
    from . import edit_noise
    from .edit_spec import NOISE
    folder = scratch / "noise"
    if not (folder / "control").is_dir():
        return []
    renderer, grid = _renderer(), Path(run.base["grid"])
    jobs = []
    for lead in leads:
        tag = f"f{int(round(lead)):03d}"
        control = folder / "control" / f"{tag}.nc"
        for name in [m for m in members if m != NOISE] + ["envelope"]:
            subject = folder / name / f"{tag}.nc"
            if not subject.is_file():
                continue
            window = receipt["windows"].get(NOISE if name == "envelope" else name)
            held = _variables(subject)
            present = [m for m in maps if (f"{m}_noise_envelope" if name == "envelope" else m) in held]
            if not present:
                continue
            for scope in (["globe"] if view in ("globe", "both") else []) + (
                    ["edits"] if view in ("edits", "both") and window else []):
                jobs.append((name, lead, tag, subject, control, scope, present,
                             edit_noise.window_bounds(window) if scope == "edits" else None))

    def draw(job) -> list[dict[str, Any]]:
        name, lead, tag, subject, control, scope, present, bounds = job
        envelope = name == "envelope"
        who, kind = (NOISE, "noise-envelope") if envelope else (name, "beyond-noise")
        products = [f"mesh:{m}_noise_envelope" if envelope else f"meshdiff:{m}" for m in present]
        render = scratch / "render" / f"noise-{name}-{scope}-{tag}"
        pictures, failure = edit_noise.render_mesh(
            renderer, products, subject, render, grid=grid, store=render / "store",
            reference=None if envelope else control,
            labels=None if envelope else (f"{name} beyond noise", "control"), bounds=bounds)
        rows: list[dict[str, Any]] = []
        suffix = "" if scope == "globe" else f"_{scope}"
        for m, product in zip(present, products):
            picture = pictures.get(product.replace(":", "_"))
            if picture is None:
                continue
            target = out / who / m / f"{who}-{'envelope' if envelope else 'beyond-noise'}_{m}{suffix}_{tag}.png"
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(picture), target)
            rows.append({"member": who, "map": m, "view": scope, "lead_hours": lead, "path": str(target),
                         "product": product, "kind": kind})
        if failure:
            rows.append({"member": who, "view": scope, "lead_hours": lead, "failed": failure, "kind": kind})
        shutil.rmtree(render, ignore_errors=True)
        return rows

    drawn: list[dict[str, Any]] = []
    for rows in pool.map(draw, jobs):
        drawn += rows
    return drawn


def _variables(path: Path) -> set[str]:
    from netCDF4 import Dataset
    from ..netcdf_lock import NETCDF
    with NETCDF, Dataset(path) as ds:
        return set(ds.variables)


def _numbers_csv(rows: Sequence[Mapping[str, Any]], path: Path) -> None:
    header = ["member", "lead_hours"]
    flat_rows = []
    for row in rows:
        flat = {"member": row["member"], "lead_hours": row["lead_hours"]}
        for key, value in row.items():
            if key.endswith(("_hPa", "_m", "_mm", "_K")) and isinstance(value, dict):
                for scope, stats in value.items():
                    for stat, number in stats.items():
                        flat[f"{key}.{scope}.{stat}"] = number
        for key, block in (row.get("noise") or {}).items():
            if not isinstance(block, dict):
                continue
            for metric in ("within_noise_area_fraction", "within_noise_cell_by_cell_area_fraction"):
                for scope, number in (block.get(metric) or {}).items():
                    flat[f"noise.{key}.{metric}.{scope}"] = number
            for scope, stats in (block.get("beyond_noise") or {}).items():
                if "max_abs" in stats:
                    flat[f"noise.{key}.beyond_noise_max_abs.{scope}"] = stats["max_abs"]
        minimum = row.get("window_mslp_minimum_hpa") or {}
        for who in ("member", "control"):
            if minimum.get(who):
                flat[f"window_mslp_min_{who}_hpa"] = minimum[who]["value"]
                flat[f"window_mslp_min_{who}_lat"] = minimum[who]["lat"]
                flat[f"window_mslp_min_{who}_lon"] = minimum[who]["lon"]
        for key in flat:
            if key not in header:
                header.append(key)
        flat_rows.append(flat)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=header)
        writer.writeheader()
        for flat in flat_rows:
            writer.writerow(flat)


__all__ = ["make_products", "history_frames", "read_numbers", "follow_minimum", "MAPS"]
