# SPDX-License-Identifier: Apache-2.0
"""The evidence report: the question, the experiment chosen and why, the result against the test stated before it
ran, a confidence and its caveats, the maps (Rust renderer), the numbers, and the receipts to run it again.

A conclusion never says more than the experiment showed: the verdict is the stated test's, read from the numbers
here; the words around it come from tables in this file, each tied to the facts that make it true.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from . import investigate_measure as M

REPORT_SCHEMA = "gpuwm-hex.investigate-report/v1"


# ------------------------------------------------------------------------------------------------ locate and measure

def _lead_frame(run: str | Path, plan: Mapping[str, Any]) -> M.Frame:
    return M.read_frame(M.frame_at(Path(run), M.lead_valid(plan["case"]["cycle"], plan["case"]["lead_h"])))


def locate(ctx, step: Mapping[str, Any]) -> dict:
    """Place the question's feature on the case's own run at the lead: the named point or place, else the low whose
    depth differs most from the first truth."""
    plan = ctx.plan
    q = plan["question"]
    frame = _lead_frame(ctx.results["case_run"]["run"], plan)
    kind = q["measure"]["kind"]
    region = q.get("region") or {}
    truths = ctx.results.get("truths", {})
    how = None
    if "auto" in region:
        if not truths:
            lows = M.lows(frame, None, n=1)
            if not lows:
                raise M.MeasureError("no closed low at the lead to measure")
            pick = lows[0]
            how = "the deepest low at the lead (no truth was read)"
        else:
            name, init = next(iter(truths.items()))
            ranked = M.worst_low_errors(frame, M.read_frame(init))
            if not ranked:
                raise M.MeasureError("no forecast low matched a low in the analysis within 800 km")
            pick = ranked[0]["forecast"]
            how = (f"the low whose central pressure differs most from the {name} analysis "
                   f"({ranked[0]['depth_error_hpa']:+.1f} hPa; the next: "
                   + ", ".join(f"{r['forecast']['lat']:.0f},{r['forecast']['lon']:.0f} {r['depth_error_hpa']:+.1f}"
                               for r in ranked[1:4]) + ")")
            ctx.results["ranked_lows"] = ranked
    elif "circle" in region:
        c = region["circle"]
        if kind in ("low_depth", "high_strength"):
            pick = M.centre_near(frame, c["lat"], c["lon"], max(float(c.get("radius_km", 600)), 300.0),
                                 high=kind == "high_strength")
            how = f"the {'highest' if kind == 'high_strength' else 'lowest'} pressure within {c.get('radius_km', 600):g} km of the asked place"
        else:
            pick = {"lat": c["lat"], "lon": c["lon"]}
            how = "the asked place"
    elif "box" in region:
        b = region["box"]
        pick = {"lat": 0.5 * (b["south"] + b["north"]),
                "lon": float(M.wrap180(b["west"] + ((b["east"] - b["west"]) % 360) / 2))}
        how = "the asked box"
    else:
        raise M.MeasureError("the question names no place and its measure is not a low")
    feature = {"lat": float(pick["lat"]), "lon": float(pick["lon"]), "how": how}
    if "mslp_hpa" in pick:
        feature["mslp_hpa"] = pick["mslp_hpa"]
    if kind in ("rain_box", "rain_centroid_lon", "rain_centroid_lat", "t2m_box", "wind10_max", "ps_box"):
        feature["region"] = region if ("box" in region or "circle" in region) else M.box_around(pick["lat"], pick["lon"], 5.0)
    ctx.results["feature"] = feature
    return feature


def _measure_spec(plan: Mapping[str, Any], feature: Mapping[str, Any]) -> dict:
    kind = plan["question"]["measure"]["kind"]
    if kind in ("low_depth", "high_strength"):
        return {"kind": kind, "lat": feature["lat"], "lon": feature["lon"], "search_km": 600.0}
    return {"kind": kind, "region": feature.get("region") or M.box_around(feature["lat"], feature["lon"], 5.0)}


def case_grid(ctx) -> Path | None:
    """The case run's mesh grid, for frames written outside a run folder (restarted members carry no plan)."""
    run = (ctx.results.get("case_run") or {}).get("run")
    return M.run_grid(Path(run) / "forecast" / "x") if run else None


def measure_all(ctx, step: Mapping[str, Any]) -> dict:
    """The measure on every run at the lead and on every truth, each run's error against each truth, and for edited
    members the adjoint's own measure (the box's mean surface pressure) beside the question's."""
    plan = ctx.plan
    feature = ctx.results.get("feature") or locate(ctx, step)
    spec = _measure_spec(plan, feature)
    valid = M.lead_valid(plan["case"]["cycle"], plan["case"]["lead_h"])
    window_start = M.lead_valid(plan["case"]["cycle"], plan["values"].get("window_start_h", 0.0))
    out: dict[str, Any] = {"measure": spec, "valid": valid.strftime("%Y-%m-%dT%H"), "runs": {}, "truths": {}}
    for name, init in ctx.results.get("truths", {}).items():
        f = M.read_frame(init)
        try:
            out["truths"][name] = M.measure(f, spec)
        except M.MeasureError as e:
            out["truths"][name] = {"error": str(e)}
    for label, run in ctx.results.get("runs", {}).items():
        f = _lead_frame(run, plan)
        earlier = None
        if spec["kind"].startswith("rain"):
            earlier = M.read_frame(M.frame_at(Path(run), valid - timedelta(hours=24))) if valid - timedelta(hours=24) >= \
                datetime.strptime(plan["case"]["cycle"], "%Y-%m-%dT%H") else None
        value = M.measure(f, spec, earlier=earlier)
        value["errors"] = [{"truth": t, "error": round(value["value"] - v["value"], 3)}
                           for t, v in out["truths"].items() if "value" in v]
        out["runs"][label] = value
    members = ctx.results.get("restart_members", {}).get("members", [])
    if members:
        box = ctx.results["sensitivity"]["region"] if ctx.results.get("sensitivity") else \
            {"circle": {"lat": feature["lat"], "lon": feature["lon"], "radius_km": 600.0}}
        out["adjoint_measure"] = {"kind": "ps_box", "region": box}
        rows = {}
        grid = case_grid(ctx)
        for m in members:
            f = M.read_frame(M.frame_at(Path(m["run"]) / "forecast" if (Path(m["run"]) / "forecast").is_dir()
                                        else Path(m["run"]), valid), grid=grid)
            rows[m["name"]] = {"ps_box": M.measure(f, {"kind": "ps_box", "region": box})["value"],
                               "question_measure": M.measure(f, spec)}
        ctrl = rows.get("restart-control")
        straight = M.measure(_lead_frame(ctx.results["case_run"]["run"], plan), {"kind": "ps_box", "region": box})["value"]
        out["restart_check"] = {"straight_run_ps_box": straight,
                                "restart_control_ps_box": ctrl["ps_box"] if ctrl else None,
                                "difference": round(ctrl["ps_box"] - straight, 4) if ctrl else None}
        for name, r in rows.items():
            if ctrl and name != "restart-control":
                r["change_ps_box"] = round(r["ps_box"] - ctrl["ps_box"], 4)
                r["change_question_measure"] = round(r["question_measure"]["value"] - ctrl["question_measure"]["value"], 3)
        out["members"] = rows
    if ctx.results.get("case_run") and spec["kind"] in ("low_depth", "high_strength"):
        try:
            out["track"] = M.track_back(ctx.results["case_run"]["run"], valid, feature["lat"], feature["lon"],
                                        start=datetime.strptime(plan["case"]["cycle"], "%Y-%m-%dT%H"))
        except M.MeasureError as e:
            out["track_error"] = str(e)
    path = ctx.qdir / "numbers.json"
    path.write_text(json.dumps(out, indent=2, default=str) + "\n", encoding="utf-8")
    ctx.results["numbers"] = out
    return {"numbers": str(path)}


# ------------------------------------------------------------------------------------------------ the verdict

def judge(plan: Mapping[str, Any], numbers: Mapping[str, Any], results: Mapping[str, Any]) -> dict:
    """The stated test, read from the numbers.  Outcomes: confirmed, rejected, not-judged (a step it needs did not
    give a number; named), described (a template that tests nothing)."""
    rule = plan["test"]["rule"]
    if rule == "targeted_vs_decoy":
        return _judge_targeted(plan, numbers, results)
    if rule == "start_comparison":
        return _judge_starts(plan, numbers)
    if rule == "error_reduced":
        runs = numbers.get("runs") or {}
        base, trial = runs.get(plan["case"]["source"]), runs.get("recipe")
        if not base or not trial or not base.get("errors") or not trial.get("errors"):
            return {"outcome": "not-judged", "why": "the control or the trial gave no error against a truth"}
        factor = float(plan["test"].get("factor", 0.7))
        be = {e["truth"]: e["error"] for e in base["errors"]}
        te = {e["truth"]: e["error"] for e in trial["errors"]}
        ok = all(abs(te[t]) <= factor * abs(be[t]) for t in be if t in te)
        info = results.get("trial") or {}
        return {"outcome": "confirmed" if ok else "rejected", "trial": {"term": info.get("term"), "value": info.get("value"),
                "recipe_id": info.get("recipe_id")},
                "words": (f"Changing alpha_{info.get('term')} to {info.get('value')} moved the error from "
                          + ", ".join(f"{be[t]:+.2f} to {te.get(t, float('nan')):+.2f} against {t}" for t in be)
                          + (": a candidate for the bench." if ok else ": not a candidate."))}
    if rule == "within_spread":
        vals = [r["value"] for r in numbers.get("runs", {}).values()]
        truths = [t["value"] for t in numbers.get("truths", {}).values() if "value" in t]
        if not vals or not truths:
            return {"outcome": "not-judged", "why": "no run or no truth gave a number"}
        inside = all(min(vals) <= t <= max(vals) for t in truths)
        return {"outcome": "confirmed" if inside else "rejected",
                "words": (f"The truth ({', '.join(f'{t:.1f}' for t in truths)}) lies {'inside' if inside else 'outside'} "
                          f"the set's range {min(vals):.1f} to {max(vals):.1f}.")}
    if rule == "detectable_change":
        return {"outcome": "described", "words": "The change is reported against the stated floor in the numbers."}
    if rule == "ci_excludes_zero":
        res = (results.get("bench_score") or {}).get("result") or {}
        comps = res.get("components") or []
        biases = [c for c in comps if c.get("metric") == "bias"]
        if not biases:
            return {"outcome": "not-judged", "why": "the bench scorer returned no bias component for this selection"}
        if any(c.get("n_cases", 0) < 2 or not c.get("ci90") for c in biases):
            return {"outcome": "not-judged", "components": biases,
                    "why": "need at least two scored cases and an interval for each bias"}
        shown = [c for c in biases if c["ci90"][0] > 0 or c["ci90"][1] < 0]
        return {"outcome": "confirmed" if shown else "rejected", "components": biases,
                "words": f"{len(shown)} of {len(biases)} bias components have a 90 % interval that excludes zero."}
    return {"outcome": "described", "words": "This template reports; it tests nothing."}


def _sign(x: float, eps: float) -> int:
    return 0 if abs(x) <= eps else (1 if x > 0 else -1)


def _judge_targeted(plan, numbers, results) -> dict:
    members = numbers.get("members") or {}
    aim = results.get("aim_edits") or {}
    need = [m for m in ("target-plus", "target-minus", "decoy") if m in (plan["values"].get("members") or
                                                                       ["target-plus", "target-minus", "decoy"])]
    missing = [m for m in need if m not in members or "change_ps_box" not in members[m]]
    if missing or not aim:
        return {"outcome": "not-judged", "why": f"members without a number: {', '.join(missing) or 'the aim'}"}
    s = int(aim["target"]["gradient_sign"])
    plus, minus = members["target-plus"]["change_ps_box"], members["target-minus"]["change_ps_box"]
    # members and their restart control restart the same way, so their differences are the edits' alone (a run is
    # deterministic); how far that restart itself is from the straight run is a caveat, not a noise floor
    floor = 0.005
    signs_ok = _sign(plus, floor) == s and _sign(minus, floor) == -s
    out = {"gradient_sign": s, "change_plus_hpa": plus, "change_minus_hpa": minus, "noise_floor_hpa": floor,
           "predicted_plus": aim["target"].get("predicted_change_plus")}
    if "decoy" in members:
        decoy = members["decoy"]["change_ps_box"]
        targeted = 0.5 * (abs(plus) + abs(minus))
        ratio = targeted / max(abs(decoy), floor)
        out.update({"change_decoy_hpa": decoy, "targeted_over_decoy": round(ratio, 2)})
        ok = signs_ok and ratio >= float(plan["test"].get("min_ratio", 3.0))
    else:
        ok = signs_ok
    way = "raises" if s > 0 else "lowers"
    out["outcome"] = "confirmed" if ok else "rejected"
    out["words"] = (f"The gradient says warming the air at {aim['target']['lat']:.1f}, {aim['target']['lon']:.1f} "
                    f"({aim['target']['layer']['bottom_hpa']:.0f} to {aim['target']['layer']['top_hpa']:.0f} hPa) at the "
                    f"window's start {way} the mean surface pressure within 600 km of the low at the lead. The +{aim['delta_k']:g} K member "
                    f"changed it by {plus:+.3f} hPa and the -{aim['delta_k']:g} K member by {minus:+.3f} hPa"
                    + (f"; the same change at the decoy ({aim['decoy']['lat']:.1f}, {aim['decoy']['lon']:.1f}) by "
                       f"{out['change_decoy_hpa']:+.3f} hPa, so the targeted change moved it {out['targeted_over_decoy']:.1f} "
                       "times as much" if "change_decoy_hpa" in out else "") + ".")
    return out


def _judge_starts(plan, numbers) -> dict:
    runs = numbers.get("runs") or {}
    base = plan["case"]["source"]
    if base not in runs or not runs[base].get("errors"):
        return {"outcome": "not-judged", "why": "the base run or its truths gave no number"}
    frac = float(plan["test"].get("caught_fraction", 0.5))
    base_err = {e["truth"]: e["error"] for e in runs[base]["errors"]}
    caught, rows = [], []
    for src, r in runs.items():
        if src == base:
            continue
        errs = {e["truth"]: e["error"] for e in r.get("errors", [])}
        ok = all(abs(errs[t]) <= frac * abs(base_err[t]) for t in base_err if t in errs) and bool(errs)
        rows.append({"start": src, "errors": errs, "caught": ok})
        if ok:
            caught.append(src)
    vals = [r["value"] for r in runs.values()]
    spread = max(vals) - min(vals)
    mean_base = float(np.mean([abs(v) for v in base_err.values()]))
    start_explains = spread >= float(plan["test"].get("start_explains_fraction", 1.0)) * mean_base
    units = runs[base].get("units", "")
    words = (f"This run's error: " + ", ".join(f"{v:+.2f} {units} against the {t} analysis" for t, v in base_err.items())
             + ". " + " ".join(f"From the {r['start']} start: " + ", ".join(f"{v:+.2f} against {t}" for t, v in r["errors"].items())
                               + (" (caught it)." if r["caught"] else " (did not catch it).") for r in rows)
             + f" The starts differ by {spread:.2f} {units}, "
             + ("as much as this run's error or more: the start explains it." if start_explains else
                "less than this run's error: the start does not explain it alone."))
    return {"outcome": "confirmed" if caught else "rejected", "caught_by": caught, "rows": rows,
            "start_spread": round(spread, 3), "base_error_mean_abs": round(mean_base, 3),
            "start_explains": start_explains, "words": words}


def start_levels(sources) -> dict:
    """The pressure levels each start's source carries (data/init-sources.v1.json, first_guess.nfglevels)."""
    try:
        table = json.loads((Path(__file__).resolve().parent.parent / "data" / "init-sources.v1.json").read_text())
    except OSError:
        return {}
    rows = {r["id"]: r for r in table.get("sources", [])}
    out = {}
    for src in sources:
        n = ((rows.get(src) or {}).get("first_guess") or {}).get("nfglevels")
        if n:
            out[src] = n
    return out


def confidence(plan, verdict, numbers, results) -> tuple[str, list[str]]:
    """A confidence (high, medium, low) and the caveats that set it."""
    caveats = ["One case: what holds here is not shown to hold on other days (the bench decides that)."]
    level = 2
    if plan["test"]["rule"] == "ci_excludes_zero":
        count = len(numbers.get("cases", []))
        caveats = [f"Scored {count} dev controls. Intervals describe this sample, separately for each truth.",
                   "The selected latitude band covers all longitudes. A small sample can give a narrow interval."]
        level = 1
    if plan["test"]["rule"] == "targeted_vs_decoy":
        grad = (results.get("sensitivity") or {})
        g = next((s.get("gradient") for s in plan["steps"] if s["kind"] == "sensitivity"), {}) or {}
        if not g.get("native", True):
            caveats.append(f"The gradient was taken on the {g.get('row')} mesh from the same start (the machine does not "
                           "hold the gfs_v17 adjoint at the case's mesh): it is used for direction only; the edits and "
                           "their effect are the 60 km model's own.")
            level = min(level, 2)
        caveats.append("The window starts from the run's own dycore state, vapour and condensate at hour "
                       f"{plan['values']['window_start_h']:g}; its physics' land, sea-surface and ozone start is built "
                       "from the GFS analysis the run started from, dated at that hour.")
        caveats.append(f"The adjoint covers hours {plan['values']['window_start_h']:g} to {plan['case']['lead_h']:g} (the "
                       "window the gradient is measured trustworthy over, about 3 h): it names what in the state "
                       f"{plan['values']['window_h']:g} h before drives the measure, not what started the error days before.")
        v = (grad.get("verdict") or "").upper()
        if v and v not in ("PASS", "AGREES TO FIRST ORDER"):
            caveats.append(f"The gradient's own check read {v}; the edits test the direction it gave directly in "
                           "the 60 km model.")
            level = min(level, 1)
        rc = (numbers.get("restart_check") or {}).get("difference")
        if rc is not None and abs(rc) >= 0.05:
            caveats.append(f"The restart itself moves the measure {rc:+.2f} hPa from the straight run; every member is "
                           "compared with that same restart unedited, so the changes are the edits' own.")
        if (results.get("aim_edits") or {}).get("gradient_offered") is False:
            caveats.append("The temperature gradient that placed the edits was withheld by the door's own check "
                           f"(read from {Path(results['aim_edits']['gradient_file']).name}); it was used for "
                           "direction only, and the members are the test of it.")
            level = min(level, 1)
        if verdict.get("outcome") == "confirmed" and verdict.get("targeted_over_decoy", 0) >= 10:
            level = min(level + 1, 3) if g.get("native", True) else level
    if plan["test"]["rule"] == "start_comparison":
        caveats.append("Truth is an analysis, not observations; a GFS analysis is closer to a GFS start than to "
                       "another centre's, which favours the GFS start slightly.")
        levels = start_levels([s["source"] for s in plan["steps"] if s["kind"] == "base"])
        if len(set(levels.values())) > 1:
            caveats.append("The starts carry different vertical detail into the same 55-level model: "
                           + ", ".join(f"{src} {n} pressure levels" for src, n in levels.items())
                           + " (the init-source table's first guess).")
        rows = verdict.get("rows") or []
        if rows and len({t for r in rows for t in r["errors"]}) < 2:
            level = min(level, 1)
            caveats.append("Judged against one analysis only.")
    if verdict.get("outcome") == "not-judged":
        level = 0
    if verdict.get("outcome") == "described":
        return "not graded (nothing was tested)", caveats
    return ["not judged", "low", "medium", "high"][level], caveats


# ------------------------------------------------------------------------------------------------ maps

MSLP_COLOURS = [[49, 54, 149], [69, 117, 180], [116, 173, 209], [171, 217, 233], [224, 243, 248], [255, 255, 191],
                [254, 224, 144], [253, 174, 97], [244, 109, 67], [215, 48, 39], [165, 0, 38]]
DIVERGING = [[5, 48, 97], [33, 102, 172], [67, 147, 195], [146, 197, 222], [209, 229, 240], [247, 247, 247],
             [253, 219, 199], [244, 165, 130], [214, 96, 77], [178, 24, 43], [103, 0, 31]]


#: Mean sea-level pressure over ground higher than this is a reduction, not weather: its cells are left blank on a
#: map (the standard products draw no isobars there either).  THE BREAKAGE THIS PREVENTS: Greenland's ice sheet
#: showed blocks of +-10 hPa "error" on every MSLP difference map of the 18 Dec proof.
MSLP_TERRAIN_M = 1500.0


def mask_high_ground(values, frame: "M.Frame"):
    v = np.asarray(values, float).copy()
    if frame.terrain_m is not None:
        v[frame.terrain_m > MSLP_TERRAIN_M] = np.nan
    return v


def draw(out: Path, frame_lat, frame_lon, values, *, variable: str, title: str, units: str, valid: datetime,
         diverging: bool, bounds: str | None = None, overlays: dict | None = None, step_deg: float = 0.5,
         levels: Sequence[float] | None = None) -> dict:
    """A cell field drawn by the Rust renderer: GPU nearest-cell remap onto a lat-lon grid, gpuwm's Rust NetCDF
    plane, rw_wrfbatch --cf.  No field is drawn in Python."""
    import cupy as cp
    from gpuwm.rustwx import run_cf_renderer
    from ..ad_doors import write_cf_plane
    from ..ocean_products import physical_renderer
    from ..s2s_products import product_grid
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    renderer = physical_renderer()
    yy, xx, index = product_grid(cp, np.radians(np.asarray(frame_lat, float)), np.radians(np.asarray(frame_lon, float)), step_deg)
    plane = cp.asarray(np.asarray(values, np.float32))[index].reshape(yy.shape)
    vals = np.asarray(values, float)
    vals = vals[np.isfinite(vals)]
    if levels is None:
        if diverging:
            top = float(np.percentile(np.abs(vals), 99.5)) or 1.0
            mag = 10 ** math.floor(math.log10(top))
            top = math.ceil(top / mag * 2) / 2 * mag
            levels = [round(top * (i - 5.5) / 5.5, 6) for i in range(12)]
        else:
            lo, hi = np.percentile(vals, [0.5, 99.5])
            lo, hi = 4 * math.floor(lo / 4), 4 * math.ceil(hi / 4)
            stepv = max(4, 4 * math.ceil((hi - lo) / 11 / 4))
            levels = [lo + stepv * i for i in range(12)]
    colours = DIVERGING if diverging else MSLP_COLOURS
    table = out / f"cf-{variable}.json"
    table.write_text(json.dumps([{"names": [variable], "standard_names": [], "product": variable, "title": title,
                                  "default_units": units, "display_units": units, "unit_factors": {units: 1},
                                  "scale": {"levels": list(levels), "colors": colours}}], indent=1))
    data = out / f"{variable}.nc"
    clipped = cp.where(cp.isfinite(plane), cp.clip(plane, levels[0], levels[-1]), cp.float32(cp.nan))
    write_cf_plane(data, cp, yy, xx, valid, variable, units, clipped, "gpuwm-hex investigate")
    ov = None
    if overlays:
        ov = out / f"{variable}.overlays.json"
        ov.write_text(json.dumps(overlays) + "\n", encoding="utf-8")
    images = out / f"map-{variable}"
    receipt = out / f"{variable}.render.json"
    rc = run_cf_renderer(renderer, data, variable=variable, out_dir=images, valid=valid.strftime("%Y-%m-%dT%H:%M:%S") + "Z",
                         bounds=bounds or "-180,180,-89,89", table=table, size=(1100, 760), receipt=receipt,
                         overlays=ov)
    pictures = sorted(str(p.resolve()) for p in images.rglob("*.png"))
    if rc != 0 or not pictures:
        raise RuntimeError(f"the Rust renderer failed for {variable}: rc={rc}")
    return {"variable": variable, "title": title, "images": pictures, "plane": str(data), "levels": list(levels),
            "render_receipt": str(receipt), "bounds": bounds or "globe"}


def view_bounds(lat: float, lon: float, half_lat: float = 14.0, aspect: float = 1100.0 / 760.0) -> str:
    """A view about a point with the map frame's own aspect (the renderer widens a view that is not, and a view
    asked 151 by 44 degrees at 62 N was drawn from the equator to the pole)."""
    half_lon = min(170.0, half_lat * aspect / max(math.cos(math.radians(lat)), 0.35))
    w, e = lon - half_lon, lon + half_lon
    return f"{w:.1f},{e:.1f},{max(-89.0, lat - half_lat):.1f},{min(89.0, lat + half_lat):.1f}"


def _marks(points: Sequence[Mapping[str, Any]], box: Mapping[str, Any] | None = None,
           rings: Sequence[Mapping[str, Any]] = (), track: Sequence[Mapping[str, Any]] = ()) -> dict:
    out: dict[str, list] = {"points": [], "labels": [], "lines": [], "rings": []}
    for p in points:
        out["points"].append({"lat": p["lat"], "lon": p["lon"], "color": p.get("color", "#000000"), "radius_px": 7,
                              "width_px": 3, "shape": p.get("shape", "circle")})
        if p.get("text"):
            out["labels"].append({"lat": p["lat"] + 1.2, "lon": p["lon"], "text": p["text"]})
    if box:
        b = box["box"] if "box" in box else box
        pts = [(b["south"], b["west"]), (b["south"], b["east"]), (b["north"], b["east"]), (b["north"], b["west"]),
               (b["south"], b["west"])]
        out["lines"].append({"points": pts, "color": "#202020", "width": 2})
    for r in rings:
        out["rings"].append({"lat": r["lat"], "lon": r["lon"], "radii_km": [r["radius_km"]], "color": r.get("color", "#000000"),
                             "width": 3})
    if len(track) > 1:
        out["lines"].append({"points": [(t["lat"], t["lon"]) for t in track], "color": "#c01818", "width": 3})
    return {k: v for k, v in out.items() if v}


def draw_maps(ctx, step: Mapping[str, Any]) -> dict:
    plan = ctx.plan
    numbers = ctx.results.get("numbers") or {}
    feature = ctx.results.get("feature") or {}
    valid = M.lead_valid(plan["case"]["cycle"], plan["case"]["lead_h"])
    mdir = ctx.qdir / "maps"
    drawn: list[dict] = []
    bounds = view_bounds(feature["lat"], feature["lon"]) if feature else None
    track = numbers.get("track") or []
    truth_name, truth_init = next(iter(ctx.results.get("truths", {}).items()), (None, None))
    truth = M.read_frame(truth_init) if truth_init else None
    tmark = []
    if truth is not None and plan["question"]["measure"]["kind"] in ("low_depth", "high_strength"):
        tv = numbers.get("truths", {}).get(truth_name, {}).get("centre")
        if tv:
            tmark = [{"lat": tv["lat"], "lon": tv["lon"], "color": "#000000", "shape": "square",
                      "text": f"{truth_name} analysis {tv['mslp_hpa']:.0f}"}]
    lv = f"+{plan['case']['lead_h']:g} h, valid {valid:%Y-%m-%d %HZ}"
    wanted = set(step.get("maps", []))
    runs = ctx.results.get("runs", {})

    def fmark(label):
        c = (numbers.get("runs", {}).get(label) or {}).get("centre")
        return [{"lat": c["lat"], "lon": c["lon"], "color": "#c01818", "text": f"{label} start {c['mslp_hpa']:.0f}"}] if c else []

    if wanted & {"field_at_lead", "field_each_start"}:
        labels = list(runs) if "field_each_start" in wanted else [plan["case"]["source"]]
        for label in labels:
            f = _lead_frame(runs[label], plan)
            drawn.append(draw(mdir, f.lat, f.lon, mask_high_ground(f.mslp_hpa, f), variable=f"mslp_{label}",
                              title=f"Mean sea-level pressure, 60 km gfs_v17 from the {label} start, {lv}", units="hPa",
                              valid=valid, diverging=False, bounds=bounds,
                              overlays=_marks(fmark(label) + tmark, track=track if label == plan["case"]["source"] else ())))
        if truth is not None:
            drawn.append(draw(mdir, truth.lat, truth.lon, mask_high_ground(truth.mslp_hpa, truth), variable=f"mslp_{truth_name}_analysis",
                              title=f"Mean sea-level pressure, {truth_name} analysis on the same mesh (truth only), "
                                    f"valid {valid:%Y-%m-%d %HZ}", units="hPa", valid=valid, diverging=False,
                              bounds=bounds, overlays=_marks(tmark)))
    if wanted & {"error_at_lead", "error_each_start"} and truth is not None:
        labels = list(runs) if "error_each_start" in wanted else [plan["case"]["source"]]
        for label in labels:
            f = _lead_frame(runs[label], plan)
            drawn.append(draw(mdir, f.lat, f.lon, mask_high_ground(f.mslp_hpa - truth.mslp_hpa, f), variable=f"mslp_error_{label}",
                              title=f"MSLP error: the {label} start's forecast minus the {truth_name} analysis, {lv}",
                              units="hPa", valid=valid, diverging=True, bounds=bounds,
                              overlays=_marks(fmark(label) + tmark)))
    if "start_minus_start" in wanted and len(runs) >= 2:
        a, b = list(runs)[:2]
        fa, fb = _lead_frame(runs[a], plan), _lead_frame(runs[b], plan)
        drawn.append(draw(mdir, fa.lat, fa.lon, mask_high_ground(fa.mslp_hpa - fb.mslp_hpa, fa), variable=f"mslp_{a}_minus_{b}",
                          title=f"MSLP: the {a} start's forecast minus the {b} start's, {lv}", units="hPa", valid=valid,
                          diverging=True, bounds=bounds, overlays=_marks(fmark(a) + fmark(b))))
    if "sensitivity" in wanted and ctx.results.get("sensitivity") and ctx.results.get("aim_edits"):
        from .investigate_steps import _gradient_field, find_gradient_file
        aim = ctx.results["aim_edits"]
        name, g = _gradient_field(find_gradient_file(Path(ctx.results["sensitivity"]["out"])))
        g = np.squeeze(g)
        start = M.read_frame(Path(ctx.results["midrun_start"]["start"]) / "init" / "init.nc")
        if g.shape[0] != start.lat.size:
            g = g.T
        k0, k1 = aim["target"]["levels_1based"]
        layer = g[:, k0 - 1:k1].sum(axis=1)
        when = M.lead_valid(plan["case"]["cycle"], plan["values"]["window_start_h"])
        grad = next(s.get("gradient") for s in plan["steps"] if s["kind"] == "sensitivity")
        rings = [{"lat": aim["target"]["lat"], "lon": aim["target"]["lon"], "radius_km": aim["radius_km"], "color": "#c01818"},
                 {"lat": aim["decoy"]["lat"], "lon": aim["decoy"]["lon"], "radius_km": aim["radius_km"], "color": "#606060"}]
        drawn.append(draw(mdir, start.lat, start.lon, layer, variable="sensitivity",
                          title=(f"d(mean surface pressure within 600 km of the low at +{plan['case']['lead_h']:g} h) / d(theta_m at "
                                 f"+{plan['values']['window_start_h']:g} h), model levels {k0}-{k1} summed "
                                 f"({grad.get('row')}, {grad.get('label')})"),
                          units=f"{name} summed", valid=when, diverging=True, bounds=bounds,
                          overlays=_marks([{"lat": aim["target"]["lat"], "lon": aim["target"]["lon"], "color": "#c01818", "text": "target"},
                                           {"lat": aim["decoy"]["lat"], "lon": aim["decoy"]["lon"], "color": "#606060", "text": "decoy"}],
                                          rings=rings + [{**ctx.results["sensitivity"]["region"]["circle"], "color": "#202020"}])))
    if "member_minus_control" in wanted and ctx.results.get("restart_members"):
        members = {m["name"]: m for m in ctx.results["restart_members"]["members"]}
        ctrl = members.get("restart-control")
        if ctrl:
            grid = case_grid(ctx)
            fc = M.read_frame(M.frame_at(Path(ctrl["run"]) / "forecast", valid), grid=grid)
            for name, m in members.items():
                if name == "restart-control":
                    continue
                fm = M.read_frame(M.frame_at(Path(m["run"]) / "forecast", valid), grid=grid)
                e = m["edits"][0]["region"]["circle"] if m["edits"] else None
                drawn.append(draw(mdir, fm.lat, fm.lon, mask_high_ground(fm.mslp_hpa - fc.mslp_hpa, fm), variable=f"mslp_{name}_minus_control",
                                  title=f"MSLP: member '{name}' minus the restart control, {lv}", units="hPa",
                                  valid=valid, diverging=True, bounds=bounds,
                                  overlays=_marks([], rings=([{**e, "color": "#c01818"}] if e else []) + (
                                      [{**ctx.results["sensitivity"]["region"]["circle"], "color": "#202020"}]
                                      if ctx.results.get("sensitivity") else []))))
    path = ctx.qdir / "maps.json"
    path.write_text(json.dumps(drawn, indent=2) + "\n", encoding="utf-8")
    ctx.results["maps"] = drawn
    return {"maps": str(path), "count": len(drawn)}


# ------------------------------------------------------------------------------------------------ the report

def build_report(ctx) -> dict:
    plan = ctx.plan
    numbers = ctx.results.get("numbers") or {}
    if plan["test"]["rule"] == "ci_excludes_zero" and ctx.results.get("bench_score"):
        bench = ctx.results["bench_score"]
        numbers = {"cases": bench["cases"], "select": bench["select"], "score": bench["score"]}
    verdict = judge(plan, numbers, ctx.results) if numbers else {"outcome": "not-judged", "why": "no numbers"}
    level, caveats = confidence(plan, verdict, numbers, ctx.results)
    receipts = []
    from .investigate_steps import global_argv
    for step in plan["steps"]:   # a run this plan reused: the command that makes it
        if step.get("cached") and step["kind"] in ("base", "gradient_run", "truth"):
            where = Path(step.get("reuses") or "")
            if step["kind"] == "truth":
                argv = ["gpuwm-hex", "global", "--row", step["row"], "--source", step["source"], "--cycle", step["cycle"],
                        "--hours", "1", "--work-dir", str(where), "--skip", "forecast", "--skip", "products",
                        "--skip", "export", "--skip", "score"]
            else:
                class _Hex:
                    hex = ["gpuwm-hex"]
                argv = global_argv(_Hex, step, where, stage=None)[:-8]   # every stage: drop the processor-only skips
            receipts.append({"step": step["id"], "command": argv, "env": {}, "reused": str(where),
                             "note": "made earlier in this session; this command makes it again"})
    for c in ctx.commands:
        receipts.append({"step": c["step"], "command": c["argv"], "env": c.get("env") or {}})
    report = {
        "schema": REPORT_SCHEMA, "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "question": plan["question"]["text"], "parsed": plan["question"].get("parsed", []),
        "assumed": plan["question"].get("assumed", []), "kind": plan["kind"], "template": plan["template"],
        "experiment": plan["title"], "why": plan["why"], "case": plan["case"],
        "feature": ctx.results.get("feature"), "test": plan["test"], "result": verdict,
        "confidence": level, "caveats": caveats, "maps": ctx.results.get("maps", []), "numbers": numbers,
        "steps": ctx.results.get("_steps", []), "receipts": receipts, "no_future_data": plan["no_future_data"],
        "quote": plan["quote"], "spent_s": ctx.results.get("_spent"), "status": ctx.results.get("_status", "done"),
        "follow_up": ctx.results.get("_follow_up"),
    }
    (ctx.qdir / "report.json").write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    (ctx.qdir / "report.md").write_text(markdown(report, ctx.qdir), encoding="utf-8")
    return report


def _rel(path: str, root: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path)


def markdown(r: Mapping[str, Any], root: Path) -> str:
    L = [f"# {r['question']}", ""]
    case = r["case"]
    L += [f"Case: {case['mesh']} gfs_v17 from the {case['source']} start of {case['cycle']}Z, lead {case['lead_h']:g} h "
          f"(valid {case['valid']}Z).", ""]
    if r.get("feature"):
        f = r["feature"]
        L += [f"Measured at {f['lat']:.1f}, {f['lon']:.1f}: {f['how']}.", ""]
    if r.get("assumed"):
        L += ["Assumed (not in the question): " + "; ".join(r["assumed"]) + ".", ""]
    L += ["## The experiment and why", "", f"**{r['experiment']}.** {r['why']}", ""]
    L += ["## Result against the test stated before it ran", ""]
    if r["test"].get("idea"):
        L += [f"The idea tested: {r['test']['idea']}.", ""]
    L += [f"Test: {r['test']['confirm']}", "",
          f"**{r['result'].get('outcome', '').upper()}.** {r['result'].get('words') or r['result'].get('why', '')}", ""]
    L += [f"## Confidence: {r['confidence']}", ""] + [f"- {c}" for c in r["caveats"]] + [""]
    if r.get("maps"):
        L += ["## Maps", ""]
        for m in r["maps"]:
            for img in m["images"][:1]:
                L += [f"![{m['title']}]({_rel(img, root)})", "", f"*{m['title']}*", ""]
    n = r.get("numbers") or {}
    if n.get("cases"):
        L += ["## Controls", "", ", ".join(n["cases"]), "",
              "| Field | Band | Hour | Truth | Mean bias | 90% interval | Cases |",
              "|---|---|---|---|---|---|---|"]
        for row in r["result"].get("components", []):
            L.append(f"| {row['var']} | {row['region']} | {row['lead_h']} | {row['truth']} | "
                     f"{row['value']} | {row['ci90']} | {row['n_cases']} |")
        L.append("")
    if n.get("runs"):
        unit = next(iter(n["runs"].values())).get("units", "")
        L += ["## Numbers", "", f"Measure: {M.MEASURES.get(n['measure']['kind'], {}).get('words', n['measure']['kind'])}, "
              f"valid {n.get('valid')}Z ({unit}).", ""]
        truths = list(n.get("truths", {}))
        L += ["| run | value | " + " | ".join(f"error vs {t}" for t in truths) + " |",
              "|---|---|" + "---|" * len(truths)]
        for label, v in n["runs"].items():
            errs = {e["truth"]: e["error"] for e in v.get("errors", [])}
            L += [f"| {label} start | {v['value']:.2f} | " + " | ".join(f"{errs.get(t, float('nan')):+.2f}" for t in truths) + " |"]
        for t, v in n.get("truths", {}).items():
            if "value" in v:
                L += [f"| {t} analysis (truth) | {v['value']:.2f} | " + " | ".join("" for _ in truths) + " |"]
        L += [""]
    if n.get("members"):
        L += ["| member | mean surface pressure within 600 km of the low (hPa) | change vs restart control | question's measure | change |",
              "|---|---|---|---|---|"]
        for name, v in n["members"].items():
            L += [f"| {name} | {v['ps_box']:.3f} | {v.get('change_ps_box', 0):+.3f} | {v['question_measure']['value']:.2f} | "
                  f"{v.get('change_question_measure', 0):+.2f} |"]
        rc = n.get("restart_check") or {}
        if rc.get("difference") is not None:
            L += ["", f"Restart check: the restart control differs from the straight run by {rc['difference']:+.4f} hPa "
                      "in the box mean (the floor a member's change is read against)."]
        L += [""]
    if r.get("follow_up"):
        L += ["## Follow-up", "", json.dumps(r["follow_up"]), ""]
    L += ["## Inputs and their times", ""] + [f"- {i['input']}: {i['role']}" for i in r["no_future_data"]["inputs"]] + [""]
    L += ["## Re-run", "", "Each command, in order (the card runner prefix, if any, is part of the command):", ""]
    for c in r["receipts"]:
        if c.get("reused"):
            L += [f"{c['step']} (reused; {c['note']}):"]
        L += ["```", " ".join(str(w) for w in c["command"]), "```"]
    spent = r.get("spent_s")
    L += ["", f"Quoted: {r['quote']['words']}." + (f" Spent: {spent / 60:.1f} min." if spent else ""), ""]
    return "\n".join(L)


class _Saved:
    """A finished step's view for a step run in its own process: the plan, the question folder and the results."""

    def __init__(self, qdir: Path):
        self.qdir = Path(qdir)
        self.plan = json.loads((self.qdir / "plan.json").read_text(encoding="utf-8"))
        self.results = json.loads((self.qdir / "work" / "results.json").read_text(encoding="utf-8"))


if __name__ == "__main__":   # python -m hexcore.hillclimb.investigate_report maps QDIR STEP_ID
    import sys
    if len(sys.argv) != 4 or sys.argv[1] != "maps":
        raise SystemExit("usage: python -m hexcore.hillclimb.investigate_report maps QDIR STEP_ID")
    saved = _Saved(Path(sys.argv[2]))
    step = next(s for s in saved.plan["steps"] if s["id"] == sys.argv[3])
    print(json.dumps(draw_maps(saved, step)))
