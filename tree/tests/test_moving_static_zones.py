"""Static zones in a moving case (ask E4, experimental): drawn areas held in every member while the region follows.

THE BREAKAGE THESE PREVENT: a moving case carried caps only.  A drawn polygon stopped the frozen-far-field builder
("moving-zone spacing evaluates cap regions only"); a static 3 km cap was taken for the 3 km following core when the
move's rotation was found (the finest cap); a geometry 2 member (the moving case's default) was rebuilt against the
tanh blend of geometry 1, whose spacing is the background a few widths past the cap while the generator's ramp grows
for thousands of km; and a rotated member would have carried the static zones away with the region.
"""
import json
import math

import numpy as np
import pytest

from hexcore import mesh_ask, moving_members as members
from hexcore.moving_author import author_case, mesh_block
from hexcore.moving_case import MovingCaseError, load_case, spec, static_regions
from hexcore.moving_zone import spec_anchor, spec_density, spec_spacing_m, unit_from_deg

POLYGON = {"kind": "polygon", "vertices_deg": [[44.0, -100.0], [44.0, -94.0], [48.0, -94.0], [48.0, -100.0]]}
STATIC = [{"name": "drawn", "shape": POLYGON, "fine_dx_m": 3000.0}]


def _case(tmp_path, zones=STATIC, geometry=None, corridor=False, center=(35.0, -97.0)):
    mesh = mesh_block(3.0, 96.0, 150.0, geometry)
    if zones is not None:
        mesh["static_zones"] = zones
    if corridor:
        mesh["corridor"] = {"cross_track_km": 450.0}
    case = {"start_time": "2026-12-09_00:00:00", "dt_seconds": 18.75, "n_levels": 55,
            "vertical_spec": "tc55-v1.json", "storm": {"initial_center_deg": list(center)}, "mesh": mesh, "hours": 6}
    path = tmp_path / "case.json"
    path.write_text(json.dumps(case))
    return path, case


def test_without_static_zones_the_member_spec_is_unchanged(tmp_path):
    _, case = _case(tmp_path, zones=None)
    assert spec(case, "m", 35.0, -97.0) == {
        "name": "m", "background_km": 96.0,
        "regions": [{"shape": {"kind": "cap", "center_deg": [35.0, -97.0], "radius_km": 150.0},
                     "spacing_km": 3.0, "transition_km": 54.0}]}


def test_static_zones_are_the_same_regions_in_every_member_and_the_core_is_marked(tmp_path):
    _, case = _case(tmp_path)
    a, b = spec(case, "a", 35.0, -97.0), spec(case, "b", 36.0, -95.5)
    statics = static_regions(case)
    assert statics and a["regions"][-len(statics):] == b["regions"][-len(statics):] == statics
    assert not any(r.get("moving") for r in statics)
    # the moving core first: the products door's first view ("Moving core") is the spec's first fine region
    assert [r.get("moving") for r in a["regions"][:-len(statics)]] == [True]
    assert a["regions"][0]["shape"]["center_deg"] == [35.0, -97.0]
    # the static zone is the mesh-ask expansion of the row, under the case's own background and geometry 2, named
    row = {"kind": mesh_ask.ROW_KIND, "background_km": 96.0, "zones": STATIC, "generator": {"geometry": 2}}
    assert statics == [dict(r, name="drawn") for r in mesh_ask.expand(row)["spec"]["regions"]]


def test_the_anchor_is_the_moving_region_not_a_static_cap_as_fine():
    static_cap = {"shape": {"kind": "cap", "center_deg": [46.0, -90.0], "radius_km": 200.0}, "spacing_km": 3.0,
                  "transition_km": 54.0}
    body = {"background_km": 96.0, "regions": [
        static_cap, {"shape": {"kind": "cap", "center_deg": [35.0, -97.0], "radius_km": 150.0}, "spacing_km": 3.0,
                     "transition_km": 54.0, "moving": True}]}
    assert np.allclose(spec_anchor(body), unit_from_deg(35.0, -97.0))
    # without the mark (every spec without static zones) the finest cap, as before
    plain = {"background_km": 96.0, "regions": [body["regions"][1] | {"moving": False}]}
    assert np.allclose(spec_anchor(plain), unit_from_deg(35.0, -97.0))


def test_a_polygon_is_evaluated_through_the_census_field(tmp_path):
    _, case = _case(tmp_path)
    body = spec(case, "a", 35.0, -97.0)
    lat = np.array([46.0, 40.0, 35.0, 0.0])
    lon = np.array([-97.0, -97.0, -97.0, 60.0])
    points = np.stack([unit_from_deg(a, b) for a, b in zip(lat, lon)])
    got = spec_spacing_m(body, points, case["mesh"]["generator"])
    want = 1000.0 * mesh_ask.field_spacing_km({"spec": body, "generator": case["mesh"]["generator"]}, lat, lon)
    assert np.allclose(got, want, rtol=1e-9)
    assert got[0] == pytest.approx(3000.0)        # inside the drawn polygon
    assert got[2] == pytest.approx(3000.0)        # inside the moving core
    assert got[3] == pytest.approx(96000.0)       # the far background


def test_geometry_2_members_are_relaxed_against_the_ramp_not_the_tanh(tmp_path):
    _, case = _case(tmp_path, zones=None)
    body = spec(case, "a", 0.0, 0.0)
    # 1,000 km from the centre: 850 km past the 150 km cap's line, ramp width 54 km doubling in 81 km
    point = unit_from_deg(math.degrees(1000.0 / 6371.229), 0.0)[None, :]
    assert spec_spacing_m(body, point, {"geometry": 2})[0] == pytest.approx(3000.0 * (1.0 + 850.0 / 81.0), rel=1e-6)
    # geometry 1 (no generator): the tanh blend as it always was, at the background there
    assert spec_spacing_m(body, point)[0] == pytest.approx(96000.0, rel=1e-6)
    assert spec_density(body, point, {"geometry": 2})[0] == pytest.approx((3.0 / 34.48148148) ** 4, rel=1e-6)


def test_geometry_1_caps_keep_the_old_field_bytes():
    body = {"background_km": 48.0, "regions": [
        {"shape": {"kind": "cap", "center_deg": [20.0, -60.0], "radius_km": 300.0}, "spacing_km": 6.0,
         "transition_km": 108.0},
        {"shape": {"kind": "cap", "center_deg": [20.0, -60.0], "radius_km": 200.0}, "spacing_km": 3.0,
         "transition_cells": 18}]}
    rng = np.random.default_rng(3)
    points = rng.normal(size=(64, 3))
    points /= np.linalg.norm(points, axis=1, keepdims=True)
    back = 1.0 / 48000.0
    inv = np.full(len(points), back)
    for region in body["regions"]:
        centre = unit_from_deg(*region["shape"]["center_deg"])
        s = np.arctan2(np.linalg.norm(np.cross(points, centre), axis=-1), points @ centre) - \
            region["shape"]["radius_km"] * 1000.0 / 6371229.0
        width = (region.get("transition_km") or region["transition_cells"] * region["spacing_km"]) * 1000.0 / 6371229.0
        inv = np.maximum(inv, back + (1.0 / (region["spacing_km"] * 1000.0) - back) * 0.5 * (1.0 - np.tanh(s / width)))
    assert np.array_equal(spec_spacing_m(body, points), 1.0 / inv)


def test_static_zones_are_refused_under_geometry_1_and_on_a_corridor(tmp_path):
    path, _ = _case(tmp_path, geometry=1)
    with pytest.raises(MovingCaseError, match="geometry 2"):
        load_case(path)
    path, _ = _case(tmp_path, corridor=True)
    with pytest.raises(MovingCaseError, match="whole-globe"):
        load_case(path)
    path, _ = _case(tmp_path, zones=[{"shape": POLYGON}])
    with pytest.raises(MovingCaseError, match="fine_dx_m"):
        load_case(path)


def test_the_case_door_writes_static_zones_and_refuses_another_background(tmp_path):
    zones = tmp_path / "zones.json"
    zones.write_text(json.dumps({"kind": mesh_ask.ROW_KIND, "zones": STATIC}))
    case = author_case(tmp_path / "c.json", point=(35.0, -97.0), target="low", cycle="2026-12-09T00", fine_km=3.0,
                       background_km=96.0, fine_radius_km=150.0, hours=6.0, static_zones=zones)
    assert case["mesh"]["static_zones"] == STATIC
    assert load_case(tmp_path / "c.json")["mesh"]["static_zones"] == STATIC
    zones.write_text(json.dumps({"background_km": 120.0, "zones": STATIC}))
    with pytest.raises(MovingCaseError, match="one background"):
        author_case(tmp_path / "d.json", point=(35.0, -97.0), target="low", cycle="2026-12-09T00", fine_km=3.0,
                    background_km=96.0, fine_radius_km=150.0, hours=6.0, static_zones=zones)
    assert not (tmp_path / "d.json").exists()


def test_a_case_with_static_zones_generates_its_start_and_is_never_rotated(tmp_path, monkeypatch):
    path, case = _case(tmp_path)
    monkeypatch.setattr(members, "load_case", lambda _: case)
    monkeypatch.setattr(members, "read_stage", lambda _: {})
    calls = {}
    monkeypatch.setattr(members, "rotation_template", lambda *a, **k: calls.setdefault("template", True))
    monkeypatch.setattr(members, "prepare_member",
                        lambda *a, **kw: calls.setdefault("rotate_from", kw.get("rotate_from")) or {})
    members.prepare_case(path, tmp_path, log=lambda _: None)
    assert "template" not in calls and calls["rotate_from"] is None
    monkeypatch.undo()
    with pytest.raises(MovingCaseError, match="not rotated"):
        members.prepare_member(path, tmp_path, "m", 36.0, -95.0, rotate_from="start")


def test_the_crossing_test_is_skipped_only_where_no_point_can_be_inside():
    lat = np.concatenate((np.linspace(40.0, 52.0, 97), np.full(5, 46.0), [-46.0, 0.0]))
    lon = np.concatenate((np.full(97, -97.0), [-103.0, -99.0, -97.0, -95.0, -91.0], [83.0, 10.0]))
    d = mesh_ask.signed_distance_km(POLYGON, lat, lon)
    inside = (lat > 44.0) & (lat < 48.0) & (lon > -100.0) & (lon < -94.0)
    near_edge = (np.abs(lat - 44.0) < 0.05) | (np.abs(lat - 48.0) < 0.05)
    assert np.array_equal((d < 0)[~near_edge], inside[~near_edge])
    assert (d[-2:] > 5000.0).all()


def _sphere(n=3000):
    from scipy.spatial import ConvexHull
    k = np.arange(n) + 0.5
    z = 1 - 2 * k / n
    r = np.sqrt(1 - z * z)
    t = k * np.pi * (3 - np.sqrt(5))
    points = np.stack([r * np.cos(t), r * np.sin(t), z], -1)
    neighbours = [set() for _ in range(n)]
    for a, b, c in ConvexHull(points).simplices:
        neighbours[a] |= {b, c}
        neighbours[b] |= {a, c}
        neighbours[c] |= {a, b}
    counts = np.array([len(s) for s in neighbours])
    cells_on_cell = np.zeros((n, counts.max()), dtype=np.int64)
    for i, s in enumerate(neighbours):
        cells_on_cell[i, :len(s)] = sorted(s)
    return points, cells_on_cell, counts


def test_a_frozen_far_field_member_with_a_polygon_carries_its_generators_word_for_word():
    from hexcore.moving_zone import build_member_centres
    points, cells_on_cell, counts = _sphere()
    assert (np.linalg.norm(points, axis=1) != 1.0).any()     # generators a rounding off unit length

    def member(lat, lon):
        return {"background_km": 400.0, "regions": [
            {"shape": POLYGON | {"vertices_deg": [[-10, 100], [-10, 120], [10, 120], [10, 100]]},
             "spacing_km": 399.6, "transition_km": 600.0},
            {"shape": {"kind": "cap", "center_deg": [lat, lon], "radius_km": 1200.0}, "spacing_km": 320.0,
             "transition_km": 600.0, "moving": True}]}

    result = build_member_centres(points, np.ones(len(points)), cells_on_cell, counts, member(40, -30), member(41, -28),
                                  generator={"geometry": 2}, quality_floor=0.0)
    carried = result.carried_source
    assert 0 < len(carried) < len(points)
    assert result.centres[:len(carried)].tobytes() == points[carried].tobytes()
    assert result.receipt["spacing_field"]["generator"] == {"geometry": 2}


@pytest.mark.parametrize("static, carry", [(True, True), (False, False)])
def test_a_static_zone_move_asks_for_the_carry_operator(tmp_path, monkeypatch, static, carry):
    """The whole-domain overlap of two frozen-far-field members stopped a static-zone run at 2 h ("overlap area
    marginals failed to converge: 1.5e-09", queue box, 10 Dec 2026); the controller asks for the carry operator."""
    from types import SimpleNamespace
    from hexcore import moving_run
    _, case = _case(tmp_path, zones=STATIC if static else None)
    started = []
    monkeypatch.setattr(moving_run, "start_child", lambda argv, **kw: started.append(argv) or object())
    controller = moving_run.Controller.__new__(moving_run.Controller)
    controller.case, controller.stitch, controller.zone_transfer = case, False, False
    controller.a = SimpleNamespace(zone_carry=True)
    controller.members_dir, controller.procs = tmp_path, {}
    controller.state = {"current": "a", "members": {"a": {"grid": "a.nc"}, "b": {"grid": "b.nc", "status": "ready"}}}
    controller.event = lambda *a, **k: None
    assert controller.ensure_operator("b") is False
    assert ("--carry" in [str(x) for x in started[0]]) is carry
