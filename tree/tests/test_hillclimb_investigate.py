# SPDX-License-Identifier: Apache-2.0
"""gpuwm-hex hillclimb investigate and gpuwm-hex ask: the playbook, question parsing, plans (stated test, quote, no
future data), the gradient-mesh rule, session reuse, the verdicts, the budget, the tools, and that a plain forecast
does not load any of it.  CPU only; the card runs are in docs/hillclimb-investigate.md (proven on a 60 km case)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from hexcore.hillclimb import investigate as I
from hexcore.hillclimb import investigate_measure as M
from hexcore.hillclimb import investigate_plan as P
from hexcore.hillclimb import investigate_report as R

Q_CAUSE = "why did the 60 km run deepen this low 8 hPa too much by day 3?"
Q_RAIN = "what made the rain shift east over the Great Plains at 48 h?"
Q_START = "would an IFS start have caught this?"


def test_playbook_rows_are_complete():
    book = P.playbook()
    for kind in book["kinds"]:
        assert kind["template"] in book["templates"], kind
    for name, t in book["templates"].items():
        assert t["test"]["rule"] and t["test"]["confirm"] and t["test"]["reject"], name
        assert t["steps"], name
    # the front door's six templates (forecast, zoom, what-if, sensitivity, start comparison, bias)
    assert set(book["front_door_templates"]) == {"forecast", "zoom", "whatif", "cause", "starts", "bias"}
    assert all(book["templates"][t].get("front_door") for t in book["front_door_templates"])


def test_parse_the_three_example_questions():
    q = P.parse_question(Q_CAUSE, case={"cycle": "2026-12-15T00"})
    assert (q["kind"], q["template"], q["lead_h"]) == ("cause", "cause", 72.0)
    assert q["measure"]["kind"] == "low_depth" and q["measure"]["direction"] == "too_deep"
    assert q["measure"]["amount"]["value"] == 8.0 and q["measure"]["amount"]["unit"] == "hPa"
    assert q["region"] == {"auto": "worst_low"}
    q = P.parse_question(Q_RAIN, case={"cycle": "2026-12-15T00"})
    assert (q["kind"], q["measure"]["kind"], q["lead_h"]) == ("cause", "rain_centroid_lon", 48.0)
    assert q["measure"]["direction"] == "shift_east" and q["region"]["name"] == "great plains"
    q = P.parse_question(Q_START, case={"cycle": "2026-12-15T00"})
    assert (q["kind"], q["template"], q["other_sources"]) == ("start", "starts", ["ifs"])


def test_the_60_km_in_a_question_is_not_a_lead():
    q = P.parse_question("why is the 60 km low too deep?", case={"cycle": "2026-12-15T00", "hours": 48})
    assert q["lead_h"] == 48.0 and any("no lead" in a for a in q["assumed"])


def test_a_question_outside_the_templates_names_the_nearest():
    q = P.parse_question("why did the radar show hail at Denver?", case={"cycle": "2026-12-15T00"})
    assert q["outside"]["nearest"] == "zoom" and q["template"] == "zoom"


def test_fields_win_over_words():
    q = P.parse_question(Q_CAUSE, {"at": "52.0,-30.0", "lead_h": 48, "measure": "ps_box"},
                         case={"cycle": "2026-12-15T00"})
    assert q["region"]["circle"]["lat"] == 52.0 and q["lead_h"] == 48.0 and q["measure"]["kind"] == "ps_box"


def test_gradient_mesh_rule_reads_the_doors_own_price():
    small = P.gradient_mesh_for(32_607)
    assert small["row"] == "global-120km" and not small["native"]
    assert small["label"] == "coarse-mesh gradient, direction only"
    big = P.gradient_mesh_for(97_887)
    assert big["row"] == "global-60km" and big["native"]
    with pytest.raises(P.PlanError):
        P.gradient_mesh_for(8_000)


def _plan(question, card="32gb", **fields):
    q = P.parse_question(question, {"cycle": "2026-12-15T00", **fields})
    return P.make_plan(q, card=P.card_for_class(card))


def test_a_plan_states_its_test_quote_and_inputs_before_it_runs():
    plan = _plan(Q_CAUSE)
    assert plan["status"] == "proposed" and plan["test"]["rule"] == "targeted_vs_decoy"
    assert plan["quote"]["total_s"] > 0 and plan["card"]["class"] == "32gb" and "gb" not in plan["quote"]["words"]
    kinds = [s["kind"] for s in plan["steps"]]
    assert kinds[:5] == ["base", "truth", "gradient_run", "midrun_start", "sensitivity"]
    sens = next(s for s in plan["steps"] if s["kind"] == "sensitivity")
    assert sens["row"] == "global-120km" and sens["steps"] == 15 and sens["metric"] == "ps"
    assert plan["no_future_data"]["ok"]
    truth = next(i for i in plan["no_future_data"]["inputs"] if i["step"] == "s2")
    assert truth["role"].startswith("truth only")
    plan96 = _plan(Q_CAUSE, "96gb")
    assert "gradient_run" not in [s["kind"] for s in plan96["steps"]]
    starts = _plan(Q_START, lead_h=72)
    assert [s["source"] for s in starts["steps"] if s["kind"] == "base"] == ["gfs", "ifs"]
    assert {s["source"] for s in starts["steps"] if s["kind"] == "truth"} == {"gfs", "ifs"}


def test_future_data_is_refused():
    plan = _plan(Q_START, lead_h=72)
    plan["steps"][1]["cycle"] = "2026-12-16T00"   # a start a day after the case's
    check = P.check_no_future_data(plan)
    assert not check["ok"] and check["breaches"][0]["step"] == "s2"


def test_icon_is_refused_for_a_cycle_older_than_its_archive():
    plan = _plan("would an ICON start have caught this?", lead_h=72)
    assert [s["source"] for s in plan["steps"] if s["kind"] == "base"] == ["gfs"]
    assert plan["question"]["refused_sources"][0]["source"] == "icon"


def test_session_remembers_this_for_a_follow_up(tmp_path):
    s = I.Session(tmp_path / "s")
    s.set_case({"mesh": "global-60km", "cycle": "2026-12-15T00", "source": "gfs", "suite": "gfs_v17", "lead_h": 72})
    s.doc["last"] = {"question": "q001", "feature": {"lat": 47.5, "lon": -172.0}, "measure": "low_depth", "lead_h": 72.0}
    s.save()
    plan, qdir = I.plan_question(s, Q_START, card=P.card_for_class("32gb"))
    assert plan["question"]["region"]["circle"] == {"lat": 47.5, "lon": -172.0, "radius_km": 600.0}
    assert plan["question"]["lead_h"] == 72.0 and (qdir / "plan.json").is_file()
    assert "session's last question" in plan["question"]["parsed"][-1]["from"]


def test_unapproved_plans_and_budgets_are_refused_before_any_card(tmp_path):
    s = I.Session(tmp_path / "s")
    plan, qdir = I.plan_question(s, Q_START, {"cycle": "2026-12-15T00", "lead_h": 72}, card=P.card_for_class("32gb"))
    with pytest.raises(P.PlanError, match="not approved"):
        I.run_plan(qdir, session=s)
    with pytest.raises(P.PlanError, match="over the budget"):
        I.run_plan(qdir, session=s, budget_min=1, autonomous=True)
    approved = I.approve(qdir, by="test", choose="one-truth", session=s)
    assert approved["status"] == "approved" and approved["approval"]["choose"] == "one-truth"
    assert [st["source"] for st in approved["steps"] if st["kind"] == "truth"] == ["gfs"]


def test_judge_targeted_against_decoy():
    plan = {"test": {"rule": "targeted_vs_decoy", "min_ratio": 3.0}, "values": {}}
    aim = {"target": {"gradient_sign": 1, "lat": 50.0, "lon": -30.0, "layer": {"bottom_hpa": 900, "top_hpa": 600}},
           "decoy": {"lat": 45.0, "lon": 30.0}, "delta_k": 1.0}
    numbers = {"restart_check": {"difference": 0.0},
               "members": {"target-plus": {"change_ps_box": 0.40}, "target-minus": {"change_ps_box": -0.38},
                           "decoy": {"change_ps_box": 0.02}}}
    v = R.judge(plan, numbers, {"aim_edits": aim})
    assert v["outcome"] == "confirmed" and v["targeted_over_decoy"] > 3
    numbers["members"]["decoy"]["change_ps_box"] = 0.30
    assert R.judge(plan, numbers, {"aim_edits": aim})["outcome"] == "rejected"
    numbers["members"]["decoy"]["change_ps_box"] = 0.0
    numbers["members"]["target-minus"]["change_ps_box"] = 0.2   # the wrong sign
    assert R.judge(plan, numbers, {"aim_edits": aim})["outcome"] == "rejected"


def test_judge_start_comparison():
    plan = {"test": {"rule": "start_comparison", "caught_fraction": 0.5, "start_explains_fraction": 1.0},
            "case": {"source": "gfs"}}
    numbers = {"runs": {"gfs": {"value": 960.0, "units": "hPa", "errors": [{"truth": "gfs", "error": -8.0}, {"truth": "ifs", "error": -7.0}]},
                        "ifs": {"value": 966.0, "units": "hPa", "errors": [{"truth": "gfs", "error": -2.0}, {"truth": "ifs", "error": -1.0}]}}}
    v = R.judge(plan, numbers, {})
    assert v["outcome"] == "confirmed" and v["caught_by"] == ["ifs"] and v["start_explains"] is False or v["start_spread"] == 6.0
    numbers["runs"]["ifs"]["errors"][0]["error"] = -5.0
    assert R.judge(plan, numbers, {})["outcome"] == "rejected"


def _frame():
    lat = np.repeat(np.arange(-80.0, 81.0, 4.0), 90)
    lon = np.tile(np.arange(-180.0, 180.0, 4.0), lat.size // 90)
    d = M.distance_km(lat, lon, 52.0, -31.0)
    mslp = 1012.0 - 30.0 * np.exp(-(d / 800.0) ** 2)
    n = lat.size
    idx = np.arange(n).reshape(-1, 90)
    nb = np.stack([np.roll(idx, 1, 1).ravel(), np.roll(idx, -1, 1).ravel(),
                   np.clip(idx.ravel() - 90, 0, n - 1), np.clip(idx.ravel() + 90, 0, n - 1)], axis=1)
    return M.Frame(path=Path("synthetic"), valid=None, lat=lat, lon=lon, area=np.cos(np.radians(lat)) + 0.01,
                   neighbours=nb, psfc_hpa=mslp, mslp_hpa=mslp, t2m_k=None, rain_mm=None, wind10=None)


def test_measures_on_a_synthetic_low():
    f = _frame()
    low = M.lows(f, n=1)[0]
    assert (low["lat"], low["lon"]) == (52.0, -32.0)
    c = M.centre_near(f, 50.0, -25.0, 900.0)
    assert c["mslp_hpa"] < 990
    box = M.box_around(52.0, -30.0, 5.0)
    assert M.measure(f, {"kind": "ps_box", "region": box})["value"] < 1000
    across = {"box": {"south": 40, "north": 60, "west": 170, "east": -170}}   # across the date line
    assert M.in_region(f.lat, f.lon, across).sum() > 0


def test_tools_manifest():
    names = [t["name"] for t in I.TOOLS]
    assert names == ["investigate_ask", "investigate_plan", "investigate_approve", "investigate_run",
                     "investigate_report", "investigate_propose", "investigate_session"]
    for t in I.TOOLS:
        assert t["description"] and t["input_schema"]["type"] == "object" and callable(t["handler"])
    assert json.dumps(I.tool_manifest())


def test_the_recipe_bridge_refuses_without_a_model_finding(tmp_path):
    q = tmp_path / "q001"
    q.mkdir()
    (q / "report.json").write_text(json.dumps({"template": "starts", "result": {"outcome": "confirmed"},
                                               "question": Q_START}))
    with pytest.raises(P.PlanError, match="no recipe to propose"):
        I.propose(q)


def test_the_doors_answer_help():
    for words in (["ask", "--help"], ["hillclimb", "investigate", "--help"], ["hillclimb", "investigate", "templates"]):
        r = subprocess.run([sys.executable, "-m", "hexcore.cli", *words], capture_output=True, text=True, timeout=120)
        assert r.returncode == 0, r.stderr


def test_a_plain_forecast_does_not_load_investigate():
    """THE BREAKAGE THIS PREVENTS: investigate is opt-in; a forecast door that imported it would put it on every
    plain run's path."""
    code = ("import sys, hexcore.forecast_door, hexcore.global_door; "
            "print(any(m.startswith('hexcore.hillclimb.investigate') for m in sys.modules))")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and r.stdout.strip() == "False", r.stderr


def test_the_words_a_person_reads_name_no_card():
    """THE BREAKAGE THIS PREVENTS: customers are never told which card runs their job; the plan's prose named the
    card class and the adjoint's memory price (the site stripped it with a fragile filter)."""
    import re
    for question, card in ((Q_CAUSE, "32gb"), (Q_START, "96gb")):
        plan = _plan(question, card, lead_h=72)
        words = [plan["title"], plan["why"], plan["quote"]["words"], plan["test"]["confirm"], plan["test"]["reject"],
                 *[s.get("about", "") for s in plan["steps"]], *[a["about"] for a in plan["alternatives"]],
                 *plan["question"].get("assumed", [])]
        for w in words:
            assert not re.search(r"\d+\s*gb|MiB|RTX|5090|4090|node-\d", w, re.IGNORECASE), w


def test_a_tool_plans_a_question(tmp_path):
    out = I.TOOLS[1]["handler"]({"question": Q_START, "session": str(tmp_path / "s"), "card_class": "32gb",
                                 "fields": {"cycle": "2026-12-15T00", "lead_h": 72}})
    assert out["plan"]["template"] == "starts" and Path(out["folder"], "plan.json").is_file()
    assert "Test (stated before it runs)" in out["text"]


def test_the_default_budget_covers_a_first_run():
    assert I.default_budget_min({"quote": {"total_s": 600}}) == 30.0      # quote + 20 min
    assert I.default_budget_min({"quote": {"total_s": 3600}}) == 120.0    # twice the quote


def test_two_questions_in_one_session_keep_each_other(tmp_path):
    a, b = I.Session(tmp_path / "s"), I.Session(tmp_path / "s")
    a.new_question_dir("first")
    b.new_question_dir("second")
    a.doc["last"] = {"question": "q001", "feature": {"lat": 1, "lon": 2}, "measure": "low_depth", "lead_h": 72}
    a.save()
    doc = json.loads((tmp_path / "s" / "session.json").read_text())
    assert len(doc["questions"]) == 2 and doc["last"]["question"] == "q001"
    assert sorted(p.name[:4] for p in (tmp_path / "s" / "q").iterdir()) == ["q001", "q002"]


def test_resume_skips_finished_steps(tmp_path):
    s = I.Session(tmp_path / "s")
    plan, qdir = I.plan_question(s, Q_START, {"cycle": "2026-12-15T00", "lead_h": 72}, card=P.card_for_class("32gb"))
    plan["status"] = "failed"
    plan["approval"] = {"by": "test"}
    I.write_plan(qdir, plan)
    (qdir / "work").mkdir()
    (qdir / "work" / "results.json").write_text(json.dumps({"_steps": [{"id": st["id"]} for st in plan["steps"]]}))
    report = I.run_plan(qdir, session=s, resume=True, dry=True, card_runner="")
    events = [json.loads(line) for line in (qdir / "events.jsonl").read_text().splitlines()]
    assert all(e["event"] == "skipped" for e in events if e["step"].startswith("s")) and report["status"] == "dry"


def test_a_midrun_start_converts_the_ice_that_crossed(tmp_path):
    """A frame carries the ice but not the categories: a column that froze and one that melted since the run's start
    are converted by MPAS's sst_update rule, and the forecast driver's own surface admission passes the start."""
    netCDF4 = pytest.importorskip("netCDF4")
    from hexcore.hillclimb import investigate_steps as S
    from hexcore.surface_signature import classify_native_surface

    def write(path, xice, xland, ivgtyp):
        with netCDF4.Dataset(path, "w") as d:
            d.createDimension("Time", None)
            d.createDimension("nCells", 4)
            d.createDimension("nSoilLevels", 4)
            for name, value in (("xice", xice), ("xland", xland), ("vegfra", [.5, 0, 0, .3]),
                                ("skintemp", [270.0, 272.0, 285.0, 280.0]), ("sst", [271.0, 272.0, 285.0, 280.0]),
                                ("tmn", [280.0] * 4), ("sfc_albbck", [.2] * 4), ("landmask", [0, 0, 0, 1])):
                var = d.createVariable(name, "i4" if name == "landmask" else "f4", ("Time", "nCells")
                                       if name != "landmask" else ("nCells",))
                var[:] = np.asarray(value)[None] if name != "landmask" else np.asarray(value)
            for name in ("ivgtyp", "isltyp"):
                d.createVariable(name, "i4", ("nCells",))[:] = ivgtyp if name == "ivgtyp" else [14, 16, 14, 5]
            for name in ("tslb", "smois", "sh2o"):
                d.createVariable(name, "f4", ("Time", "nCells", "nSoilLevels"))[:] = np.full((1, 4, 4), 0.3)

    init0 = tmp_path / "init0.nc"
    write(init0, xice=[0.0, 0.5, 0.0, 0.0], xland=[2, 1, 2, 1], ivgtyp=[17, 15, 17, 10])
    start = tmp_path / "start.nc"     # the frame: cell 0 froze, cell 1 melted, cells 2 and 3 unchanged
    write(start, xice=[0.4, 0.01, 0.0, 0.0], xland=[2, 1, 2, 1], ivgtyp=[17, 15, 17, 10])
    with netCDF4.Dataset(start, "a") as d:
        kept = S.ice_crossings(d, init0)
        v = d.variables
        assert [int(i) for i in v["ivgtyp"][:]] == [15, 17, 17, 10]
        assert [float(x) for x in v["xland"][0]] == [1.0, 2.0, 2.0, 1.0]
        assert [int(i) for i in v["isltyp"][:]] == [16, 14, 14, 5]
        assert np.allclose(v["tslb"][0, 0], 270.0) and np.allclose(v["sh2o"][0, 0], 0.0)
        assert np.allclose(v["tslb"][0, 1], 272.0) and np.allclose(v["sh2o"][0, 1], 1.0)
        assert np.allclose(v["tslb"][0, 3], 0.3)
        classify_native_surface(xland=v["xland"][:], xice=v["xice"][:], ivgtyp=v["ivgtyp"][:],
                                landmask=v["landmask"][:], xice_threshold=0.02)
    assert [k["why"].split(" column")[0] for k in kept] == ["1", "1"]
