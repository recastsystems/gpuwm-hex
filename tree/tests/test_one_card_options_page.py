"""Row 848 of the 20 Dec 2026 list (its last part): the options that run on one card only, listed in one table that
says the same as the refusals."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_the_one_card_table_says_what_the_refusals_say():
    from hexcore import wind_farm

    page = (ROOT / "docs" / "known-issues.md").read_text(encoding="utf-8")
    table = page.split("**These options run on one card only.**", 1)[1].split("\n- **", 1)[0]
    sources = {
        "`--nest-triggers`": ("src/hexcore/mpasphys/nest_look_v842.py", "trigger looks run on one card"),
        "`--iau-window-seconds`": ("src/hexcore/mpasphys/forecast_v842.py", "IAU on more than one card"),
        "`--chemistry-config`": ("src/hexcore/chem_transport.py", "runs on one card: the split over several cards does not carry"),
        "`--balance-series`": ("src/hexcore/mpasphys/runtime_v842.py", "the balance series is sampled on one card"),
        "stochastic physics with active local time stepping": ("src/hexcore/mpasphys/lts_v842.py",
                                                               "stochastic forcing with active local time stepping on several cards"),
        "`--host-memory on`": ("src/hexcore/forecast_door.py", "--host-memory on is for a run on one card"),
    }
    for option, (path, words) in sources.items():
        assert option in table, option
        assert words in (ROOT / path).read_text(encoding="utf-8"), (option, path)
    assert "`--wind-farms`" in table and "no turbine owner" in wind_farm.MULTI_CARD_REFUSAL
    # --smoke is not among them since 0.7.15: it runs on several cards of one machine, and is refused over machines
    assert "| `--smoke` |" not in table
    assert "--smoke runs on the cards of one machine" in (ROOT / "src/hexcore/smoke_inputs.py").read_text(encoding="utf-8")
    assert "So does `--smoke`; over several machines (`--hosts`) it is refused" in page
    # the coupled ocean is not among them: it runs on several cards of one machine
    ocean = " ".join((ROOT / "docs" / "coupled-ocean.md").read_text(encoding="utf-8").split())
    assert "split over several cards of one machine" in ocean
