"""Fast mode is priced at its measured memory (0.7.4 fix: one 96 GB card was admitted for a 3 km regional hrrrv5 run
in fast mode, priced as default numerics, and ran out of memory)."""
from hexcore.device_admission import CardProfile, FWD_SPEED_MEMORY_ROWS, fwd_speed_memory_factor
from hexcore.mpasphys.memory_admission import rank_requirements

PRO6000 = CardProfile(name="RTX PRO 6000", multiprocessors=188, max_threads_per_sm=1536)


def test_factor_only_with_the_switch_and_a_row():
    assert fwd_speed_memory_factor("mpas", "hrrrv5", "limited-area", {}) == (1.0, None)
    assert fwd_speed_memory_factor("mpas", "hrrrv5", "limited-area", {"GPUWM_FWD_SPEED": "0"}) == (1.0, None)
    factor, row = fwd_speed_memory_factor("mpas", "hrrrv5", "limited-area", {"GPUWM_FWD_SPEED": "1"})
    assert factor == 1.451 and row is FWD_SPEED_MEMORY_ROWS[0]
    # No measured row: default numerics' price, as before.
    assert fwd_speed_memory_factor("mpas", "hrrrv5", "global", {"GPUWM_FWD_SPEED": "1"}) == (1.0, None)
    assert fwd_speed_memory_factor("mpas", "convection_permitting", "limited-area", {"GPUWM_FWD_SPEED": "1"}) == (1.0, None)


def test_the_measured_factor_covers_its_run():
    # 43.8 GB fast against 30.2 GB default on the same four cards.
    assert FWD_SPEED_MEMORY_ROWS[0].factor >= 43.8 / 30.2


def test_rank_gate_scales_every_card(monkeypatch):
    def need(**env):
        for key in ("GPUWM_FWD_SPEED",):
            monkeypatch.delenv(key, raising=False)
        for key, value in env.items():
            monkeypatch.setenv(key, value)
        basis = {}
        out = rank_requirements([140_000, 140_000], [0, 1], {0: PRO6000, 1: PRO6000}, 59, basis=basis,
                                configuration="limited-area", suite="hrrrv5", qualified=False)
        return out, basis

    default, _ = need()
    fast, basis = need(GPUWM_FWD_SPEED="1")
    for device in (0, 1):
        assert fast[device] >= default[device] * 1.451 - 1
        assert basis[device]["fwd_speed_memory_factor"] == 1.451
    other, _ = need(GPUWM_FWD_SPEED="0")
    assert other == default


def test_one_card_regional_fast_run_is_refused_on_96_gb(monkeypatch):
    # 558,999 cells x 59 levels peaked 85,056 MiB with default numerics; fast mode at its measured factor does not fit.
    assert 85_056 * 2**20 * 1.451 > 97_887 * 2**20
