import numpy as np
import pytest
from core import *


def run(**kw):
    return predict(Inputs(**kw))


def test_handbook_ranges():
    c = run(fiber="Carbon", radius_um=3.5, matrix="Epoxy")
    g = run(fiber="Glass (E-glass)", radius_um=8.5, matrix="Epoxy")
    a = run(fiber="Aramid (Kevlar-49)", radius_um=6.0, matrix="Epoxy")
    assert 1500 < c["composite_strength_MPa"] < 2600
    assert 900 < g["composite_strength_MPa"] < 1600
    assert 1100 < a["composite_strength_MPa"] < 1800
    assert c["composite_modulus_GPa"] > a["composite_modulus_GPa"] > g["composite_modulus_GPa"]


def test_size_effect_longer_is_weaker():
    s = [mean_fiber_strength("Carbon", 3.5, L) for L in (5, 25, 100, 500)]
    assert all(x > y for x, y in zip(s, s[1:]))


def test_thicker_fibers_weaker():
    assert mean_fiber_strength("Carbon", 3.0, 25) > mean_fiber_strength("Carbon", 6.0, 25)


def test_more_fibers_scales_load_linearly():
    a, b = run(n_fibers=1000), run(n_fibers=2000)
    assert b["breaking_load_N"] == pytest.approx(2 * a["breaking_load_N"], rel=0.05)


def test_first_break_below_peak():
    for fb in FIBERS:
        r = run(fiber=fb, radius_um=FIBERS[fb]["r0"])
        assert r["first_fiber_break_stress_MPa"] < r["composite_strength_MPa"]


def test_bundle_mc_matches_analytic():
    sim = simulate_bundle("Carbon", 4000, 3.5, 25, trials=300)
    ana = bundle_strength_analytic("Carbon", 3.5, 25)
    assert sim["mean"] == pytest.approx(ana, rel=0.04)


def test_single_fiber_is_just_weibull():
    sim = simulate_bundle("Glass (E-glass)", 1, 8.5, 25, trials=2000)
    assert sim["mean"] == pytest.approx(mean_fiber_strength("Glass (E-glass)", 8.5, 25), rel=0.06)


def test_temperature_hurts():
    assert run(temp_c=110)["composite_strength_MPa"] < run(temp_c=25)["composite_strength_MPa"]
    assert any("exceeds" in w for w in run(temp_c=200)["warnings"])


def test_brittle_matrix_warning():
    r = run(fiber="Glass (E-glass)", radius_um=8.5, matrix="Polyester")
    assert r["matrix_cracks_first"] and r["warnings"]


def test_best_matrix_hot():
    rk = recommend_matrix(Inputs(temp_c=200))
    assert rk.iloc[0]["Matrix"] in ("PEEK", "Phenolic")


def test_cost_priority_changes_winner():
    rk = recommend_matrix(Inputs(), dict(strength=0.05, strain=0.05, temperature=0.05,
                                         weight=0.05, cost=1.0))
    assert rk.iloc[0]["Matrix"] in ("Polyester", "Polypropylene")


def test_reliability():
    r = run(design_load_N=1.0)
    assert r["prob_failure_at_design_load"] < 1e-6
    r = run(design_load_N=1e9)
    assert r["prob_failure_at_design_load"] > 0.999


@pytest.mark.parametrize("bad", [dict(n_fibers=0), dict(radius_um=0), dict(vf=0.95),
                                 dict(fiber="Steel"), dict(matrix="Wood"), dict(gauge_mm=-1)])
def test_bad_inputs(bad):
    with pytest.raises(ValueError):
        run(**bad)


def test_extreme_values_finite():
    for kw in (dict(n_fibers=5_000_000), dict(n_fibers=1), dict(gauge_mm=5000), dict(gauge_mm=0.1),
               dict(temp_c=600), dict(vf=0.05)):
        r = run(**kw)
        assert np.isfinite(r["composite_strength_MPa"]) and r["composite_strength_MPa"] >= 0


def test_curve_peak_matches():
    r = run()
    c = stress_strain_curve(r)
    assert c.stress_MPa.max() == pytest.approx(r["composite_strength_MPa"], rel=0.02)


def test_surrogate_agrees():
    import surrogate
    inp = Inputs()
    ml, ph = surrogate.predict_ml(inp), predict(inp)
    assert ml["composite_strength_MPa"] == pytest.approx(ph["composite_strength_MPa"], rel=0.15)


def test_app_runs():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file("app.py", default_timeout=120).run()
    assert not at.exception, at.exception
    for fiber in ("Glass (E-glass)", "Aramid (Kevlar-49)"):
        at.sidebar.selectbox[0].set_value(fiber).run()
        assert not at.exception, at.exception
