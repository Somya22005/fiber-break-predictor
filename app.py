"""Fiber Break Predictor - Streamlit UI.   Run:  streamlit run app.py"""
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from core import FIBERS, MATRICES, Inputs, full_report, predict, stress_strain_curve, DEFAULT_WEIGHTS
import surrogate


@st.cache_resource(show_spinner="Preparing ML surrogate (first run only, ~1-2 min)...")
def get_models():
    return surrogate.load()

st.set_page_config(page_title="Fiber Break Predictor", page_icon="🧵", layout="wide")
st.title("🧵 Fiber Break Prediction – Carbon · Glass · Aramid")
st.caption("Weibull statistics + fiber-bundle theory + shear-lag model, cross-checked by an ML surrogate. "
           "Typical handbook data – for screening and learning, not certified design.")

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Inputs")
    fiber = st.selectbox("Fiber", list(FIBERS))
    f = FIBERS[fiber]
    n = st.number_input("Number of fibers in section", 1, 5_000_000, 12000, step=500)
    radius = st.number_input("Fiber radius (µm)", 0.5, 50.0, float(f["r0"]), step=0.1)
    gauge = st.number_input("Gauge length (mm)", 0.1, 5000.0, 25.0, step=5.0)
    vf = st.slider("Fiber volume fraction", 0.10, 0.75, 0.60, 0.01)
    temp = st.slider("Service temperature (°C)", -50, 300, 25)
    load = st.number_input("Design load (N) – optional", 0.0, 1e9, 0.0, step=100.0)
    st.subheader("Matrix")
    auto = st.checkbox("Let the tool pick the best matrix", True)
    matrix = st.selectbox("Matrix (used if auto is off)", list(MATRICES), disabled=auto)
    st.subheader("Selection priorities")
    w = {k: st.slider(k.capitalize(), 0.0, 1.0, v, 0.05) for k, v in DEFAULT_WEIGHTS.items()}

inp = Inputs(fiber=fiber, n_fibers=int(n), radius_um=radius, gauge_mm=gauge, vf=vf,
             matrix=matrix, temp_c=float(temp), design_load_N=load)

try:
    rep = full_report(inp, w)
    if auto:                       # re-run the full prediction on the winning matrix
        inp.matrix = rep["best_matrix"]
        ranking = rep["matrix_ranking"]
        rep = predict(inp)
        rep["matrix_ranking"], rep["best_matrix"] = ranking, inp.matrix
except ValueError as e:
    st.error(str(e))
    st.stop()

st.subheader(f"Result: {fiber} / {inp.matrix}" + ("  ⭐ best matrix" if auto else ""))
c = st.columns(4)
c[0].metric("Composite strength", f"{rep['composite_strength_MPa']:.0f} MPa")
c[1].metric("Breaking load", f"{rep['breaking_load_N']:.0f} N")
c[2].metric("Failure strain", f"{rep['failure_strain_pct']:.2f} %")
c[3].metric("Modulus (long.)", f"{rep['composite_modulus_GPa']:.0f} GPa")
c = st.columns(4)
c[0].metric("First fiber breaks at", f"{rep['first_fiber_break_stress_MPa']:.0f} MPa",
            f"{rep['first_fiber_break_strain_pct']:.2f} % strain", delta_color="off")
c[1].metric("Fibers broken at peak", f"{rep['frac_fibers_broken_at_peak']*100:.1f} %")
c[2].metric("Critical fiber length", f"{rep['critical_length_mm']:.2f} mm")
c[3].metric("Specific strength", f"{rep['specific_strength_kNm_kg']:.0f} kN·m/kg")

for msg in rep["warnings"]:
    st.warning(msg)
if rep["prob_failure_at_design_load"] is not None:
    p = rep["prob_failure_at_design_load"]
    (st.error if p > 0.01 else st.success)(
        f"Probability of failure at {load:.0f} N: {p:.2e}  "
        f"(safety factor on mean = {rep['breaking_load_N']/load:.2f})")

t1, t2, t3, t4 = st.tabs(["Stress–strain & break", "Matrix ranking", "ML cross-check", "Details"])

with t1:
    curve = stress_strain_curve(rep)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].plot(curve.strain_pct, curve.stress_MPa, lw=2)
    ax[0].scatter([rep["failure_strain_pct"]], [rep["composite_strength_MPa"]], c="r", zorder=3,
                  label="Predicted break")
    ax[0].scatter([rep["first_fiber_break_strain_pct"]], [rep["first_fiber_break_stress_MPa"]],
                  c="orange", zorder=3, label="First fiber break")
    ax[0].set(xlabel="Strain (%)", ylabel="Stress (MPa)", title="Progressive-damage curve")
    ax[0].legend(); ax[0].grid(alpha=.3)
    pc = rep["load_percentiles_N"]
    ax[1].barh(["1 %", "5 %", "50 %", "95 %"], [pc["p1"], pc["p5"], pc["p50"], pc["p95"]],
               color=["#c0392b", "#e67e22", "#2ecc71", "#2980b9"])
    ax[1].set(xlabel="Breaking load (N)", title="Strength scatter (percentiles)")
    if load > 0:
        ax[1].axvline(load, c="k", ls="--", label="Design load"); ax[1].legend()
    st.pyplot(fig)
    plt.close(fig)

with t2:
    st.dataframe(rep["matrix_ranking"], width="stretch")
    st.caption("Score blends interface strength, strain compatibility (matrix strain ≥ 2× fiber), "
               "temperature margin, weight and cost using your sliders.")

with t3:
    try:
        ml = surrogate.predict_ml(inp, get_models())
        cmp = pd.DataFrame({
            "Physics model": [rep["composite_strength_MPa"], rep["failure_strain_pct"],
                              rep["composite_modulus_GPa"], rep["first_fiber_break_stress_MPa"]],
            "ML surrogate": [ml[k] for k in surrogate.TARGETS]},
            index=["Strength (MPa)", "Failure strain (%)", "Modulus (GPa)", "First break (MPa)"])
        cmp["Difference %"] = 100 * (cmp["ML surrogate"] / cmp["Physics model"] - 1)
        st.dataframe(cmp.round(2), width="stretch")
        st.caption("A large gap means the inputs are outside the surrogate's training range.")
    except Exception as e:  # pragma: no cover
        st.info(f"Surrogate unavailable: {e}")

with t4:
    keys = ["tau_MPa", "fiber_mean_strength_GPa", "fiber_weibull_scale_GPa", "weibull_m",
            "dry_bundle_strength_GPa", "dry_bundle_cov", "fiber_stress_at_failure_GPa",
            "transverse_modulus_GPa", "ineffective_length_mm", "density_g_cc",
            "area_fibers_mm2", "area_composite_mm2"]
    st.table(pd.DataFrame({"value": [round(rep[k], 4) for k in keys]}, index=keys))
