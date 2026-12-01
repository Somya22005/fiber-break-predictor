"""
core.py - Physics engine for fiber / composite break prediction.

Models used
-----------
1. Weibull weakest-link statistics with size effect (length AND radius)
2. Daniels fiber-bundle model (equal load sharing) via Monte-Carlo + analytic
3. Curtin global-load-sharing shear-lag model for fibers embedded in a matrix
4. Kelly-Tyson critical fiber length
5. Rule of mixtures for stiffness, Halpin-Tsai for transverse stiffness
6. Weighted multi-criteria matrix selection

All property values are TYPICAL handbook values - good for screening/learning,
NOT a substitute for certified test data in safety-critical design.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from math import gamma, exp, log, pi, sqrt
import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Material databases
# --------------------------------------------------------------------------
# sigma0 : Weibull scale strength [GPa] at reference length L0 and radius r0
# m      : Weibull modulus   | E: Young's modulus [GPa] | rho [g/cc]
# eta    : composite efficiency (local load sharing, misalignment, voids,
#          handling damage) calibrated so UD composites land in handbook range
FIBERS = {
    "Carbon": dict(E=230.0, sigma0=3.9, m=5.5, L0=25.0, r0=3.5, rho=1.76,
                   eta=0.55, r_min=2.5, r_max=6.0, cost=4.0, T_limit=400.0),
    "Glass (E-glass)": dict(E=72.0, sigma0=3.6, m=5.0, L0=25.0, r0=8.5, rho=2.55,
                            eta=0.45, r_min=3.0, r_max=12.0, cost=1.0, T_limit=350.0),
    "Aramid (Kevlar-49)": dict(E=112.0, sigma0=3.4, m=8.0, L0=25.0, r0=6.0, rho=1.44,
                               eta=0.60, r_min=4.0, r_max=9.0, cost=3.5, T_limit=250.0),
}

# E: GPa | eps_f: failure strain [%] | Tmax: service temp [C] | rho g/cc
# cost: 1 (cheap) .. 5 (expensive) | tau: fiber-matrix interfacial shear [MPa]
MATRICES = {
    "Epoxy":        dict(E=3.0, eps_f=4.0,   Tmax=120, rho=1.20, cost=3.0,
                         tau=dict(Carbon=50, **{"Glass (E-glass)": 45, "Aramid (Kevlar-49)": 35})),
    "Polyester":    dict(E=3.3, eps_f=2.0,   Tmax=80,  rho=1.20, cost=1.0,
                         tau=dict(Carbon=28, **{"Glass (E-glass)": 35, "Aramid (Kevlar-49)": 22})),
    "Vinyl ester":  dict(E=3.4, eps_f=4.0,   Tmax=100, rho=1.12, cost=2.0,
                         tau=dict(Carbon=38, **{"Glass (E-glass)": 40, "Aramid (Kevlar-49)": 30})),
    "PEEK":         dict(E=3.6, eps_f=40.0,  Tmax=250, rho=1.30, cost=5.0,
                         tau=dict(Carbon=65, **{"Glass (E-glass)": 45, "Aramid (Kevlar-49)": 40})),
    "Nylon 6 (PA6)": dict(E=2.8, eps_f=50.0, Tmax=120, rho=1.14, cost=2.5,
                          tau=dict(Carbon=40, **{"Glass (E-glass)": 40, "Aramid (Kevlar-49)": 30})),
    "Polypropylene": dict(E=1.5, eps_f=100.0, Tmax=100, rho=0.91, cost=1.0,
                          tau=dict(Carbon=15, **{"Glass (E-glass)": 20, "Aramid (Kevlar-49)": 12})),
    "Phenolic":     dict(E=3.5, eps_f=1.5,   Tmax=200, rho=1.30, cost=1.5,
                         tau=dict(Carbon=30, **{"Glass (E-glass)": 30, "Aramid (Kevlar-49)": 25})),
}

DEFAULT_WEIGHTS = dict(strength=0.40, strain=0.20, temperature=0.15, weight=0.10, cost=0.15)


# --------------------------------------------------------------------------
# Input / output containers
# --------------------------------------------------------------------------
@dataclass
class Inputs:
    fiber: str = "Carbon"
    n_fibers: int = 12000          # number of fibers in the load-bearing section
    radius_um: float = 3.5         # fiber radius [micrometre]
    gauge_mm: float = 25.0         # gauge length [mm]
    vf: float = 0.60               # fiber volume fraction
    matrix: str = "Epoxy"
    temp_c: float = 25.0           # service temperature
    design_load_N: float = 0.0     # optional applied load for reliability check

    def validate(self) -> None:
        if self.fiber not in FIBERS:
            raise ValueError(f"Unknown fiber '{self.fiber}'. Options: {list(FIBERS)}")
        if self.matrix not in MATRICES:
            raise ValueError(f"Unknown matrix '{self.matrix}'. Options: {list(MATRICES)}")
        if int(self.n_fibers) < 1:
            raise ValueError("n_fibers must be >= 1")
        if not (0.5 <= self.radius_um <= 50):
            raise ValueError("radius_um must be between 0.5 and 50 micrometre")
        if not (0.05 <= self.gauge_mm <= 5000):
            raise ValueError("gauge_mm must be between 0.05 and 5000 mm")
        if not (0.05 <= self.vf <= 0.80):
            raise ValueError("vf must be between 0.05 and 0.80")
        if not (-100 <= self.temp_c <= 600):
            raise ValueError("temp_c must be between -100 and 600 C")
        if self.design_load_N < 0:
            raise ValueError("design_load_N cannot be negative")


# --------------------------------------------------------------------------
# Fiber statistics
# --------------------------------------------------------------------------
def weibull_scale(fiber: str, radius_um: float, gauge_mm: float) -> float:
    """Weibull scale strength [GPa] at the requested volume (L * r^2 scaling)."""
    p = FIBERS[fiber]
    v_ratio = (gauge_mm * radius_um ** 2) / (p["L0"] * p["r0"] ** 2)
    return p["sigma0"] * v_ratio ** (-1.0 / p["m"])


def mean_fiber_strength(fiber: str, radius_um: float, gauge_mm: float) -> float:
    m = FIBERS[fiber]["m"]
    return weibull_scale(fiber, radius_um, gauge_mm) * gamma(1 + 1 / m)


def bundle_strength_analytic(fiber: str, radius_um: float, gauge_mm: float) -> float:
    """Daniels infinite-bundle strength per fiber [GPa]."""
    m = FIBERS[fiber]["m"]
    return weibull_scale(fiber, radius_um, gauge_mm) * (m * exp(1)) ** (-1.0 / m)


def simulate_bundle(fiber: str, n: int, radius_um: float, gauge_mm: float,
                    trials: int = 300, seed: int = 42, n_cap: int = 4000) -> dict:
    """Monte-Carlo equal-load-sharing bundle test (strain controlled)."""
    rng = np.random.default_rng(seed)
    m = FIBERS[fiber]["m"]
    scale = weibull_scale(fiber, radius_um, gauge_mm)
    n_sim = int(min(n, n_cap))
    s = scale * (-np.log(rng.random((trials, n_sim)))) ** (1.0 / m)
    s.sort(axis=1)
    k = np.arange(n_sim)
    load = s * (n_sim - k) / n_sim            # load per ORIGINAL fiber
    peak = load.max(axis=1)
    idx = load.argmax(axis=1)
    # statistical scatter shrinks with sqrt(N): rescale if we capped N
    mean = peak.mean()
    std = peak.std(ddof=1) * sqrt(n_sim / n)
    return dict(mean=mean, std=std, cov=std / mean,
                frac_broken_at_peak=float(np.mean(idx / n_sim)),
                first_break=float(s[:, 0].mean() * (n_sim / n) ** (1 / m)
                                  if n > n_sim else s[:, 0].mean()),
                n_sim=n_sim)


# --------------------------------------------------------------------------
# Matrix / interface
# --------------------------------------------------------------------------
def temp_factor(matrix: str, temp_c: float) -> float:
    """Interface/matrix knock-down vs temperature (1 at <=50% of Tmax range)."""
    tmax = MATRICES[matrix]["Tmax"]
    t_lo = 25 + 0.5 * (tmax - 25)
    if temp_c <= t_lo:
        return 1.0
    if temp_c >= tmax:
        return max(0.05, 0.3 * (1 - (temp_c - tmax) / 100))
    return 1.0 - 0.7 * (temp_c - t_lo) / (tmax - t_lo)


def interface_tau(fiber: str, matrix: str, temp_c: float) -> float:
    """Effective interfacial shear strength [MPa]."""
    return MATRICES[matrix]["tau"][fiber] * temp_factor(matrix, temp_c)


# --------------------------------------------------------------------------
# Composite prediction
# --------------------------------------------------------------------------
def predict(inp: Inputs, trials: int = 300) -> dict:
    inp.validate()
    f, mx = FIBERS[inp.fiber], MATRICES[inp.matrix]
    m, E_f = f["m"], f["E"]
    r_m = inp.radius_um * 1e-6
    tau = interface_tau(inp.fiber, inp.matrix, inp.temp_c)          # MPa

    # ---- dry bundle (no matrix) -------------------------------------------
    sim = simulate_bundle(inp.fiber, inp.n_fibers, inp.radius_um, inp.gauge_mm, trials)
    bundle_inf = bundle_strength_analytic(inp.fiber, inp.radius_um, inp.gauge_mm)
    n_corr = min(1.0, sim["mean"] / bundle_inf)       # small-N penalty

    # ---- Curtin global-load-sharing composite -----------------------------
    sigma0_eff = f["sigma0"] * (f["r0"] / inp.radius_um) ** (2.0 / m) * 1e9   # Pa at L0
    L0_m = f["L0"] * 1e-3
    sigma_char = (sigma0_eff ** m * (tau * 1e6) * L0_m / r_m) ** (1.0 / (m + 1))
    sigma_c_fiber = sigma_char * (2.0 / (m + 2)) ** (1.0 / (m + 1)) * (m + 1) / (m + 2)
    sigma_f = sigma_c_fiber * f["eta"] * n_corr / 1e9                         # GPa in fiber
    # a composite can never beat the intrinsic single-fiber strength at ~1 mm
    sigma_f = min(sigma_f, 2.2 * f["sigma0"])

    d = 2 * r_m
    l_crit_mm = (sigma_f * 1e9) * d / (2 * tau * 1e6) * 1e3                   # Kelly-Tyson
    ineff_mm = l_crit_mm / 2

    eps_f_break = sigma_f / E_f                                               # fraction
    eps_m_fail = mx["eps_f"] / 100
    matrix_cracks_first = eps_m_fail < eps_f_break

    sigma_m = 0.0 if matrix_cracks_first else mx["E"] * eps_f_break           # GPa
    sigma_c = inp.vf * sigma_f + (1 - inp.vf) * sigma_m                       # GPa composite
    E_c = inp.vf * E_f + (1 - inp.vf) * mx["E"]
    eps_c = sigma_c / E_c

    # transverse modulus (Halpin-Tsai, xi=2)
    ratio = E_f / mx["E"]
    eta_ht = (ratio - 1) / (ratio + 2)
    E_t = mx["E"] * (1 + 2 * eta_ht * inp.vf) / (1 - eta_ht * inp.vf)

    rho_c = inp.vf * f["rho"] + (1 - inp.vf) * mx["rho"]

    # ---- geometry / load --------------------------------------------------
    A_fiber_mm2 = inp.n_fibers * pi * (inp.radius_um * 1e-3) ** 2
    A_comp_mm2 = A_fiber_mm2 / inp.vf
    F_break_N = sigma_c * 1e3 * A_comp_mm2                                    # GPa*1e3 = MPa

    # ---- break-point details ----------------------------------------------
    scale_L = weibull_scale(inp.fiber, inp.radius_um, inp.gauge_mm)
    first_break_dry = scale_L * inp.n_fibers ** (-1 / m) * gamma(1 + 1 / m)   # GPa
    first_break_comp = min(first_break_dry * f["eta"], sigma_f) * inp.vf      # GPa composite
    frac_broken = 1 - exp(-1 / m)

    # scatter: lognormal around the mean with CoV from MC (>= 4% floor)
    cov = max(sim["cov"], 0.04)
    s_ln = sqrt(log(1 + cov ** 2))
    mu_ln = log(F_break_N) - 0.5 * s_ln ** 2
    z = {"p1": -2.326, "p5": -1.645, "p50": 0.0, "p95": 1.645}
    pct = {k: exp(mu_ln + s_ln * v) for k, v in z.items()}

    p_fail = None
    if inp.design_load_N > 0:
        from math import erf
        zz = (log(inp.design_load_N) - mu_ln) / s_ln
        p_fail = 0.5 * (1 + erf(zz / sqrt(2)))

    warnings = []
    if matrix_cracks_first:
        warnings.append(f"Matrix fails at {mx['eps_f']:.1f}% strain, before fibers "
                        f"({eps_f_break*100:.2f}%). Expect matrix cracking and poor load transfer.")
    if inp.temp_c > mx["Tmax"]:
        warnings.append(f"{inp.temp_c:.0f} C exceeds {inp.matrix} service limit ({mx['Tmax']} C).")
    if inp.temp_c > f["T_limit"]:
        warnings.append(f"{inp.temp_c:.0f} C exceeds the {inp.fiber} fiber limit.")
    if not (f["r_min"] <= inp.radius_um <= f["r_max"]):
        warnings.append(f"Radius {inp.radius_um} um is outside the usual {inp.fiber} range "
                        f"({f['r_min']}-{f['r_max']} um); results are extrapolated.")
    if inp.gauge_mm < 2 * l_crit_mm:
        warnings.append("Gauge length is short relative to critical length; "
                        "fibers may pull out rather than break (model less reliable).")
    if inp.n_fibers < 50:
        warnings.append("Very few fibers: strength scatter is large; treat the mean with care.")

    return dict(
        inputs=asdict(inp), tau_MPa=tau,
        fiber_mean_strength_GPa=mean_fiber_strength(inp.fiber, inp.radius_um, inp.gauge_mm),
        fiber_weibull_scale_GPa=scale_L, weibull_m=m,
        dry_bundle_strength_GPa=sim["mean"], dry_bundle_cov=sim["cov"],
        fiber_stress_at_failure_GPa=sigma_f,
        composite_strength_MPa=sigma_c * 1e3,
        composite_modulus_GPa=E_c, transverse_modulus_GPa=E_t,
        failure_strain_pct=eps_c * 100, fiber_failure_strain_pct=eps_f_break * 100,
        first_fiber_break_stress_MPa=first_break_comp * 1e3,
        first_fiber_break_strain_pct=first_break_comp / E_c * 100,
        frac_fibers_broken_at_peak=frac_broken,
        critical_length_mm=l_crit_mm, ineffective_length_mm=ineff_mm,
        density_g_cc=rho_c, specific_strength_kNm_kg=sigma_c * 1e9 / (rho_c * 1e3) / 1e3,
        area_fibers_mm2=A_fiber_mm2, area_composite_mm2=A_comp_mm2,
        breaking_load_N=F_break_N, load_percentiles_N=pct,
        design_load_N=inp.design_load_N, prob_failure_at_design_load=p_fail,
        matrix_cracks_first=matrix_cracks_first, warnings=warnings,
        _eps_peak=eps_c, _sigma_peak_MPa=sigma_c * 1e3, _E_c=E_c,
    )


def stress_strain_curve(res: dict, points: int = 200) -> pd.DataFrame:
    """Progressive-damage curve shaped by the ELS bundle law, scaled to the prediction."""
    m = res["weibull_m"]
    eps_pk, sig_pk, E_c = res["_eps_peak"], res["_sigma_peak_MPa"], res["_E_c"]
    eps = np.linspace(0, eps_pk * 1.35, points)
    x_pk = m ** (-1 / m)                          # peak location of x*exp(-x^m)
    x = eps / eps_pk * x_pk
    shape = x * np.exp(-x ** m)
    shape /= x_pk * np.exp(-x_pk ** m)            # normalise peak to 1
    sigma = sig_pk * shape
    return pd.DataFrame({"strain_pct": eps * 100, "stress_MPa": sigma})


# --------------------------------------------------------------------------
# Matrix recommendation
# --------------------------------------------------------------------------
def recommend_matrix(inp: Inputs, weights: dict | None = None) -> pd.DataFrame:
    w = dict(DEFAULT_WEIGHTS)
    if weights:
        w.update(weights)
    tot = sum(w.values()) or 1.0
    w = {k: v / tot for k, v in w.items()}

    rows = []
    strengths = {}
    for name in MATRICES:
        r = predict(Inputs(**{**asdict(inp), "matrix": name}), trials=60)
        strengths[name] = r
    vals = [v["composite_strength_MPa"] for v in strengths.values()]
    s_max, s_min = max(vals), min(vals)
    span = max(s_max - s_min, 1e-9)

    for name, mx in MATRICES.items():
        r = strengths[name]
        s_str = 0.15 + 0.85 * (r["composite_strength_MPa"] - s_min) / span
        # want matrix strain-to-failure >= 2x fiber failure strain (toughness margin)
        s_strain = min(1.0, (mx["eps_f"] / r["fiber_failure_strain_pct"]) / 2.0)
        s_temp = float(np.clip((mx["Tmax"] - inp.temp_c) / 150, 0, 1))
        s_weight = float(np.clip(1 - (r["density_g_cc"] - 1.2) / 1.0, 0, 1))
        s_cost = 1 - (mx["cost"] - 1) / 5
        score = (w["strength"] * s_str + w["strain"] * s_strain +
                 w["temperature"] * s_temp + w["weight"] * s_weight + w["cost"] * s_cost)
        if inp.temp_c > mx["Tmax"]:
            score *= 0.3                                  # unusable at this temperature
        rows.append(dict(Matrix=name, Score=round(score * 100, 1),
                         Strength_MPa=round(r["composite_strength_MPa"], 0),
                         Failure_strain_pct=round(r["failure_strain_pct"], 2),
                         Interface_tau_MPa=round(r["tau_MPa"], 1),
                         Matrix_strain_ok="yes" if not r["matrix_cracks_first"] else "NO",
                         Tmax_C=mx["Tmax"], Density=round(r["density_g_cc"], 2)))
    df = pd.DataFrame(rows).sort_values("Score", ascending=False).reset_index(drop=True)
    df.index += 1
    return df


def full_report(inp: Inputs, weights: dict | None = None) -> dict:
    res = predict(inp)
    res["matrix_ranking"] = recommend_matrix(inp, weights)
    res["best_matrix"] = res["matrix_ranking"].iloc[0]["Matrix"]
    return res
