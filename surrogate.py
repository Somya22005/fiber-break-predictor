"""
surrogate.py - ML surrogate that learns the physics model (and fibre scatter).

Why: gives instant predictions, enables sweeps/optimisation, and is the place to
plug in REAL experimental data later (replace `generate_dataset` with your CSV).
"""
from __future__ import annotations
import os
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_percentage_error

from core import FIBERS, MATRICES, Inputs, predict

MODEL_PATH = os.path.join(os.path.dirname(__file__), "surrogate.joblib")
FEATURES = ["fiber_id", "matrix_id", "n_fibers", "radius_um", "gauge_mm", "vf", "temp_c"]
TARGETS = ["composite_strength_MPa", "failure_strain_pct", "composite_modulus_GPa",
           "first_fiber_break_stress_MPa"]
FIBER_LIST, MATRIX_LIST = list(FIBERS), list(MATRICES)


def generate_dataset(n: int = 6000, seed: int = 0, noise: float = 0.04) -> pd.DataFrame:
    """Sample the input space, evaluate the physics, add measurement-like noise."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        fi = rng.integers(len(FIBER_LIST))
        f = FIBERS[FIBER_LIST[fi]]
        inp = Inputs(
            fiber=FIBER_LIST[fi], matrix=MATRIX_LIST[rng.integers(len(MATRIX_LIST))],
            n_fibers=int(10 ** rng.uniform(2, 5)),
            radius_um=float(rng.uniform(f["r_min"], f["r_max"])),
            gauge_mm=float(10 ** rng.uniform(0.5, 2.3)),
            vf=float(rng.uniform(0.3, 0.7)), temp_c=float(rng.uniform(-20, 220)))
        r = predict(inp, trials=20)
        row = dict(fiber_id=fi, matrix_id=MATRIX_LIST.index(inp.matrix), n_fibers=inp.n_fibers,
                   radius_um=inp.radius_um, gauge_mm=inp.gauge_mm, vf=inp.vf, temp_c=inp.temp_c)
        for t in TARGETS:
            row[t] = r[t] * float(np.exp(rng.normal(0, noise)))
        rows.append(row)
    return pd.DataFrame(rows)


def train(df: pd.DataFrame | None = None, save: bool = True) -> dict:
    df = generate_dataset() if df is None else df
    X = df[FEATURES]
    Xtr, Xte, idx_tr, idx_te = train_test_split(X, df.index, test_size=0.2, random_state=1)
    models, report = {}, {}
    for t in TARGETS:
        y = np.log(df[t])
        mdl = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.06,
                                            categorical_features=[0, 1], random_state=0)
        mdl.fit(Xtr, y.loc[idx_tr])
        pred = np.exp(mdl.predict(Xte))
        true = df.loc[idx_te, t]
        report[t] = dict(R2=round(r2_score(true, pred), 4),
                         MAPE_pct=round(100 * mean_absolute_percentage_error(true, pred), 2))
        models[t] = mdl
    if save:
        joblib.dump(models, MODEL_PATH)
    return report


def load():
    """Load saved models; retrain automatically if missing or built with another sklearn version."""
    try:
        return joblib.load(MODEL_PATH)
    except Exception:
        train()
        return joblib.load(MODEL_PATH)


def predict_ml(inp: Inputs, models=None) -> dict:
    models = models or load()
    x = pd.DataFrame([dict(fiber_id=FIBER_LIST.index(inp.fiber),
                           matrix_id=MATRIX_LIST.index(inp.matrix), n_fibers=inp.n_fibers,
                           radius_um=inp.radius_um, gauge_mm=inp.gauge_mm, vf=inp.vf,
                           temp_c=inp.temp_c)])[FEATURES]
    return {t: float(np.exp(models[t].predict(x)[0])) for t in TARGETS}


if __name__ == "__main__":
    print(train())
