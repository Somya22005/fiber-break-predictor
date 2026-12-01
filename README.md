# Fiber Break Predictor (Carbon · Glass · Aramid)

Inputs: fiber type, number of fibers, radius, gauge length, fiber volume fraction,
temperature, (optional) design load, matrix priorities.
Outputs: composite strength, breaking load, failure strain, modulus, first-fiber-break
stress/strain, % fibers broken at peak, critical length, strength scatter (1/5/50/95 %),
failure probability at a design load, ranked best matrix, ML cross-check.

## Run
    pip install -r requirements.txt
    python surrogate.py          # trains the ML surrogate (~1 min)
    streamlit run app.py
    pytest -q                    # 22 tests

## Files
- core.py       physics: Weibull size effect, Daniels bundle MC, Curtin shear-lag, Kelly-Tyson, Halpin-Tsai, matrix scoring
- surrogate.py  gradient-boosting surrogate trained on physics data (swap in real CSV data here)
- app.py        Streamlit UI
- test_all.py   physics + input + UI tests

## Limits
Typical handbook values; unidirectional loading only; global load sharing + calibrated efficiency factor
(eta) in FIBERS. Calibrate sigma0, m, eta, tau with your own tests before trusting absolute numbers.
