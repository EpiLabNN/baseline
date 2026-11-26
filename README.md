# Classical SIR baseline

**Coordinator: Kaining Zhang.** This directory estimates beta with classical
least-squares fitting so the team can compare the neural network with a consistent
reference method. The starter implementation works; your job is to review its
assumptions, verify edge cases, and explain its performance. Everyone can contribute.

## Files and interface

| File or interface | Purpose |
| --- | --- |
| `sir_fitting.py` | Fits one transmission rate for each outbreak using SciPy |
| `__init__.py` | Exposes `SIRFitter` for other components |
| `SIRFitter(config, beta_bounds)` | Sets known SIR assumptions and allowed beta range |
| `fit_one(counts)` | Accepts 21 daily reports and returns one beta estimate |
| `predict(X)` | Accepts shape `(n_outbreaks, 21)` and returns shape `(n_outbreaks,)` |

Inputs are **reported new infections per day**, not the number currently infected.
Outputs are beta in units of per day. The baseline calls
`simulator.sir.expected_reports` and minimizes the sum of squared differences
between predicted reports and observed reports with bounded `minimize_scalar`.
Both beta endpoints are checked explicitly. The predicted trajectory uses the same
discrete daily hazards as the simulator, with expected flows substituted for random
draws; this is a mean-field approximation.

## What Kaining should do next

- [ ] Review `sir_fitting.py` with Jaden and confirm infections, recoveries, and
  reporting match the simulator's daily update rules.
- [ ] Confirm population, gamma, initial compartments, reporting probability, and
  beta bounds match the dataset metadata and agreed experiment settings.
- [ ] Check noiseless trajectories at interior beta values and both bounds. Review
  zero-report and low-case outbreaks, including solutions at a bound.
- [ ] Explain which parameters the baseline knows and why only beta is fitted.
  Use the known simulation range, never an outbreak's true beta, to set bounds.
- [ ] Compare errors on the exact same held-out rows as Alan's neural network.
  Freeze assumptions before final testing; use validation data for any tuning.
- [ ] Review the 50% reporting sensitivity results and record that the current
  baseline retains its original 70% reporting assumption in that experiment.
- [ ] Give Nicolas a short methods paragraph, limitations, and representative
  failure cases. Report results even when the baseline performs better.

## Inputs, outputs, and handoffs

Jaden's [simulator](../simulator/README.md) supplies `SIRConfig` and expected
reported incidence. Hassan's [data component](../data/README.md) supplies counts,
outbreak IDs, split labels, true beta labels for evaluation, and simulation metadata.
The fitter itself uses counts and known settings; true beta is used only to score it.

The root runner calls `predict` and sends results to
[evaluation](../evaluation/README.md) and [visualization](../visualization/README.md).
It saves baseline estimates in `predictions.csv` and error/timing summaries in
`metrics.json`. Coordinate interface changes with Alan before changing arguments,
array shapes, or output units. Shared defaults live in
[configs/default.json](../configs/default.json).

## Run and check

Keep the component directories beside one another and run commands from the
**EpiLab workspace root**, after the setup in the [main README](../README.md).

```powershell
.\venv\Scripts\python.exe -m unittest discover -s tests -k baseline -v
.\venv\Scripts\python.exe run_experiment.py --num-outbreaks 200 --epochs 20 --no-plots --output-dir artifacts/baseline_review
```

The first command checks recovery of deterministic beta values, including bounds.
The small experiment checks integration; it is not the final performance study.
Kaining's handoff should include reviewed assumptions, bound/edge-case evidence,
and interpretation of shared test MAE and inference time. Final repeated-seed
experiments follow the [project plan](../docs/PROJECT_PLAN.md).
