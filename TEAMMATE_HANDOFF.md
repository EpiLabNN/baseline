# Neural Network Integration Handoff for Kaining Zhang

**From:** Alan Lu's neural-network and integration work
**Status:** Classical baseline review required before final submission

The validation-selected network was compared with the current SIR least-squares fitter on identical held-out outbreaks. Your next task is to verify that the comparison method and its assumptions are correct and fairly described.

## What to review

- Confirm the fitter minimizes squared error between the 21 observed reports and deterministic expected reports.
- Confirm it uses the same population, initial conditions, gamma, reporting assumption, discrete hazards, and beta bounds as the generator.
- Confirm beta is searched only within 0.08 to 0.45 per day.
- Confirm the method is described as a deterministic mean-field approximation rather than the exact mean of the stochastic process.
- Review cases in `predictions.csv` where SIR fitting outperforms the network and identify any recurring pattern for the limitations section.
- Confirm the warmed batch timing description is fair and excludes imports, loading, training, and file input/output.

## Confirmation results to verify

| Condition | Network MAE | SIR MAE | Network improvement |
| --- | ---: | ---: | ---: |
| 70% standard reporting | 0.01443 | 0.01784 | 19.1% |
| 50% reporting sensitivity | 0.01557 | 0.02427 | 35.9% |

## Resources

| Resource | Location |
| --- | --- |
| Baseline implementation | `baseline/sir_fitting.py` |
| Confirmation summary | `artifacts/alan_candidate_final/summary.json` |
| Per-outbreak comparisons | `artifacts/alan_candidate_final/seed_<seed>/predictions.csv` |
| Effective settings | `artifacts/alan_candidate_final/run_settings.json` |
| Alan's report | `neural_network/BASELINE_REPORT.md` |
| Alan's work log | `neural_network/WORK_LOG.md` |

Please give Nicolas a concise explanation of the fitter, its known assumptions, and any cases in which its error pattern differs from the network.
