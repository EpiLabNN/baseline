# SIR Simulator Integration Handoff for Kaining Zhang

**From:** Jaden Bongco's SIR simulation work
**Status:** Simulator-to-fitter checks passed. The confirmation runner's reporting setting still needs verification.

The simulator and fitter share the daily infection and recovery rules. For each candidate β, `expected_reports` replaces the random draws with expected flows and returns 21 expected daily reports. The fitter compares that curve with the 21 observed counts.

## What to review

- Confirm that infection and recovery calculations both use the starting susceptible and infected counts for each day. The recovery probability is 1 − exp(−0.1), about 9.52%.
- Use the known population of 100,000, the initial 10 infected and 0 recovered, and the fitting bounds 0.08 to 0.45 per day.
- In the 50% condition, compare the thinned reports from the same held-out outbreaks with expected reports still calculated at 70%.
- Describe the smooth curve as a mean-field approximation. Early random differences change later infection counts, so a single observed outbreak can depart from that curve.

## Confirmation results to verify

These are component checks using the supplied fitter at 70% reporting.

| Input to the fitter | Known β per day | Verified result |
| --- | ---: | --- |
| Three smooth expected-report curves | 0.09, 0.25, 0.42 | Each estimate was within 0.000001 per day of its input β |
| 21 zero reports from the seed 545 example | 0.09 | The fitter selected its lower bound of 0.08 |

## Resources

| Resource | Location |
| --- | --- |
| Expected-report implementation | `simulator/sir.py` |
| Fitter implementation | `baseline/sir_fitting.py` |
| Reproducible component checks | `simulator/check_simulator.py` |
| Example counts and smooth curves | `simulator/sample_trajectories.csv` |
| Confirmation runner and saved settings to compare | `run_experiment.py`, `artifacts/alan_candidate_final/run_settings.json` |

Please confirm the fitter configuration used in both reporting conditions and give Nicolas the mean-field limitation for the methods section.
