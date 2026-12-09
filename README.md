# Classical SIR fitting baseline

This component implements the classical baseline assigned to Kaining Zhang and records the paired evaluation for the baseline milestone.

## Method

For each outbreak, choose the beta that minimizes the sum of squared differences between the 21 observed daily reports and the simulator's deterministic expected daily reports. The search evaluates 3,701 equally spaced candidates from 0.08 to 0.45 per day, including both endpoints, with a step of 0.0001 per day. If candidates tie, the smaller beta wins. The fitter precomputes the candidate trajectories once and uses the same search for each outbreak. It takes only daily reported new infections as input.

The trajectory assumes a population of 100,000, 10 initially infected, zero initially recovered, a recovery rate of 0.1 per day, and 70% reporting. It uses the simulator's mean-field recursion, which substitutes expected infection and recovery flows for stochastic draws. Individual outbreaks can deviate from this approximation. Sparse observations give little information about beta and can push estimates to the search boundary. The bounds use the known synthetic generation range.

`SIRFitter.fit_one(counts)` expects one vector of length `config.days`. `SIRFitter.predict(counts)` expects an array of shape `(n_outbreaks, config.days)` and returns estimates in input order. Both methods return beta in inverse days.

## Evaluation protocol

Generate 5,000 independent outbreaks per seed with the existing data component and use its fixed outbreak-level splits of 3,500 training, 750 validation, and 750 test rows. Train the existing 21/32/1 network with training-only preprocessing and validation-based early stopping. Both methods predict on the same 750 held-out rows in the same order. The baseline uses the shared simulation settings and fixed beta grid.

For the reporting sensitivity check, independently retain each held-out report with probability 0.50/0.70 using a separate seeded random stream. This yields a marginal reporting probability of 50% for the same outbreaks. Both methods retain their 70% calibration. Define a low-case outbreak as at most 20 reports over the 21 days, using counts from each condition. Report subgroup sample sizes because some outbreaks cross that threshold after thinning.

The primary metric is beta MAE, with RMSE also recorded. Timing is the mean of three warmed batch predictions divided by the number of outbreaks. It excludes grid construction, training, and disk I/O and depends on the machine and batch size.

## Milestone results

These runs used the documented starter settings and seeds 3346, 3347, and 3348. Each reporting condition includes 2,250 held-out predictions per method across the three seeds.

| Reporting | Baseline MAE (per day) | Network MAE (per day) | Network MAE reduction | Low-case outbreaks |
| --- | ---: | ---: | ---: | ---: |
| 70% | 0.01799 | 0.01436 | 20.2% | 226 |
| 50% with 70% calibration | 0.02445 | 0.01614 | 34.0% | 322 |

The proposed 10% MAE goal was met in all three 70% runs. Both methods had higher overall MAE under reduced reporting, and both had higher MAE on low-case outbreaks than on other outbreaks in each seed and condition. At 70% reporting, mean warmed inference time across seeds was about 0.122 ms per outbreak for the baseline and 0.00063 ms per outbreak for the network. Full settings, per-seed errors, subgroup results, and timings are in [milestone_metrics.json](milestone_metrics.json).

## Reproduce

Place this package beside the simulator, data, and neural network components. The evaluation script accepts ordinary sibling repository names and extracted archives with the `-main` suffix. Run from the workspace root with Python and NumPy installed.

```powershell
py -B baseline/evaluate.py --seeds 3346 3347 3348 --output-dir baseline/milestone_results
```

The run recorded here used Python 3.14.7 and NumPy 2.5.3. The output directory contains `metrics.json` and a compressed NumPy file for each seed with outbreak IDs, true beta, both conditions' counts, and corresponding predictions. Baseline checks recovered exact on-grid beta values from deterministic trajectories, checked zero-count and empty batches, rejected malformed inputs, and recovered an exact beta using a custom horizon and reporting assumption.