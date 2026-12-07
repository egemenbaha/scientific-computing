# Neural surrogate for a damped harmonic oscillator

EXP-001 is an educational scientific machine learning experiment inspired by Mistral Crash Dynamics. It does not use its model or weights.

The MLP predicts displacement for `m*x'' + c*x' + k*x = 0` with `x(0)=1 m` and `x'(0)=0`. The analytical reference and experiment cover underdamped systems. The baseline uses 24,000 sampled training points, a 4–64–64–64–1 Tanh MLP, Adam, and 100 epochs. The baseline model, training seed and original 5,000-point test sampling are unchanged.

## Run

From this directory:

```sh
python -m pip install -r requirements.txt
python oscillator_experiment.py
python oscillator_experiment.py --sampling focused --output-dir focused-output
python -m unittest -v
```

The script uses CPU and writes these diagnostics to `experiment-output/` (override with `--output-dir`):

- `metrics.json`: the original random-point evaluation, the original single demo trajectory, and separate validation/test metrics for 64 previously unseen parameter triples each, evaluated at 301 times from 0 to 5 s. The three parameter sets are disjoint.
- `worst_points.csv`: the five largest errors from the original point test, with time, parameters, reference, prediction, and absolute error.
- `worst_point_trajectory.png`: the full signal and error curve for the parameters of the worst random test point.
- `worst_test_trajectory.png`: the full held-out test trajectory with the highest trajectory RMSE.

`--epochs 1` is a quick smoke test, not a comparable result.

## Previously reported baseline

MAE 0.01035 m; RMSE 0.01843 m; maximum absolute error 0.82657 m; original demo trajectory RMSE 0.01334 m. These were the figures recorded before adding trajectory diagnostics; hardware and library versions may affect reproduction.

## Reproduced baseline and focused comparison

On CPU with PyTorch 2.15.0+cpu and NumPy 2.3.5, the uniform run reproduced the previously reported numbers. The five largest errors in the 5,000-point test were all after 4.8 s. The largest was at 4.892 s with m ≈ 0.514 kg: reference −0.267 m, MLP +0.560 m.

The optional focused run replaces 20% of training points with late-time, fast-oscillator points (t ≥ 3.5 s, damped angular frequency ≥ 2 rad/s). It keeps the network, training size, optimizer, 100 epochs and evaluation cases fixed.

| Metric (m) | Uniform | Focused |
|---|---:|---:|
| Random-point RMSE | 0.01843 | 0.01256 |
| Random-point maximum error | 0.82657 | 0.49919 |
| Held-out validation trajectory RMSE (all grid points) | 0.01212 | 0.00881 |
| Held-out test trajectory RMSE (all grid points) | 0.01428 | 0.01011 |
| Held-out test maximum pointwise error | 0.28460 | 0.10170 |
| Worst held-out test trajectory RMSE | 0.04819 | 0.02550 |

[Uniform metrics](results/baseline-metrics.json) · [Uniform worst points](results/baseline-worst-points.csv) · [Focused metrics](results/focused-metrics.json)

## Limitations

The held-out groups test unseen parameters **inside** the sampled range, not extrapolation. This is a supervised MLP with no physics residual or enforced initial conditions, and no speed advantage over the analytical solution is claimed. This comparison uses one training seed; the focused rule was motivated by the original random-point errors, so that point set is diagnostic rather than a fresh final test. The held-out trajectory split is separate. A 0.50 m worst point remains; use separate validation trajectories to choose further changes and reserve a fresh final test.
