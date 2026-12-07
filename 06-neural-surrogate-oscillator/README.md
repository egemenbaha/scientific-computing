# Neural surrogate for a damped harmonic oscillator

EXP-001 — educational scientific machine learning experiment inspired by Mistral Crash Dynamics, not using its model or weights.

The MLP predicts displacement for m*x'' + c*x' + k*x = 0, with x(0)=1 m and x'(0)=0. The analytical reference is restricted to underdamped systems. Training uses 24,000 sampled points and testing uses 5,000 independently sampled points. Architecture: 4–64–64–64–1, Tanh, Adam, 100 epochs.

## Run

```sh
python -m pip install -r requirements.txt
python oscillator_experiment.py
```

The script prints MAE, RMSE, maximum absolute error and trajectory RMSE, and generates `oscillator_result.png` locally.

## Previously reported baseline

MAE 0.01035 m; RMSE 0.01843 m; maximum absolute error 0.82657 m; trajectory RMSE 0.01334 m. These are prior reported results, not independently rerun during repository upload. Hardware and library versions may affect reproduction.

## Limitations

No physics residual in the loss, no extrapolation validation, no speed advantage demonstrated over the analytical solution. Large worst-case errors require investigation. Next step: physics-informed neural network and parameter-held-out validation.
