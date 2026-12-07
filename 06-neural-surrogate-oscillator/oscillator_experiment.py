"""Train the baseline MLP and evaluate on points and held-out trajectories."""

import argparse
import csv
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn


CENTER = np.array([2.5, 1.25, .45, 3], dtype=np.float32)
SCALE = np.array([2.5, .75, .35, 2], dtype=np.float32)
PARAMETER_LOW = np.array([.5, .1, 1], dtype=np.float32)
PARAMETER_HIGH = np.array([2, .8, 5], dtype=np.float32)


def sample_points(rng, n):
    # Keep the original sampling order so seed 42 reproduces the baseline inputs.
    return np.column_stack([
        rng.uniform(0, 5, n), rng.uniform(.5, 2, n),
        rng.uniform(.1, .8, n), rng.uniform(1, 5, n),
    ]).astype(np.float32)


def focus_training(points, seed):
    """Replace 20% of uniform samples with fast, late-time oscillator examples."""
    rng = np.random.default_rng(seed)
    focused = points.copy()
    remaining = len(points) // 5
    start = len(points) - remaining
    while remaining:
        proposal = sample_points(rng, 4 * remaining)
        _, m, c, k = proposal.T
        omega_squared = k / m - (c / (2 * m)) ** 2
        selected = proposal[(proposal[:, 0] >= 3.5) & (omega_squared >= 4)][:remaining]
        focused[start:start + len(selected)] = selected
        start += len(selected)
        remaining -= len(selected)
    return focused


def exact(points):
    t, m, c, k = points.T
    decay = c / (2 * m)
    omega = np.sqrt(k / m - decay * decay)
    return np.exp(-decay * t) * (np.cos(omega * t) + decay / omega * np.sin(omega * t))


def features(points):
    return torch.tensor((points - CENTER) / SCALE)


def split_parameters(training_points, count=64, seed=2026):
    """Select disjoint in-range parameter triples without changing training."""
    used = {tuple(row) for row in training_points[:, 1:]}
    rng = np.random.default_rng(seed)
    held_out = []
    while len(held_out) < 2 * count:
        triple = rng.uniform(PARAMETER_LOW, PARAMETER_HIGH).astype(np.float32)
        key = tuple(triple)
        if key not in used:
            used.add(key)
            held_out.append(triple)
    return np.array(held_out[:count]), np.array(held_out[count:])


def trajectory_points(parameters, times):
    return np.column_stack([
        np.tile(times, len(parameters)), np.repeat(parameters, len(times), axis=0)
    ])


def metrics(error):
    absolute = np.abs(error)
    return {
        "mae_m": float(absolute.mean()),
        "rmse_m": float(np.sqrt(np.mean(error**2))),
        "max_error_m": float(absolute.max()),
    }


def predict(model, points):
    with torch.inference_mode():
        return model(features(points)).numpy().ravel()


def evaluate_trajectories(model, times, parameters):
    points = trajectory_points(parameters, times)
    reference = exact(points).reshape(len(parameters), len(times))
    predicted = predict(model, points).reshape(reference.shape)
    error = predicted - reference
    rmse_by_trajectory = np.sqrt(np.mean(error**2, axis=1))
    worst = int(np.argmax(rmse_by_trajectory))
    return {
        **metrics(error),
        "trajectory_count": len(parameters),
        "points_per_trajectory": len(times),
        "worst_trajectory_rmse_m": float(rmse_by_trajectory[worst]),
        "worst_trajectory_parameters": dict(zip(
            ["m_kg", "c_ns_per_m", "k_n_per_m"], map(float, parameters[worst])
        )),
        "max_initial_displacement_error_m": float(np.max(np.abs(error[:, 0]))),
    }, reference[worst], predicted[worst]


def save_worst_points(output, points, predicted, reference):
    error = np.abs(predicted - reference)
    ranked = np.argsort(-error, kind="stable")[:5]
    with (output / "worst_points.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["t_s", "m_kg", "c_ns_per_m", "k_n_per_m", "actual_m",
                         "predicted_m", "absolute_error_m"])
        for i in ranked:
            writer.writerow([*points[i], reference[i], predicted[i], error[i]])
    return points[ranked[0]]


def plot_trajectory(output, filename, times, parameters, reference, predicted, highlight=None):
    m, c, k = parameters
    fig, (signal, error) = plt.subplots(2, 1, sharex=True, figsize=(7, 5))
    signal.plot(times, reference, label="Analytical solution")
    signal.plot(times, predicted, "--", label="MLP surrogate")
    signal.set(ylabel="Displacement (m)", title=f"m={m:.3g} kg, c={c:.3g} N·s/m, k={k:.3g} N/m")
    signal.legend()
    error.plot(times, predicted - reference, color="tab:red")
    error.axhline(0, color="0.5", linewidth=1)
    if highlight is not None:
        for axis in (signal, error):
            axis.axvline(highlight, color="0.45", linestyle=":", linewidth=1)
    error.set(xlabel="Time (s)", ylabel="Error (m)")
    for axis in (signal, error):
        axis.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(output / filename, dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=100, help="Override only for a smoke test.")
    parser.add_argument("--sampling", choices=("uniform", "focused"), default="uniform")
    parser.add_argument("--output-dir", type=Path, default=Path("experiment-output"))
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")

    torch.manual_seed(42)
    torch.set_num_threads(2)
    rng = np.random.default_rng(42)
    training = sample_points(rng, 24000)
    if args.sampling == "focused":
        training = focus_training(training, seed=4242)
    X = features(training)
    y = torch.tensor(exact(training))[:, None]
    model = nn.Sequential(
        nn.Linear(4, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(),
        nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=.002)
    start = time.perf_counter()
    for _ in range(args.epochs):
        for idx in torch.randperm(len(X)).split(512):
            loss = (model(X[idx]) - y[idx]).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    elapsed = time.perf_counter() - start
    model.eval()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    sampled = sample_points(rng, 5000)
    reference = exact(sampled)
    predicted = predict(model, sampled)
    worst_point = save_worst_points(args.output_dir, sampled, predicted, reference)
    worst_point_parameters = worst_point[1:]

    times = np.linspace(0, 5, 301, dtype=np.float32)
    validation, test = split_parameters(training)
    validation_metrics, _, _ = evaluate_trajectories(model, times, validation)
    test_metrics, test_reference, test_predicted = evaluate_trajectories(model, times, test)
    test_worst_parameters = list(test_metrics["worst_trajectory_parameters"].values())
    plot_trajectory(
        args.output_dir, "worst_test_trajectory.png", times, test_worst_parameters,
        test_reference, test_predicted,
    )
    worst_point_trajectory = trajectory_points(worst_point_parameters[None], times)
    plot_trajectory(
        args.output_dir, "worst_point_trajectory.png", times, worst_point_parameters,
        exact(worst_point_trajectory), predict(model, worst_point_trajectory), highlight=worst_point[0],
    )

    fixed_trajectory = trajectory_points(np.array([[1, .4, 4]], dtype=np.float32), times)
    report = {
        "epochs": args.epochs,
        "sampling": args.sampling,
        "training_seconds": elapsed,
        "versions": {"numpy": np.__version__, "torch": torch.__version__},
        "random_points": {"point_count": len(sampled), **metrics(predicted - reference)},
        "original_demo_trajectory": metrics(predict(model, fixed_trajectory) - exact(fixed_trajectory)),
        "in_range_validation": validation_metrics,
        "in_range_test": test_metrics,
    }
    text = json.dumps(report, indent=2, allow_nan=False)
    (args.output_dir / "metrics.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
