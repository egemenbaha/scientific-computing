# 01 — 1D heat equation (finite differences)

**Semester:** 1 · **Stack:** Python

## Physical model

One-dimensional heat conduction on a rod. State the PDE, initial condition, and boundary conditions before any code.

## Mathematical formulation

$$\partial_t u = \alpha \, \partial_{xx} u$$

Discretisation, CFL / stability restriction, truncation error.

## Numerical method

- Forward Euler + second-order central differences
- Optional: implicit / Crank–Nicolson

## Stability

Derive the restriction on $\Delta t / (\Delta x)^2$. Show a stable and an unstable run.

## Convergence

Grid refinement. Measured order vs expected order.

## Results

Plots of $u(x,t)$ and error vs exact (or manufactured) solution.

## Error analysis

Local truncation vs global error. What the scheme cannot do.
