# Neural Semi-Lagrangian (NSL) Method

A PyTorch implementation of **Algorithm 1** from:

> **Neural semi-Lagrangian method for high-dimensional advection-diffusion problems**  
> Franck, Michel-Dansac, Navoret, Vigon (2025) — [arXiv:2504.20715](https://arxiv.org/abs/2504.20715)

---

## Overview

Classical numerical methods (finite volume, finite difference) suffer from the **curse of dimensionality** when applied to high-dimensional PDEs: the number of degrees of freedom grows exponentially with dimension. The semi-Lagrangian method avoids stability-driven time-step restrictions but remains grid-based. This code combines both ideas:

- **Semi-Lagrangian transport** — the solution is propagated along backward characteristic curves at each time step, eliminating CFL-like stability conditions.
- **Neural network approximation** — the solution is represented as a feedforward network whose weights are updated at each step by solving a nonlinear least-squares problem. No mesh is required.

The result is a mesh-free, GPU-friendly solver that scales gracefully to high dimensions and supports **parametric PDEs** (where physical parameters such as advection speed or variance are inputs to the network).

### Supported PDE

The parametric linear advection-diffusion problem:

```
∂_t u + a(t, x, µ) · ∇u − σ Δu = 0,   x ∈ Ω ⊂ ℝᵈ, t ∈ (0, T), µ ∈ M ⊂ ℝᵖ
u(0, x, µ) = u₀(x, µ)
```

Pure advection (`σ = 0`) and parametric problems are fully supported.

---

## Algorithm

**Initialization** — fit network parameters θ⁰ to the initial condition u₀ by minimising

```
θ⁰ ∈ argmin_ϑ  Σₖ |u_ϑ(xₖ, µₖ) − u₀(xₖ, µₖ)|²
```

**Time loop** — at each step n, update the parameters by solving

```
θⁿ⁺¹ ∈ argmin_ϑ  Σₖ |u_ϑ(xₖ, µₖ) − u_θⁿ( X̃(tⁿ; tⁿ⁺¹, xₖ, µₖ) )|²
```

where `X̃` is the approximate foot of the backward characteristic curve (computed via RK4). Collocation points `(xₖ, µₖ)` are resampled randomly at every iteration of the optimiser.

---

## File structure

```
neural_semi_lagrangian.py   # full implementation + 1D demo
README.md                   # this file
```

---

## Requirements

```bash
pip install torch matplotlib
```

Python ≥ 3.10 and PyTorch ≥ 2.0 are recommended. A CUDA-capable GPU is optional but speeds things up significantly for larger problems.

---

## Quick start

Run the built-in 1D demo (Section 4.1.1 of the paper — constant advection of a Gaussian pulse):

```bash
python neural_semi_lagrangian.py
```

This solves

```
∂_t u + ∂_x u = 0,   x ∈ (0, 2), t ∈ (0, 1)
u(0, x) = exp(−(x − 0.5)² / (2 · 0.1²))
```

using 4 time steps and saves a comparison plot to `nsl_demo.png`.

---

## API reference

### `NeuralSemiLagrangian`

The main solver class implementing Algorithm 1.

```python
solver = NeuralSemiLagrangian(
    u0,                     # Callable(x, mu) -> tensor   initial condition
    advection_field,        # Callable(t, x, mu) -> tensor  velocity a(t, x, µ)
    domain,                 # list of (lo, hi) per spatial dimension
    param_domain=None,      # list of (lo, hi) per parameter dimension, or None
    hidden_sizes=[64,64,64],
    activation="tanh",      # "tanh" | "sin" | "hat"
    Nc=5000,                # collocation points per step
    n_epochs_init=1000,
    n_epochs_iter=500,
    lr=1.5e-2,
    use_lbfgs=True,         # switch to L-BFGS for last 10 % of epochs
    n_char_substeps=1,      # RK4 sub-steps for characteristic curve
    use_natural_gradient=False,
    device="cpu",
    verbose=True,
)

times, snapshots = solver.solve(T=1.0, dt=0.25)
u_pred = solver.predict(x_test, mu=None, model=snapshots[-1])
```

#### Key methods

| Method | Description |
|--------|-------------|
| `solver.initialize()` | Fit θ⁰ to the initial condition (called automatically by `solve`). |
| `solver.solve(T, dt)` | Run the full time loop; returns `(times, snapshots)` where `snapshots[n]` is a copy of the network at time `tⁿ`. |
| `solver.predict(x, mu, model)` | Evaluate the network at arbitrary points. Pass a snapshot to evaluate at a past time. |

---

### `FeedforwardNet`

Standard tanh/sin/hat feedforward network.

```python
net = FeedforwardNet(input_dim=1, hidden_sizes=[64, 64, 64], output_dim=1, activation="tanh")
```

The regularised hat activation (Eq. B.1 of the paper) is `activation="hat"`:

```
hat(x) = exp(−12 · tanh(x/2)²)
```

It is particularly effective for localised solutions such as Gaussian bumps.

---

### `compute_characteristic_foot`

Backward RK4 integration of `dX/ds = a(s, X, µ)` from `t_{n+1}` back to `t_n`.

```python
X_foot = compute_characteristic_foot(
    x, mu, t_n=0.75, t_n1=1.0,
    advection_field=my_advection,
    n_substeps=4,
)
```

---

## Extending to your own problem

### Non-parametric advection

Set `param_domain=None`. The network input is then `x` only.

### Parametric advection

Set `param_domain` to a list of `(lo, hi)` intervals. The network input becomes `[x, µ]` concatenated, so a single network covers the entire parameter space.

### Advection-diffusion

Following Section 3.4 of the paper, replace the single characteristic foot with `2d` diffusion-shifted feet:

```
X̃ᵢ(tⁿ; tⁿ⁺¹, x) = X̃(tⁿ; tⁿ⁺¹, x) + √(2d σ Δt) · vᵢ
```

where `v₁, …, v_{2d}` are the canonical basis vectors and their negatives. The optimisation target becomes the average of the network evaluated at all `2d` feet.

### Natural gradient preconditioning (Section 3.5.1)

Set `use_natural_gradient=True`. This applies a diagonal Fisher preconditioner to the Adam gradient at each step, often yielding substantially lower errors for the same number of epochs (see Table 5 of the paper).

---

## Hyperparameter guidance

| Hyperparameter | Effect | Typical range |
|---|---|---|
| `Nc` | Reduces Monte-Carlo integration error (∝ 1/√Nc) | 1 000 – 150 000 |
| `n_epochs_init` | Accuracy of the initial condition fit | 500 – 2 500 |
| `n_epochs_iter` | Accuracy of each time step | 50 – 500 |
| `hidden_sizes` | Network expressiveness | `[40,40,40]` – `[80,80,80,80]` |
| `dt` | Larger Δt → fewer (harder) optimisation problems; smaller Δt → more (easier) ones | problem-dependent |
| `activation` | `tanh` for smooth solutions; `sin` for oscillatory; `hat` for localised | — |

A good starting point is the configuration from Table B.9 of the paper (reproduced in the demo's `__main__` block).

---

## Reproducing paper results

The demo in `__main__` reproduces the non-parametric 1D constant advection experiment (Section 4.1.1). To reproduce other experiments, adjust the following:

| Section | Key changes |
|---|---|
| 4.1.2 Parametric 1D | Add `param_domain=[(0.05,0.15),(0.5,1.0)]`; increase `Nc`, `n_epochs_iter` |
| 4.2.1 2D rotating transport | 2D `domain`; exact characteristic curve via closed-form `X_ex` |
| 4.2.2 Vlasov 1D1V | 2D `domain`; RK4 characteristic solver with `n_char_substeps=5`; double precision |
| 4.5 High-dimensional | Increase `d`; use `activation="sin"` or `"hat"`; enable `use_natural_gradient=True` |

---

## Citation

```bibtex
@article{franck2025nsl,
  title   = {Neural semi-{L}agrangian method for high-dimensional advection-diffusion problems},
  author  = {Franck, Emmanuel and Michel-Dansac, Victor and Navoret, Laurent and Vigon, Vincent},
  journal = {arXiv preprint arXiv:2504.20715},
  year    = {2025}
}
```

---

## License

MIT
