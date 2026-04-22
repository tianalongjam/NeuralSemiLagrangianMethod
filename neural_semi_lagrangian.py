import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import copy
from typing import Callable, Optional, Tuple


class FeedforwardNet(nn.Module):
    """
    Simple tanh feedforward network.

    Parameters
    ----------
    input_dim : int
        Spatial dimension d (+ parameter dimension p if parametric).
    hidden_sizes : list[int]
        Widths of hidden layers, e.g. [64, 64, 64].
    output_dim : int
        Output dimension (1 for scalar PDE solution).
    activation : str
        One of 'tanh' | 'sin' | 'hat'.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_sizes: list[int],
        output_dim: int = 1,
        activation: str = "tanh",
    ):
        super().__init__()
        act_map = {
            "tanh": nn.Tanh(),
            "sin": SinActivation(),
            "hat": HatActivation(),
        }
        act = act_map[activation]

        layers = []
        prev = input_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(prev, h))
            layers.append(copy.deepcopy(act))
            prev = h
        layers.append(nn.Linear(prev, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class SinActivation(nn.Module):
    def forward(self, x):
        return torch.sin(x)


class HatActivation(nn.Module):
    """Regularised hat function from Eq. (B.1): exp(-12 tanh(x/2)²)."""
    def forward(self, x):
        return torch.exp(-12.0 * torch.tanh(x / 2.0) ** 2)


def compute_characteristic_foot(
    x: torch.Tensor,
    mu: Optional[torch.Tensor],
    t_n: float,
    t_n1: float,
    advection_field: Callable,
    n_substeps: int = 1,
) -> torch.Tensor:
    """
    Compute the approximate foot X̃(tⁿ; tⁿ⁺¹, x, µ) of the backward
    characteristic curve via RK4 (Algorithm 3, third branch).

    Solves  dX/ds = a(s, X, µ),  X(tⁿ⁺¹) = x,  backwards to s = tⁿ.

    Parameters
    ----------
    x        : (Nc, d) tensor  – current positions (at time tⁿ⁺¹)
    mu       : (Nc, p) tensor or None – parameter values
    t_n      : float  – start time of the step
    t_n1     : float  – end time of the step  (t_n1 > t_n)
    advection_field : Callable(s, x, mu) -> (Nc, d)
    n_substeps : int  – number of RK4 sub-steps

    Returns
    -------
    X_foot : (Nc, d) tensor – approximate foot at time tⁿ
    """
    dt = t_n1 - t_n          
    dtau = dt / n_substeps    

    X = x.clone()
    tau = t_n1

    for _ in range(n_substeps):
        def f(s, y):
            return -advection_field(s, y, mu)

        k1 = f(tau,           X)
        k2 = f(tau - dtau/2,  X + dtau/2 * k1)
        k3 = f(tau - dtau/2,  X + dtau/2 * k2)
        k4 = f(tau - dtau,    X + dtau   * k3)

        X = X + (dtau / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        tau = tau - dtau

    return X


def sample_collocation_points(
    Nc: int,
    domain: list[Tuple[float, float]],
    param_domain: Optional[list[Tuple[float, float]]],
    device: torch.device,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """
    Uniformly sample Nc collocation points in Ω × M.

    Parameters
    ----------
    Nc : number of collocation points
    domain : list of (lo, hi) for each spatial dimension
    param_domain : list of (lo, hi) for each parameter dimension, or None

    Returns
    -------
    x  : (Nc, d) tensor
    mu : (Nc, p) tensor or None
    """
    d = len(domain)
    lo = torch.tensor([b[0] for b in domain], dtype=torch.float32, device=device)
    hi = torch.tensor([b[1] for b in domain], dtype=torch.float32, device=device)
    x = lo + (hi - lo) * torch.rand(Nc, d, device=device)

    mu = None
    if param_domain is not None:
        p = len(param_domain)
        lo_m = torch.tensor([b[0] for b in param_domain], dtype=torch.float32, device=device)
        hi_m = torch.tensor([b[1] for b in param_domain], dtype=torch.float32, device=device)
        mu = lo_m + (hi_m - lo_m) * torch.rand(Nc, p, device=device)

    return x, mu



def optimize_step(
    model: FeedforwardNet,
    target_values: torch.Tensor,        
    x_pts: torch.Tensor,                
    mu_pts: Optional[torch.Tensor],     
    n_epochs: int,
    lr: float = 1e-3,
    use_lbfgs: bool = True,
    lbfgs_frac: float = 0.1,
    device: torch.device = torch.device("cpu"),
    use_natural_gradient: bool = False, 
) -> float:
    """
    Solve   θⁿ⁺¹ ∈ argmin_ϑ (1/Nc) Σ_k |u_ϑ(x_k,µ_k) - target_k|²

    Parameters
    ----------
    model         : neural network to optimise (modified in-place)
    target_values : (Nc,) tensor – right-hand side u_θⁿ(X̃)
    x_pts, mu_pts : collocation points and parameters
    n_epochs      : total number of optimisation epochs
    lr            : Adam learning rate
    use_lbfgs     : switch to L-BFGS for the last `lbfgs_frac` fraction
    use_natural_gradient : apply natural gradient preconditioning (NGD)

    Returns
    -------
    final_loss : float
    """
    inp = x_pts if mu_pts is None else torch.cat([x_pts, mu_pts], dim=-1)
    target = target_values.detach()

    n_adam = int(n_epochs * (1 - lbfgs_frac)) if use_lbfgs else n_epochs
    n_lbfgs = n_epochs - n_adam

    optimizer_adam = optim.Adam(model.parameters(), lr=lr)
    loss_val = 0.0
    for _ in range(n_adam):
        optimizer_adam.zero_grad()
        pred = model(inp)
        loss = torch.mean((pred - target) ** 2)
        loss.backward()
        if use_natural_gradient:
            _apply_natural_gradient(model, inp)
        optimizer_adam.step()
        loss_val = loss.item()

    if n_lbfgs > 0:
        optimizer_lbfgs = optim.LBFGS(
            model.parameters(),
            lr=1.0,
            max_iter=n_lbfgs,
            history_size=50,
            line_search_fn="strong_wolfe",
        )
        def closure():
            optimizer_lbfgs.zero_grad()
            pred = model(inp)
            loss = torch.mean((pred - target) ** 2)
            loss.backward()
            return loss
        loss_obj = optimizer_lbfgs.step(closure)
        loss_val = loss_obj.item() if loss_obj is not None else loss_val

    return loss_val


def _apply_natural_gradient(model: FeedforwardNet, inp: torch.Tensor, eps: float = 1e-4):
    """
    Simple diagonal NGD preconditioner:  g ← g / (F_diag + eps)
    where F_diag ≈ E[|∂_θ N|²] estimated from the current batch.
    """
    with torch.no_grad():
        for p in model.parameters():
            if p.grad is not None:
                fisher_diag = p.grad.data ** 2 + eps
                p.grad.data /= fisher_diag



class NeuralSemiLagrangian:
    """
    Neural Semi-Lagrangian solver for the parametric advection equation.

    Algorithm 1 (from the paper):
      Initialization : fit θ⁰ to u0
      Time loop      : θⁿ⁺¹ = argmin Σ|u_ϑ(x_k) - u_θⁿ(X̃(tⁿ;tⁿ⁺¹,x_k,µ_k))|²

    Parameters
    ----------
    u0 : Callable(x, mu) -> tensor  – initial condition
    advection_field : Callable(t, x, mu) -> tensor  – velocity a(t, x, µ)
    domain : list of (lo, hi) for each spatial dimension
    param_domain : list of (lo, hi) or None (non-parametric case)
    hidden_sizes : hidden layer widths
    activation : 'tanh' | 'sin' | 'hat'
    Nc : number of collocation points per step
    n_epochs_init : epochs for initial condition fitting
    n_epochs_iter : epochs per time step
    lr : Adam learning rate
    use_lbfgs : use L-BFGS for last 10 % of epochs
    n_char_substeps : RK4 sub-steps for characteristic curve
    use_natural_gradient : apply NGD preconditioning
    device : 'cpu' or 'cuda'
    verbose : print progress
    """

    def __init__(
        self,
        u0: Callable,
        advection_field: Callable,
        domain: list[Tuple[float, float]],
        param_domain: Optional[list[Tuple[float, float]]] = None,
        hidden_sizes: list[int] = (64, 64, 64),
        activation: str = "tanh",
        Nc: int = 5000,
        n_epochs_init: int = 1000,
        n_epochs_iter: int = 500,
        lr: float = 1.5e-2,
        use_lbfgs: bool = True,
        n_char_substeps: int = 1,
        use_natural_gradient: bool = False,
        device: str = "cpu",
        verbose: bool = True,
    ):
        self.u0 = u0
        self.advection_field = advection_field
        self.domain = domain
        self.param_domain = param_domain
        self.Nc = Nc
        self.n_epochs_init = n_epochs_init
        self.n_epochs_iter = n_epochs_iter
        self.lr = lr
        self.use_lbfgs = use_lbfgs
        self.n_char_substeps = n_char_substeps
        self.use_natural_gradient = use_natural_gradient
        self.verbose = verbose
        self.device = torch.device(device)

        d = len(domain)
        p = len(param_domain) if param_domain is not None else 0
        input_dim = d + p

        self.model = FeedforwardNet(
            input_dim, list(hidden_sizes), output_dim=1, activation=activation
        ).to(self.device)

        self.history: dict = {"times": [], "losses": []}


    def initialize(self):
        """
        Step 3 of Algorithm 1:
          θ⁰ ∈ argmin_ϑ Σ_k |u_ϑ(x_k, µ_k) - u0(x_k, µ_k)|²
        """
        if self.verbose:
            print("=== Initialization: fitting θ⁰ to u0 ===")

        x, mu = sample_collocation_points(
            self.Nc, self.domain, self.param_domain, self.device
        )

        with torch.no_grad():
            target = self.u0(x, mu)  # (Nc,)

        loss = optimize_step(
            self.model, target, x, mu,
            n_epochs=self.n_epochs_init,
            lr=self.lr,
            use_lbfgs=self.use_lbfgs,
            device=self.device,
            use_natural_gradient=self.use_natural_gradient,
        )
        if self.verbose:
            print(f"  Init loss: {loss:.3e}")

#algo 1
    def solve(self, T: float, dt: float):
        """
        Run Algorithm 1 from t=0 to t=T with time step dt.

        Parameters
        ----------
        T  : final time
        dt : time step

        Returns
        -------
        times   : list of floats
        snapshots : list of model copies at each time
        """
        self.initialize()
        self.history["times"].append(0.0)
        self.history["losses"].append(0.0)
        snapshots = [copy.deepcopy(self.model)]

        t = 0.0
        step = 0

        while t < T - 1e-12:
            dt_eff = min(dt, T - t)
            t_n  = t
            t_n1 = t + dt_eff
            step += 1

            x_k, mu_k = sample_collocation_points(
                self.Nc, self.domain, self.param_domain, self.device
            )

            with torch.no_grad():
                X_foot = compute_characteristic_foot(
                    x_k, mu_k,
                    t_n=t_n, t_n1=t_n1,
                    advection_field=self.advection_field,
                    n_substeps=self.n_char_substeps,
                )

            with torch.no_grad():
                inp_foot = X_foot if mu_k is None else torch.cat([X_foot, mu_k], dim=-1)
                target = self.model(inp_foot)   # u_θⁿ(X̃)


            loss = optimize_step(
                self.model, target, x_k, mu_k,
                n_epochs=self.n_epochs_iter,
                lr=self.lr,
                use_lbfgs=self.use_lbfgs,
                device=self.device,
                use_natural_gradient=self.use_natural_gradient,
            )

            t = t_n1
            self.history["times"].append(t)
            self.history["losses"].append(loss)
            snapshots.append(copy.deepcopy(self.model))

            if self.verbose:
                print(f"  Step {step:4d} | t = {t:.4f} / {T:.4f} | loss = {loss:.3e}")

        return self.history["times"], snapshots

#evaluate the model

    @torch.no_grad()
    def predict(
        self,
        x: torch.Tensor,
        mu: Optional[torch.Tensor] = None,
        model: Optional[FeedforwardNet] = None,
    ) -> torch.Tensor:
        """
        Evaluate u_θ(t)(x, µ) = N(x, µ; θ).

        Parameters
        ----------
        x   : (N, d) tensor
        mu  : (N, p) tensor or None
        model : use this model instead of self.model (e.g. a snapshot)
        """
        m = model if model is not None else self.model
        inp = x if mu is None else torch.cat([x, mu], dim=-1)
        return m(inp.to(self.device))



if __name__ == "__main__":
    import matplotlib.pyplot as plt

    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}\n")

    a_val  = 1.0        
    nu_val = 0.1        
    T      = 1.0        
    dt     = 0.25       

    def u0(x, mu):
        return torch.exp(-((x[:, 0] - 0.5) ** 2) / (2 * nu_val ** 2))

    def u_exact(t, x):
        return torch.exp(-((x - 0.5 - a_val * t) ** 2) / (2 * nu_val ** 2))

    def advection(t, x, mu):
        return torch.full_like(x, a_val)

    solver = NeuralSemiLagrangian(
        u0=u0,
        advection_field=advection,
        domain=[(0.0, 2.0)],
        param_domain=None,                     
        hidden_sizes=[40, 40, 40],
        activation="tanh",
        Nc=3000,
        n_epochs_init=1500,
        n_epochs_iter=150,
        lr=1.5e-2,
        use_lbfgs=True,
        n_char_substeps=1,                     
        use_natural_gradient=False,
        device=device,
        verbose=True,
    )

    times, snapshots = solver.solve(T=T, dt=dt)

    x_test = torch.linspace(0.0, 2.0, 500, device=device).unsqueeze(-1)
    x_np   = x_test.cpu().numpy().flatten()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("NSL – 1D constant advection (Algorithm 1 demo)", fontsize=13)

    ax = axes[0]
    t_plot = times[-1]
    u_nsl  = solver.predict(x_test, model=snapshots[-1]).cpu().numpy()
    u_ref  = u_exact(t_plot, x_test.cpu()).numpy()
    ax.plot(x_np, u_ref,  "k-",  linewidth=1.5, label="Exact")
    ax.plot(x_np, u_nsl, "r--", linewidth=1.5, label=f"NSL (t={t_plot:.2f})")
    ax.set_xlabel("x"); ax.set_ylabel("u"); ax.set_title("Solution at final time")
    ax.legend(); ax.grid(True, alpha=0.3)

    ax2 = axes[1]
    ax2.plot(x_np, u_ref - u_nsl, "b-", linewidth=1.2)
    ax2.set_xlabel("x"); ax2.set_ylabel("error")
    ax2.set_title(f"Pointwise error  (L∞ ≈ {np.max(np.abs(u_ref - u_nsl)):.2e})")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    # plt.savefig("/mnt/user-data/outputs/nsl_demo.png", dpi=150)
    print("\nPlot saved to nsl_demo.png")
    plt.show()
