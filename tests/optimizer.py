import mlx.core as mx

from dataclasses import dataclass
from functools import partial
from typing import cast
from fplot import plot, figure
from prettytable import PrettyTable

from nn.optim import adamW, linear_warmup_decay

def rosenbrock(x: mx.array) -> mx.array:
    """Rosenbrock function, a standard test problem for optimisers.

    ``f(x) = sum_i [100 (x_{i+1} - x_i^2)^2 + (1 - x_i)^2]`` for ``i = 1 .. n-1``.
    The minimum ``f = 0`` is at ``x = (1, ..., 1)``, inside a long, curved,
    flat valley along ``x_{i+1} = x_i^2`` (Rosenbrock, 1960).

    Parameters
    ----------
    x : mx.array
        Points of shape ``(n, ...)``, with ``n >= 2``; axis 0 holds the
        coordinates, the other axes index the points (e.g. a grid).

    Returns
    -------
    mx.array
        Values of shape ``x.shape[1:]``; never negative.

    Examples
    --------
    >>> rosenbrock(mx.array([1.0, 1.0])).item()
    0.0
    >>> rosenbrock(mx.array([0.0, 0.0])).item()
    1.0
    >>> rosenbrock(mx.zeros((3, 4, 5))).shape
    (4, 5)
    """
    return (100 * ( x[1:] - x[:-1]**2 )**2 + (1 - x[:-1])**2).sum(axis=0)

# All settings of one run; a CLI can later build this from its arguments
@dataclass(frozen=True)
class Config:
    # AI-generated: written by Claude Opus 5.5 (Anthropic), reviewed by the author
    theta0: tuple[float, float] = (-1.2, 1.0)  # standard start (Moré, Garbow & Hillstrom, 1981)
    dtype: mx.Dtype = mx.float32
    T: int = 5000
    T_w: int = 250
    lr: float = 1e-1
    lmbda: float = 0.0  # weight decay pulls theta to 0 and moves the minimum away from (1, 1)
    B1: float = 0.9
    B2: float = 0.999
    stop_early: bool = False  # allclose fires during warmup, when steps are tiny
    xlim: tuple[float, float] = (-1.5, 1.5)
    ylim: tuple[float, float] = (-1.0, 2.0)
    res: int = 500
    save: str | None = None


# Run AdamW on the Rosenbrock function; returns the points visited, shape (steps + 1, 2)
def run(cfg: Config) -> mx.array:
    # AI-generated: written by Claude Opus 5.5 (Anthropic), reviewed by the author
    # Linear warmup and decay setup
    eta = partial(linear_warmup_decay, T_w=cfg.T_w, T=cfg.T)
    # Freezing static params in optimizer
    step = partial(adamW, eta=eta, lr=cfg.lr, lmbda=cfg.lmbda, B1=cfg.B1, B2=cfg.B2)
    # Gradient for the objective function
    df = mx.grad(rosenbrock)
    # Initial weights
    theta = mx.array(cfg.theta0, dtype=cfg.dtype)
    # Initial conditions
    t, m, v = 1, 0, 0
    # Store path of solutions
    path = [theta]
    # Running optimizer
    for _ in range(cfg.T):
        # Optimizer step
        t, theta, m, v = step(theta, df(theta), t, m_tm1=m, v_tm1=v)
        path.append(theta)
        # Stop once a step no longer changes theta
        if cfg.stop_early and mx.allclose(path[-2], path[-1]): break
    # mx array from path
    return mx.stack(path)


# Three panels: path over the log heatmap, error per step, learning-rate schedule
def plot_run(cfg: Config, path: mx.array):
     # AI-generated: written by Claude Opus 5.5 (Anthropic), reviewed by the author
    x, y = mx.linspace(*cfg.xlim, cfg.res), mx.linspace(*cfg.ylim, cfg.res)
    X, Y = mx.meshgrid(x, y)
    Z = rosenbrock(mx.stack([X, Y], axis=-1).T).T

    xs, ys = path.T
    k = max(1, len(path) // 50)
    p_path = plot().heatmap(mx.log1p(Z), x=x, y=y, cbar_label=r"$\log(1 + f)$") \
        .line(xs, ys, color="r", lw=1.5, label="AdamW") \
        .scatter(xs[::k], ys[::k], color="r", s=12) \
        .scatter([1.0], [1.0], color="w", marker="*", s=120, zorder=3, label=r"$x^*$") \
        .labels(x=r"$x_1$", y=r"$x_2$",
                title=r"$f(\mathbf{x}) = \sum_{i=1}^{n-1} \left[100\,(x_{i+1} - x_i^2)^2 + (1 - x_i)^2\right]$") \
        .legend()

    # Error per step: f* = 0 and x* = (1, 1)
    ts = mx.arange(len(path))
    p_err = plot().line(ts, rosenbrock(path.T), label=r"$f(\theta_t) - f^*$") \
        .line(ts, mx.linalg.norm(path - 1, axis=1), label=r"$\|\theta_t - x^*\|$") \
        .logy().grid(alpha=0.3).legend() \
        .labels(x=r"$t$", y="error", title=f"Convergence ({len(path) - 1} steps)")

    ts_eta = list(range(1, cfg.T + 1))
    p_eta = plot().line(ts_eta, [linear_warmup_decay(t, cfg.T_w, cfg.T) for t in ts_eta]) \
        .grid(alpha=0.3) \
        .labels(x=r"$t$", y=r"$\eta(t)$",
                title=rf"Linear warmup ($T_w = {cfg.T_w}$) and decay ($T = {cfg.T}$)")

    return figure(p_path, p_err, p_eta).size(18, 5)


# Table of the start, the final point and the optimum: theta, f(theta) and distance to x*
def report(path: mx.array) -> str:
    # AI-generated: written by Claude Opus 5.5 (Anthropic), reviewed by the author
    x_star = mx.array([1.0, 1.0])
    t = PrettyTable(["point", "theta", "f(theta)", "|theta - x*|"], align="r")
    t.align["point"] = "l"
    for name, p in [("start", path[0]), (f"final ({len(path) - 1} steps)", path[-1]), ("optimum x*", x_star)]:
        theta = "(" + ", ".join(f"{v:.6f}" for v in cast(list[float], p.tolist())) + ")"
        t.add_row([name, theta, f"{rosenbrock(p).item():.3e}", f"{mx.linalg.norm(p - x_star).item():.3e}"])
    return t.get_string()


# Entry point: run, print the report, then show or save the figure
def main(cfg: Config = Config()) -> mx.array:
    # AI-generated: written by Claude Opus 5.5 (Anthropic), reviewed by the author
    path = run(cfg)
    print(report(path))
    fig = plot_run(cfg, path)
    fig.save(cfg.save) if cfg.save else fig.show()
    return path


if __name__ == "__main__":
    main()
