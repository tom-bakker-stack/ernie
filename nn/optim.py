import mlx.core as mx
from typing import NamedTuple, Callable

class AdamWState(NamedTuple):
    """State of ``adamW`` after one step; pass it back in for the next step.

    Attributes
    ----------
    t : int
        Next step number; starts at 1.
    theta : mx.array
        Updated parameters.
    m, v : mx.array
        First and second moment estimates, without bias correction.
    """

    t: int
    theta: mx.array
    m: mx.array
    v: mx.array

def adamW(
    theta_tm1: mx.array,
    g_t: mx.array,
    t: int,
    m_tm1: mx.array | float = 0,
    v_tm1: mx.array | float = 0,
    lr: float = 1e-3,
    lmbda: float = 1e-2,
    B1: float = 0.9,
    B2: float = 0.999,
    eta: Callable[[int], float] | float = 1,
    eps: float = 1e-10
) -> AdamWState:
    """One step of AdamW: Adam with decoupled weight decay.

    ``m_t = B1 m_{t-1} + (1 - B1) g_t`` and ``v_t = B2 v_{t-1} + (1 - B2) g_t^2``,
    ``m̂_t = m_t / (1 - B1^t)`` and ``v̂_t = v_t / (1 - B2^t)``, then
    ``theta_t = theta_{t-1} - eta_t (lr m̂_t / (sqrt(v̂_t) + eps) + lmbda theta_{t-1})``.

    The step in each coordinate is about ``lr * eta_t``, whatever the scale of
    the gradient. The weight decay acts on ``theta`` directly, not through the
    gradient, so ``v`` does not rescale it.

    Parameters
    ----------
    theta_tm1 : mx.array
        Parameters before the step.
    g_t : mx.array
        Gradient of the loss at ``theta_tm1``, same shape.
    t : int
        Step number, starting at 1; ``t = 0`` divides by zero in the bias correction.
    m_tm1, v_tm1 : mx.array or float, default 0
        Moments from the previous step; ``0`` at the start.
    lr : float, default 1e-3
        Step size ``alpha`` of the Adam term.
    lmbda : float, default 1e-2
        Weight decay; ``0`` gives plain Adam.
    B1, B2 : float, default 0.9, 0.999
        Decay rates of the first and second moment.
    eta : Callable[[int], float] or float, default 1
        Schedule multiplier ``eta_t``: a function of ``t`` or a constant.
        Scales both the Adam step and the weight decay.
    eps : float, default 1e-10
        Added to ``sqrt(v̂_t)`` to avoid division by zero.

    Returns
    -------
    AdamWState
        ``t + 1``, the new ``theta``, and the moments ``m_t``, ``v_t``.

    Examples
    --------
    The first step is ``lr`` per coordinate, whatever the gradient size:

    >>> s = adamW(mx.array(1.0), mx.array(1.0), t=1, lr=0.1, lmbda=0)
    >>> s.t, round(s.theta.item(), 6)
    (2, 0.9)
    >>> round(adamW(mx.array(1.0), mx.array(100.0), t=1, lr=0.1, lmbda=0).theta.item(), 6)
    0.9
    """
    eta_t =eta(t) if isinstance(eta, Callable) else eta
    # First moment - EMA modelling isclose(m_t, E[g])
    m_t = B1 * m_tm1 + (1 - B1) * g_t
    # Second moment - EMA modelling isclose(v_t, E[g**2] = E[g]**2 + Var[g])
    v_t = B2 * v_tm1 + (1 - B2) * g_t**2
    # Bias correction
    m_t_hat = m_t / (1 - B1**t); v_t_hat = v_t / (1 - B2**t)
    # Computing new weights
    theta_t = theta_tm1  - eta_t * ( lr * m_t_hat / (mx.sqrt(v_t_hat) + eps) + lmbda * theta_tm1)
    # Building new state
    return AdamWState(
        t = t + 1,
        theta = theta_t,
        m = m_t,
        v = v_t,
    )

def linear_warmup_decay(t: int, T_w: int, T: int) -> float:
    """Learning-rate multiplier: linear rise to 1, then linear fall to 0.

    ``eta(t) = t / T_w`` for ``t <= T_w``, else ``(T - t) / (T - T_w)``.
    The warmup keeps the first steps small while Adam's moment estimates
    are still noisy.

    Parameters
    ----------
    t : int
        Step number, starting at 1.
    T_w : int
        Number of warmup steps; ``eta`` peaks at 1 when ``t = T_w``.
    T : int
        Total number of steps; ``eta`` is 0 at ``t = T``, negative after.

    Returns
    -------
    float
        Multiplier in ``[0, 1]`` for ``1 <= t <= T``.

    Examples
    --------
    >>> [linear_warmup_decay(t, T_w=100, T=1000) for t in (50, 100, 550, 1000)]
    [0.5, 1.0, 0.5, 0.0]
    """
    return t / T_w if t <= T_w else (T - t) / (T - T_w)