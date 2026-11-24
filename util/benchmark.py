import mlx.core as mx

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
