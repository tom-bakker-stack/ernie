import mlx.core as mx
import math

# Constant for the sqrt(2 / pi)
_SQRT_2dPI: float = math.sqrt(2 / math.pi)

def GELU(x: mx.array, c: float = 0.044715) -> mx.array:
    """Gaussian Error Linear Unit, tanh approximation.

    ``GELU(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + c * x^3)))``.

    Parameters
    ----------
    x : mx.array
        Input of any shape.
    c : float, default 0.044715
        Coefficient of the cubic term.

    Returns
    -------
    mx.array
        Output of the same shape as ``x``.

    Examples
    --------
    >>> round(GELU(mx.array(1.0)).item(), 4)
    0.8412
    """
    return 0.5 * x * (1 + mx.tanh( _SQRT_2dPI * (x + c * x**3)) )

def softmax(x: mx.array, axis: int = -1) -> mx.array:
    """Softmax along one axis.

    ``softmax(x)_i = exp(x_i) / sum_j exp(x_j)``.

    Parameters
    ----------
    x : mx.array
        Input of any shape.
    axis : int, default -1
        Axis to normalize over.

    Returns
    -------
    mx.array
        Output of the same shape as ``x``; entries along ``axis`` are in
        ``(0, 1)`` and sum to 1.

    Examples
    --------
    >>> softmax(mx.array([[0.0, 0.0], [0.0, 1000.0]])).tolist()
    [[0.5, 0.5], [0.0, 1.0]]
    """
    # Computing the exponent for softmax using log-sum-exp 
    e = mx.exp(x - x.max(axis=axis, keepdims=True))
    # Computing softmax
    return e / e.sum(axis=axis, keepdims=True)


def tanh(x: mx.array) -> mx.array:
    e2x = mx.exp(2 * x)
    return (e2x - 1) / (e2x + 1)