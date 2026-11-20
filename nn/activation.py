import mlx.core as mx
import math
from typing import Callable

# Activation type
Activation = Callable[[mx.array], mx.array]

# Constant for the sqrt(2 / pi)
_SQRT_2dPI: float = math.sqrt(2 / math.pi)

# Implementation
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