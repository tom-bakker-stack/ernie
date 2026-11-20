import mlx.core as mx
import math


def _normal2d(n_in: int, n_out: int, var: float, dtype: mx.Dtype = mx.float32) -> mx.array:
    """Sample an ``(n_in, n_out)`` matrix from ``N(0, var)``."""
    return mx.random.normal((n_in, n_out), dtype=dtype) * math.sqrt(var)

def xavier(n_in: int, n_out: int, dtype: mx.Dtype = mx.float32) -> mx.array:
    """Xavier/Glorot normal initialisation.

    Samples from ``N(0, 2 / (n_in + n_out))``. Keeps the variance of the
    activations and of the gradients about constant across layers. Suited to
    symmetric activations such as tanh.

    Parameters
    ----------
    n_in : int
        Number of input features (fan-in).
    n_out : int
        Number of output features (fan-out).
    dtype : mx.Dtype, default mx.float32
        Dtype of the weights.

    Returns
    -------
    mx.array
        Weight matrix of shape ``(n_in, n_out)``.

    Examples
    --------
    >>> abs(xavier(1000, 1000).var().item() - 2 / 2000) < 1e-4
    True
    """
    # Normal initialisation with variance for Xavier/Glorot initialisation
    return _normal2d(n_in, n_out, 2/(n_in + n_out), dtype)

def kaiming(n_in: int, n_out: int, dtype: mx.Dtype = mx.float32) -> mx.array:
    """He/Kaiming normal initialisation.

    Samples from ``N(0, 2 / n_in)``. The factor 2 makes up for ReLU-like
    activations, which set about half of the inputs to zero.

    Parameters
    ----------
    n_in : int
        Number of input features (fan-in).
    n_out : int
        Number of output features (fan-out).
    dtype : mx.Dtype, default mx.float32
        Dtype of the weights.

    Returns
    -------
    mx.array
        Weight matrix of shape ``(n_in, n_out)``.

    Examples
    --------
    >>> abs(kaiming(1000, 1000).var().item() - 2 / 1000) < 1e-4
    True
    """
    # Normal initialisation with variance for He/Kaiming initialisation
    return _normal2d(n_in, n_out, 2/n_in, dtype)
