import mlx.core as mx
import math


def _normal(n_in: int, n_out: int, var: float, dtype: mx.Dtype = mx.float32, batch: int = 1) -> mx.array:
    """Sample from ``N(0, var)``: an ``(n_in, n_out)`` matrix, or ``(batch, n_in, n_out)`` if ``batch > 1``."""
    shape = (n_in, n_out) if batch == 1 else (batch, n_in, n_out)
    return mx.random.normal(shape, dtype=dtype) * math.sqrt(var)

def xavier(n_in: int, n_out: int, dtype: mx.Dtype = mx.float32, batch: int = 1) -> mx.array:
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
    batch : int, default 1
        Number of independent matrices, e.g. one per attention head.

    Returns
    -------
    mx.array
        Weights of shape ``(n_in, n_out)`` if ``batch == 1``, else
        ``(batch, n_in, n_out)``.

    Examples
    --------
    >>> abs(xavier(1000, 1000).var().item() - 2 / 2000) < 1e-4
    True
    """
    # Normal initialisation with variance for Xavier/Glorot initialisation
    return _normal(n_in, n_out, 2/(n_in + n_out), dtype, batch)

def kaiming(n_in: int, n_out: int, dtype: mx.Dtype = mx.float32, batch: int = 1) -> mx.array:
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
    batch : int, default 1
        Number of independent matrices, e.g. one per attention head.

    Returns
    -------
    mx.array
        Weights of shape ``(n_in, n_out)`` if ``batch == 1``, else
        ``(batch, n_in, n_out)``.

    Examples
    --------
    >>> abs(kaiming(1000, 1000).var().item() - 2 / 1000) < 1e-4
    True
    >>> kaiming(4, 2).shape, kaiming(4, 2, batch=8).shape
    ((4, 2), (8, 4, 2))
    """
    # Normal initialisation with variance for He/Kaiming initialisation
    return _normal(n_in, n_out, 2/n_in, dtype, batch)
