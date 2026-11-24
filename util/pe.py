import mlx.core as mx

def PE(seq_len: int, d: int, n: int = 10_000, dtype: mx.Dtype = mx.float32) -> mx.array:
    """Sinusoidal positional encoding of shape ``(seq_len, d)``.

    ``PE[p, 2i] = sin(p / n^(2i/d))`` and ``PE[p, 2i+1] = cos(p / n^(2i/d))``.

    Parameters
    ----------
    seq_len : int
        Number of positions.
    d : int
        Embedding dimension. Must be even.
    n : int
        Base of the wavelengths, usually ``10000``.
    dtype : mx.Dtype, default mx.float32
        Dtype of the result.

    Returns
    -------
    mx.array
        Encoding of shape ``(seq_len, d)``; row ``p`` is position ``p``.

    Examples
    --------
    >>> PE(1, 4, 10000).tolist()
    [[0.0, 1.0, 0.0, 1.0]]
    """
    assert d % 2 == 0
    # Dimension indices 
    i = mx.arange(int(d/2), dtype=mx.float32)[None, :]
    # Positional indices
    P = mx.arange(seq_len, dtype=mx.float32)[:, None]
    # The x called in either sin(x) or cos(x) for even and uneven dimensions respectively
    x = P * n**(-2*i/d) 
    # Building positional encoding matrix
    PE = mx.zeros((seq_len, d), dtype=mx.float32)
    # Computing even dimensions
    PE[:, ::2] = mx.sin(x)
    # Computing odd dimensions
    PE[:, 1::2] = mx.cos(x)
    # Casting to required dtype
    return PE.astype(dtype)