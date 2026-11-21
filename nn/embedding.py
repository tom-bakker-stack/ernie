import mlx.core as mx

from util.decorators import config_parse


@config_parse
def embedding(X: mx.array, W: mx.array) -> mx.array:
    """Look up the embedding of each token id, ``W[X]``.

    Parameters
    ----------
    X : mx.array
        Integer token ids of any shape, each in ``[0, vocab_size)``.
    W : mx.array
        Embedding table of shape ``(vocab_size, d)``.

    Returns
    -------
    mx.array
        Embeddings of shape ``X.shape + (d,)``.

    Examples
    --------
    >>> W = mx.arange(6, dtype=mx.float32).reshape(3, 2)
    >>> embedding(mx.array([2, 0]), W).tolist()
    [[4.0, 5.0], [0.0, 1.0]]
    >>> embedding(mx.array([[1, 2]]), **{"W": W}).shape
    (1, 2, 2)
    """
    return W[X]
