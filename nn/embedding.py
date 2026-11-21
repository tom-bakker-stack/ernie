import mlx.core as mx

from typing import Any
from dataclasses import dataclass
from .dtypes import Config

@dataclass
class EmbeddingConfig(Config):
    """Parameters of an embedding layer, passed as ``Embedding.f(X, config)`` or ``**config``.

    Attributes
    ----------
    W : mx.array
        Embedding table of shape ``(vocab_size, d)``.
    """

    W: mx.array


class Embedding:

    @staticmethod
    def f(X: mx.array, W: mx.array | EmbeddingConfig | dict[str, Any]) -> mx.array:
        """Look up the embedding of each token id, ``W[X]``.

        Parameters
        ----------
        X : mx.array
            Integer token ids of any shape, each in ``[0, vocab_size)``.
        W : mx.array, EmbeddingConfig or dict
            Embedding table of shape ``(vocab_size, d)``, or a config or dict
            that holds it as ``W``.

        Returns
        -------
        mx.array
            Embeddings of shape ``X.shape + (d,)``.

        Examples
        --------
        >>> W = mx.arange(6, dtype=mx.float32).reshape(3, 2)
        >>> Embedding.f(mx.array([2, 0]), W).tolist()
        [[4.0, 5.0], [0.0, 1.0]]
        >>> Embedding.f(mx.array([[1, 2]]), EmbeddingConfig(W=W)).shape
        (1, 2, 2)
        """
        # Forward a config or dict as keyword arguments
        if isinstance(W, (Config, dict)):
            return Embedding.f(X, **W)
        return W[X]
