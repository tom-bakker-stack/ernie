import mlx.core as mx
import math
from util.decorators import config_parse
from dataclasses import dataclass
from nn.dtypes import Config, Activation
from nn.activation import softmax


@dataclass
class AttentionConfig(Config):
    """Parameters of a single-head self-attention layer, passed as ``Attention.f(X, **config)``.

    Attributes
    ----------
    d_model : int
        Dimension of the input tokens.
    d_k : int
        Dimension of the queries, keys and values.
    W_Q : mx.array
        Query projection of shape ``(d_model, d_k)``.
    W_K : mx.array
        Key projection of shape ``(d_model, d_k)``.
    W_V : mx.array
        Value projection of shape ``(d_model, d_k)``.
    act : Activation, default softmax
        Normalisation of the attention scores over the keys.

    Raises
    ------
    AssertionError
        If a projection does not have shape ``(d_model, d_k)``.
    """

    d_model: int
    d_k : int
    h   : int
    W_Q : mx.array
    W_K : mx.array
    W_V : mx.array
    act: Activation = softmax

    def __post_init__(self):
        assert self.W_Q.shape == self.W_K.shape == self.W_V.shape
        if self.W_Q.ndim == 2:
            assert self.h == 1 and self.W_Q.shape == (self.d_model, self.d_k)
        else:
            assert self.W_Q.shape == (self.h, self.d_model, self.d_k)

class Attention:

    @staticmethod
    @config_parse
    def f(
        X: mx.array,
        W_Q: mx.array,
        W_K: mx.array,
        W_V: mx.array,
        act: Activation = softmax
    ) -> mx.array:
        """Scaled dot-product self-attention ``act(Q K^T / sqrt(d_k)) V``.

        ``Q``, ``K`` and ``V`` are projections of the same input ``X``. Each
        output row is a weighted mean of the rows of ``V``.

        Parameters
        ----------
        X : mx.array
            Input of shape ``(n, d_model)``.
        W_Q : mx.array
            Query projection of shape ``(d_model, d_k)``.
        W_K : mx.array
            Key projection of shape ``(d_model, d_k)``.
        W_V : mx.array
            Value projection of shape ``(d_model, d_k)``.
        act : Activation, default softmax
            Normalisation of the scores over the keys (last axis).

        Returns
        -------
        mx.array
            Output of shape ``(n, d_k)``.

        Examples
        --------
        >>> X, W = mx.ones((3, 4)), mx.ones((4, 2))
        >>> Attention.f(X, W, W, W, d_k=2).tolist()
        [[4.0, 4.0], [4.0, 4.0], [4.0, 4.0]]
        """
        # Extracting d_k from weights
        d_k = W_Q.shape[-1]
        # Q, K, V pairs
        Q, K, V = X @ W_Q, X @ W_K, X @ W_V
        # Attention computation
        return act(Q @ K.swapaxes(-1, -2) / math.sqrt(d_k)) @ V