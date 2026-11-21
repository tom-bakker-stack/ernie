import mlx.core as mx
import math
from typing import NamedTuple
from util.decorators import config_parse
from dataclasses import dataclass
from nn.dtypes import Config, Activation
from nn.activation import softmax


@dataclass
class MultiHeadAttentionConfig(Config):
    """Parameters of multi-head self-attention, passed as ``MultiHeadAttention.f(X, **config)``.

    Attributes
    ----------
    W_Q : mx.array
        Query projections of shape ``(h, d_model, d_k)``, one per head.
    W_K : mx.array
        Key projections of shape ``(h, d_model, d_k)``.
    W_V : mx.array
        Value projections of shape ``(h, d_model, d_k)``.
    W_O : mx.array
        Output projection of shape ``(h * d_k, d_model)``.
    act : Activation, default softmax
        Normalisation of the scores over the keys (last axis).
    M : mx.array or float, default 0
        Additive mask on the scores, broadcast to ``(h, n, n)``; ``-inf``
        blocks a key, ``0`` keeps it.
    """

    W_Q : mx.array
    W_K : mx.array
    W_V : mx.array
    W_O : mx.array
    act : Activation = softmax
    M   : mx.array | float = 0

class QKV(NamedTuple):
    """Queries, keys and values, each of shape ``(h, n, d_k)``."""

    Q: mx.array
    K: mx.array
    V: mx.array

class MultiHeadAttention:

    @staticmethod
    @config_parse
    def proj(X: mx.array, W_Q: mx.array, W_K: mx.array, W_V: mx.array) -> QKV:
        """Project the input to queries, keys and values for every head.

        Parameters
        ----------
        X : mx.array
            Input of shape ``(n, d_model)``.
        W_Q, W_K, W_V : mx.array
            Projections of shape ``(h, d_model, d_k)``.

        Returns
        -------
        QKV
            ``Q``, ``K`` and ``V``, each of shape ``(h, n, d_k)``.
        """
        return QKV( Q = X @ W_Q, K = X @ W_K, V = X @ W_V )

    @staticmethod
    @config_parse
    def attention(Q: mx.array, K: mx.array, V: mx.array, act: Activation, M: mx.array | float = 0) -> mx.array:
        """Scaled dot-product attention ``act(Q K^T / sqrt(d_k) + M) V``, per head.

        Parameters
        ----------
        Q, K, V : mx.array
            Queries, keys and values of shape ``(..., n, d_k)``.
        act : Activation
            Normalisation of the scores over the last axis. ``mx.softmax``
            without ``axis`` normalises over the whole array; pass ``softmax``
            from ``nn.activation``.
        M : mx.array or float, default 0
            Additive mask on the scores, broadcast to ``(..., n, n)``.

        Returns
        -------
        mx.array
            Output of shape ``(..., n, d_k)``; each row is a weighted mean of
            the rows of ``V``.
        """
        d_k = Q.shape[-1]
        return act(Q @ K.swapaxes(-1, -2) / math.sqrt(d_k) + M) @ V

    @staticmethod
    @config_parse
    def f(
        X: mx.array,
        W_Q : mx.array,
        W_K : mx.array,
        W_V : mx.array,
        act : Activation,
        W_O : mx.array,
        M   : mx.array | float = 0
    ) -> mx.array:
        """Multi-head self-attention: attend per head, concatenate, project.

        Parameters
        ----------
        X : mx.array
            Input of shape ``(n, d_model)``.
        W_Q, W_K, W_V : mx.array
            Projections of shape ``(h, d_model, d_k)``.
        act : Activation
            Normalisation of the scores over the keys.
        W_O : mx.array
            Output projection of shape ``(h * d_k, d_model)``.
        M : mx.array or float, default 0
            Additive mask on the scores, broadcast to ``(h, n, n)``.

        Returns
        -------
        mx.array
            Output of shape ``(n, d_model)``.

        Examples
        --------
        >>> X, W = mx.ones((3, 4)), mx.ones((2, 4, 2))
        >>> MultiHeadAttention.f(X, W, W, W, softmax, mx.ones((4, 4))).tolist()[0]
        [16.0, 16.0, 16.0, 16.0]
        """
        # Key query value projections
        qkv = MultiHeadAttention.proj(X, W_Q, W_K, W_V)
        # Attention operation
        Z = MultiHeadAttention.attention(*qkv, act=act, M=M)
        # The dimensions (head, tokens, head dimensions)
        (h, n, d_k) = Z.shape
        # Multihead attention
        return Z.transpose(1, 0, 2).reshape(n, d_k*h) @ W_O
