import mlx.core as mx
from typing import Callable

from dataclasses import dataclass
from functools import reduce

from util.pe import PE
from nn.dtypes import Activation
from nn.params import *
from nn.embedding import embedding
from nn.activation import softmax, GELU
from nn.linear import linear
from nn.attention import multi_head_attention
from nn.layernorm import layer_norm


@dataclass(frozen=True)
class EncoderConfig:
    vocab_size: int = 30522
    n_layers: int = 12
    h: int = 12
    d_model: int = 768
    d_ffn: int = 3072
    eps: float = 1e-12
    prob_act: Activation = softmax
    act: Activation = GELU
    dtype: mx.Dtype = mx.bfloat16


def encoder(X: mx.array, params: EncoderParams, config: EncoderConfig) -> mx.array:
    """Encoder block (post-LN): attention and feed-forward, each with residual and layer norm.

    ``Z = layer_norm(X + attention(X))``, then ``layer_norm(Z + ffn(Z))``.

    Parameters
    ----------
    X : mx.array
        Input of shape ``(n, d_model)``.
    params : EncoderParams
        Parameters of the block.
    config : ErnieConfig
        Supplies ``prob_act``, ``act`` and ``eps``.

    Returns
    -------
    mx.array
        Output of shape ``(n, d_model)``.
    """
    # Attention on input X
    R = multi_head_attention(X, **params.attn, act=config.prob_act, M=0)
    # Layernorm + residual
    X = layer_norm(X + R, **params.ln1, eps=config.eps)
    # FFN
    R = linear(linear(X, **params.ffn1, act=config.act), **params.ffn2)
    # Layernorm + residual for the output
    return layer_norm(X + R, **params.ln2, eps=config.eps)