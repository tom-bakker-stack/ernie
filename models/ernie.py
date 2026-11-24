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

class ErnieParams(Params):
    """Parameters of ``ernie``: arrays only, so ``mx.grad`` can take them.

    Attributes
    ----------
    embedding : EmbeddingParams
        Token embedding table of shape ``(vocab_size, d_model)``.
    layers : list[EncoderParams]
        One parameter tree per encoder block, ``n_layers`` in total.
    """

    embedding: EmbeddingParams
    layers: list[EncoderParams]

@dataclass(frozen=True)
class ErnieConfig:
    """Hyperparameters of ``ernie``: the fixed, non-trainable choices.

    Defaults follow BERT-base, except for the positional encoding.

    Attributes
    ----------
    vocab_size : int, default 30522
        Number of tokens in the vocabulary.
    n_layers : int, default 12
        Number of encoder blocks.
    h : int, default 12
        Number of attention heads; must divide ``d_model``.
    d_model : int, default 768
        Size of the embeddings.
    d_ffn : int, default 3072
        Hidden size of the feed-forward network.
    eps : float, default 1e-12
        Variance offset of the layer norms.
    bias : bool, default True
        Add biases to the attention and the feed-forward layers.
    pe : Callable[[int, int], mx.array], default PE
        Positional encoding ``pe(seq_len, d_model)``; sinusoidal by default.
        Computed in its own precision, then cast to ``dtype``.
    prob_act : Activation, default softmax
        Normalisation of the attention scores.
    act : Activation, default GELU
        Activation of the feed-forward network.
    dtype : mx.Dtype, default mx.bfloat16
        Type of the parameters made by ``init`` and of the positional encoding.

    Examples
    --------
    >>> cfg = ErnieConfig(n_layers=2, h=2, d_model=8, d_ffn=16, vocab_size=10)
    >>> cfg.d_k
    4
    >>> ernie(mx.array([1, 2, 3]), cfg.init(), cfg).shape
    (3, 8)
    """

    vocab_size: int = 30522
    n_layers: int = 12
    h: int = 12
    d_model: int = 768
    d_ffn: int = 3072
    eps: float = 1e-12
    bias: bool = True
    pe: Callable[[int, int], mx.array] = PE #TODO: these are learned in BERt
    prob_act: Activation = softmax
    act: Activation = GELU
    dtype: mx.Dtype = mx.bfloat16

    def __post_init__(self):
        assert self.d_model % self.h == 0, "d_model must be divisible by h"

    @property
    def d_k(self) -> int:
        """Size of each head's queries, keys and values, ``d_model // h``."""
        return self.d_model // self.h

    def init(self) -> ErnieParams:
        """Random parameters for ``ernie`` with this configuration.

        Returns
        -------
        ErnieParams
            The embedding table and ``n_layers`` encoder blocks, of type ``dtype``.
        """
        return ErnieParams(
            embedding=EmbeddingParams.init(self.vocab_size, self.d_model, dtype=self.dtype),
            layers=[
                EncoderParams.init(
                    self.h, self.d_model, self.d_k, self.d_ffn, self.bias, dtype=self.dtype
                ) for _ in range(self.n_layers)],
        )


def encoder(X: mx.array, params: EncoderParams, config: ErnieConfig) -> mx.array:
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

def ernie(X: mx.array, params: ErnieParams, config: ErnieConfig) -> mx.array:
    """Ernie forward pass: token ids to contextual embeddings.

    Embeds the ids, adds the positional encoding, then applies the encoder
    blocks in order.

    Parameters
    ----------
    X : mx.array
        Token ids of shape ``(n,)``; one sequence, no batch axis.
    params : ErnieParams
        Parameters of the model, e.g. from ``config.init()``.
    config : ErnieConfig
        Hyperparameters of the model.

    Returns
    -------
    mx.array
        Output of shape ``(n, d_model)``, one vector per token.
    """
    assert X.ndim == 1
    # Embedding
    X = embedding(X, **params.embedding)
    # Positional Encoding
    # Cast after computing: sinusoids of large angles need float32, the sum stays in dtype
    X = X + config.pe(X.shape[0], config.d_model).astype(config.dtype)
    # Passing through the encoder layers
    Y = reduce(lambda x, l: encoder(x, l, config=config), params.layers, X)
    # The Encoder output
    return Y

