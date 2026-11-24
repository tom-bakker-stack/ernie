import mlx.core as mx
from typing import NotRequired, TypedDict, Callable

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
    embedding: EmbeddingParams
    layers: list[EncoderParams]

@dataclass(frozen=True)
class ErnieConfig:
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
    dtype: mx.Dtype = mx.float32

    def __post_init__(self):
        assert self.d_model % self.h == 0, "d_model must be divisible by h"

    @property
    def d_k(self) -> int:
        return self.d_model // self.h

    def init(self) -> ErnieParams:
        return ErnieParams(
            embedding=EmbeddingParams.init(self.vocab_size, self.d_model, dtype=self.dtype),
            layers=[EncoderParams.init(self.h, self.d_model, self.d_k, self.d_ffn, self.bias, dtype=self.dtype)
                    for _ in range(self.n_layers)],
        )


def encoder(X: mx.array, params: EncoderParams, config: ErnieConfig) -> mx.array:
    # Attention on input X
    R = multi_head_attention(X, **params.attn, act=config.prob_act, M=0)
    # Layernorm + residual
    X = layer_norm(X + R, **params.ln1, eps=config.eps)
    # FFN
    R = linear(linear(X, **params.ffn1, act=config.act), **params.ffn2)
    # Layernorm + residual for the output
    return layer_norm(X + R, **params.ln2, eps=config.eps)

def ernie(X: mx.array, params: ErnieParams, config: ErnieConfig) -> mx.array:
    assert X.ndim == 1
    # Embedding
    X = embedding(X, **params.embedding)
    # Positional Encoding
    X = X + PE(X.shape[0], config.d_model)
    # Passing through the encoder layers
    Y = reduce(lambda x, l: encoder(x, l, config=config), params.layers, X)
    # The Encoder output
    return Y

