import time
import mlx.core as mx
from nn.util import kaiming
from nn.attention import MultiHeadAttention, MultiHeadAttentionConfig
from nn.layernorm import LayerNorm, LayerNormConfig

d_model = 768
d_k = 64
h = d_model // d_k
n = 1000
print(d_model, h, d_k)

DTYPE = mx.float32

wq = kaiming(d_model, d_k, batch=h, dtype=DTYPE)
wk = kaiming(d_model, d_k, batch=h, dtype=DTYPE)
wv = kaiming(d_model, d_k, batch=h, dtype=DTYPE)
wo = kaiming(d_model, d_model, dtype=DTYPE)

c1 = MultiHeadAttentionConfig(wq, wk, wv, wo)

g = mx.random.normal((d_model,), dtype=DTYPE)
b = mx.random.normal((d_model,), dtype=DTYPE)
c2 = LayerNormConfig(g, b)

x = mx.random.normal((n, d_model), dtype=DTYPE)

Z = MultiHeadAttention.f(x, **c1)
X = LayerNorm.f(Z, **c2)
