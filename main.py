import time
import mlx.core as mx
from nn.util import kaiming
from nn.attention import MultiHeadAttention, MultiHeadAttentionConfig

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

c = MultiHeadAttentionConfig(wq, wk, wv, wo)
x = mx.random.normal((n, d_model), dtype=DTYPE)

# Stack of residual attention layers, shared weights
def run(x: mx.array, layers: int = 1000) -> mx.array:
    for _ in range(layers):
        x = x + MultiHeadAttention.f(x, **c) / layers
    return x

mx.eval(x, wq, wk, wv, wo)
# warm-up: kernel compilation
mx.eval(run(x))
t = time.perf_counter()
y = run(x)
t_graph = time.perf_counter() - t
# lazy graph runs here
mx.eval(y)               
t_total = time.perf_counter() - t
print(f"graph {t_graph*1e3:.1f} ms | total {t_total*1e3:.1f} ms | {t_total/1000*1e3:.2f} ms/layer")
print(y)