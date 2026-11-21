import mlx.core as mx
from nn.attention import Attention, AttentionConfig
from nn.util import kaiming

d_model = 512
d_k = 64
h = 512 // d_k
n = 1000
print(d_model, h, d_k)



wq = kaiming(d_model, d_k)[None, :, :]
wk = kaiming(d_model, d_k)[None, :, :]
wv = kaiming(d_model, d_k)[None, :, :]

c = AttentionConfig(d_model, d_k, 1, wq, wk, wv)

X = kaiming(n, d_model)

print(Attention.f(X, **c))
