from typing import Any
import mlx.core as mx
from nn.util import kaiming
from nn.attention import multi_head_attention
from nn.layernorm import layer_norm
from nn.activation import softmax, GELU
from nn.encoder import encoder_block
from nn.models import LinearParams

print(LinearParams.init(100, 100))

# DTYPE = mx.float32

# d_model = 768
# d_k = 64
# d_ffn = 4 * d_model
# h = d_model // d_k

# n = 1000
# X = mx.random.normal((n, d_model), dtype=DTYPE)


# encoder = {
#     "attn":{
#         "W_Q": kaiming(d_model, d_k, batch=h, dtype=DTYPE),
#         "W_K": kaiming(d_model, d_k, batch=h, dtype=DTYPE),
#         "W_V": kaiming(d_model, d_k, batch=h, dtype=DTYPE),
#         "W_O": kaiming(d_model, d_model, dtype=DTYPE),
#         "act": softmax,
#         "M": 0
#     },
#     "ln1":{
#         "gamma": mx.ones((d_model,), dtype=DTYPE),
#         "beta": mx.zeros((d_model,), dtype=DTYPE),
#     },
#     "ffn1":{
#         "W": kaiming(d_model, d_ffn, dtype=DTYPE),
#         "b": mx.ones((d_ffn,), dtype=DTYPE),
#         "act": GELU
#     },
#     "ffn2":{
#         "W": kaiming(d_ffn, d_model, dtype=DTYPE),
#         "b": mx.ones((d_model,), dtype=DTYPE)
#     },
#     "ln2":{
#             "gamma": mx.ones((d_model,), dtype=DTYPE),
#             "beta": mx.zeros((d_model,), dtype=DTYPE),
#     },

# }

# # Print every parameter with its path, shape, dtype and size
# def print_params(params: dict[str, Any]) -> None:
#     from mlx.utils import tree_flatten
#     total = 0
#     print(f"{'name':<14} {'shape':<18} {'dtype':<10} {'params':>12}")
#     for name, v in tree_flatten(params):
#         if isinstance(v, mx.array):
#             total += v.size
#             print(f"{name:<14} {str(v.shape):<18} {str(v.dtype).split('.')[-1]:<10} {v.size:>12,}")
#         else:
#             print(f"{name:<14} {getattr(v, '__name__', repr(v))}")
#     print(f"{'total':<44} {total:>12,}")

# dims = {"d_model": d_model, "heads": h, "d_k": d_k, "d_ffn": d_ffn, "tokens": n, "dtype": str(DTYPE).split(".")[-1]}
# print("  ".join(f"{k}={v}" for k, v in dims.items()), "\n")
# print_params(encoder)

# print(encoder_block(X, **encoder).shape)