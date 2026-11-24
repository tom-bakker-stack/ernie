from typing import Any
import mlx.core as mx
from nn.util import kaiming
from nn.attention import multi_head_attention
from nn.layernorm import layer_norm
from nn.activation import softmax, GELU
from nn.encoder import encoder_block
from nn.params import LinearParams

from util.tokenizer import AutoTokenizer

from models.ernie import ErnieConfig, encoder, ernie

from typing import Callable
# DTYPE = mx.float32

# model = ErnieConfig()
# params = model.init()

# # Number of tokens
# n = 100
# # Sample input
# tokenizer = AutoTokenizer("bert-base-uncased")

# sentence = "Plants create [MASK] through a process known as photosynthesis."
# X = tokenizer.encode(sentence)

# # Forward pass in the model
# Z = ernie(X, params, model)
# print(Z, Z.shape)

# print(tokenizer.decode(X))


# Plotting
# plot().heatmap(mx.log1p(Z), x=x, y=y, cbar_label=r"$\log(1 + f)$").labels(
#     x=r"$x$", y=r"$y$", title=r"$f(\mathbf{x}) = \sum_{i=1}^{n-1} \left[100\,(x_{i+1} - x_i^2)^2 + (1 - x_i)^2\right]$"
# ).show()
