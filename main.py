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
DTYPE = mx.float32

model = ErnieConfig()
params = model.init()

# Number of tokens
n = 100
# Sample input
tokenizer = AutoTokenizer("bert-base-uncased")

sentence = "Plants create [MASK] through a process known as photosynthesis."
X = tokenizer.encode(sentence)

# Forward pass in the model
Z = ernie(X, params, model)
print(Z, Z.shape)

print(tokenizer.decode(X))


