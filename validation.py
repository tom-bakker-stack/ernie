import mlx.core as mx
from typing import Any
from huggingface_hub import hf_hub_download
from util.tokenizer import AutoTokenizer
from nn.activation import softmax, GELU
from nn.embedding import embedding
from nn.layernorm import layer_norm
from nn.encoder import encoder_block
from nn.linear import linear

# Download the vocab and load the tokenizer
tokenizer = AutoTokenizer("bert-base-uncased")
# Download the weights file and get its local path
path = hf_hub_download("bert-base-uncased", "model.safetensors")
# Load the weights into a dict: parameter name -> array
loaded = mx.load(path)
# Ensuring type safety
assert isinstance(loaded, dict)
weights: dict[str, mx.array] = loaded

d_model, h, n_layers, eps = 768, 12, 12, 1e-12
d_k = d_model // h
