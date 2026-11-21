import mlx.core as mx
from typing import Callable

# Activation type
Activation = Callable[[mx.array], mx.array]
