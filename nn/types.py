import mlx.core as mx
from typing import Callable, TypedDict, NotRequired

# Activation type
Activation = Callable[[mx.array], mx.array]

class Params(TypedDict):
    id: NotRequired[str] 
