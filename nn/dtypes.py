import mlx.core as mx
from typing import Callable, TypedDict, NotRequired
from abc import ABC

# Activation type
Activation = Callable[[mx.array], mx.array]

class Config(TypedDict):
    id: NotRequired[str] 
