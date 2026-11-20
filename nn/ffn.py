import mlx.core as mx
from typing import NotRequired

from .types import Config


class LinearConfig(Config):
    W: mx.array
    b: NotRequired[mx.array]