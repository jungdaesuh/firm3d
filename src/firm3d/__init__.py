from ._core.device import (
    clear_gpu_field_cache,
    device_config,
    get_device,
    set_device,
)
from . import catapult as _catapult  # noqa: F401  registers GPU backend statically

__all__ = [
    "set_device",
    "get_device",
    "device_config",
    "clear_gpu_field_cache",
]
