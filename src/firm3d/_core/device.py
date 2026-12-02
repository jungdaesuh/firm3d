"""Process-wide device configuration and GPU backend registry.

This mirrors DESC's ``set_device``/``get_device``/``device_config`` interface:
the active device, precision, and optional interpolation resolution are
process-wide. Concrete CATAPULT table construction and caching live in
:mod:`firm3d.catapult._device_backend`, which registers itself here at import
time so :mod:`firm3d.field` never depends directly on :mod:`firm3d.catapult`.
"""

__all__ = [
    "set_device",
    "get_device",
    "is_gpu",
    "device_config",
    "require_cuda_available",
    "mark_cuda_initialized",
    "clear_gpu_field_cache",
    "register_gpu_backend",
    "get_gpu_backend",
    "resolve_gpu_resolution",
    "get_catapult_boozer_field",
    "get_catapult_perturbed_field",
]

import os

import numpy as np

import firm3dpp

_PRECISIONS = {"double": np.float64, "single": np.float32}
_MODES = ("gc", "gc_vac", "gc_nok")

_config = {
    "kind": "cpu",
    "gpuid": None,
    "precision": "double",
    "resolution": None,
}

_cuda_initialized = False
_bound_gpuid = None
_gpu_backend = None
_original_visible_devices = None
_last_written_visible_devices = None


def _normalize_precision(precision):
    """Return ``"double"`` or ``"single"``, or raise ``ValueError``."""
    if isinstance(precision, str):
        name = precision.lower()
        if name not in _PRECISIONS:
            raise ValueError(
                f"precision must be 'double' or 'single', got {precision!r}"
            )
        return name
    if precision is None:
        raise ValueError(
            f"precision must be 'double' or 'single', got {precision!r}"
        )
    try:
        dtype = np.dtype(precision)
    except (TypeError, ValueError):
        raise ValueError(
            f"precision must be 'double' or 'single', got {precision!r}"
        ) from None
    if dtype == np.float64:
        return "double"
    if dtype == np.float32:
        return "single"
    raise ValueError(f"precision must be 'double' or 'single', got {precision!r}")


def _validate_gpuid(gpuid):
    if gpuid is None:
        return None
    if not isinstance(gpuid, (int, np.integer)) or isinstance(gpuid, bool):
        raise ValueError(f"gpuid must be a non-negative integer or None, got {gpuid!r}")
    if gpuid < 0:
        raise ValueError(f"gpuid must be a non-negative integer or None, got {gpuid!r}")
    return int(gpuid)


def _validate_resolution(resolution):
    if resolution is None:
        return None
    if isinstance(resolution, (int, np.integer)) and not isinstance(resolution, bool):
        if resolution < 1:
            raise ValueError(
                "resolution must be a positive integer or a 3-tuple of positive "
                f"integers, got {resolution!r}"
            )
        value = int(resolution)
        return (value, value, value)
    if isinstance(resolution, (tuple, list)) and len(resolution) == 3:
        values = []
        for value in resolution:
            if (
                not isinstance(value, (int, np.integer))
                or isinstance(value, bool)
                or value < 1
            ):
                raise ValueError(
                    "resolution must be a positive integer or a 3-tuple of positive "
                    f"integers, got {resolution!r}"
                )
            values.append(int(value))
        return tuple(values)
    raise ValueError(
        "resolution must be a positive integer or a 3-tuple of positive integers, "
        f"got {resolution!r}"
    )


def register_gpu_backend(backend):
    """Register the concrete CATAPULT GPU backend provider."""
    global _gpu_backend
    _gpu_backend = backend


def get_gpu_backend():
    """Return the registered CATAPULT GPU backend provider."""
    if _gpu_backend is None:
        raise RuntimeError(
            "CATAPULT GPU backend is not registered; import firm3d or "
            "firm3d.catapult first."
        )
    return _gpu_backend


def _visible_device_list():
    """Return the effective visible GPU list from ``CUDA_VISIBLE_DEVICES``."""
    global _original_visible_devices, _last_written_visible_devices
    current = os.environ.get("CUDA_VISIBLE_DEVICES")
    if (
        _last_written_visible_devices is not None
        and current == _last_written_visible_devices
    ):
        raw_visible = _original_visible_devices
    else:
        _original_visible_devices = current
        _last_written_visible_devices = None
        raw_visible = current

    if raw_visible is None:
        return None, None
    visible = [tok.strip() for tok in raw_visible.split(",") if tok.strip()]
    return raw_visible, visible


def require_cuda_available():
    """Fail closed if CUDA bindings are absent or all GPUs are masked out."""
    if not hasattr(firm3dpp, "boozer_gpu_tracing"):
        raise RuntimeError(
            "firm3d was built without CUDA GPU support; rebuild with CUDA or "
            "call firm3d.set_device('cpu')."
        )
    raw_visible, visible = _visible_device_list()
    if visible is not None and len(visible) == 0:
        raise RuntimeError("No CUDA GPU visible (CUDA_VISIBLE_DEVICES is empty).")
    return raw_visible, visible


def set_device(kind="cpu", gpuid=None, *, precision="double", resolution=None):
    """
    Select the process-wide device and the precision/resolution GPU tables use.

    On GPU, particles always stop at the plasma boundary ``s = 1.0``,
    ``forget_exact_path=True`` is recommended (saving trajectories launches
    ``tmax / dt_save`` chunks), ``ODE_solver="boost"`` and ``"dormand_prince"``
    both select the native Dormand-Prince GPU integrator, and MPI runs should
    assign one rank per GPU.

    Args:
        kind: ``"cpu"`` or ``"gpu"`` (case-insensitive).
        gpuid: For ``"gpu"``, an optional non-negative CUDA device index. When
            ``CUDA_VISIBLE_DEVICES`` is already set (for example by Slurm),
            ``gpuid`` indexes into that original visible list; otherwise it
            sets ``CUDA_VISIBLE_DEVICES`` directly. Must be selected before the
            first GPU trace, because CUDA cannot be rebound after
            initialization.
        precision: ``"double"`` (default), ``"single"``, ``np.float64``, or
            ``np.float32``. The CPU device only supports double precision.
        resolution: For ``"gpu"``, a positive integer (used for all three
            coordinates) or a ``(ns, ntheta, nzeta)`` tuple of positive
            integers. By default the resolution is inferred from an
            :class:`InterpolatedBoozerField`.
    """
    global _bound_gpuid, _last_written_visible_devices
    if not isinstance(kind, str):
        raise ValueError(f"kind must be 'cpu' or 'gpu', got {kind!r}")
    kind = kind.lower()
    if kind not in ("cpu", "gpu"):
        raise ValueError(f"kind must be 'cpu' or 'gpu', got {kind!r}")

    precision = _normalize_precision(precision)
    gpuid = _validate_gpuid(gpuid)
    resolution = _validate_resolution(resolution)

    if kind == "cpu":
        if gpuid is not None:
            raise ValueError("gpuid is only supported when kind='gpu'")
        if precision != "double":
            raise ValueError("the CPU device only supports double precision")
        if resolution is not None:
            raise ValueError("resolution is only supported when kind='gpu'")

        _config["kind"] = "cpu"
        _config["gpuid"] = None
        _config["precision"] = "double"
        _config["resolution"] = None
        return

    raw_visible, visible = require_cuda_available()

    if gpuid is not None:
        if _cuda_initialized and _bound_gpuid != gpuid:
            raise RuntimeError(
                "Cannot change gpuid after CUDA has already been initialized in "
                "this process; call firm3d.set_device('gpu', gpuid=...) before "
                "the first GPU trace."
            )
        if not _cuda_initialized:
            if visible is not None:
                if gpuid >= len(visible):
                    raise ValueError(
                        f"gpuid={gpuid} is out of range for "
                        f"CUDA_VISIBLE_DEVICES={raw_visible!r} "
                        f"({len(visible)} visible GPU(s))."
                    )
                chosen = visible[gpuid]
                os.environ["CUDA_VISIBLE_DEVICES"] = chosen
                _last_written_visible_devices = chosen
            else:
                os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
                chosen = str(gpuid)
                os.environ["CUDA_VISIBLE_DEVICES"] = chosen
                _last_written_visible_devices = chosen
            _bound_gpuid = gpuid

    _config["kind"] = "gpu"
    _config["gpuid"] = gpuid
    _config["precision"] = precision
    _config["resolution"] = resolution


def get_device():
    """Return the active device, ``"cpu"`` or ``"gpu"``."""
    return _config.get("kind", "cpu")


def is_gpu():
    """Return whether the active device is ``"gpu"``."""
    return get_device() == "gpu"


def device_config():
    """Return a copy of the active device configuration."""
    return {
        "kind": _config.get("kind", "cpu"),
        "gpuid": _config.get("gpuid"),
        "precision": _config.get("precision", "double"),
        "resolution": _config.get("resolution"),
    }


def mark_cuda_initialized():
    """Record that CUDA has been initialized, binding the configured gpuid."""
    global _cuda_initialized, _bound_gpuid
    _cuda_initialized = True
    gpuid = _config.get("gpuid")
    if _bound_gpuid is None and gpuid is not None:
        _bound_gpuid = int(gpuid)


def clear_gpu_field_cache():
    """Drop all cached GPU field tables."""
    if _gpu_backend is not None:
        _gpu_backend.clear_cache()


def resolve_gpu_resolution(field, resolution=None):
    """Resolve the ``(ns, ntheta, nzeta)`` GPU interpolation resolution."""
    return get_gpu_backend().resolve_gpu_resolution(field, resolution=resolution)


def get_catapult_boozer_field(field, *, mode=None, precision=None, resolution=None):
    """Return the cached :class:`CatapultBoozerField` for ``field``."""
    return get_gpu_backend().get_catapult_boozer_field(
        field, mode=mode, precision=precision, resolution=resolution
    )


def get_catapult_perturbed_field(
    perturbed_field, *, mode=None, precision=None, resolution=None
):
    """Return the cached :class:`CatapultPerturbedBoozerField` for a SAW."""
    return get_gpu_backend().get_catapult_perturbed_field(
        perturbed_field, mode=mode, precision=precision, resolution=resolution
    )
