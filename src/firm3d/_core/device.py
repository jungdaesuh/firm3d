"""Process-wide device configuration and GPU backend registry.

This mirrors DESC's ``set_device``/``get_device``/``device_config`` interface.
The concrete CATAPULT backend lives in :mod:`firm3d.catapult._device_backend`,
which registers itself here so :mod:`firm3d.field` never imports
:mod:`firm3d.catapult` directly.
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
_DEFAULT_CONFIG = {"kind": "cpu", "gpuid": None, "precision": "double"}
_config = {**_DEFAULT_CONFIG, "resolution": None}
_cuda_initialized = False
_bound_gpuid = None
_gpu_backend = None
# CUDA_VISIBLE_DEVICES as found before we rewrote it, and what we wrote, so
# repeated set_device("gpu", gpuid=...) calls keep indexing the original list.
_original_visible_devices = None
_last_written_visible_devices = None


def _reset_state():
    """Restore the import-time device state (test isolation only)."""
    global _cuda_initialized, _bound_gpuid
    global _original_visible_devices, _last_written_visible_devices
    _config.update(_DEFAULT_CONFIG, resolution=None)
    _cuda_initialized = False
    _bound_gpuid = _original_visible_devices = _last_written_visible_devices = None


def _is_int(value):
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _normalize_precision(precision):
    """Return ``"double"`` or ``"single"``, or raise ``ValueError``."""
    if isinstance(precision, str) and precision.lower() in _PRECISIONS:
        return precision.lower()
    if precision is not None and not isinstance(precision, str):
        try:
            dtype = np.dtype(precision)
        except (TypeError, ValueError):
            dtype = None
        for name, value in _PRECISIONS.items():
            if dtype == value:
                return name
    raise ValueError(f"precision must be 'double' or 'single', got {precision!r}")


def _validate_gpuid(gpuid):
    if gpuid is not None and (not _is_int(gpuid) or gpuid < 0):
        raise ValueError(f"gpuid must be a non-negative integer or None, got {gpuid!r}")
    return None if gpuid is None else int(gpuid)


def _validate_resolution(resolution):
    if resolution is None:
        return None
    values = (resolution,) * 3 if _is_int(resolution) else resolution
    if (
        not isinstance(values, (tuple, list))
        or len(values) != 3
        or not all(_is_int(v) and v >= 1 for v in values)
    ):
        raise ValueError(
            "resolution must be a positive integer or a 3-tuple of positive "
            f"integers, got {resolution!r}"
        )
    return tuple(int(v) for v in values)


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
    """Return ``(raw, list)`` for the original ``CUDA_VISIBLE_DEVICES``."""
    global _original_visible_devices, _last_written_visible_devices
    current = os.environ.get("CUDA_VISIBLE_DEVICES")
    if current != _last_written_visible_devices or current is None:
        # Not our own write: the environment is the new source of truth.
        _original_visible_devices = current
        _last_written_visible_devices = None
    raw = _original_visible_devices
    if raw is None:
        return None, None
    # Per CUDA runtime rules, parsing stops at the first negative integer or
    # "NoDevFiles" sentinel, masking all subsequent (or all) GPUs.
    visible = []
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if tok == "NoDevFiles" or tok.startswith("-"):
            break
        visible.append(tok)
    return raw, visible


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

    On GPU, Dormand-Prince tracing always stops at the plasma boundary
    ``s = 1.0``, and symplectic tracing always stops at the radial table
    bounds ``s = 0.0`` and ``s = 1.0`` (emitting a ``RuntimeWarning`` and
    omitting the unmapped wall hit when no matching flux stopping criterion
    is supplied, whereas CPU symplectic has no implicit radial walls).
    ``forget_exact_path=True`` is recommended (saving trajectories launches
    ``tmax / dt_save`` chunks for Dormand-Prince), ``ODE_solver="boost"`` and
    ``"dormand_prince"`` both select the native Dormand-Prince GPU integrator
    while ``"symplectic"`` selects the FP64 symplectic GPU integrator, and
    MPI runs should assign one rank per GPU.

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

    All arguments are validated before any state changes, so a rejected call
    leaves the previous configuration untouched.
    """
    global _bound_gpuid, _last_written_visible_devices
    if not isinstance(kind, str) or kind.lower() not in ("cpu", "gpu"):
        raise ValueError(f"kind must be 'cpu' or 'gpu', got {kind!r}")
    kind = kind.lower()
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
        # CUDA_VISIBLE_DEVICES is deliberately left alone.
        _config.update(_DEFAULT_CONFIG, resolution=None)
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
            if visible is None:
                os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
                chosen = str(gpuid)
            elif gpuid < len(visible):
                chosen = visible[gpuid]
            else:
                raise ValueError(
                    f"gpuid={gpuid} is out of range for "
                    f"CUDA_VISIBLE_DEVICES={raw_visible!r} "
                    f"({len(visible)} visible GPU(s))."
                )
            os.environ["CUDA_VISIBLE_DEVICES"] = _last_written_visible_devices = chosen
            _bound_gpuid = gpuid

    _config.update(kind="gpu", gpuid=gpuid, precision=precision, resolution=resolution)


def get_device():
    """Return the active device, ``"cpu"`` or ``"gpu"``."""
    return _config["kind"]


def is_gpu():
    """Return whether the active device is ``"gpu"``."""
    return get_device() == "gpu"


def device_config():
    """Return a copy of the active device configuration."""
    return dict(_config)


def mark_cuda_initialized():
    """Record that CUDA has been initialized, binding the configured gpuid."""
    global _cuda_initialized, _bound_gpuid
    _cuda_initialized = True
    if _bound_gpuid is None and _config["gpuid"] is not None:
        _bound_gpuid = int(_config["gpuid"])


def clear_gpu_field_cache():
    """Drop all cached GPU field tables."""
    if _gpu_backend is not None:
        _gpu_backend.clear_cache()


def resolve_gpu_resolution(field, resolution=None):
    """Resolve the ``(ns, ntheta, nzeta)`` GPU interpolation resolution."""
    return get_gpu_backend().resolve_gpu_resolution(field, resolution=resolution)


def get_catapult_boozer_field(
    field, *, mode=None, precision=None, resolution=None, comm=None
):
    """Return the cached :class:`CatapultBoozerField` for ``field``."""
    kwargs = {} if comm is None else {"comm": comm}
    return get_gpu_backend().get_catapult_boozer_field(
        field, mode=mode, precision=precision, resolution=resolution, **kwargs
    )


def get_catapult_perturbed_field(
    perturbed_field, *, mode=None, precision=None, resolution=None, comm=None
):
    """Return the cached :class:`CatapultPerturbedBoozerField` for a SAW."""
    kwargs = {} if comm is None else {"comm": comm}
    return get_gpu_backend().get_catapult_perturbed_field(
        perturbed_field,
        mode=mode,
        precision=precision,
        resolution=resolution,
        **kwargs,
    )
