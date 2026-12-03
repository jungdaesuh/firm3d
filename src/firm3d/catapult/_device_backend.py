"""CATAPULT GPU field caching and tracing backend for :mod:`firm3d._core.device`."""

import threading
import weakref
from contextlib import nullcontext, suppress

import numpy as np

import firm3dpp
from firm3d._core.device import (
    _normalize_precision,
    _validate_resolution,
    device_config,
    register_gpu_backend,
)
from firm3d.catapult.field import (
    CatapultBoozerField,
    CatapultPerturbedBoozerField,
    _check_stellarator_symmetry,
    _dtype_from_precision,
    _normalize_mode,
    _snapshot_perturbed_waves,
)
from firm3d.catapult.tracing import (
    trace_particles_boozer_gpu,
    trace_particles_boozer_perturbed_gpu,
    trace_particles_boozer_perturbed_with_collisions_gpu,
    trace_particles_boozer_with_collisions_gpu,
    trace_poincare_boozer_gpu,
    trace_poincare_boozer_perturbed_gpu,
)
from firm3d.catapult.utils import field_eval_lock
from firm3d.field.boozermagneticfield import (
    BoozerMagneticField,
    BoozerRadialInterpolant,
    InterpolatedBoozerField,
    ShearAlfvenHarmonic,
    ShearAlfvenWavesSuperposition,
)

# Fields without parameter setters whose equilibrium data cannot mutate in place.
_CACHEABLE_EQUILIBRIA = (InterpolatedBoozerField, BoozerRadialInterpolant)

# Lazy InterpolatedBoozerField flags read by boozer_saw_interpolant().
_SAW_INTERP_STATUS_ATTRS = (
    "status_G",
    "status_iota",
    "status_modB",
    "status_modB_derivs",
    "status_dGds",
    "status_I",
    "status_dIds",
    "status_diotads",
)

# Tables live in an inline ``_catapult_tables`` dict on the owning field, so they
# die with it; the WeakSet only lets ``clear_cache`` find them without pinning
# anything (a WeakKeyDictionary would leak, since each table references its key).
_CACHED_OWNERS = weakref.WeakSet()
_CACHE_ATTR = "_catapult_tables"
_CACHE_LOCK = threading.RLock()
_CACHE_GENERATION = 0


def _saw_interp_collective_flags(B0):
    """Return per-quantity booleans for InterpolatedBoozerField MPI collectives."""
    if not isinstance(B0, InterpolatedBoozerField):
        return (False,) * len(_SAW_INTERP_STATUS_ATTRS)
    has_comm = bool(B0.has_mpi_comm()) if hasattr(B0, "has_mpi_comm") else False
    if not has_comm:
        return (False,) * len(_SAW_INTERP_STATUS_ATTRS)
    return tuple(not bool(getattr(B0, attr)) for attr in _SAW_INTERP_STATUS_ATTRS)


def _field_table_cache(owner):
    """Return the inline table dict on ``owner``, or None if uncacheable."""
    try:
        cache = getattr(owner, _CACHE_ATTR, None)
        if cache is None:
            cache = {}
            setattr(owner, _CACHE_ATTR, cache)
    except (AttributeError, TypeError):
        return None
    with suppress(TypeError):
        _CACHED_OWNERS.add(owner)
    return cache


def _precision(precision):
    if precision is None:
        return device_config()["precision"]
    return _normalize_precision(precision)


class _CatapultBackend:
    """Concrete GPU backend registered with :mod:`firm3d._core.device`."""

    CatapultBoozerField = CatapultBoozerField
    CatapultPerturbedBoozerField = CatapultPerturbedBoozerField
    trace_particles_boozer_gpu = staticmethod(trace_particles_boozer_gpu)
    trace_particles_boozer_perturbed_gpu = staticmethod(
        trace_particles_boozer_perturbed_gpu
    )
    trace_particles_boozer_perturbed_with_collisions_gpu = staticmethod(
        trace_particles_boozer_perturbed_with_collisions_gpu
    )
    trace_particles_boozer_with_collisions_gpu = staticmethod(
        trace_particles_boozer_with_collisions_gpu
    )
    trace_poincare_boozer_gpu = staticmethod(trace_poincare_boozer_gpu)
    trace_poincare_boozer_perturbed_gpu = staticmethod(
        trace_poincare_boozer_perturbed_gpu
    )

    @staticmethod
    def is_catapult_boozer_field(field):
        return isinstance(field, CatapultBoozerField)

    @staticmethod
    def is_catapult_perturbed_field(field):
        return isinstance(field, CatapultPerturbedBoozerField)

    @staticmethod
    def field_eval_lock(field):
        """Context manager serializing stateful ``field.set_points()`` evaluations."""
        return field_eval_lock(field)

    @staticmethod
    def clear_cache():
        global _CACHE_GENERATION
        with _CACHE_LOCK:
            _CACHE_GENERATION += 1
            for owner in list(_CACHED_OWNERS):
                getattr(owner, _CACHE_ATTR, {}).clear()
            _CACHED_OWNERS.clear()

    @staticmethod
    def resolve_gpu_resolution(field, resolution=None):
        interpolated = isinstance(field, InterpolatedBoozerField)
        if interpolated:
            s_range = field.s_range
            if float(s_range[0]) != 0.0 or float(s_range[1]) != 1.0:
                raise NotImplementedError("GPU tracing requires s_range=(0, 1, ns).")
        if resolution is not None:
            return _validate_resolution(resolution)
        if device_config()["resolution"] is not None:
            return device_config()["resolution"]
        if not interpolated:
            raise ValueError(
                "Cannot infer GPU grid resolution for a non-InterpolatedBoozerField; "
                "pass resolution=(ns, ntheta, nzeta) to "
                "firm3d.set_device('gpu', resolution=...) or use "
                "InterpolatedBoozerField."
            )
        counts = tuple(
            int(r[2]) for r in (field.s_range, field.theta_range, field.zeta_range)
        )
        if any(count < 1 for count in counts):
            raise ValueError(
                "GPU tracing requires positive grid sizes; got "
                f"(ns, ntheta, nzeta)={counts}"
            )
        return counts

    @classmethod
    def get_catapult_boozer_field(
        cls, field, *, mode=None, precision=None, resolution=None
    ):
        if isinstance(field, CatapultBoozerField):
            if mode is not None and field.mode != _normalize_mode(mode):
                raise ValueError(
                    f"mode={mode!r} is inconsistent with the tabulated field "
                    f"(expected mode={field.mode!r})"
                )
            if precision is not None and field.dtype != _dtype_from_precision(
                _normalize_precision(precision)
            ):
                raise ValueError(
                    f"precision={precision!r} does not match the tabulated "
                    f"field precision {field.precision!r}"
                )
            return field

        if not isinstance(field, BoozerMagneticField):
            raise TypeError(
                "get_catapult_boozer_field needs a BoozerMagneticField equilibrium; "
                "use get_catapult_perturbed_field for a ShearAlfvenWave"
            )
        _check_stellarator_symmetry(field)

        if mode is None:
            mode = "gc_" + field.field_type if field.field_type else "gc"
        mode = _normalize_mode(mode)
        prec = _precision(precision)
        res = cls.resolve_gpu_resolution(field, resolution=resolution)

        slot = ("boozer", mode, prec, *res)
        sig = (field.field_type, float(field.psi0), int(field.nfp))
        cacheable = isinstance(field, _CACHEABLE_EQUILIBRIA)
        with _CACHE_LOCK:
            cache = _field_table_cache(field) if cacheable else None
            if cache is not None and slot in cache:
                cached_sig, cached_field = cache[slot]
                if cached_sig == sig:
                    return cached_field

        build_lock = field_eval_lock(field)
        with build_lock:
            with _CACHE_LOCK:
                gen = _CACHE_GENERATION
                cache = _field_table_cache(field) if cacheable else None
                if cache is not None and slot in cache:
                    cached_sig, cached_field = cache[slot]
                    if cached_sig == sig:
                        return cached_field
            cfield = CatapultBoozerField(field, *res, precision=prec, mode=mode)
            if cacheable:
                with _CACHE_LOCK:
                    if gen == _CACHE_GENERATION:
                        cache = _field_table_cache(field)
                        if cache is not None:
                            cache[slot] = (sig, cfield)
            return cfield

    @classmethod
    def get_catapult_perturbed_field(
        cls, perturbed_field, *, mode=None, precision=None, resolution=None, comm=None
    ):
        local_err = None
        local_exc = None
        is_pretabulated = False
        cached_field = None
        B0 = None
        res = None
        prec = None
        resolved_mode = None
        snapshot = None
        slot = None
        sig = None
        cacheable = False
        will_collective = (False,) * len(_SAW_INTERP_STATUS_ATTRS)

        # Resolve B0 first without triggering evaluation, inspect lazy-cache
        # state under B0's lock, then RELEASE the lock before comm.allgather so
        # no Python lock is ever held across an MPI collective.
        try:
            if isinstance(perturbed_field, CatapultPerturbedBoozerField):
                is_pretabulated = True
            elif isinstance(
                perturbed_field,
                (
                    ShearAlfvenWavesSuperposition,
                    ShearAlfvenHarmonic,
                    firm3dpp.ShearAlfvenHarmonic,
                ),
            ):
                B0 = perturbed_field.B0
            else:
                raise TypeError(
                    "get_catapult_perturbed_field needs a "
                    "ShearAlfvenWavesSuperposition or ShearAlfvenHarmonic"
                )
        except Exception as exc:
            local_err = f"{type(exc).__name__}: {exc}"
            local_exc = exc

        gen = None
        lock_ctx = field_eval_lock(B0) if B0 is not None else nullcontext()
        with lock_ctx:
            if local_exc is None:
                try:
                    if is_pretabulated:
                        if mode is not None:
                            expected = (
                                "gc_vac"
                                if _normalize_mode(mode) == "gc_vac"
                                else "gc_nok"
                            )
                            if perturbed_field.mode != expected:
                                raise ValueError(
                                    f"mode={mode!r} is inconsistent with the "
                                    "tabulated perturbed field "
                                    f"(expected mode={perturbed_field.mode!r})"
                                )
                        cached_field = perturbed_field
                    else:
                        if isinstance(perturbed_field, ShearAlfvenWavesSuperposition):
                            wave_getter = getattr(
                                perturbed_field, "peek_wave", perturbed_field.get_wave
                            )
                            waves = [
                                wave_getter(i) for i in range(len(perturbed_field))
                            ]
                        else:
                            waves = [perturbed_field]

                        _check_stellarator_symmetry(B0)
                        if mode is not None:
                            resolved_mode = _normalize_mode(mode)
                            resolved_mode = (
                                "gc_nok" if resolved_mode == "gc" else resolved_mode
                            )
                        elif B0.field_type in ("vac", "nok", ""):
                            resolved_mode = (
                                "gc_vac" if B0.field_type == "vac" else "gc_nok"
                            )
                        else:
                            raise ValueError(
                                f"Unsupported field type {B0.field_type!r}"
                            )

                        prec = _precision(precision)
                        snapshot = _snapshot_perturbed_waves(
                            waves, dtype=_dtype_from_precision(prec)
                        )
                        res = cls.resolve_gpu_resolution(B0, resolution=resolution)

                        # Prune any cached entry bound to a superseded B0 across
                        # all slots so reassigning wave.B0 + changing resolution
                        # never retains it.
                        slot = ("perturbed", resolved_mode, prec, *res)
                        sig = (
                            id(B0),
                            B0.field_type,
                            float(B0.psi0),
                            int(B0.nfp),
                            snapshot["fingerprint"],
                        )
                        cacheable = isinstance(B0, _CACHEABLE_EQUILIBRIA)
                        with _CACHE_LOCK:
                            gen = _CACHE_GENERATION
                            existing = getattr(perturbed_field, _CACHE_ATTR, None)
                            if isinstance(existing, dict):
                                for k in [
                                    k
                                    for k, (_, cf) in existing.items()
                                    if cf.B0 is not B0
                                ]:
                                    del existing[k]
                            cache = (
                                _field_table_cache(perturbed_field)
                                if cacheable
                                else None
                            )
                            if cache is not None and slot in cache:
                                cached_sig, hit_field = cache[slot]
                                if (
                                    cached_sig == sig
                                    and hit_field.B0 is B0
                                    and hit_field.saw_nharmonics
                                    == snapshot["nharmonics"]
                                    and hit_field.saw_srange == snapshot["srange"]
                                    and np.array_equal(
                                        hit_field.saw_omegas, snapshot["omegas"]
                                    )
                                    and np.array_equal(
                                        hit_field.saw_phases, snapshot["phases"]
                                    )
                                    and np.array_equal(
                                        hit_field.saw_phihats, snapshot["phihats"]
                                    )
                                    and list(hit_field.saw_m) == list(snapshot["m"])
                                    and list(hit_field.saw_n) == list(snapshot["n"])
                                ):
                                    cached_field = hit_field

                        if (
                            cached_field is None
                            and isinstance(B0, InterpolatedBoozerField)
                            and hasattr(B0, "has_source_field")
                            and not B0.has_source_field()
                            and any(
                                not bool(getattr(B0, attr))
                                for attr in _SAW_INTERP_STATUS_ATTRS
                            )
                        ):
                            raise RuntimeError(
                                "Cannot compute new quantities on a loaded "
                                "InterpolatedBoozerField: no BoozerRadialInterpolant "
                                "is available."
                            )
                        will_collective = _saw_interp_collective_flags(B0)
                except Exception as exc:
                    local_err = f"{type(exc).__name__}: {exc}"
                    local_exc = exc

        if comm is not None:
            # Exchange validation failures, cache-hit state, and
            # InterpolatedBoozerField lazy-collective flags outside any lock
            # before any rank enters boozer_saw_interpolant().
            statuses = comm.allgather(
                (
                    local_err,
                    cached_field is not None,
                    is_pretabulated,
                    will_collective,
                )
            )
            failed = [
                (r, msg)
                for r, (msg, _, _, _) in enumerate(statuses)
                if msg is not None
            ]
            if failed:
                rank, msg = failed[0]
                raise RuntimeError(
                    f"GPU perturbed field setup failed on {len(failed)} of "
                    f"{comm.size} rank(s); first failure on rank {rank} -- {msg}"
                )
            if len({pre for _, _, pre, _ in statuses}) > 1:
                raise ValueError(
                    "All MPI ranks must pass the same perturbed_field "
                    "representation (all tabulated or all raw)."
                )
            if all(hit for _, hit, _, _ in statuses):
                return cached_field
            if len({wc for _, _, _, wc in statuses}) > 1:
                raise RuntimeError(
                    "GPU perturbed field setup detected mismatched "
                    "InterpolatedBoozerField lazy-cache states across MPI ranks; "
                    "initialize the equilibrium quantities identically on all "
                    "ranks before tracing."
                )
        else:
            if local_exc is not None:
                raise local_exc
            if cached_field is not None:
                return cached_field

        with field_eval_lock(B0):
            with _CACHE_LOCK:
                gen = _CACHE_GENERATION
                if comm is None and cacheable:
                    cache = _field_table_cache(perturbed_field)
                    if cache is not None and slot in cache:
                        cached_sig, hit_field = cache[slot]
                        if (
                            cached_sig == sig
                            and hit_field.B0 is B0
                            and hit_field.saw_nharmonics == snapshot["nharmonics"]
                            and hit_field.saw_srange == snapshot["srange"]
                            and np.array_equal(hit_field.saw_omegas, snapshot["omegas"])
                            and np.array_equal(hit_field.saw_phases, snapshot["phases"])
                            and np.array_equal(
                                hit_field.saw_phihats, snapshot["phihats"]
                            )
                            and list(hit_field.saw_m) == list(snapshot["m"])
                            and list(hit_field.saw_n) == list(snapshot["n"])
                        ):
                            return hit_field

            cfield = CatapultPerturbedBoozerField(
                perturbed_field,
                *res,
                precision=prec,
                mode=resolved_mode,
                _wave_snapshot=snapshot,
                _B0=B0,
            )
            if cacheable:
                with _CACHE_LOCK:
                    if gen == _CACHE_GENERATION and perturbed_field.B0 is B0:
                        cache = _field_table_cache(perturbed_field)
                        if cache is not None:
                            cache[slot] = (sig, cfield)
            return cfield


register_gpu_backend(_CatapultBackend)
