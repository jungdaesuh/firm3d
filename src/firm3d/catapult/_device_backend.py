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
    _check_consistent_equilibrium_generation,
    _check_stellarator_symmetry,
    _dtype_from_precision,
    _is_immutable_equilibrium,
    _normalize_mode,
    _snapshot_perturbed_waves,
)
from firm3d.catapult.tracing import (
    trace_particles_boozer_gpu,
    trace_particles_boozer_perturbed_gpu,
    trace_particles_boozer_symplectic_gpu,
    trace_particles_boozer_perturbed_with_collisions_gpu,
    trace_particles_boozer_with_collisions_gpu,
    trace_poincare_boozer_gpu,
    trace_poincare_boozer_perturbed_gpu,
    trace_wba_boozer_gpu,
    trace_wba_boozer_perturbed_gpu,
)
from firm3d.catapult.utils import (
    _SAW_INTERP_STATUS_ATTRS,
    _boozer_orbit_status_attrs,
    _has_mpi_comm,
    field_eval_lock,
)
from firm3d.field.boozermagneticfield import (
    BoozerMagneticField,
    BoozerRadialInterpolant,
    InterpolatedBoozerField,
    ShearAlfvenHarmonic,
    ShearAlfvenWavesSuperposition,
    _effective_quantity_token,
)

# Fields without parameter setters whose equilibrium data cannot mutate in place.
_CACHEABLE_EQUILIBRIA = (InterpolatedBoozerField, BoozerRadialInterpolant)

# Tables live in an inline ``_catapult_tables`` dict on the owning field, so they
# die with it; the WeakSet only lets ``clear_cache`` find them without pinning
# anything (a WeakKeyDictionary would leak, since each table references its key).
_CACHED_OWNERS = weakref.WeakSet()
_CACHE_ATTR = "_catapult_tables"
_CACHE_LOCK = threading.RLock()
_CACHE_GENERATION = 0


def _boozer_interp_status_attrs(mode, field=None):
    """Return status_* attributes required by CatapultBoozerField for ``mode``."""
    attrs = _boozer_orbit_status_attrs(mode == "gc_vac", mode == "gc_nok")
    if field is not None and not _is_immutable_equilibrium(field):
        attrs += ("status_psip",)
        if mode == "gc_vac" and field.field_type != "vac":
            attrs += ("status_I",)
    return attrs


def _saw_interp_status_attrs(B0):
    """Return status_* attributes required by CatapultPerturbedBoozerField."""
    if B0 is not None and not _is_immutable_equilibrium(B0):
        return (*_SAW_INTERP_STATUS_ATTRS, "status_psip")
    return _SAW_INTERP_STATUS_ATTRS


def _interpolation_sources(field):
    """Yield the field followed by its nested interpolated sources."""
    while field is not None:
        yield field
        field = getattr(field, "_interpolated_source", None)


def _interp_collective_flags(field, attrs):
    """Identify which wrapper depths will enter a collective for each quantity."""
    sources = tuple(
        (src, _has_mpi_comm(src)) for src in _interpolation_sources(field)
    )
    pending = []
    for attr in attrs:
        depths = []
        for depth, (source, has_comm) in enumerate(sources):
            if getattr(source, attr, True):
                break
            if has_comm:
                depths.append(depth)
        pending.append(tuple(depths))
    return tuple(pending)


def _equilibrium_signature(field, attrs):
    _check_consistent_equilibrium_generation(field, attrs)
    return (
        id(field),
        field.field_type,
        float(field.psi0),
        int(field.nfp),
        tuple(_effective_quantity_token(field, attr) for attr in attrs),
    )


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
    trace_particles_boozer_symplectic_gpu = staticmethod(
        trace_particles_boozer_symplectic_gpu
    )
    trace_particles_boozer_with_collisions_gpu = staticmethod(
        trace_particles_boozer_with_collisions_gpu
    )
    trace_poincare_boozer_gpu = staticmethod(trace_poincare_boozer_gpu)
    trace_poincare_boozer_perturbed_gpu = staticmethod(
        trace_poincare_boozer_perturbed_gpu
    )
    trace_wba_boozer_gpu = staticmethod(trace_wba_boozer_gpu)
    trace_wba_boozer_perturbed_gpu = staticmethod(trace_wba_boozer_perturbed_gpu)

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
        cls, field, *, mode=None, precision=None, resolution=None, comm=None
    ):
        local_err = None
        local_exc = None
        generation_exc = None
        cached_field = None
        resolved_mode = None
        prec = None
        res = None
        slot = None
        sig = None
        cacheable = False
        gen = None
        will_collective = ()

        try:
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
                cached_field = field
            elif not isinstance(field, BoozerMagneticField):
                raise TypeError(
                    "get_catapult_boozer_field needs a BoozerMagneticField "
                    "equilibrium; use get_catapult_perturbed_field for a "
                    "ShearAlfvenWave"
                )
            else:
                _check_stellarator_symmetry(field)
                resolved_mode = (
                    ("gc_" + field.field_type if field.field_type else "gc")
                    if mode is None
                    else _normalize_mode(mode)
                )
                prec = _precision(precision)
                res = cls.resolve_gpu_resolution(field, resolution=resolution)
                slot = ("boozer", resolved_mode, prec, *res)
                req_attrs = _boozer_interp_status_attrs(resolved_mode, field)
                cacheable = isinstance(field, _CACHEABLE_EQUILIBRIA)
                with field_eval_lock(field):
                    will_collective = _interp_collective_flags(field, req_attrs)
                    try:
                        sig = _equilibrium_signature(field, req_attrs)
                    except ValueError as exc:
                        generation_exc = exc
                        raise
                    with _CACHE_LOCK:
                        gen = _CACHE_GENERATION
                        cache = _field_table_cache(field) if cacheable else None
                        if cache is not None and slot in cache:
                            cached_sig, hit = cache[slot]
                            if cached_sig == sig:
                                cached_field = hit
                    if (
                        cached_field is None
                        and isinstance(field, InterpolatedBoozerField)
                        and hasattr(field, "has_source_field")
                        and not field.has_source_field()
                        and any(not bool(getattr(field, attr)) for attr in req_attrs)
                    ):
                        raise RuntimeError(
                            "Cannot compute new quantities on a loaded "
                            "InterpolatedBoozerField: no BoozerRadialInterpolant "
                            "is available."
                        )
        except Exception as exc:
            local_err = f"{type(exc).__name__}: {exc}"
            local_exc = exc

        needs_build = cached_field is None
        if comm is not None:
            statuses = comm.allgather(
                (local_err, generation_exc is not None, needs_build, will_collective)
            )
            failed = [
                (r, err) for r, (err, generation, _, _) in enumerate(statuses)
                if err and not generation
            ]
            if failed:
                rank, err = failed[0]
                raise RuntimeError(
                    "GPU Boozer field setup failed on "
                    f"{len(failed)} of {comm.size} rank(s); first failure on "
                    f"rank {rank} -- {err}"
                )
            collective_states = [
                tuple(wc) if (nb and any(wc)) else () for _, _, nb, wc in statuses
            ]
            if len(set(collective_states)) > 1:
                raise RuntimeError(
                    "GPU Boozer field setup detected mismatched "
                    "InterpolatedBoozerField lazy-cache states across MPI ranks; "
                    "initialize the equilibrium identically on all ranks before "
                    "tracing."
                )
            for rank, (err, generation, _, _) in enumerate(statuses):
                if generation:
                    raise RuntimeError(
                        f"GPU Boozer field setup failed on rank {rank} -- {err}"
                    )

        if local_exc is not None:
            raise local_exc
        if cached_field is not None:
            return cached_field

        use_collective = any(
            _has_mpi_comm(src) for src in _interpolation_sources(field)
        )
        build_lock = nullcontext() if use_collective else field_eval_lock(field)
        with build_lock:
            if not use_collective and comm is None:
                sig = _equilibrium_signature(field, req_attrs)
                with _CACHE_LOCK:
                    gen = _CACHE_GENERATION
                    cache = _field_table_cache(field) if cacheable else None
                    if cache is not None and slot in cache:
                        cached_sig, hit = cache[slot]
                        if cached_sig == sig:
                            return hit
            cfield = CatapultBoozerField(
                field, *res, precision=prec, mode=resolved_mode
            )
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
        generation_exc = None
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
        will_collective = ()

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
                        req_attrs = _saw_interp_status_attrs(B0)
                        will_collective = _interp_collective_flags(B0, req_attrs)
                        try:
                            equilibrium_sig = _equilibrium_signature(B0, req_attrs)
                        except ValueError as exc:
                            generation_exc = exc
                            raise

                        # Prune any cached entry bound to a superseded B0 across
                        # all slots so reassigning wave.B0 + changing resolution
                        # never retains it.
                        slot = ("perturbed", resolved_mode, prec, *res)
                        sig = (equilibrium_sig, snapshot["fingerprint"])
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
                                for attr in req_attrs
                            )
                        ):
                            raise RuntimeError(
                                "Cannot compute new quantities on a loaded "
                                "InterpolatedBoozerField: no BoozerRadialInterpolant "
                                "is available."
                            )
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
                    generation_exc is not None,
                    cached_field is not None,
                    is_pretabulated,
                    will_collective,
                )
            )
            failed = [
                (r, msg)
                for r, (msg, generation, _, _, _) in enumerate(statuses)
                if msg is not None and not generation
            ]
            if failed:
                rank, msg = failed[0]
                raise RuntimeError(
                    f"GPU perturbed field setup failed on {len(failed)} of "
                    f"{comm.size} rank(s); first failure on rank {rank} -- {msg}"
                )
            if len({pre for _, _, _, pre, _ in statuses}) > 1:
                raise ValueError(
                    "All MPI ranks must pass the same perturbed_field "
                    "representation (all tabulated or all raw)."
                )
            collective_states = [
                tuple(wc) if ((not hit) and any(wc)) else ()
                for _, _, hit, _, wc in statuses
            ]
            if len(set(collective_states)) > 1:
                raise RuntimeError(
                    "GPU perturbed field setup detected mismatched "
                    "InterpolatedBoozerField lazy-cache states across MPI ranks; "
                    "initialize the equilibrium quantities identically on all "
                    "ranks before tracing."
                )
            for rank, (err, generation, _, _, _) in enumerate(statuses):
                if generation:
                    raise RuntimeError(
                        f"GPU perturbed field setup failed on rank {rank} -- {err}"
                    )
            if all(hit for _, _, hit, _, _ in statuses):
                return cached_field
        else:
            if local_exc is not None:
                raise local_exc
            if cached_field is not None:
                return cached_field

        use_collective = any(_has_mpi_comm(src) for src in _interpolation_sources(B0))
        build_lock = nullcontext() if use_collective else field_eval_lock(B0)
        with build_lock:
            if not use_collective and comm is None:
                sig = (_equilibrium_signature(B0, req_attrs), snapshot["fingerprint"])
            with _CACHE_LOCK:
                gen = _CACHE_GENERATION
                if not use_collective and comm is None and cacheable:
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
