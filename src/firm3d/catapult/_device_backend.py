"""CATAPULT GPU field caching and tracing backend for :mod:`firm3d._core.device`."""

import threading
import weakref
from contextlib import suppress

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
    _validate_perturbed_waves,
)
from firm3d.catapult.tracing import (
    trace_particles_boozer_gpu,
    trace_particles_boozer_perturbed_gpu,
    trace_particles_boozer_perturbed_with_collisions_gpu,
    trace_particles_boozer_with_collisions_gpu,
    trace_poincare_boozer_gpu,
    trace_poincare_boozer_perturbed_gpu,
)
from firm3d.field.boozermagneticfield import (
    BoozerMagneticField,
    BoozerRadialInterpolant,
    InterpolatedBoozerField,
    ShearAlfvenHarmonic,
    ShearAlfvenWavesSuperposition,
)

# Fields without parameter setters whose equilibrium data cannot mutate in place.
_CACHEABLE_EQUILIBRIA = (InterpolatedBoozerField, BoozerRadialInterpolant)

# Tables live in an inline ``_catapult_tables`` dict on the owning field, so they
# die with it; the WeakSet only lets ``clear_cache`` find them without pinning
# anything (a WeakKeyDictionary would leak, since each table references its key).
_CACHED_OWNERS = weakref.WeakSet()
_CACHE_ATTR = "_catapult_tables"
_CACHE_LOCK = threading.RLock()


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


def _wave_fingerprint(waves):
    def key(wave):
        s_basis = [float(s) for s in wave.phihat.get_s_basis()]
        phihat = tuple(float(wave.phihat(s)) for s in s_basis)
        omega, phase = float(wave.omega), float(wave.phase)
        return (int(wave.Phim), int(wave.Phin), omega, phase, tuple(s_basis), phihat)

    return tuple(key(wave) for wave in waves)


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
    def clear_cache():
        with _CACHE_LOCK:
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
            cfield = CatapultBoozerField(field, *res, precision=prec, mode=mode)
            if cache is not None:
                cache[slot] = (sig, cfield)
            return cfield

    @classmethod
    def get_catapult_perturbed_field(
        cls, perturbed_field, *, mode=None, precision=None, resolution=None
    ):
        if isinstance(perturbed_field, CatapultPerturbedBoozerField):
            if mode is not None:
                expected = "gc_vac" if _normalize_mode(mode) == "gc_vac" else "gc_nok"
                if perturbed_field.mode != expected:
                    raise ValueError(
                        f"mode={mode!r} is inconsistent with the tabulated "
                        f"perturbed field (expected mode={perturbed_field.mode!r})"
                    )
            return perturbed_field

        with _CACHE_LOCK:
            if isinstance(perturbed_field, ShearAlfvenWavesSuperposition):
                superposition = perturbed_field
            elif isinstance(
                perturbed_field, (ShearAlfvenHarmonic, firm3dpp.ShearAlfvenHarmonic)
            ):
                superposition = ShearAlfvenWavesSuperposition([perturbed_field])
            else:
                raise TypeError(
                    "get_catapult_perturbed_field needs a "
                    "ShearAlfvenWavesSuperposition or ShearAlfvenHarmonic"
                )

            B0 = superposition.B0
            _check_stellarator_symmetry(B0)
            if mode is not None:
                mode = _normalize_mode(mode)
                mode = "gc_nok" if mode == "gc" else mode
            elif B0.field_type in ("vac", "nok", ""):
                mode = "gc_vac" if B0.field_type == "vac" else "gc_nok"
            else:
                raise ValueError(f"Unsupported field type {B0.field_type!r}")

            waves = [superposition.get_wave(i) for i in range(len(superposition))]
            _validate_perturbed_waves(waves)
            prec = _precision(precision)
            res = cls.resolve_gpu_resolution(B0, resolution=resolution)

            # Prune any cached entry bound to a superseded B0 across all slots
            # so reassigning wave.B0 + changing resolution never retains it.
            slot = ("perturbed", mode, prec, *res)
            sig = (
                id(B0),
                B0.field_type,
                float(B0.psi0),
                int(B0.nfp),
                _wave_fingerprint(waves),
            )
            cacheable = isinstance(B0, _CACHEABLE_EQUILIBRIA)
            existing = getattr(perturbed_field, _CACHE_ATTR, None)
            if isinstance(existing, dict):
                for k in [k for k, (_, cf) in existing.items() if cf.B0 is not B0]:
                    del existing[k]
            cache = _field_table_cache(perturbed_field) if cacheable else None
            if cache is not None and slot in cache:
                cached_sig, cached_field = cache[slot]
                if cached_sig == sig and cached_field.B0 is B0:
                    return cached_field
            cfield = CatapultPerturbedBoozerField(
                superposition, *res, precision=prec, mode=mode
            )
            if cache is not None:
                cache[slot] = (sig, cfield)
            return cfield


register_gpu_backend(_CatapultBackend)
