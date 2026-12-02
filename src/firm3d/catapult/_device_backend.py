"""CATAPULT GPU field caching and tracing backend for :mod:`firm3d._core.device`."""

import weakref
from contextlib import suppress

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
    _validate_perturbed_waves,
)
from firm3d.catapult.tracing import (
    trace_particles_boozer_gpu,
    trace_particles_boozer_perturbed_gpu,
    trace_particles_boozer_with_collisions_gpu,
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

# WeakSet of field objects holding an inline ``_catapult_tables`` dict so
# ``clear_gpu_field_cache`` can drop them without pinning any field or table in
# memory (unlike WeakKeyDictionary, which leaks when the value references key).
_CACHED_OWNERS = weakref.WeakSet()
_CACHE_ATTR = "_catapult_tables"


def _mode_from_field_type(field_type):
    if field_type == "":
        return "gc"
    return "gc_" + field_type


def _field_table_cache(owner):
    """Return the inline table dict on ``owner``, or None if uncacheable."""
    try:
        cache = getattr(owner, _CACHE_ATTR, None)
        if cache is None:
            cache = {}
            setattr(owner, _CACHE_ATTR, cache)
        with suppress(TypeError):
            _CACHED_OWNERS.add(owner)
        return cache
    except (AttributeError, TypeError):
        return None


def _wave_fingerprint(waves):
    fingerprint = []
    for wave in waves:
        s_basis = np.asarray(wave.phihat.get_s_basis(), dtype=np.float64)
        phihat_values = tuple(float(wave.phihat(float(s))) for s in s_basis)
        fingerprint.append(
            (
                int(wave.Phim),
                int(wave.Phin),
                float(wave.omega),
                float(wave.phase),
                tuple(float(s) for s in s_basis),
                phihat_values,
            )
        )
    return tuple(fingerprint)


class _CatapultBackend:
    """Concrete GPU backend registered with :mod:`firm3d._core.device`."""

    CatapultBoozerField = CatapultBoozerField
    CatapultPerturbedBoozerField = CatapultPerturbedBoozerField
    trace_particles_boozer_gpu = staticmethod(trace_particles_boozer_gpu)
    trace_particles_boozer_perturbed_gpu = staticmethod(
        trace_particles_boozer_perturbed_gpu
    )
    trace_particles_boozer_with_collisions_gpu = staticmethod(
        trace_particles_boozer_with_collisions_gpu
    )

    @staticmethod
    def is_catapult_boozer_field(field):
        return isinstance(field, CatapultBoozerField)

    @staticmethod
    def is_catapult_perturbed_field(field):
        return isinstance(field, CatapultPerturbedBoozerField)

    @staticmethod
    def clear_cache():
        for owner in list(_CACHED_OWNERS):
            cache = getattr(owner, _CACHE_ATTR, None)
            if cache is not None:
                cache.clear()
        _CACHED_OWNERS.clear()

    @staticmethod
    def resolve_gpu_resolution(field, resolution=None):
        if isinstance(field, InterpolatedBoozerField):
            s_range = field.s_range
            if float(s_range[0]) != 0.0 or float(s_range[1]) != 1.0:
                raise NotImplementedError("GPU tracing requires s_range=(0, 1, ns).")

        if resolution is not None:
            return _validate_resolution(resolution)
        cfg_res = device_config()["resolution"]
        if cfg_res is not None:
            return cfg_res

        if isinstance(field, InterpolatedBoozerField):
            s_range = field.s_range
            theta_range = field.theta_range
            zeta_range = field.zeta_range
            counts = (int(s_range[2]), int(theta_range[2]), int(zeta_range[2]))
            if any(count < 1 for count in counts):
                raise ValueError(
                    "GPU tracing requires positive grid sizes; got "
                    f"(ns, ntheta, nzeta)={counts}"
                )
            return counts

        raise ValueError(
            "Cannot infer GPU grid resolution for a non-InterpolatedBoozerField; "
            "pass resolution=(ns, ntheta, nzeta) to "
            "firm3d.set_device('gpu', resolution=...) or use "
            "InterpolatedBoozerField."
        )

    @classmethod
    def get_catapult_boozer_field(
        cls, field, *, mode=None, precision=None, resolution=None
    ):
        if isinstance(field, CatapultBoozerField):
            if mode is not None:
                mode = _normalize_mode(mode)
                if field.mode != mode:
                    raise ValueError(
                        f"mode={mode!r} is inconsistent with the tabulated field "
                        f"(expected mode={field.mode!r})"
                    )
            if precision is not None:
                precision = _normalize_precision(precision)
                if _dtype_from_precision(precision) != field.dtype:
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

        effective_mode = (
            _mode_from_field_type(field.field_type)
            if mode is None
            else _normalize_mode(mode)
        )
        prec = (
            _normalize_precision(precision)
            if precision is not None
            else device_config()["precision"]
        )
        ns, ntheta, nzeta = cls.resolve_gpu_resolution(field, resolution=resolution)

        cacheable = isinstance(field, _CACHEABLE_EQUILIBRIA)
        key = (
            "boozer",
            effective_mode,
            prec,
            ns,
            ntheta,
            nzeta,
            field.field_type,
            float(field.psi0),
            int(field.nfp),
        )
        cache = _field_table_cache(field) if cacheable else None
        if cache is not None and key in cache:
            return cache[key]

        cfield = CatapultBoozerField(
            field, ns, ntheta, nzeta, precision=prec, mode=effective_mode
        )
        if cache is not None:
            cache[key] = cfield
        return cfield

    @classmethod
    def get_catapult_perturbed_field(
        cls, perturbed_field, *, mode=None, precision=None, resolution=None
    ):
        if isinstance(perturbed_field, CatapultPerturbedBoozerField):
            if mode is not None:
                mode = _normalize_mode(mode)
                expected = "gc_vac" if mode == "gc_vac" else "gc_nok"
                if perturbed_field.mode != expected:
                    raise ValueError(
                        f"mode={mode!r} is inconsistent with the tabulated "
                        f"perturbed field (expected mode={perturbed_field.mode!r})"
                    )
            return perturbed_field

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

        if mode is None:
            effective_mode = {
                "vac": "gc_vac",
                "nok": "gc_nok",
                "": "gc_nok",
            }.get(B0.field_type)
            if effective_mode is None:
                raise ValueError(f"Unsupported field type {B0.field_type!r}")
        else:
            effective_mode = _normalize_mode(mode)
            if effective_mode == "gc":
                effective_mode = "gc_nok"

        waves = [superposition.get_wave(i) for i in range(len(superposition))]
        _validate_perturbed_waves(waves)

        prec = (
            _normalize_precision(precision)
            if precision is not None
            else device_config()["precision"]
        )
        ns, ntheta, nzeta = cls.resolve_gpu_resolution(B0, resolution=resolution)

        cacheable = isinstance(B0, _CACHEABLE_EQUILIBRIA)
        key = (
            "perturbed",
            id(B0),
            effective_mode,
            prec,
            ns,
            ntheta,
            nzeta,
            B0.field_type,
            float(B0.psi0),
            int(B0.nfp),
            _wave_fingerprint(waves),
        )
        cache = _field_table_cache(perturbed_field) if cacheable else None
        if cache is not None and key in cache and cache[key].B0 is B0:
            return cache[key]

        cfield = CatapultPerturbedBoozerField(
            superposition,
            ns,
            ntheta,
            nzeta,
            precision=prec,
            mode=effective_mode,
        )
        if cache is not None:
            cache[key] = cfield
        return cfield


register_gpu_backend(_CatapultBackend)
