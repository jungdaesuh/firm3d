import math
from warnings import warn

import numpy as np

try:
    from mpi4py import MPI
except ImportError:  # pragma: no cover - optional dependency
    MPI = None

import firm3dpp as sopp

from .._core.device import (
    device_config,
    get_catapult_boozer_field,
    get_catapult_perturbed_field,
    get_gpu_backend,
    is_gpu,
    require_cuda_available,
)
from .._core.types import RealArray
from .._core.util import parallel_loop_bounds
from ..field.boozermagneticfield import (
    BoozerMagneticField,
    InterpolatedBoozerField,
    ShearAlfvenWave,
)
from ..field.tracing_helpers import _validate_parallel_speeds
from ..util.constants import (
    ALPHA_PARTICLE_CHARGE,
    ALPHA_PARTICLE_MASS,
    FUSION_ALPHA_PARTICLE_ENERGY,
)

__all__ = [
    "MinToroidalFluxStoppingCriterion",
    "MaxToroidalFluxStoppingCriterion",
    "IterationStoppingCriterion",
    "ToroidalTransitStoppingCriterion",
    "StepSizeStoppingCriterion",
    "trace_particles_boozer",
]


_GPU_BOUNDARY_STOPPING_MESSAGE = (
    "GPU tracing only supports stopping at the plasma boundary s = 1.0 "
    "(stopping_criteria=None or [MaxToroidalFluxStoppingCriterion(1.0)])."
)


def _has_gpu_event_options(
    phases, n_zetas, m_thetas, omegas, vpars, phases_stop, vpars_stop
):
    """Return True if any phase-plane or vpar event option was supplied."""
    if bool(phases_stop) or bool(vpars_stop):
        return True
    for seq in (phases, n_zetas, m_thetas, omegas, vpars):
        if seq is not None and len(seq) > 0:
            return True
    return False


def _validate_gpu_stopping_criteria(stopping_criteria):
    """Refuse every stopping criterion the GPU kernel cannot apply."""
    if stopping_criteria is None:
        return
    if not isinstance(stopping_criteria, (list, tuple)):
        raise NotImplementedError(_GPU_BOUNDARY_STOPPING_MESSAGE)
    if len(stopping_criteria) == 0:
        return
    if len(stopping_criteria) == 1:
        criterion = stopping_criteria[0]
        if isinstance(criterion, sopp.MaxToroidalFluxStoppingCriterion) and np.isclose(
            criterion.get_max_s(), 1.0, rtol=0.0, atol=1e-12
        ):
            return
    raise NotImplementedError(_GPU_BOUNDARY_STOPPING_MESSAGE)


def _validate_gpu_tol(tol, abstol, reltol):
    """Return the single tolerance the GPU kernels use for both tolerances."""
    eff_rel = float(tol if reltol is None else reltol)
    eff_abs = float(tol if abstol is None else abstol)
    if not (np.isfinite(eff_rel) and eff_rel > 0) or not (
        np.isfinite(eff_abs) and eff_abs > 0
    ):
        raise ValueError("tol, abstol, and reltol must be finite and positive.")
    if eff_abs != eff_rel:
        raise NotImplementedError(
            "GPU tracing uses a single tolerance for both abstol and reltol; "
            "pass equal abstol and reltol, or set tol only."
        )
    return eff_rel


def _validate_gpu_scalar_ekin(Ekin, nparticles):
    """Return the one kinetic energy the GPU kernel applies to all particles."""
    arr = np.asarray(Ekin, dtype=np.float64)
    if arr.ndim == 0:
        val = float(arr)
        if not np.isfinite(val) or val <= 0.0:
            raise ValueError(f"Ekin must be finite and positive, got {val}")
        return val
    if arr.shape != (nparticles,):
        raise ValueError(
            f"Ekin must be a scalar or have shape ({nparticles},), got {arr.shape}"
        )
    if nparticles == 0:
        return float(FUSION_ALPHA_PARTICLE_ENERGY)
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError("Ekin must contain finite positive values.")
    if np.all(arr == arr[0]):
        return float(arr[0])
    raise NotImplementedError(
        "GPU tracing requires a single kinetic energy Ekin for all particles; "
        "per-particle Ekin arrays are CPU-only."
    )


def _validate_gpu_tmax(tmax, nparticles, *, require_uniform=False):
    """Normalize ``tmax`` to a 1D non-negative float64 array of shape (nparticles,)."""
    arr = np.asarray(tmax, dtype=np.float64)
    if arr.ndim == 0:
        val = float(arr)
        if not np.isfinite(val) or val < 0.0:
            raise ValueError(f"tmax must be finite and non-negative, got {val}")
        return np.full(nparticles, val, dtype=np.float64)
    if arr.shape != (nparticles,):
        raise ValueError(
            f"tmax must be a scalar or have shape ({nparticles},), got {arr.shape}"
        )
    if nparticles > 0 and (not np.all(np.isfinite(arr)) or np.any(arr < 0.0)):
        raise ValueError("tmax must contain finite non-negative values.")
    if require_uniform and nparticles > 0 and np.ptp(arr) != 0.0:
        raise NotImplementedError(
            "trajectories are saved to one tmax for all particles; pass a scalar "
            "tmax, or forget_exact_path=True for per-particle values"
        )
    return np.ascontiguousarray(arr, dtype=np.float64)


def _validate_gpu_axis(axis):
    """The GPU kernels integrate in (s cos theta, s sin theta, zeta)."""
    if axis is None or axis == 2:
        return
    raise NotImplementedError(
        "GPU Boozer tracing only supports axis=2 (pseudo-Cartesian coordinates)."
    )


def _validate_gpu_ode_solver(solver, allowed=("boost", "dormand_prince")):
    """Refuse ODE solvers the GPU kernels do not implement."""
    if solver in allowed:
        return
    raise NotImplementedError(
        f"GPU tracing does not support ODE_solver={solver!r}; "
        "use firm3d.set_device('cpu')."
    )


def _validate_gpu_particle_arrays(stz_inits, parallel_speeds):
    """Normalize and validate particle position and parallel-speed arrays."""
    stz = np.asarray(stz_inits, dtype=np.float64)
    if stz.ndim != 2 or stz.shape[1] != 3:
        raise ValueError(f"stz_inits must have shape (nparticles, 3), got {stz.shape}")
    if stz.size > 0 and not np.all(np.isfinite(stz)):
        raise ValueError("stz_inits contains NaN or infinite values.")
    nparticles = stz.shape[0]
    vpar = np.asarray(parallel_speeds, dtype=np.float64)
    if vpar.ndim != 1 or vpar.shape != (nparticles,):
        raise ValueError(
            f"parallel_speeds must have shape ({nparticles},), got {vpar.shape}"
        )
    if vpar.size > 0 and not np.all(np.isfinite(vpar)):
        raise ValueError("parallel_speeds contains NaN or infinite values.")
    return stz, vpar, nparticles


def _resolve_gpu_mode(field, mode, *, is_catapult, warn_fn=warn):
    """Resolve and validate the guiding-center mode for GPU dispatch."""
    if is_catapult:
        expected_mode = field.mode
    else:
        if isinstance(field, (ShearAlfvenWave, sopp.ShearAlfvenWave)):
            equilibrium = field.B0
            field_type = getattr(equilibrium, "field_type", None)
            if field_type is None:
                field_type = equilibrium.get_field_type()
        else:
            field_type = field.field_type
        expected_mode = "gc" if field_type == "" else "gc_" + field_type
    if mode is None:
        return expected_mode
    mode = mode.lower()
    if mode not in ("gc", "gc_vac", "gc_nok"):
        raise ValueError(f"mode must be 'gc', 'gc_vac' or 'gc_nok', got {mode!r}")
    if not is_catapult and expected_mode != mode:
        warn_fn(
            f"Prescribed mode is inconsistent with field_type. "
            f"Proceeding with mode={mode}.",
            RuntimeWarning,
            stacklevel=3,
        )
    return mode


def _mpi_checked(comm, fn, *, label, check_equal=None):
    """Run setup ``fn()`` symmetrically across ranks without hanging on error."""
    failure = None
    failure_exc = None
    result = None
    eq_val = None
    try:
        result = fn()
        if check_equal is not None:
            eq_val = check_equal(result)
    except Exception as exc:
        failure = f"{type(exc).__name__}: {exc}"
        failure_exc = exc

    if comm is not None:
        statuses = comm.allgather((failure, eq_val))
        failed = [(r, msg) for r, (msg, _) in enumerate(statuses) if msg is not None]
        if failed:
            rank, msg = failed[0]
            raise RuntimeError(
                f"{label} failed on {len(failed)} of {comm.size} "
                f"rank(s); first failure on rank {rank} -- {msg}"
            )
        if check_equal is not None:
            vals = {v for _, v in statuses}
            if len(vals) > 1:
                raise ValueError(
                    f"{label} received mismatched parameters across MPI "
                    f"ranks: {sorted(vals, key=repr)}"
                )
        return result
    if failure_exc is not None:
        raise failure_exc
    return result


def _run_active_gpu_slice(
    tmax_slice, launch_active, make_zero_row, *, empty_hit_shape=(0,)
):
    """Run ``launch_active(mask)`` only on ``tmax > 0`` particles."""
    active = tmax_slice > 0.0
    if np.all(active):
        return launch_active(active)
    m = len(tmax_slice)
    tys = [None] * m
    hits = [np.empty(empty_hit_shape, dtype=np.float64) for _ in range(m)]
    if np.any(active):
        act_tys, act_hits = launch_active(active)
        for idx, ty, hit in zip(np.flatnonzero(active), act_tys, act_hits):
            tys[int(idx)] = ty
            hits[int(idx)] = hit
    for j in np.flatnonzero(~active):
        tys[int(j)] = make_zero_row(int(j))
    return tys, hits


def _mpi_gpu_dispatch(comm, nparticles, launch_slice, *, label):
    """Run ``launch_slice(first, last)`` on this rank without MPI hang on error."""
    first, last = parallel_loop_bounds(comm, nparticles)
    local_tys = []
    local_hits = []
    failure = None
    failure_exc = None
    if first < last:
        try:
            local_tys, local_hits = launch_slice(first, last)
        except Exception as exc:
            failure = f"{type(exc).__name__}: {exc}"
            failure_exc = exc

    if comm is not None:
        failures = comm.allgather(failure)
        failed = [(r, msg) for r, msg in enumerate(failures) if msg is not None]
        if failed:
            rank, msg = failed[0]
            raise RuntimeError(
                f"{label} failed on {len(failed)} of {comm.size} "
                f"rank(s); first failure on rank {rank} -- {msg}"
            )
        res_tys = [i for o in comm.allgather(local_tys) for i in o]
        res_hits = [i for o in comm.allgather(local_hits) for i in o]
        return res_tys, res_hits
    if failure_exc is not None:
        raise failure_exc
    return local_tys, local_hits


_INT32_MAX = 2**31 - 1


def _symplectic_finite_float(
    name, value, *, positive=False, nonnegative=False, nonzero=False
):
    """Validate a finite real scalar, raising TypeError on wrong scalar types."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(
            f"{name} must be a real numeric scalar, got {type(value).__name__}"
        )
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be representable in float64") from exc
    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if positive and value <= 0.0:
        raise ValueError(f"{name} must be finite and positive, got {value!r}")
    if nonnegative and value < 0.0:
        raise ValueError(f"{name} must be finite and non-negative, got {value!r}")
    if nonzero and value == 0.0:
        raise ValueError(f"{name} must be finite and non-zero, got {value!r}")
    return value


def _symplectic_bool(name, value):
    """Require a real Python bool (matching direct API and native bindings)."""
    if type(value) is not bool:
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _validate_symplectic_tmax(tmax, nparticles):
    """Validate scalar or 1D non-negative ``tmax`` before float64 coercion."""
    if isinstance(tmax, (bool, np.bool_)):
        raise TypeError(
            f"tmax must be a real numeric scalar, got {type(tmax).__name__}"
        )
    if isinstance(tmax, (int, float, np.integer, np.floating)):
        val = _symplectic_finite_float("tmax", tmax, nonnegative=True)
        return np.full(nparticles, val, dtype=np.float64)
    if isinstance(tmax, np.ndarray):
        if tmax.ndim != 1:
            raise ValueError(
                f"tmax must be a scalar or 1D array of shape ({nparticles},), "
                f"got {tmax.shape}"
            )
        if (
            tmax.dtype == np.bool_
            or not np.issubdtype(tmax.dtype, np.number)
            or np.issubdtype(tmax.dtype, np.complexfloating)
        ):
            raise ValueError(
                f"tmax must contain real numeric values, got dtype {tmax.dtype}"
            )
        if tmax.shape != (nparticles,):
            raise ValueError(
                f"tmax must be a scalar or have shape ({nparticles},), "
                f"got {tmax.shape}"
            )
        arr = np.ascontiguousarray(tmax, dtype=np.float64)
        if nparticles > 0 and (
            not np.all(np.isfinite(arr)) or np.any(arr < 0.0)
        ):
            raise ValueError("tmax must contain finite non-negative values.")
        return arr
    if isinstance(tmax, (list, tuple)):
        if len(tmax) != nparticles:
            raise ValueError(
                f"tmax must be a scalar or have shape ({nparticles},), "
                f"got ({len(tmax)},)"
            )
        return np.ascontiguousarray(
            [
                _symplectic_finite_float("tmax entries", v, nonnegative=True)
                for v in tmax
            ],
            dtype=np.float64,
        )
    raise TypeError(
        f"tmax must be a real numeric scalar or 1D array, got {type(tmax).__name__}"
    )


def _validate_symplectic_ekin(Ekin, nparticles):
    """Validate scalar or uniform 1D kinetic energy before float64 coercion."""
    if isinstance(Ekin, (bool, np.bool_)):
        raise TypeError(
            f"Ekin must be a real numeric scalar, got {type(Ekin).__name__}"
        )
    if isinstance(Ekin, (int, float, np.integer, np.floating)):
        return _symplectic_finite_float("Ekin", Ekin, positive=True)
    if isinstance(Ekin, np.ndarray):
        if Ekin.ndim != 1:
            raise ValueError(
                f"Ekin must be a scalar or 1D array of shape ({nparticles},), "
                f"got {Ekin.shape}"
            )
        if (
            Ekin.dtype == np.bool_
            or not np.issubdtype(Ekin.dtype, np.number)
            or np.issubdtype(Ekin.dtype, np.complexfloating)
        ):
            raise ValueError(
                f"Ekin must contain real numeric values, got dtype {Ekin.dtype}"
            )
        return _validate_gpu_scalar_ekin(Ekin, nparticles)
    if isinstance(Ekin, (list, tuple)):
        vals = [
            _symplectic_finite_float("Ekin entries", v, positive=True)
            for v in Ekin
        ]
        return _validate_gpu_scalar_ekin(
            np.asarray(vals, dtype=np.float64), nparticles
        )
    raise TypeError(
        f"Ekin must be a real numeric scalar or 1D array, got {type(Ekin).__name__}"
    )


def _parse_symplectic_stopping_criteria(stopping_criteria):
    """Return ``(s_min, s_max, min_index, max_index, bounds)`` for symplectic GPU."""
    if stopping_criteria is None:
        return 0.0, 1.0, None, None, ()
    if not isinstance(stopping_criteria, (list, tuple)):
        raise NotImplementedError(
            "GPU symplectic tracing only supports MinToroidalFluxStoppingCriterion "
            "and MaxToroidalFluxStoppingCriterion."
        )
    min_value = None
    max_value = None
    min_index = None
    max_index = None
    bounds = []
    for index, criterion in enumerate(stopping_criteria):
        if isinstance(criterion, sopp.MinToroidalFluxStoppingCriterion):
            val = _symplectic_finite_float(
                "MinToroidalFluxStoppingCriterion value",
                criterion.get_min_s(),
            )
            if not 0.0 <= val <= 1.0:
                raise ValueError(
                    "MinToroidalFluxStoppingCriterion requires s_min in [0, 1], "
                    f"got {val!r}"
                )
            bounds.append((index, "min", val))
            if min_value is None or val > min_value:
                min_value = val
                min_index = index
        elif isinstance(criterion, sopp.MaxToroidalFluxStoppingCriterion):
            val = _symplectic_finite_float(
                "MaxToroidalFluxStoppingCriterion value",
                criterion.get_max_s(),
            )
            if not 0.0 <= val <= 1.0:
                raise ValueError(
                    "MaxToroidalFluxStoppingCriterion requires s_max in [0, 1], "
                    f"got {val!r}"
                )
            bounds.append((index, "max", val))
            if max_value is None or val < max_value:
                max_value = val
                max_index = index
        else:
            raise NotImplementedError(
                "GPU symplectic tracing only supports "
                "MinToroidalFluxStoppingCriterion and "
                "MaxToroidalFluxStoppingCriterion, got "
                f"{type(criterion).__name__}."
            )
    s_min = 0.0 if min_value is None else min_value
    s_max = 1.0 if max_value is None else max_value
    if not s_min < s_max:
        raise ValueError(
            f"symplectic stopping bounds require s_min < s_max, got "
            f"{s_min!r} and {s_max!r}"
        )
    return s_min, s_max, min_index, max_index, tuple(bounds)


def _validate_symplectic_events(
    phases, n_zetas, m_thetas, omegas, vpars, phases_stop, vpars_stop
):
    """Validate crossing planes and stopping flags identically across APIs."""
    def _values(name, values):
        if values is None:
            return []
        try:
            values = list(values)
        except TypeError as exc:
            raise ValueError(
                f"{name} must be a sequence of finite numbers"
            ) from exc
        return [_symplectic_finite_float(f"{name} entries", value) for value in values]

    phases = _values("phases", phases)
    n_zetas = _values("n_zetas", n_zetas)
    m_thetas = _values("m_thetas", m_thetas)
    omegas = _values("omegas", omegas)
    vpars = _values("vpars", vpars)
    if not len(phases) == len(n_zetas) == len(m_thetas) == len(omegas):
        raise ValueError(
            "phases, n_zetas, m_thetas and omegas must have matching lengths"
        )
    if len(phases) + len(vpars) > _INT32_MAX:
        raise ValueError("too many phase or vpar planes")
    phases_stop = _symplectic_bool("phases_stop", phases_stop)
    vpars_stop = _symplectic_bool("vpars_stop", vpars_stop)
    if vpars_stop and not vpars:
        raise ValueError("No vpars provided for the vpar stopping criterion")
    return phases, n_zetas, m_thetas, omegas, vpars, phases_stop, vpars_stop


def _remap_symplectic_hits(
    hits,
    min_index,
    max_index,
    criteria_bounds=(),
    stop_status=None,
    *,
    warn_stacklevel=2,
):
    """Map wall hit codes onto ``stopping_criteria`` indices and warn if dropped."""
    remapped = []
    dropped_max = 0
    dropped_min = 0
    for hit in hits:
        if hit.size == 0:
            remapped.append(hit.reshape(0, 6))
            continue
        max_mask = hit[:, 1] == -1.0
        min_mask = hit[:, 1] == -2.0
        keep = np.ones(hit.shape[0], dtype=bool)
        for row_idx in np.flatnonzero(max_mask):
            if max_index is None:
                keep[row_idx] = False
                dropped_max += 1
                continue
            s_hit = float(hit[row_idx, 2])
            matched = None
            for crit_idx, kind, threshold in criteria_bounds:
                if kind == "max" and s_hit >= threshold:
                    matched = crit_idx
                    break
            hit[row_idx, 1] = -(
                (max_index if matched is None else matched) + 1
            )
        for row_idx in np.flatnonzero(min_mask):
            if min_index is None:
                keep[row_idx] = False
                dropped_min += 1
                continue
            s_hit = float(hit[row_idx, 2])
            matched = None
            for crit_idx, kind, threshold in criteria_bounds:
                if kind == "min" and s_hit <= threshold:
                    matched = crit_idx
                    break
            hit[row_idx, 1] = -(
                (min_index if matched is None else matched) + 1
            )
        remapped.append(hit[keep] if not np.all(keep) else hit)

    if stop_status is not None:
        status_arr = np.asarray(stop_status, dtype=np.int32)
        n_implicit_max = (
            int(np.count_nonzero(status_arr == -1)) if max_index is None else 0
        )
        n_implicit_min = (
            int(np.count_nonzero(status_arr == -2)) if min_index is None else 0
        )
    else:
        n_implicit_max = dropped_max
        n_implicit_min = dropped_min

    if n_implicit_max or n_implicit_min:
        parts = []
        if n_implicit_min:
            parts.append(f"{n_implicit_min} at s = 0.0")
        if n_implicit_max:
            parts.append(f"{n_implicit_max} at s = 1.0")
        joined = " and ".join(parts)
        warn(
            "GPU symplectic tracing stopped "
            f"{n_implicit_min + n_implicit_max} particle(s) at an implicit "
            f"radial table boundary ({joined}) without a matching "
            "MinToroidalFluxStoppingCriterion or "
            "MaxToroidalFluxStoppingCriterion; the unmapped wall hit(s) were "
            "omitted from res_hits. Pass explicit flux stopping criteria to "
            "record them (CPU symplectic has no implicit radial walls).",
            RuntimeWarning,
            stacklevel=warn_stacklevel,
        )
    return remapped


def _validate_srange(cfield, *, label="radial cells"):
    """Validate ``cfield.srange`` and return its radial cell count ``n_x1``."""
    raw_srange = np.asarray(cfield.srange, dtype=np.float64)
    if raw_srange.shape != (3,):
        raise ValueError(
            f"{label}: srange must have shape (3,), got {raw_srange.shape}"
        )
    if not np.all(np.isfinite(raw_srange)):
        raise ValueError(f"{label}: srange must contain finite values")
    if not raw_srange[1] > raw_srange[0]:
        raise ValueError(f"{label}: srange must end after it starts")
    npoints = float(raw_srange[2])
    if (
        not (npoints >= 4.0)
        or np.floor(npoints) != npoints
        or npoints > 1e9
        or (int(npoints) - 1) % 3 != 0
    ):
        raise ValueError(
            f"{label}: srange must hold 3*n + 1 points with n >= 1, "
            f"got {npoints!r}"
        )
    return (int(npoints) - 1) // 3


def _validate_radial_cells(cfield, *, need_I=False, label="radial cells"):
    """Fetch ``psip_cells``/``I_cells`` before validating against ``srange``."""
    # Fetch every required profile before validating any of them so a rank-local
    # validation error on psip_cells cannot strand peers inside a collective I_cells().
    raw_psip = cfield.psip_cells()
    raw_I = cfield.I_cells() if need_I else None
    n_x1 = _validate_srange(cfield, label=label)

    def _check(raw, name):
        cells = np.asarray(raw, dtype=np.float64)
        if cells.ndim != 2 or cells.shape != (n_x1, 4):
            raise ValueError(
                f"{label}: {name}() must have shape ({n_x1}, 4), "
                f"got {cells.shape}"
            )
        if not np.all(np.isfinite(cells)):
            raise ValueError(
                f"{label}: {name}() contains NaN or infinite values"
            )

    _check(raw_psip, "psip_cells")
    if need_I:
        _check(raw_I, "I_cells")
    return n_x1


def _warm_symplectic_psip_cells(cfield, comm, label):
    """Warm lazy ``psip`` radial cells collectively before sharding."""
    local_err = None
    local_exc = None
    collective_schedule = ()
    try:
        _validate_srange(cfield, label=label)
        if hasattr(cfield, "ns"):
            raw_ns = cfield.ns
            if (
                isinstance(raw_ns, bool)
                or not isinstance(raw_ns, (int, np.integer))
                or int(raw_ns) < 1
            ):
                raise ValueError(
                    f"cfield.ns must be a positive integer, got {raw_ns!r}"
                )
        source = getattr(cfield, "field", None)
        if not hasattr(source, "psip"):
            raise AttributeError("Equilibrium field does not expose psip()")
        with cfield._gpu_lock:
            psip_missing = getattr(cfield, "_psip_cells", None) is None
        if isinstance(source, InterpolatedBoozerField):
            needed = psip_missing
            seen = set()
            cur = source
            depth = 0
            coll_layers = []
            while (
                isinstance(cur, InterpolatedBoozerField)
                and id(cur) not in seen
                and needed
            ):
                seen.add(id(cur))
                with get_gpu_backend().field_eval_lock(cur):
                    has_comm = (
                        bool(cur.has_mpi_comm())
                        if hasattr(cur, "has_mpi_comm")
                        else False
                    )
                    has_src = (
                        bool(cur.has_source_field())
                        if hasattr(cur, "has_source_field")
                        else True
                    )
                    cold = needed and not bool(getattr(cur, "status_psip", True))
                if not has_src and cold:
                    raise RuntimeError(
                        "Cannot compute psip radial cells on a loaded "
                        "InterpolatedBoozerField without a source field."
                    )
                if has_comm and cold:
                    coll_layers.append(depth)
                needed = cold
                depth += 1
                cur = getattr(cur, "_interpolated_source", None)
            collective_schedule = tuple(coll_layers)
    except Exception as exc:
        local_err = f"{type(exc).__name__}: {exc}"
        local_exc = exc

    if comm is not None:
        statuses = comm.allgather((local_err, collective_schedule))
        failed = [(rank, err) for rank, (err, _) in enumerate(statuses) if err]
        if failed:
            rank, err = failed[0]
            raise RuntimeError(
                f"{label} failed on {len(failed)} of {comm.size} rank(s); "
                f"first failure on rank {rank} -- {err}"
            )
        if len({sched for _, sched in statuses}) > 1:
            raise RuntimeError(
                f"{label} detected mismatched InterpolatedBoozerField lazy-cache "
                "states across MPI ranks; initialize the equilibrium quantities "
                "identically on all ranks before tracing."
            )
    elif local_exc is not None:
        raise local_exc

    _mpi_checked(
        comm,
        lambda: _validate_radial_cells(cfield, label=label),
        label=label,
    )


def _allgather_array_chunked(comm, arr, max_chunk_bytes=256 * 1024 * 1024):
    """Gather numeric rows in rank order using byte-bounded flat MPI buffers."""

    def _prep():
        local = np.asarray(arr)
        if local.ndim < 1:
            raise ValueError("_allgather_array_chunked requires ndim >= 1")
        local = np.ascontiguousarray(local)
        if (
            isinstance(max_chunk_bytes, bool)
            or not isinstance(max_chunk_bytes, (int, np.integer))
            or max_chunk_bytes < local.dtype.itemsize
        ):
            raise ValueError("max_chunk_bytes must hold at least one whole element")
        mpi_type_name = {
            np.dtype(np.float64): "DOUBLE",
            np.dtype(np.float32): "FLOAT",
            np.dtype(np.int32): "INT32_T",
            np.dtype(np.int64): "INT64_T",
            np.dtype(np.uint8): "UINT8_T",
            np.dtype(np.bool_): "C_BOOL",
        }.get(local.dtype)
        if mpi_type_name is None:
            raise TypeError(f"_allgather_array_chunked unsupported dtype {local.dtype}")
        mpi_dtype = None
        if comm is not None:
            if MPI is None:
                raise RuntimeError(
                    "_allgather_array_chunked requires mpi4py with MPI"
                )
            mpi_dtype = getattr(MPI, mpi_type_name)
        return (
            local,
            mpi_dtype,
            local.shape[0],
            local.shape[1:],
            local.dtype.str,
            int(max_chunk_bytes),
        )

    arr, mpi_dtype, local_n, trailing_shape, dtype_str, cap = _mpi_checked(
        comm, _prep, label="_allgather_array_chunked"
    )
    if comm is None:
        return arr

    metadata = comm.allgather((local_n, trailing_shape, dtype_str, cap))
    if any(
        shape != trailing_shape or dtype != dtype_str
        for _, shape, dtype, _ in metadata
    ):
        raise ValueError(
            "_allgather_array_chunked requires matching trailing shapes and dtypes"
        )
    counts = [n for n, _, _, _ in metadata]
    n_total = sum(counts)
    row_elements = math.prod(trailing_shape)
    effective_cap = min(cap_r for _, _, _, cap_r in metadata)
    budget = min(2**31 - 1, effective_cap // arr.dtype.itemsize)

    def _allocate():
        # Allocate output/scratch buffers and precompute every round's slice
        # views here so a rank-local failure is reported by _mpi_checked
        # before any peer enters Allgatherv.
        send_flat = arr.reshape(-1)
        out = np.empty((n_total,) + trailing_shape, dtype=arr.dtype)
        out_flat = out.reshape(-1)
        total_elems = n_total * row_elements
        scratch = np.empty(min(budget, total_elems), dtype=arr.dtype)
        elem_counts = [count * row_elements for count in counts]
        elem_offsets = [0]
        for count in elem_counts:
            elem_offsets.append(elem_offsets[-1] + count)
        rounds = []
        if total_elems > 0:
            cursors = [0] * comm.size
            remaining_total = total_elems
            while remaining_total > 0:
                remaining = budget
                chunk_counts = [0] * comm.size
                for rank, count in enumerate(elem_counts):
                    take = min(count - cursors[rank], remaining)
                    chunk_counts[rank] = take
                    remaining -= take
                    if remaining == 0:
                        break
                displs = []
                pos = 0
                for count in chunk_counts:
                    displs.append(pos)
                    pos += count
                my_start = cursors[comm.rank]
                my_count = chunk_counts[comm.rank]
                sendbuf = send_flat[my_start : my_start + my_count]
                recvbuf = scratch[:pos]
                copies = []
                for rank, count in enumerate(chunk_counts):
                    if count:
                        start = elem_offsets[rank] + cursors[rank]
                        offset = displs[rank]
                        copies.append(
                            (
                                out_flat[start : start + count],
                                recvbuf[offset : offset + count],
                            )
                        )
                        cursors[rank] += count
                rounds.append((sendbuf, recvbuf, chunk_counts, displs, copies))
                remaining_total -= pos
        return out, rounds

    out, rounds = _mpi_checked(
        comm, _allocate, label="_allgather_array_chunked allocation"
    )
    for sendbuf, recvbuf, chunk_counts, displs, copies in rounds:
        comm.Allgatherv(sendbuf, (recvbuf, chunk_counts, displs, mpi_dtype))
        for dst, src in copies:
            np.copyto(dst, src)
    return out


def _allgather_ragged_float64(comm, arrays, max_chunk_bytes=256 * 1024 * 1024):
    """Gather rank-ordered lists of one-dimensional float64 arrays."""
    if comm is None:
        return [np.asarray(array, dtype=np.float64) for array in arrays]

    def _pack():
        local = [np.asarray(array, dtype=np.float64) for array in arrays]
        if any(array.ndim != 1 for array in local):
            raise ValueError("_allgather_ragged_float64 requires 1D arrays")
        lengths = np.asarray([len(array) for array in local], dtype=np.int64)
        values = np.concatenate(local) if local else np.empty(0, dtype=np.float64)
        return lengths, values

    lengths, values = _mpi_checked(comm, _pack, label="_allgather_ragged_float64")
    all_lengths = _allgather_array_chunked(
        comm, lengths, max_chunk_bytes=max_chunk_bytes
    )
    all_values = _allgather_array_chunked(comm, values, max_chunk_bytes=max_chunk_bytes)
    return np.split(all_values, np.cumsum(all_lengths[:-1])) if all_lengths.size else []


def _gather_gpu_symplectic_results(comm, local_tys, local_hits):
    """Gather symplectic trajectories and hits with bounded numeric buffers."""
    if comm is None:
        return local_tys, local_hits

    def _pack():
        tys = [
            np.asarray(array, dtype=np.float64).reshape(-1, 5)
            for array in local_tys
        ]
        hits = [
            np.asarray(array, dtype=np.float64).reshape(-1, 6)
            for array in local_hits
        ]
        tys_lens = np.asarray([array.size for array in tys], dtype=np.int64)
        tys_vals = (
            np.concatenate([array.reshape(-1) for array in tys])
            if tys
            else np.empty(0, dtype=np.float64)
        )
        hits_lens = np.asarray([array.size for array in hits], dtype=np.int64)
        hits_vals = (
            np.concatenate([array.reshape(-1) for array in hits])
            if hits
            else np.empty(0, dtype=np.float64)
        )
        return tys_lens, tys_vals, hits_lens, hits_vals

    tys_lens, tys_vals, hits_lens, hits_vals = _mpi_checked(
        comm, _pack, label="_gather_gpu_symplectic_results"
    )
    all_tys_lens = _allgather_array_chunked(comm, tys_lens)
    all_tys_vals = _allgather_array_chunked(comm, tys_vals)
    all_hits_lens = _allgather_array_chunked(comm, hits_lens)
    all_hits_vals = _allgather_array_chunked(comm, hits_vals)
    tys_splits = (
        np.split(all_tys_vals, np.cumsum(all_tys_lens[:-1]))
        if all_tys_lens.size
        else []
    )
    hits_splits = (
        np.split(all_hits_vals, np.cumsum(all_hits_lens[:-1]))
        if all_hits_lens.size
        else []
    )
    return (
        [values.reshape(-1, 5) for values in tys_splits],
        [values.reshape(-1, 6) for values in hits_splits],
    )


def _mpi_gpu_dispatch_symplectic(comm, nparticles, launch_slice, *, label):
    """Run a symplectic GPU slice and gather its numeric results collectively."""
    local_tys = []
    local_hits = []
    failure = None
    failure_exc = None
    try:
        first, last = parallel_loop_bounds(comm, nparticles)
        if first < last:
            local_tys, local_hits = launch_slice(first, last)
    except Exception as exc:
        failure = f"{type(exc).__name__}: {exc}"
        failure_exc = exc

    if comm is not None:
        failures = comm.allgather(failure)
        failed = [(rank, msg) for rank, msg in enumerate(failures) if msg is not None]
        if failed:
            rank, msg = failed[0]
            raise RuntimeError(
                f"{label} failed on {len(failed)} of {comm.size} "
                f"rank(s); first failure on rank {rank} -- {msg}"
            )
        return _gather_gpu_symplectic_results(comm, local_tys, local_hits)
    if failure_exc is not None:
        raise failure_exc
    return local_tys, local_hits


def _append_perturbed_time_column(res_tys, res_hits):
    """Append the 5th state component ``t`` to match CPU perturbed tracing layout."""
    out_tys = [np.column_stack((ty, ty[:, 0])) if ty.size else ty for ty in res_tys]
    out_hits = [
        np.column_stack((hit, hit[:, 0])) if hit.size else hit for hit in res_hits
    ]
    return out_tys, out_hits


def trace_particles_boozer_perturbed(
    perturbed_field: ShearAlfvenWave,
    stz_inits: RealArray,
    parallel_speeds: RealArray,
    mus: RealArray,
    tmax=1e-4,
    mass=ALPHA_PARTICLE_MASS,
    charge=ALPHA_PARTICLE_CHARGE,
    Ekin=None,
    dt_max=None,
    tol=1e-9,
    abstol=None,
    reltol=None,
    comm=None,
    phases=None,
    n_zetas=None,
    m_thetas=None,
    omegas=None,
    vpars=None,
    stopping_criteria=None,
    dt_save=1e-6,
    mode=None,
    forget_exact_path=False,
    phases_stop=False,
    vpars_stop=False,
    axis=2,
    ODE_solver="boost",
    DP_hmin=0.0,
):
    r"""
    Follow particles in a perturbed field of class :class:`ShearAlfvenWave`.
    This is modeled after
    :func:`trace_particles`.


    In the case of ``mode='gc_vac'`` we solve the guiding center equations under
    the vacuum assumption, i.e :math:`G =` const. and :math:`I = 0`:

    .. math::

        \dot s = (\alpha_{,\theta} B v_{||} - Phi_{,\theta})/\psi_0
        -|B|_{,\theta} m(v_{||}^2/|B| + \mu)/(q \psi_0)

        \dot \theta = \Phi_{,\psi}/\psi_0 + |B|_{,s} m(v_{||}^2/|B| + \mu)/(q \psi_0)
        + \iota v_{||} |B|/G

        \dot \zeta = v_{||}|B|/G

        \dot v_{||} = -(\iota |B|_{,\theta} + |B|_{,\zeta})\mu |B|/G,

    where :math:`q` is the charge, :math:`m` is the mass, and
    :math:`v_\perp^2 = 2\mu|B|`.

    Note that the current implementation has no perturbed guiding-center RHS
    that retains a general :math:`K(s,\theta,\zeta)`. For perturbed tracing,
    ``mode='gc'`` and ``mode='gc_noK'`` both evaluate the :math:`K=0`
    equations below; a full-:math:`K` equilibrium is silently treated as
    :math:`K=0` whenever a shear Alfvén wave perturbation is present. In the
    case of ``mode='gc'`` we solve the guiding center equations with
    :math:`K=0`:

    .. math::

        \dot s = \Big(-G \Phi_{,\theta}q + I\Phi_{,\zeta}q
        + |B| qv_{||}(\alpha_{,\theta}G-\alpha_{,\zeta}I)
        + (-|B|_{,\theta}G + |B|_{,\zeta}I)
        (mv_{||}^2/|B| + m\mu)\Big)/(D \psi_0)

        \dot \theta = \Big(G q \Phi_{,\psi}
        + |B| q v_{||} (-\alpha_{,\psi} G - \alpha G'(\psi) + \iota)
        - G'(\psi) m v_{||}^2 + |B|_{,\psi} G (mv_{||}^2/|B| + m\mu)\Big)/D

        \dot \zeta = \Big(-I (|B|_{,\psi} m \mu + \Phi_{,\psi} q)
        + |B| q v_{||} (1 + \alpha_{,\psi} I + \alpha I'(\psi))
        + (m v_{||}^2/|B|) (|B| I'(\psi) - |B|_{,\psi} I)\Big)/D

        \dot v_{||} = \Big((|B|q/m) \big(-m \mu
        (|B|_{,\zeta}(1 + \alpha_{,\psi} I + \alpha I'(\psi))
        + |B|_{,\psi} (\alpha_{,\theta} G - \alpha_{,\zeta} I)
        + |B|_{,\theta} (\iota - \alpha G'(\psi) - \alpha_{,\psi} G))
        - q \big(\dot{\alpha} (G + I (\iota - \alpha G'(\psi)) + \alpha G I'(\psi))
        + (\alpha_{,\theta} G - \alpha_{,\zeta} I) \Phi_{,\psi}
        + (\iota - \alpha G'(\psi) - \alpha_{,\psi} G) \Phi_{,\theta}
        + (1 + \alpha I'(\psi) + \alpha_{,\psi} I) \Phi_{,\zeta}\big) \big)
        + (q v_{||}/|B|) \big((|B|_{,\theta} G - |B|_{,\zeta} I) \Phi_{,\psi}
        + |B|_{,\psi} (I \Phi_{,\zeta} - G \Phi_{,\theta})\big)
        + v_{||} \big(m \mu (|B|_{,\theta} G'(\psi) - |B|_{,\zeta} I'(\psi))
        + q (\dot \alpha (G'(\psi) I - G I'(\psi))
        + G'(\psi) \Phi_{,\theta} - I'(\psi)\Phi_{,\zeta})\big)\Big)/D

        D = q (G + I(-\alpha G'(\psi) + \iota) + \alpha G I'(\psi))
        + (m v_{||}/|B|) (-G'(\psi)I + G I'(\psi))

    where primes indicate differentiation wrt :math:`\psi`.

    Args:
        perturbed_field: The :class:`ShearAlfvenWave` instance
        stz_inits: A ``(nparticles, 3)`` array with the initial positions of
            the particles in Boozer coordinates :math:`(s,\theta,\zeta)`.
        parallel_speeds: A ``(nparticles, )`` array containing the speed in
            direction of the B field for each particle.
        mus: A ``(nparticles, )`` array containing the magnetic moment for
            each particle, vperp^2/(2*B). Note that unlike the unperturbed
            tracing, mu must be provided independently from the parallel speed
            since energy is not conserved.
        tmax: integration time
        mass: particle mass in kg, defaults to the mass of an alpha particle
        charge: charge in Coulomb, defaults to the charge of an alpha particle
        Ekin: kinetic energy in Joule, defaults to 3.52MeV. Note that for
            perturbed tracing, this is simply used to determine the
            maximum timestep, dtmax = (G0/B0)*0.5*pi/vtotal, where G0 and B0
            are evaluated at the first initial condition
            and vtotal = sqrt(2*Ekin/mass). If Ekin is None, then dtmax is
            computed using data from the first initial condition with
            vtotal = sqrt(vpar^2 + 2*mu*B0).
        tol: tolerance for the adaptive ode solver
        abstol: absolute tolerance for adaptive ode solver
        reltol: relative tolerance for adaptive ode solver
        comm: MPI communicator to parallelize over
        phases: list of angles in [0, 2pi] for which intersection with the plane
            corresponding to that phase should be computed. Should only be
            used if axis = 0.
        n_zetas: list of toroidal mode numbers for stopping criterion
        m_thetas: list of poloidal mode numbers for stopping criterion
        omegas: list of frequencies defining a stopping criterion such that
              n_zetas*zeta + m_thetas*theta - omegas*t = phases. Must have the
              same length as phases.
              If provided, the solver will stop when the particle hits the
              plane defined by n_zetas, m_thetas, and omegas.
        vpars: list of parallel velocities defining a stopping criterion such
              that the solver will stop when the particle hits these values.
        stopping_criteria: list of stopping criteria, mostly used in
            combination with the ``LevelsetStoppingCriterion``
            accessed via :obj:`firm3d.field.tracing.SurfaceClassifier`.
        dt_save: Time interval for saving the results. Only use if
            forget_exact_path = False.
        mode: how to trace the particles. Options are
            `gc`: general guiding center equations.
            `gc_vac`: simplified guiding center equations for the case
            :math:`G` = const.,
            :math:`I = 0`, and :math:`K = 0`.
            `gc_noK`: simplified guiding center equations for the case :math:`K = 0`.
            By default, this is determined from field.field_type
        forget_exact_path: return only the first and last position of each
            particle for the ``res_tys``. To be used when only res_hits is
            of interest or one wants to reduce memory usage.
        phases_stop: whether to stop if hit provided phase planes.
        vpars_stop: whether to stop if hit provided vpar planes
        axis: Defines handling of coordinate singularity. If 0, tracing is
            performed in Boozer coordinates (s,theta,zeta). If 1, tracing is
            performed in coordinates (sqrt(s)*cos(theta), sqrt(s)*sin(theta),
            zeta). If 2, tracing is performed in coordinates
            (s*cos(theta),s*sin(theta),zeta). Option 2 is recommended.
        ODE_solver: Which ODE solver to use, can be "boost" or "dormand prince".
            Defaults to "boost".
        DP_hmin: Minimal timestep, in seconds, as for
            :func:`trace_particles_boozer`.
    Returns: 2 element tuple containing
        - ``res_tys``:
            A list of numpy arrays (one for each particle) describing the
            solution over time. The numpy array is of shape (ntimesteps, 5).
            Each row contains the time and the state, `[t, s, theta, zeta, v_par]`.

        - ``res_hits``:
            A list of numpy arrays (one for each particle) containing
            information on each time the particle hits one of the phase planes or
            one of the stopping criteria. Each row or the array contains
            `[time] + [idx] + state`, where `idx` tells us which of the hit
            planes or stopping criteria was hit.
            If `idx>=0` and `idx<len(phases)`, then the `phases[idx]` plane was
            hit. If `len(vpars)+len(phases)>idx>=len(phases)`, then the
            `vpars[idx-len(phases)]` value was hit.
            If `idx<0`, then `stopping_criteria[int(-idx)-1]` was hit. The
            state vector is `[s, theta, zeta, v_par, t]`.
    """
    backend = get_gpu_backend()
    is_catapult_perturbed = backend.is_catapult_perturbed_field(perturbed_field)
    if is_catapult_perturbed or is_gpu():

        def _validate_perturbed():
            require_cuda_available()
            if _has_gpu_event_options(
                phases, n_zetas, m_thetas, omegas, vpars, phases_stop, vpars_stop
            ):
                raise NotImplementedError(
                    "GPU tracing does not support phase-plane or vpar hit detection "
                    "(phases/vpars)."
                )
            if not forget_exact_path:
                raise NotImplementedError(
                    "GPU perturbed tracing requires forget_exact_path=True because "
                    "the CUDA kernel cannot save chunked wave-phase trajectories."
                )
            if dt_max is not None:
                raise NotImplementedError(
                    "GPU perturbed tracing does not support custom dt_max."
                )
            if DP_hmin != 0.0:
                raise NotImplementedError(
                    "GPU tracing does not support non-zero DP_hmin."
                )
            _validate_gpu_stopping_criteria(stopping_criteria)
            _validate_gpu_ode_solver(ODE_solver)
            _validate_gpu_axis(axis)
            gtol = _validate_gpu_tol(tol, abstol, reltol)
            if dt_save <= 0:
                raise ValueError("dt_save must be positive.")
            stz_a, vpar_a, npart = _validate_gpu_particle_arrays(
                stz_inits, parallel_speeds
            )
            mus_a = np.asarray(mus, dtype=np.float64)
            if mus_a.ndim != 1 or mus_a.shape != (npart,):
                raise ValueError(
                    f"mus must have shape ({npart},), got {mus_a.shape}"
                )
            if mus_a.size > 0 and (
                not np.all(np.isfinite(mus_a)) or np.any(mus_a < 0.0)
            ):
                raise ValueError("mus must contain finite non-negative values.")
            tmax_a = _validate_gpu_tmax(tmax, npart)
            ekin_s = (
                _validate_gpu_scalar_ekin(Ekin, npart) if Ekin is not None else None
            )
            resolved_mode = _resolve_gpu_mode(
                perturbed_field, mode, is_catapult=is_catapult_perturbed
            )
            return stz_a, vpar_a, npart, mus_a, tmax_a, ekin_s, resolved_mode, gtol

        (
            stz_arr,
            vpar_arr,
            nparticles,
            mus_arr,
            tmax_arr,
            ekin_scalar,
            resolved_mode,
            gpu_tol,
        ) = _mpi_checked(
            comm,
            _validate_perturbed,
            label="GPU perturbed validation",
            check_equal=lambda r: r[2],
        )

        def _build_perturbed():
            cf = get_catapult_perturbed_field(
                perturbed_field, mode=resolved_mode, comm=comm
            )
            ekin_out = ekin_scalar
            if nparticles > 0 and ekin_out is None:
                # Normalize by global particle 0 before MPI sharding so every
                # rank uses the same speed (as the CPU tracer does). Serialize
                # B0.set_points against concurrent table builds on the same B0.
                with backend.field_eval_lock(cf.B0):
                    cf.B0.set_points(stz_arr[:1])
                    B0 = cf.B0.modB()[0, 0]
                v2 = vpar_arr[0] ** 2 + 2 * mus_arr[0] * B0
                if not np.isfinite(v2) or v2 <= 0:
                    raise ValueError(
                        "could not derive a speed from the first particle's vpar, "
                        f"mu and |B| = {B0}; pass Ekin"
                    )
                ekin_out = 0.5 * mass * float(v2)
            return cf, ekin_out

        cfield, ekin_scalar = _mpi_checked(
            comm, _build_perturbed, label="GPU perturbed field setup"
        )
        if nparticles == 0:
            return [], []

        def _launch_perturbed_slice(first, last):
            stz_s = stz_arr[first:last]
            vpar_s = vpar_arr[first:last]
            mus_s = mus_arr[first:last]
            tmax_s = tmax_arr[first:last]
            return _run_active_gpu_slice(
                tmax_s,
                lambda mask: _append_perturbed_time_column(
                    *backend.trace_particles_boozer_perturbed_gpu(
                        cfield,
                        stz_s[mask],
                        vpar_s[mask],
                        mus_s[mask],
                        tmax=tmax_s[mask],
                        mass=mass,
                        charge=charge,
                        Ekin=ekin_scalar,
                        tol=gpu_tol,
                        forget_exact_path=forget_exact_path,
                    )
                ),
                lambda j: np.array(
                    [[0.0, stz_s[j, 0], stz_s[j, 1], stz_s[j, 2], vpar_s[j], 0.0]] * 2,
                    dtype=np.float64,
                ),
            )

        return _mpi_gpu_dispatch(
            comm,
            nparticles,
            _launch_perturbed_slice,
            label="GPU perturbed tracing",
        )

    if stopping_criteria is None:
        stopping_criteria = []
    phases = [float(p) for p in (phases or [])]
    vpars = [float(x) for x in (vpars or [])]
    n_zetas = [float(x) for x in (n_zetas or [])]
    m_thetas = [float(x) for x in (m_thetas or [])]
    omegas = [float(x) for x in (omegas or [])]
    if reltol is None:
        reltol = tol
    if abstol is None:
        abstol = tol
    if dt_save <= 0:
        raise ValueError("dt_save must be positive.")

    nparticles = stz_inits.shape[0]
    assert stz_inits.shape[0] == len(parallel_speeds)
    assert len(mus) == len(parallel_speeds)

    speed_par = parallel_speeds
    m = mass
    if Ekin is None:
        perturbed_field.set_points(
            np.asarray([[stz_inits[0, 0]], [stz_inits[0, 1]], [stz_inits[0, 2]], [0]]).T
        )
        B0 = perturbed_field.B0.modB()[0, 0]
        speed_total = float(np.sqrt(speed_par[0] ** 2 + 2 * mus[0] * B0))
    else:
        speed_total = float(np.sqrt(2 * Ekin / m))

    if mode is not None:
        mode = mode.lower()
        assert mode in ["gc", "gc_vac", "gc_nok"]
        if "gc_" + perturbed_field.B0.field_type != mode:
            warn(
                f"Prescribed mode is inconsistent with field_type. "
                f"Proceeding with mode={mode}.",
                RuntimeWarning,
                stacklevel=2,
            )
    else:
        mode = "gc_" + perturbed_field.B0.field_type

    res_tys = []
    res_hits = []
    first, last = parallel_loop_bounds(comm, nparticles)
    for i in range(first, last):
        res_ty, res_hit = sopp.particle_guiding_center_boozer_perturbed_tracing(
            perturbed_field,
            stz_inits[i, :].tolist(),
            float(m),
            float(charge),
            float(speed_total),
            float(speed_par[i]),
            float(mus[i]),
            float(tmax),
            float(abstol),
            float(reltol),
            vacuum=(mode == "gc_vac"),
            noK=(mode == "gc_nok"),
            phases=phases,
            n_zetas=n_zetas,
            m_thetas=m_thetas,
            omegas=omegas,
            vpars=vpars,
            stopping_criteria=stopping_criteria,
            dt_save=dt_save,
            phases_stop=phases_stop,
            vpars_stop=vpars_stop,
            forget_exact_path=forget_exact_path,
            axis=axis,
            ODE_solver=ODE_solver,
            DP_hmin=DP_hmin,
        )
        if not forget_exact_path:
            res_tys.append(np.asarray(res_ty))
        else:
            res_tys.append(np.asarray([res_ty[0], res_ty[-1]]))
        res_hits.append(np.asarray(res_hit))
    if comm is not None:
        res_tys = [i for o in comm.allgather(res_tys) for i in o]
        res_hits = [i for o in comm.allgather(res_hits) for i in o]

    return res_tys, res_hits


def trace_particles_boozer(
    field: BoozerMagneticField,
    stz_inits: RealArray,
    parallel_speeds: RealArray,
    tmax=1e-4,
    mass=ALPHA_PARTICLE_MASS,
    charge=ALPHA_PARTICLE_CHARGE,
    Ekin=FUSION_ALPHA_PARTICLE_ENERGY,
    tol=1e-9,
    abstol=None,
    reltol=None,
    comm=None,
    phases=None,
    n_zetas=None,
    m_thetas=None,
    omegas=None,
    vpars=None,
    stopping_criteria=None,
    dt_save=1e-6,
    mode=None,
    forget_exact_path=False,
    phases_stop=False,
    vpars_stop=False,
    axis=None,
    dt=None,
    ODE_solver="boost",
    roottol=None,
    predictor_step=None,
    DP_hmin=0.0,
):
    r"""
    Follow particles in a :class:`BoozerMagneticField`.


    In the case of ``mod='gc_vac'`` we solve the guiding center equations under
    the vacuum assumption, i.e :math:`G =` const. and :math:`I = 0`:

    .. math::

        \dot s = -|B|_{,\theta} m(v_{||}^2/|B| + \mu)/(q \psi_0)

        \dot \theta = |B|_{,s} m(v_{||}^2/|B| + \mu)/(q \psi_0) + \iota v_{||} |B|/G

        \dot \zeta = v_{||}|B|/G

        \dot v_{||} = -(\iota |B|_{,\theta} + |B|_{,\zeta})\mu |B|/G,

    where :math:`q` is the charge, :math:`m` is the mass, and
    :math:`v_\perp^2 = 2\mu|B|`.

    In the case of ``mode='gc'`` we solve the general guiding center equations
    for an MHD equilibrium:

    .. math::

        \dot s = (I |B|_{,\zeta} - G |B|_{,\theta})m(v_{||}^2/|B| + \mu)
        /(\iota D \psi_0)

        \dot \theta = ((G |B|_{,\psi} - K |B|_{,\zeta}) m(v_{||}^2/|B| + \mu)
        - C v_{||} |B|)/(\iota D)

        \dot \zeta = (F v_{||} |B| - (|B|_{,\psi} I - |B|_{,\theta} K)
        m(\rho_{||}^2 |B| + \mu) )/(\iota D)

        \dot v_{||} = (C|B|_{,\theta} - F|B|_{,\zeta})\mu |B|/(\iota D)

        C = - m v_{||} K_{,\zeta}/|B|  - q \iota + m v_{||}G'/|B|

        F = - m v_{||} K_{,\theta}/|B| + q + m v_{||}I'/|B|

        D = (F G - C I))/\iota

    where primes indicate differentiation wrt :math:`\psi`. In the case
    ``mod='gc_noK'``, the above equations are used with :math:`K=0`.

    Args:
        field: The :class:`BoozerMagneticField` instance
        stz_inits: A ``(nparticles, 3)`` array with the initial positions of
            the particles in Boozer coordinates :math:`(s,\theta,\zeta)`.
        parallel_speeds: A ``(nparticles, )`` array containing the speed in
                         direction of the B field for each particle.
        tmax: integration time
        mass: particle mass in kg, defaults to the mass of an alpha particle
        charge: charge in Coulomb, defaults to the charge of an alpha particle
        Ekin: kinetic energy in Joule, defaults to 3.52MeV. Either a scalar
            (same energy for all particles), or``(nparticles, )`` array.
        tol: default tolerance for ode solver when solver-specific tolerances
            are not set
        reltol: relative tolerance for adaptive ode solver (defaults to `tol`).
            Not used with "symplectic" ODE_solver.
        abstol: absolute tolerance for adaptive ode solver (defaults to `tol`).
            Not used with "symplectic" ODE_solver.
        comm: MPI communicator to parallelize over
        phases: list of angles in [0, 2pi] for which intersection with the plane
            corresponding to that phase should be computed. Should only be
            used if axis = 0.
        n_zetas: list of toroidal mode numbers for stopping criterion
        m_thetas: list of poloidal mode numbers for stopping criterion
        omegas: list of frequencies defining a stopping criterion such that
              n_zetas*zeta + m_thetas*theta - omegas*t = phases. Must have the
              same length as phases.
              If provided, the solver will stop when the particle hits the
              plane defined by n_zetas, m_thetas, and omegas.
        vpars: list of parallel velocities defining a stopping criterion such
              that the solver will stop when the particle hits these values.
        stopping_criteria: list of stopping criteria, mostly used in
                           combination with the ``LevelsetStoppingCriterion``
                           accessed via :obj:`firm3d.field.tracing.SurfaceClassifier`.
                           With GPU ``ODE_solver="symplectic"``, only
                           ``MinToroidalFluxStoppingCriterion`` and
                           ``MaxToroidalFluxStoppingCriterion`` are supported,
                           and particles always stop at the radial table domain
                           bounds ``s = 0.0`` and ``s = 1.0`` even when no
                           matching criterion is supplied (emitting a
                           ``RuntimeWarning`` and omitting the unmapped wall hit
                           from ``res_hits``; CPU symplectic has no implicit
                           radial walls).
        dt_save: Time interval for saving the results. Only use if
            forget_exact_path = False.
        mode: how to trace the particles. options are
            `gc`: general guiding center equations,
            `gc_vac`: simplified guiding center equations for the case
                :math:`G` = const., :math:`I = 0`, and :math:`K = 0`.
            `gc_noK`: simplified guiding center equations for the case :math:`K = 0`.
            By default, this is determined from field.field_type.
        forget_exact_path: return only the first and last position of each
                           particle for the ``res_tys``. To be used when only
                           res_hits is of interest or one wants to reduce memory usage.
        phases_stop: whether to stop if hit provided phase planes.
        vpars_stop: whether to stop if hit provided vpar planes
        axis: Defines handling of coordinate singularity. If 0, tracing is
            performed in Boozer coordinates (s,theta,zeta). Not used with "symplectic"
            ODE_solver. If 1, tracing is performed in coordinates
            (sqrt(s)*cos(theta), sqrt(s)*sin(theta), zeta). If 2, tracing is
            performed in coordinates (s*cos(theta),s*sin(theta),zeta).
            Option 2 (default) is recommended.
        dt: time step for the symplectic solver. Only used if `ODE_solver` is
            "symplectic".
        ODE_solver: Choice of ODE_solver: "boost", "dormand_prince" or "symplectic"
        roottol: root solver tolerance for the symplectic solver. Only used if
            `ODE_solver` is "symplectic". If None, defaults to `tol`.
        predictor_step: provide better initial guess for the next time step
            using predictor steps. Defaults to True if `ODE_solver` is "symplectic".
        DP_hmin: Minimal timestep, in seconds, to enforce during numerical
            integration with adaptive timestep. If the adaptive time step gets
            below DP_hmin, the stepper completes the step with DP_hmin anyway.
            It must not exceed the maximum step, a quarter of a toroidal
            transit. Default is 0.0. Only used if `ODE_solver` is
            "dormand_prince".
    Returns: 2 element tuple containing
        - ``res_tys``:
            A list of numpy arrays (one for each particle) describing the
            solution over time. The numpy array is of shape (ntimesteps, 5).
            Each row contains the time and the state, `[t, s, theta, zeta, v_par]`.

        - ``res_hits``:
            A list of numpy arrays (one for each particle) containing
            information on each time the particle hits one of the phase planes or
            one of the stopping criteria. Each row or the array contains
            `[time] + [idx] + state`, where `idx` tells us which of the hit
            planes or stopping criteria was hit.
            If `idx>=0` and `idx<len(phases)`, then the `phases[idx]` plane was hit.
            If `len(vpars)+len(phases)>idx>=len(phases)`, then the
            `vpars[idx-len(phases)]` value was hit.
            If `idx<0`, then `stopping_criteria[int(-idx)-1]` was hit.
            The state vector is `[s, theta, zeta, v_par]`.
    """
    backend = get_gpu_backend()
    is_catapult_boozer = backend.is_catapult_boozer_field(field)
    if is_catapult_boozer or is_gpu():

        symplectic = ODE_solver == "symplectic"

        def _validate_boozer():
            if isinstance(field, (ShearAlfvenWave, sopp.ShearAlfvenWave)):
                raise TypeError(
                    "trace_particles_boozer traces equilibrium fields; use "
                    "trace_particles_boozer_perturbed for a field with shear "
                    "Alfven waves"
                )
            require_cuda_available()
            if not symplectic:
                if _has_gpu_event_options(
                    phases,
                    n_zetas,
                    m_thetas,
                    omegas,
                    vpars,
                    phases_stop,
                    vpars_stop,
                ):
                    raise NotImplementedError(
                        "GPU tracing does not support phase-plane or vpar hit "
                        "detection (phases/vpars)."
                    )
                _validate_gpu_stopping_criteria(stopping_criteria)
                _validate_gpu_ode_solver(ODE_solver)
                if (
                    dt is not None
                    or roottol is not None
                    or predictor_step is not None
                ):
                    raise NotImplementedError(
                        "GPU tracing does not support symplectic solver parameters "
                        "(dt, roottol, predictor_step)."
                    )
                if DP_hmin != 0.0:
                    raise NotImplementedError(
                        "GPU tracing does not support non-zero DP_hmin."
                    )
                _validate_gpu_axis(axis)
                gtol = _validate_gpu_tol(tol, abstol, reltol)
                if dt_save <= 0:
                    raise ValueError("dt_save must be positive.")
                stz_a, vpar_a, npart = _validate_gpu_particle_arrays(
                    stz_inits, parallel_speeds
                )
                tmax_a = _validate_gpu_tmax(
                    tmax, npart, require_uniform=not forget_exact_path
                )
                ekin_s = _validate_gpu_scalar_ekin(Ekin, npart)
                resolved_mode = _resolve_gpu_mode(
                    field, mode, is_catapult=is_catapult_boozer
                )
                if npart > 0:
                    _validate_parallel_speeds(
                        vpar_a, float(np.sqrt(2.0 * ekin_s / mass))
                    )
                return {
                    "stz": stz_a,
                    "vpar": vpar_a,
                    "nparticles": npart,
                    "tmax": tmax_a,
                    "ekin": ekin_s,
                    "mode": resolved_mode,
                    "tol": gtol,
                    "symplectic": False,
                }

            _validate_gpu_ode_solver(
                ODE_solver, allowed=("boost", "dormand_prince", "symplectic")
            )
            if device_config()["precision"] != "double":
                raise ValueError(
                    "GPU symplectic tracing requires precision='double'."
                )
            if abstol is not None or reltol is not None:
                warn(
                    "Symplectic solver does not use absolute or relative "
                    "tolerance. Use dt and roottol to control timestep.",
                    RuntimeWarning,
                    stacklevel=3,
                )
            if axis is not None and axis != 0:
                warn(
                    "Symplectic solver must be run with axis = 0.",
                    RuntimeWarning,
                    stacklevel=3,
                )
            if DP_hmin != 0.0:
                raise NotImplementedError(
                    "GPU tracing does not support non-zero DP_hmin."
                )
            tol_val = _symplectic_finite_float("tol", tol, positive=True)
            mass_val = _symplectic_finite_float("mass", mass, positive=True)
            charge_val = _symplectic_finite_float("charge", charge, nonzero=True)
            dt_val = (
                1e-7
                if dt is None
                else _symplectic_finite_float("dt", dt, positive=True)
            )
            roottol_val = (
                tol_val
                if roottol is None
                else _symplectic_finite_float("roottol", roottol, positive=True)
            )
            forget_val = _symplectic_bool("forget_exact_path", forget_exact_path)
            if predictor_step is None:
                predictor_val = True
            else:
                predictor_val = _symplectic_bool("predictor_step", predictor_step)
            dt_save_val = _symplectic_finite_float(
                "dt_save", dt_save, positive=True
            )
            s_min, s_max, min_index, max_index, criteria_bounds = (
                _parse_symplectic_stopping_criteria(stopping_criteria)
            )
            (
                phase_values,
                n_zeta_values,
                m_theta_values,
                omega_values,
                vpar_values,
                phases_stop_val,
                vpars_stop_val,
            ) = _validate_symplectic_events(
                phases,
                n_zetas,
                m_thetas,
                omegas,
                vpars,
                phases_stop,
                vpars_stop,
            )
            stz_a, vpar_a, npart = _validate_gpu_particle_arrays(
                stz_inits, parallel_speeds
            )
            tmax_a = _validate_symplectic_tmax(tmax, npart)
            ekin_s = _validate_symplectic_ekin(Ekin, npart)
            vtotal = float(np.sqrt(2.0 * ekin_s / mass_val))
            if not np.isfinite(vtotal) or vtotal <= 0.0:
                raise ValueError("Ekin and mass must give a finite positive vtotal")
            if npart > 0:
                _validate_parallel_speeds(vpar_a, vtotal)
            has_events = bool(phase_values or vpar_values)
            has_wall = min_index is not None or max_index is not None
            if not (has_events or has_wall):
                max_hits = 0
            elif (
                (phases_stop_val and phase_values and not vpar_values)
                or (vpars_stop_val and vpar_values and not phase_values)
            ):
                # Only one crossing family is active and it stops on first hit,
                # so at most one crossing or wall hit can occur.
                max_hits = 1
            elif has_events:
                # Start compact; trace_particles_boozer_symplectic_gpu retries
                # overflowing particles 4x with stop_on_max_hits=False.
                max_hits = 64
            else:
                max_hits = 1
            resolved_mode = _resolve_gpu_mode(
                field, mode, is_catapult=is_catapult_boozer
            )
            # CPU SymplField always reads G, dGds, I, dIds regardless of
            # mode="gc_vac"; use the 12-column no-K table on non-vacuum fields.
            if (
                not is_catapult_boozer
                and resolved_mode == "gc_vac"
                and getattr(field, "field_type", "vac") != "vac"
            ):
                resolved_mode = "gc_nok"
            return {
                "stz": stz_a,
                "vpar": vpar_a,
                "nparticles": npart,
                "tmax": tmax_a,
                "ekin": ekin_s,
                "vtotal": vtotal,
                "mass": mass_val,
                "charge": charge_val,
                "mode": resolved_mode,
                "tol": tol_val,
                "symplectic": True,
                "dt": dt_val,
                "roottol": roottol_val,
                "forget_exact_path": forget_val,
                "predictor_step": predictor_val,
                "dt_save": dt_save_val,
                "s_min": s_min,
                "s_max": s_max,
                "min_index": min_index,
                "max_index": max_index,
                "criteria_bounds": criteria_bounds,
                "phases": phase_values,
                "n_zetas": n_zeta_values,
                "m_thetas": m_theta_values,
                "omegas": omega_values,
                "vpars": vpar_values,
                "phases_stop": phases_stop_val,
                "vpars_stop": vpars_stop_val,
                "max_hits": max_hits,
            }

        options = _mpi_checked(
            comm,
            _validate_boozer,
            label="GPU Boozer validation",
            check_equal=lambda r: (r["nparticles"], r["symplectic"], r["mode"]),
        )
        stz_arr = options["stz"]
        vpar_arr = options["vpar"]
        nparticles = options["nparticles"]
        tmax_arr = options["tmax"]
        ekin_scalar = options["ekin"]
        resolved_mode = options["mode"]
        gpu_tol = options["tol"]
        cfield = _mpi_checked(
            comm,
            lambda: get_catapult_boozer_field(
                field,
                mode=resolved_mode,
                precision="double" if symplectic else None,
                comm=comm if symplectic else None,
            ),
            label="GPU Boozer field setup",
        )
        if symplectic:
            def _validate_sympl_field():
                if cfield.dtype != np.float64:
                    raise ValueError(
                        "GPU symplectic tracing requires precision='double'."
                    )
                if cfield.vacuum and getattr(cfield, "field_type", "vac") != "vac":
                    raise ValueError(
                        "GPU symplectic tracing on a non-vacuum equilibrium "
                        "requires a 12-column non-vacuum CatapultBoozerField "
                        "(omit mode='gc_vac')."
                    )
                psi0 = _symplectic_finite_float(
                    "psi0", cfield.psi0, nonzero=True
                )
                flux_charge = psi0 * options["charge"]
                if flux_charge == 0.0 or not np.isfinite(1.0 / flux_charge):
                    raise ValueError(
                        "psi0 and charge must be non-zero with a finite "
                        "reciprocal product"
                    )

            _mpi_checked(
                comm,
                _validate_sympl_field,
                label="GPU symplectic field validation",
            )
            _warm_symplectic_psip_cells(
                cfield, comm, "GPU symplectic radial setup"
            )
        if nparticles == 0:
            return [], []

        def _launch_boozer_slice(first, last):
            stz_s = stz_arr[first:last]
            vpar_s = vpar_arr[first:last]
            tmax_s = tmax_arr[first:last]
            if not symplectic:
                return _run_active_gpu_slice(
                    tmax_s,
                    lambda mask: backend.trace_particles_boozer_gpu(
                        cfield,
                        stz_s[mask],
                        vpar_s[mask],
                        tmax=(
                            tmax_s[mask]
                            if forget_exact_path
                            else float(tmax_s[0])
                        ),
                        mass=mass,
                        charge=charge,
                        Ekin=ekin_scalar,
                        tol=gpu_tol,
                        dt_save=dt_save,
                        forget_exact_path=forget_exact_path,
                    ),
                    lambda j: np.array(
                        [[0.0, stz_s[j, 0], stz_s[j, 1], stz_s[j, 2], vpar_s[j]]]
                        * (2 if forget_exact_path else 1),
                        dtype=np.float64,
                    ),
                )

            def _launch_symplectic(mask):
                tys, hits, status = backend.trace_particles_boozer_symplectic_gpu(
                    cfield,
                    stz_s[mask],
                    vpar_s[mask],
                    tmax=tmax_s[mask],
                    mass=options["mass"],
                    charge=options["charge"],
                    Ekin=ekin_scalar,
                    dt=options["dt"],
                    roottol=options["roottol"],
                    dt_save=options["dt_save"],
                    forget_exact_path=options["forget_exact_path"],
                    predictor_step=options["predictor_step"],
                    phases=options["phases"],
                    n_zetas=options["n_zetas"],
                    m_thetas=options["m_thetas"],
                    omegas=options["omegas"],
                    vpars=options["vpars"],
                    max_hits=options["max_hits"],
                    s_min=options["s_min"],
                    s_max=options["s_max"],
                    phases_stop=options["phases_stop"],
                    vpars_stop=options["vpars_stop"],
                    return_status=True,
                    stop_on_max_hits=False,
                )
                return tys, _remap_symplectic_hits(
                    hits,
                    options["min_index"],
                    options["max_index"],
                    options["criteria_bounds"],
                    stop_status=status,
                    warn_stacklevel=7,
                )

            vtotal_s = options["vtotal"]
            return _run_active_gpu_slice(
                tmax_s,
                _launch_symplectic,
                lambda j: np.array(
                    [
                        [
                            0.0,
                            stz_s[j, 0],
                            stz_s[j, 1],
                            stz_s[j, 2],
                            float(np.clip(vpar_s[j], -vtotal_s, vtotal_s)),
                        ]
                    ]
                    * (2 if options["forget_exact_path"] else 1),
                    dtype=np.float64,
                ),
                empty_hit_shape=(0, 6),
            )

        dispatch = (
            _mpi_gpu_dispatch_symplectic
            if symplectic
            else _mpi_gpu_dispatch
        )
        return dispatch(
            comm,
            nparticles,
            _launch_boozer_slice,
            label="GPU Boozer tracing",
        )

    if isinstance(field, (ShearAlfvenWave, sopp.ShearAlfvenWave)):
        raise TypeError(
            "trace_particles_boozer traces equilibrium fields; use "
            "trace_particles_boozer_perturbed for a field with shear Alfven waves"
        )

    if stopping_criteria is None:
        stopping_criteria = []
    if vpars is None:
        vpars = []
    if phases is None:
        phases = []
    if n_zetas is None:
        n_zetas = []
    if m_thetas is None:
        m_thetas = []
    if omegas is None:
        omegas = []

    if vpars_stop and (not len(vpars)):
        raise ValueError("No vpars provided for the vpar stopping criterion")

    if ODE_solver == "symplectic":
        if abstol is not None or reltol is not None:
            warn(
                "Symplectic solver does not use absolute or relative tolerance. "
                "Use dt and roottol to control timestep.",
                RuntimeWarning,
                stacklevel=2,
            )
        if axis is not None and axis != 0:
            warn(
                "Symplectic solver must be run with axis = 0.",
                RuntimeWarning,
                stacklevel=2,
            )
            axis = 0
    else:
        if dt is not None or roottol is not None or predictor_step is not None:
            warn(
                "RK45 solver does not use dt, roottol, or predictor_step. "
                "Use abstol and reltol to control the timestep.",
                RuntimeWarning,
                stacklevel=2,
            )
    # Set default values for parameters
    if axis is None:
        axis = 2
    if reltol is None:
        reltol = tol
    if abstol is None:
        abstol = tol
    if roottol is None:
        roottol = tol
    if dt is None:
        dt = 1e-7
    if predictor_step is None:
        predictor_step = True

    if dt_save <= 0:
        raise ValueError("dt_save must be positive.")

    nparticles = stz_inits.shape[0]
    assert stz_inits.shape[0] == len(parallel_speeds)
    speed_par = parallel_speeds
    m = mass
    assert np.isscalar(Ekin) or (len(Ekin) == len(parallel_speeds))
    if np.isscalar(Ekin):
        Ekin = Ekin * np.ones((len(parallel_speeds),))
    # Ekin = 0.5 * m * v^2 <=> v = sqrt(2*Ekin/m)
    speed_total = np.sqrt(2 * Ekin / m)
    _validate_parallel_speeds(speed_par, speed_total)

    if mode is not None:
        mode = mode.lower()
        assert mode in ["gc", "gc_vac", "gc_nok"]
        if "gc_" + field.field_type != mode:
            warn(
                f"Prescribed mode is inconsistent with field_type. "
                f"Proceeding with mode={mode}.",
                RuntimeWarning,
                stacklevel=2,
            )
    else:
        mode = "gc_" + field.field_type

    res_tys = []
    res_hits = []
    first, last = parallel_loop_bounds(comm, nparticles)
    for i in range(first, last):
        # Convert to Python scalars to ensure compatibility with C++ bindings
        vtotal = np.asarray(speed_total[i]).item()
        vpar = np.asarray(speed_par[i]).item()
        res_ty, res_hit = sopp.particle_guiding_center_boozer_tracing(
            field,
            stz_inits[i, :],
            m,
            charge,
            vtotal,
            vpar,
            tmax,
            vacuum=(mode == "gc_vac"),
            noK=(mode == "gc_nok"),
            phases=phases,
            n_zetas=n_zetas,
            m_thetas=m_thetas,
            omegas=omegas,
            vpars=vpars,
            stopping_criteria=stopping_criteria,
            dt_save=dt_save,
            forget_exact_path=forget_exact_path,
            phases_stop=phases_stop,
            vpars_stop=vpars_stop,
            axis=axis,
            abstol=abstol,
            reltol=reltol,
            ODE_solver=ODE_solver,
            predictor_step=predictor_step,
            roottol=roottol,
            dt=dt,
            DP_hmin=DP_hmin,
        )
        if not forget_exact_path:
            res_tys.append(np.asarray(res_ty))
        else:
            res_tys.append(np.asarray([res_ty[0], res_ty[-1]]))
        res_hits.append(np.asarray(res_hit))
    if comm is not None:
        res_tys = [i for o in comm.allgather(res_tys) for i in o]
        res_hits = [i for o in comm.allgather(res_hits) for i in o]
    return res_tys, res_hits


class MinToroidalFluxStoppingCriterion(sopp.MinToroidalFluxStoppingCriterion):
    """
    Stop the iteration once a particle falls below a critical value of
    ``s``, the normalized toroidal flux. This :class:`StoppingCriterion` is
    important to use when tracing particles in flux coordinates, as the poloidal
    angle becomes ill-defined at the magnetic axis. This should only be used
    when tracing trajectories in a flux coordinate system
    (i.e., :class:`trace_particles_boozer`).

    Usage:

    .. code-block::

        stopping_criteria=[MinToroidalFluxStopingCriterion(s)]

    where ``s`` is the value of the minimum normalized toroidal flux.
    """

    def __init__(self, min_s):
        self.min_s = float(min_s)
        self.s_min = self.min_s
        super().__init__(self.min_s)


class MaxToroidalFluxStoppingCriterion(sopp.MaxToroidalFluxStoppingCriterion):
    """
    Stop the iteration once a particle falls above a critical value of
    ``s``, the normalized toroidal flux. This should only be used when tracing
    trajectories in a flux coordinate system (i.e., :class:`trace_particles_boozer`).

    Usage:

    .. code-block::

        stopping_criteria=[MaxToroidalFluxStopingCriterion(s)]

    where ``s`` is the value of the maximum normalized toroidal flux.
    """

    def __init__(self, max_s):
        self.max_s = float(max_s)
        super().__init__(self.max_s)


class ToroidalTransitStoppingCriterion(sopp.ToroidalTransitStoppingCriterion):
    """
    Stop the iteration once the maximum number of toroidal transits is reached.

    Usage:

    .. code-block::

        stopping_criteria=[ToroidalTransitStoppingCriterion(ntransits)]

    where ``ntransits`` is the maximum number of toroidal transits.
    """

    pass


class IterationStoppingCriterion(sopp.IterationStoppingCriterion):
    """
    Stop the iteration once the maximum number of iterations is reached.
    """

    pass


class StepSizeStoppingCriterion(sopp.StepSizeStoppingCriterion):
    """
    Stop the iteration once the step size is too small.
    """

    pass
