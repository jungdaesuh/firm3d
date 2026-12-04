import math
from warnings import warn

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from scipy import optimize

try:
    import cmcrameri.cm  # noqa: F401

    _MAP_COLORMAP = "cmc.managua"
except ImportError:  # pragma: no cover - optional plotting dependency
    _MAP_COLORMAP = "viridis"

try:
    from mpi4py import MPI
except ImportError:  # pragma: no cover - mpi4py is an optional dependency
    MPI = None

import firm3dpp
from .._core.device import (
    device_config,
    get_catapult_boozer_field,
    get_catapult_perturbed_field,
    get_gpu_backend,
    is_gpu,
    require_cuda_available,
)
from .._core.util import parallel_loop_bounds
from ..catapult.utils import (
    _warm_table_quantities,
    field_eval_lock,
    warm_mpi_collective_quantities,
)
from ..field.boozermagneticfield import (
    InterpolatedBoozerField,
    ShearAlfvenHarmonic,
    ShearAlfvenWave,
    ShearAlfvenWavesSuperposition,
)
from ..field.collisions import (
    ThermalBackground,
    _validate_coulomb_log,
    _validate_species_count,
    trace_particles_boozer_perturbed_with_collisions,
    trace_particles_boozer_with_collisions,
)
from ..field.tracing import (
    _INT32_MAX,
    MaxToroidalFluxStoppingCriterion,
    MinToroidalFluxStoppingCriterion,
    _allgather_array_chunked,
    _allgather_ragged_float64 as _allgather_ragged_float64,
    _mpi_checked,
    _symplectic_finite_float,
    _validate_gpu_axis,
    _validate_gpu_ode_solver,
    _validate_gpu_tol,
    _validate_radial_cells,
    _validate_srange,
    trace_particles_boozer,
    trace_particles_boozer_perturbed,
)

from ._utils import (
    calculate_crossings,
    calculate_QS_resonance,
    chi,
    chi_eta_to_theta_zeta,
    compute_peta,
    eta,
    return_DA,
    _solve_vpar_perturbed,
)


_GPU_POINCARE_BASE_KEYS = frozenset(
    ("tol", "abstol", "reltol", "mode", "ODE_solver", "DP_hmin")
)
_CPU_COLLISION_SOLVER_KEYS = frozenset(
    ("tol", "abstol", "reltol", "mode", "ODE_solver", "ode_solver", "DP_hmin")
)
_SAW_HARMONIC_TYPES = (ShearAlfvenHarmonic, firm3dpp.ShearAlfvenHarmonic)
_PETA_STATUS = ("status_modB", "status_G", "status_I", "status_psip")


class _SegmentStoppedError(RuntimeError):
    """Internal marker for normal particle stopping inside passing_map."""


def _gpu_theta_shift(s0, theta0):
    """Offset between requested theta0 and the kernel's atan2(x2, x1) start."""
    s = max(float(s0), 0.0)
    return float(theta0) - float(
        np.arctan2(s * np.sin(theta0), s * np.cos(theta0))
    )


def _wrap_theta(theta):
    """Wrap an angle to [-pi, pi], matching CPU axis=2 output."""
    return float(np.arctan2(np.sin(theta), np.cos(theta)))


def _validate_wba_helicity(M, N, Mp, Np):
    """Validate WBA helicities as exact integers with a nonsingular Jacobian.

    Returns the four helicities as Python ints so the determinant test is
    evaluated with arbitrary-precision integer arithmetic rather than float
    cancellation.
    """
    def _integer(name, value):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"helicity {name} must be an exact integer, got {value!r}")
        value = int(value)
        if abs(value) > 2**53:
            raise ValueError(f"helicity {name} must satisfy |{name}| <= 2**53")
        return value

    M, N = _integer("M", M), _integer("N", N)
    if Mp is None and Np is None:
        Mp, Np = (1, 0) if M == 0 else (0, -1)
    else:
        Mp, Np = _integer("Mp", Mp), _integer("Np", Np)
    det = Np * M - N * Mp
    if det == 0 or not math.isfinite(1.0 / float(det)):
        raise ValueError(
            "Chosen helicities (N, M, N', M') do not create a well defined "
            "Jacobian."
        )
    return M, N, Mp, Np


def _mpi_interp_chain_state(field, status_attrs):
    """Inspect ``field`` and nested ``InterpolatedBoozerField`` MPI sources."""
    has_any_mpi = False
    all_src_ok = True
    chain_layers = []
    seen = set()
    cur = field
    # Track which attributes are still cold at the outer layers; an inner layer
    # only runs collectives for quantities the outer layers have not cached yet.
    needed = tuple(status_attrs)
    while isinstance(cur, InterpolatedBoozerField) and id(cur) not in seen:
        seen.add(id(cur))
        has_mpi = bool(hasattr(cur, "has_mpi_comm") and cur.has_mpi_comm())
        has_src = bool(not hasattr(cur, "has_source_field") or cur.has_source_field())
        with field_eval_lock(cur):
            lazy = tuple(bool(getattr(cur, attr, True)) for attr in needed)
        if has_mpi:
            has_any_mpi = True
        if not has_src and not all(lazy):
            all_src_ok = False
        chain_layers.append((has_mpi, lazy))
        needed = tuple(attr for attr, warm in zip(needed, lazy) if not warm)
        if not needed:
            break
        cur = getattr(cur, "_interpolated_source", None)
    return has_any_mpi, all_src_ok, tuple(chain_layers)


def _sync_and_warm_mpi_interp(comm, field, status_attrs, label):
    """Agree on collective interpolation before warming outside the field lock."""
    if comm is None:
        return

    is_interp = isinstance(field, InterpolatedBoozerField)
    if is_interp:
        has_any_mpi, all_src_ok, chain_layers = _mpi_interp_chain_state(
            field, status_attrs
        )
        chain_lazy = chain_layers if has_any_mpi else ()
    else:
        has_any_mpi = False
        all_src_ok = True
        chain_lazy = ()

    states = comm.allgather(
        ("interp_prewarm", is_interp, has_any_mpi, all_src_ok, chain_lazy)
    )
    if any(mpi_r != has_any_mpi for _, _, mpi_r, _, _ in states):
        raise RuntimeError(
            f"{label} detected mismatched InterpolatedBoozerField MPI participation "
            "across ranks."
        )
    if not has_any_mpi:
        return
    if any(lazy_r != chain_lazy for _, _, _, _, lazy_r in states):
        raise RuntimeError(
            f"{label} detected mismatched InterpolatedBoozerField lazy-cache "
            "states across MPI ranks."
        )
    if any(not src_r for _, _, _, src_r, _ in states):
        raise RuntimeError(
            f"{label} cannot warm a cold InterpolatedBoozerField without a source "
            "field."
        )
    if any(has_mpi and not all(lazy) for has_mpi, lazy in chain_lazy):
        _warm_table_quantities(field, status_attrs)


def _perturbed_seed_status(field):
    """Equilibrium quantities read by the perturbed parallel-velocity solve."""
    status = (*_PETA_STATUS, "status_iota", "status_diotads")
    if field.field_type != "vac":
        status += ("status_dGds", "status_dIds")
    return status


def _warm_wba_radial_cells(cfield, comm, *, perturbed, need_I, label):
    """Warm lazy psip/I radial cells collectively before per-rank sharding."""
    local_err = None
    local_exc = None
    need_i_cells = False
    will_collective = (False, False)

    try:
        source = cfield.B0 if perturbed else cfield.field
        raw_ns = cfield.ns
        if (
            isinstance(raw_ns, bool)
            or not isinstance(raw_ns, (int, np.integer))
            or int(raw_ns) < 1
        ):
            raise ValueError(f"cfield.ns must be a positive integer, got {raw_ns!r}")
        _validate_srange(cfield, label=label)
        if not hasattr(source, "psip"):
            raise AttributeError("Equilibrium field does not expose psip()")
        need_i_cells = (
            (not perturbed) and need_I and cfield.vacuum and cfield.field_type != "vac"
        )
        if need_i_cells and not hasattr(source, "I"):
            raise AttributeError("Equilibrium field does not expose I()")
        with cfield._gpu_lock:
            psip_missing = getattr(cfield, "_psip_cells", None) is None
            i_missing = need_i_cells and getattr(cfield, "_I_cells", None) is None
        if isinstance(source, InterpolatedBoozerField):
            psip_needed = psip_missing
            i_needed = i_missing
            psip_coll = []
            i_coll = []
            seen = set()
            cur = source
            depth = 0
            while (
                isinstance(cur, InterpolatedBoozerField)
                and id(cur) not in seen
                and (psip_needed or i_needed)
            ):
                seen.add(id(cur))
                with field_eval_lock(cur):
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
                    psip_cold = psip_needed and not bool(cur.status_psip)
                    i_cold = i_needed and not bool(cur.status_I)
                if not has_src and (psip_cold or i_cold):
                    raise RuntimeError(
                        "Cannot compute radial WBA profiles on a loaded "
                        "InterpolatedBoozerField without a source field."
                    )
                if has_comm:
                    if psip_cold:
                        psip_coll.append(depth)
                    if i_cold:
                        i_coll.append(depth)
                psip_needed = psip_cold
                i_needed = i_cold
                depth += 1
                cur = getattr(cur, "_interpolated_source", None)
            will_collective = (tuple(psip_coll), tuple(i_coll))
    except Exception as exc:
        local_err = f"{type(exc).__name__}: {exc}"
        local_exc = exc

    if comm is not None:
        statuses = comm.allgather((local_err, will_collective))
        failed = [(r, err) for r, (err, _) in enumerate(statuses) if err]
        if failed:
            rank, err = failed[0]
            raise RuntimeError(
                f"{label} failed on {len(failed)} of {comm.size} rank(s); "
                f"first failure on rank {rank} -- {err}"
            )
        if len({wc for _, wc in statuses}) > 1:
            raise RuntimeError(
                f"{label} detected mismatched InterpolatedBoozerField lazy-cache "
                "states across MPI ranks; initialize the equilibrium quantities "
                "identically on all ranks before tracing."
            )
    elif local_exc is not None:
        raise local_exc

    def _build():
        # Complete all collective MPI interpolant builds before evaluating or
        # validating psip_cells so a rank-local psip failure never strands peers
        # inside a subsequent cold status_I build.
        if isinstance(source, InterpolatedBoozerField):
            warm_attrs = []
            if will_collective[0]:
                warm_attrs.append("status_psip")
            if will_collective[1]:
                warm_attrs.append("status_I")
            if warm_attrs:
                _warm_table_quantities(source, tuple(warm_attrs))
        _validate_radial_cells(cfield, need_I=need_i_cells, label=label)

    _mpi_checked(comm, _build, label=label)


def _saw_waves(saw):
    """Return the underlying C++ harmonic objects without re-evaluating points."""
    if isinstance(saw, _SAW_HARMONIC_TYPES):
        return [saw]
    wave_getter = getattr(saw, "peek_wave", saw.get_wave)
    return [wave_getter(k) for k in range(len(saw))]


def _reduce_saw_phase(phase):
    """Reduce a phase angle into (-pi, pi] before combining terms."""
    val = float(phase)
    if abs(val) <= math.pi:
        return val
    return math.atan2(math.sin(val), math.cos(val))


def _clone_saw_harmonic_with_phase(wave, new_phase):
    """Clone a ShearAlfvenHarmonic sharing B0/phihat with an updated phase."""
    clone = ShearAlfvenHarmonic.__new__(ShearAlfvenHarmonic)
    firm3dpp.ShearAlfvenHarmonic.__init__(
        clone,
        wave.phihat,
        int(wave.Phim),
        int(wave.Phin),
        float(wave.omega),
        float(new_phase),
        wave.B0,
    )
    ShearAlfvenWave.__init__(clone, wave.B0, float(wave.omega))
    return clone


def _saw_at_time(saw, t, orig_phases=None):
    """Return a local SAW shifted by omega * t without mutating ``saw``."""
    waves = _saw_waves(saw)
    if orig_phases is None:
        orig_phases = [float(wave.phase) for wave in waves]
    t_val = float(t)
    shifted = [
        _clone_saw_harmonic_with_phase(
            wave,
            _reduce_saw_phase(
                _reduce_saw_phase(orig_phase)
                + _reduce_saw_phase(float(wave.omega) * t_val)
            ),
        )
        for wave, orig_phase in zip(waves, orig_phases)
    ]
    if isinstance(saw, _SAW_HARMONIC_TYPES):
        return shifted[0]
    return ShearAlfvenWavesSuperposition(shifted)


def _validate_axis_option(axis):
    """Validate optional axis (None or integer 0, 1, 2)."""
    if axis is None:
        return None
    if isinstance(axis, bool) or not isinstance(axis, (int, np.integer)):
        raise ValueError(f"axis must be an integer 0, 1, or 2, got {axis!r}")
    axis_int = int(axis)
    if axis_int not in (0, 1, 2):
        raise ValueError(f"axis must be 0, 1, or 2, got {axis!r}")
    return axis_int


def _effective_axis(solver_options):
    """Return the effective axis actually integrated (symplectic uses 0)."""
    solver = solver_options.get("ODE_solver", solver_options.get("ode_solver"))
    if solver == "symplectic":
        return 0
    axis = _validate_axis_option(solver_options.get("axis"))
    return 2 if axis is None else axis


def _validate_positive_tol(name, value):
    """Require a finite positive tolerance scalar."""
    val = float(value)
    if not np.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and positive, got {value!r}")


def _validate_perturbed_collisional_mode(mode, field_type):
    """Enforce the same gc_vac/gc_nok mode contract on CPU and GPU."""
    if mode is None:
        effective = "gc_" + field_type if field_type else "gc"
    else:
        if not isinstance(mode, str):
            raise ValueError(f"mode must be 'gc_vac' or 'gc_nok', got {mode!r}")
        effective = mode.lower()
    if effective not in ("gc_vac", "gc_nok"):
        raise ValueError(
            "perturbed collision tracing supports 'gc_vac' and 'gc_nok' only, "
            f"got mode={effective!r}."
        )
    return effective


def _validate_poincare_backgrounds(backgrounds, mass, charge):
    """Validate collisional backgrounds up front on both CPU and GPU."""
    if isinstance(backgrounds, ThermalBackground):
        bgs = [backgrounds]
    else:
        bgs = list(backgrounds)
    if len(bgs) == 0:
        raise ValueError(
            "backgrounds is empty; pass backgrounds=None for a collisionless map."
        )
    for bg in bgs:
        if not isinstance(bg, ThermalBackground):
            raise TypeError(
                "backgrounds must be a ThermalBackground or sequence of "
                f"ThermalBackground instances, got {type(bg).__name__}."
            )
    _validate_species_count(bgs)
    cpp_bgs = [bg._to_cpp() for bg in bgs]
    _validate_coulomb_log(cpp_bgs, float(mass), float(charge))
    return bgs


def _resolve_solver_name(solver_options, default=None):
    """Extract ODE solver name, rejecting conflicting ODE_solver/ode_solver."""
    has_upper = "ODE_solver" in solver_options
    has_lower = "ode_solver" in solver_options
    if has_upper and has_lower:
        if solver_options["ODE_solver"] != solver_options["ode_solver"]:
            raise ValueError(
                "Conflicting ODE_solver and ode_solver entries in solver_options: "
                f"{solver_options['ODE_solver']!r} vs {solver_options['ode_solver']!r}."
            )
        return solver_options["ODE_solver"]
    if has_upper:
        return solver_options["ODE_solver"]
    if has_lower:
        return solver_options["ode_solver"]
    return default


def _prepare_gpu_poincare_options(
    solver_options,
    *,
    chaos_detection,
    comm,
    allow_axis=True,
    allow_lowercase_ode_solver=False,
    allow_dt_save=False,
    backgrounds=None,
    mass=None,
    charge=None,
    perturbed_field_type=None,
    perturbed=False,
):
    """
    Validate the solver options a batched GPU Poincare run can honor.

    Returns (gpu_tol, mode, solver). The GPU kernels take one tolerance and
    one ODE solver, so option combinations without a GPU counterpart fail
    closed before any launch. Validation and rank agreement on branch choices
    are gathered across MPI ranks so a bad or mismatched option raises on
    every rank instead of hanging.
    """

    def _check():
        solver = _resolve_solver_name(solver_options, default="boost")
        symplectic = solver == "symplectic"
        allowed = set(_GPU_POINCARE_BASE_KEYS)
        if allow_axis:
            allowed.add("axis")
        if allow_lowercase_ode_solver:
            allowed.add("ode_solver")
        if allow_dt_save and (chaos_detection or symplectic):
            allowed.add("dt_save")
        if chaos_detection:
            allowed.add("vram_budget_bytes")
        if symplectic:
            allowed.update(("dt", "roottol", "predictor_step"))
        unsupported = set(solver_options) - allowed
        if unsupported:
            raise NotImplementedError(
                "GPU Poincare tracing does not support solver_options "
                f"{sorted(unsupported)}; supported options are "
                f"{sorted(allowed)}."
            )
        require_cuda_available()
        if symplectic:
            if chaos_detection:
                raise NotImplementedError(
                    "GPU symplectic tracing does not support WBA chaos detection."
                )
            if backgrounds is not None:
                raise NotImplementedError(
                    "GPU symplectic tracing does not support collisions "
                    "(backgrounds)."
                )
            if perturbed:
                raise NotImplementedError(
                    "GPU symplectic tracing does not support shear Alfven "
                    "wave (perturbed) fields."
                )
            if device_config()["precision"] != "double":
                raise ValueError(
                    "GPU symplectic tracing requires precision='double'."
                )
            if (
                solver_options.get("abstol") is not None
                or solver_options.get("reltol") is not None
            ):
                warn(
                    "Symplectic solver does not use absolute or relative "
                    "tolerance. Use dt and roottol to control timestep.",
                    RuntimeWarning,
                    stacklevel=3,
                )
            gpu_tol = _symplectic_finite_float(
                "tol", solver_options.get("tol", 1e-9), positive=True
            )
            if allow_axis:
                axis = _validate_axis_option(solver_options.get("axis"))
                if axis not in (None, 0):
                    warn(
                        "Symplectic solver must be run with axis = 0.",
                        RuntimeWarning,
                        stacklevel=3,
                    )
            if solver_options.get("DP_hmin", 0.0) != 0.0:
                raise NotImplementedError(
                    "GPU Poincare tracing does not support non-zero DP_hmin."
                )
            if solver_options.get("dt") is not None:
                _symplectic_finite_float(
                    "dt", solver_options["dt"], positive=True
                )
            if solver_options.get("roottol") is not None:
                _symplectic_finite_float(
                    "roottol", solver_options["roottol"], positive=True
                )
            if allow_dt_save and "dt_save" in solver_options:
                _symplectic_finite_float(
                    "dt_save", solver_options["dt_save"], positive=True
                )
            predictor = solver_options.get("predictor_step")
            if predictor is not None and type(predictor) is not bool:
                raise TypeError(
                    "predictor_step must be a bool, got "
                    f"{type(predictor).__name__}"
                )
            mode = solver_options.get("mode")
            if mode is not None:
                if not isinstance(mode, str) or mode.lower() not in (
                    "gc",
                    "gc_vac",
                    "gc_nok",
                ):
                    raise ValueError(
                        f"mode must be 'gc', 'gc_vac' or 'gc_nok', got {mode!r}"
                    )
                mode = mode.lower()
            return gpu_tol, mode, solver
        if chaos_detection:
            if device_config()["precision"] != "double":
                raise NotImplementedError(
                    "GPU WBA chaos detection requires precision='double'."
                )
            if backgrounds is not None:
                raise NotImplementedError(
                    "GPU WBA chaos detection is not supported with collisions "
                    "(backgrounds)."
                )
            if allow_dt_save and "dt_save" in solver_options:
                dt_save_val = solver_options["dt_save"]
                if (
                    isinstance(dt_save_val, bool)
                    or not np.isfinite(float(dt_save_val))
                    or float(dt_save_val) <= 0.0
                ):
                    raise ValueError(
                        f"dt_save must be finite and positive, got {dt_save_val!r}"
                    )
            if "vram_budget_bytes" in solver_options:
                budget = solver_options["vram_budget_bytes"]
                if budget is not None and (
                    isinstance(budget, bool)
                    or not isinstance(budget, (int, np.integer))
                    or int(budget) <= 0
                ):
                    raise ValueError(
                        "vram_budget_bytes must be a positive integer or None, "
                        f"got {budget!r}"
                    )
        if device_config()["precision"] != "double":
            raise ValueError(
                "GPU Poincare tracing runs in double precision; call "
                "firm3d.set_device('gpu', precision='double')."
            )
        gpu_tol = _validate_gpu_tol(
            solver_options.get("tol", 1e-9),
            solver_options.get("abstol"),
            solver_options.get("reltol"),
        )
        _validate_gpu_ode_solver(solver, allowed=("boost", "dormand_prince"))
        if allow_axis:
            axis = _validate_axis_option(solver_options.get("axis"))
            if axis not in (None, 0):
                _validate_gpu_axis(axis)
        if solver_options.get("DP_hmin", 0.0) != 0.0:
            raise NotImplementedError(
                "GPU Poincare tracing does not support non-zero DP_hmin."
            )
        mode = solver_options.get("mode")
        if backgrounds is not None and perturbed_field_type is not None:
            mode = _validate_perturbed_collisional_mode(mode, perturbed_field_type)
        elif mode is not None:
            if not isinstance(mode, str) or mode.lower() not in (
                "gc",
                "gc_vac",
                "gc_nok",
            ):
                raise ValueError(
                    f"mode must be 'gc', 'gc_vac' or 'gc_nok', got {mode!r}"
                )
            mode = mode.lower()
        if backgrounds is not None:
            _validate_poincare_backgrounds(backgrounds, mass, charge)
        return gpu_tol, mode, solver

    return _mpi_checked(
        comm,
        _check,
        label="GPU Poincare option validation",
        check_equal=lambda r: (r[2], r[1], bool(chaos_detection)),
    )


def _validate_symplectic_poincare_horizon(nmaps, seg_tmax, *, factor=1):
    """Validate Poincare map count and segment horizon before conversion."""
    if isinstance(nmaps, (bool, np.bool_)) or not isinstance(
        nmaps, (int, np.integer)
    ):
        raise TypeError(f"Nmaps must be an integer, got {type(nmaps).__name__}")
    nmaps_int = int(nmaps)
    if nmaps_int < 0:
        raise ValueError(f"Nmaps must be non-negative, got {nmaps!r}")
    seg_val = _symplectic_finite_float("tmax", seg_tmax, nonnegative=True)
    total_hits = factor * nmaps_int
    if total_hits > _INT32_MAX:
        raise ValueError(
            f"max_hits ({total_hits}) exceeds INT32_MAX ({_INT32_MAX})"
        )
    total_tmax = float(total_hits) * seg_val
    if not np.isfinite(total_tmax):
        raise ValueError("total Poincare tracing horizon must be finite")
    return nmaps_int, total_hits, total_tmax


def _cpu_collision_options(
    solver_options, *, allow_axis=False, perturbed_field_type=None
):
    """Translate Poincare solver options to CPU collisional tracer keys."""
    allowed = (
        _CPU_COLLISION_SOLVER_KEYS | {"axis"}
        if allow_axis
        else _CPU_COLLISION_SOLVER_KEYS
    )
    unsupported = set(solver_options) - allowed
    if unsupported:
        raise TypeError(
            "Unsupported solver_options for collisional Poincare tracing: "
            f"{sorted(unsupported)}."
        )
    if allow_axis and "axis" in solver_options:
        _validate_axis_option(solver_options["axis"])
    options = {
        key: solver_options[key]
        for key in ("tol", "abstol", "reltol", "mode", "DP_hmin")
        if key in solver_options
    }
    for key in ("tol", "abstol", "reltol"):
        if key in options and options[key] is not None:
            _validate_positive_tol(key, options[key])
    solver = _resolve_solver_name(solver_options)
    if solver is not None:
        if solver not in ("boost", "dormand_prince"):
            raise ValueError(
                "collision tracing supports ode_solver 'boost' or "
                f"'dormand_prince', got {solver!r}"
            )
        options["ode_solver"] = solver
    if perturbed_field_type is not None:
        _validate_perturbed_collisional_mode(
            options.get("mode"), perturbed_field_type
        )
    elif "mode" in options and options["mode"] is not None:
        mode = options["mode"]
        if not isinstance(mode, str) or mode.lower() not in ("gc", "gc_vac", "gc_nok"):
            raise ValueError(f"mode must be 'gc', 'gc_vac' or 'gc_nok', got {mode!r}")
    if "DP_hmin" in options:
        hmin = float(options["DP_hmin"])
        if not np.isfinite(hmin) or hmin < 0.0:
            raise ValueError(f"DP_hmin must be finite and non-negative, got {hmin}")
    return options


def _validate_cpu_solver_options(solver_options, *, allow_axis):
    """Validate common CPU solver_options before loops, even when Nmaps=0."""
    if not allow_axis and "axis" in solver_options:
        raise TypeError(
            "PassingPerturbedPoincare fixes axis=0; do not pass 'axis' in "
            "solver_options."
        )
    if allow_axis and "axis" in solver_options:
        _validate_axis_option(solver_options["axis"])
    for key in ("tol", "abstol", "reltol"):
        if key in solver_options and solver_options[key] is not None:
            _validate_positive_tol(key, solver_options[key])
    if "DP_hmin" in solver_options:
        hmin = float(solver_options["DP_hmin"])
        if not np.isfinite(hmin) or hmin < 0.0:
            raise ValueError(f"DP_hmin must be finite and non-negative, got {hmin}")
    mode = solver_options.get("mode")
    if mode is not None and (
        not isinstance(mode, str) or mode.lower() not in ("gc", "gc_vac", "gc_nok")
    ):
        raise ValueError(f"mode must be 'gc', 'gc_vac' or 'gc_nok', got {mode!r}")


def _validate_cpu_collisional_setup(
    backgrounds,
    solver_options,
    *,
    mass,
    charge,
    chaos_detection,
    allow_axis,
    comm,
    label,
    perturbed_field_type=None,
):
    """Validate CPU collisional options and backgrounds collectively on all ranks."""

    def _check():
        if chaos_detection:
            raise NotImplementedError(
                "collisional Poincare maps cannot compute WBA chaos detection "
                "from the (2, 6) endpoint trajectories."
            )
        _cpu_collision_options(
            solver_options,
            allow_axis=allow_axis,
            perturbed_field_type=perturbed_field_type,
        )
        _validate_poincare_backgrounds(backgrounds, mass, charge)

    _mpi_checked(comm, _check, label=label)


def _gather_rank_lists(comm, *lists):
    """Concatenate each per-rank list across MPI ranks, preserving rank order."""
    if comm is None:
        return lists
    gathered = [comm.allgather(values) for values in lists]
    return tuple(
        [item for rank_values in values for item in rank_values]
        for values in gathered
    )


def _gather_map_initial_conditions(comm, *columns):
    """Keep the initial-condition lists ordered by rank on CPU and GPU."""
    if comm is None or not is_gpu():
        return _gather_rank_lists(comm, *columns)
    local = _mpi_checked(
        comm,
        lambda: np.asarray(columns, dtype=np.float64).T,
        label="GPU Poincare initial-condition packing",
    )
    return tuple(_allgather_array_chunked(comm, local).T.tolist())


def _gather_gpu_poincare_results(comm, local_lists):
    """Gather ragged numeric trajectories and restore the public nested lists."""
    if comm is None:
        return local_lists

    def _pack_all():
        *series, transit_indices = local_lists
        packed = []
        for arrays in (*series, transit_indices):
            local = [np.asarray(array, dtype=np.float64) for array in arrays]
            if any(array.ndim != 1 for array in local):
                raise ValueError(
                    "_gather_gpu_poincare_results requires 1D arrays"
                )
            lengths = np.asarray([len(array) for array in local], dtype=np.int64)
            values = (
                np.concatenate(local)
                if local
                else np.empty(0, dtype=np.float64)
            )
            packed.append((lengths, values))
        return packed

    packed = _mpi_checked(
        comm, _pack_all, label="_gather_gpu_poincare_results"
    )
    # Finish all MPI collectives before any rank allocates split/list outputs.
    gathered_pairs = [
        (
            _allgather_array_chunked(comm, lengths),
            _allgather_array_chunked(comm, values),
        )
        for lengths, values in packed
    ]

    def _split_one(all_lengths, all_values):
        return (
            np.split(all_values, np.cumsum(all_lengths[:-1]))
            if all_lengths.size
            else []
        )

    gathered = tuple(
        [array.tolist() for array in _split_one(all_lengths, all_values)]
        for all_lengths, all_values in gathered_pairs[:-1]
    )
    idx_lengths, idx_values = gathered_pairs[-1]
    indices = [
        [int(step) if np.isfinite(step) else float(step) for step in array]
        for array in _split_one(idx_lengths, idx_values)
    ]
    return (*gathered, indices)


class PassingPoincare:
    def __init__(
        self,
        field,
        lam,
        sign_vpar,
        mass,
        charge,
        Ekin,
        ns_poinc=None,
        ntheta_poinc=None,
        s_init=None,
        thetas_init=None,
        Nmaps=500,
        comm=None,
        tmax=1e-2,
        solver_options=None,
        helicity_N=None,
        helicity_M=None,
        helicity_Np=None,
        helicity_Mp=None,
        chaos_detection=False,
        nconvergence_points=None,
        backgrounds=None,
        rng_seed=0,
    ):
        r"""
        Initialize and compute the passing Poincare map, evaluated by
        integrating the guiding center equations until the trajectory returns
        to the zeta = 0 plane.
        We assume that the particle is passing, so the parallel velocity does
        not change sign.

        Args:
            field : The :class:`BoozerMagneticField` instance.
            lam : Pitch-angle variable :math:`\lambda = v_\perp^2/(v^2 B)`.
            sign_vpar : Sign of the parallel velocity (+1 or -1).
            mass : Particle mass.
            charge : Particle charge.
            Ekin : Particle total kinetic energy.
            s_init : List of initial s coordinates for the Poincare map.
                     (default: None, ns_poinc is used instead)
            thetas_init : List of initial theta coordinates for the Poincare
                          map. (default: None, ntheta_poinc is used instead)
            ns_poinc : Number of initial conditions in s for Poincare plot
                       (default: 120).
            ntheta_poinc : Number of initial conditions in theta for Poincare
                           plot (default: 2).
            Nmaps : Number of Poincare return maps to compute for each initial
                    condition (default: 500).
            comm : MPI communicator for parallel execution (default: None).
            tmax : Maximum integration time for each segment of the Poincare
                   map (default: 1e-2 s).
            solver_options : Dictionary of options to pass to the ODE solver
                             (default: {}).
            helicity_M : Poloidal helicity of the field-strength contours.
                         Required when computing the canonical momentum
                         :math:`p_{\eta}` or performing chaos detection.
            helicity_N : Toroidal helicity of the field-strength contours.
                         Required when computing the canonical momentum
                         :math:`p_{\eta}` or performing chaos detection.
            helicity_Mp : Poloidal helicity of the mapping coordinate eta.
                          If None, determined automatically from helicity_M.
            helicity_Np : Toroidal helicity of the mapping coordinate eta.
                          If None, determined automatically from helicity_N.
            chaos_detection : If True, compute the Weighted Birkhoff Average
                              (WBA) digit accuracy along each trajectory
                              (default: False).
            nconvergence_points : Number of WBA evaluations per trajectory
                                  used to assess convergence of the chaos
                                  detection metric. If None and
                                  chaos_detection=True, a single evaluation
                                  at the end of the trajectory is used.
            backgrounds : Optional thermal background or list of them for
                          Monte Carlo Coulomb collisions (default: None).
            rng_seed : Base collision RNG seed (default: 0).

        Notes:
            When GPU tracing is active via
            ``firm3d.set_device("gpu", precision="double")``, ``peta_all`` is
            evaluated directly on the exact ``zeta = 0`` crossing points rather
            than the last saved trajectory step used on CPU, and
            ``chaos_detection=True`` samples ``p_eta`` on one continuous uniform
            ``k * dt_save`` grid from ``t = 0`` rather than stitching separate
            per-map CPU segments.
        """
        self.comm = comm
        solver_options = {} if solver_options is None else solver_options

        def _prepare():
            if get_gpu_backend().is_catapult_boozer_field(field):
                raise TypeError(
                    "PassingPoincare expects a BoozerMagneticField, not "
                    f"{type(field).__name__}; call "
                    "firm3d.set_device('gpu', precision='double') to run on the GPU."
                )
            if sign_vpar not in [-1, 1]:
                raise ValueError("sign_vpar should be either -1 or +1")

            self.helicity_N = helicity_N
            self.helicity_M = helicity_M

            if helicity_N is None or helicity_M is None:
                self.peta_profile = False
            else:
                self.peta_profile = True
                Mp, Np = helicity_Mp, helicity_Np
                if Mp is None or Np is None:
                    Mp, Np = (1, 0) if helicity_M == 0 else (0, field.nfp)
                (
                    self.helicity_M, self.helicity_N, self.helicity_Mp, self.helicity_Np
                ) = _validate_wba_helicity(helicity_M, helicity_N, Mp, Np)

            if (self.helicity_M is None or self.helicity_N is None) and chaos_detection:
                raise ValueError(
                    "helicity_M and helicity_N must be provided for chaos detection."
                )

            self.field = field
            self.lam = lam
            self.sign_vpar = sign_vpar
            self.mass = mass
            self.charge = charge
            self.Ekin = Ekin
            if s_init is not None and thetas_init is not None:
                s_flat = s_init
                thetas_flat = thetas_init
            else:
                ns = 120 if ns_poinc is None else ns_poinc
                ntheta = 2 if ntheta_poinc is None else ntheta_poinc
                s = np.linspace(0, 1, ns + 1, endpoint=False)[1:]
                thetas = np.linspace(0, 2 * np.pi, ntheta)
                s, thetas = np.meshgrid(s, thetas)
                s_flat = s.flatten()
                thetas_flat = thetas.flatten()
            self.Nmaps = Nmaps
            self.tmax = tmax
            self.DA_poinc = chaos_detection
            # On GPU, WBA samples p_eta continuously on the uniform k * dt_save grid
            # from t = 0 rather than stitching separate per-bounce CPU segments.
            self.nconvergence_points = nconvergence_points
            self.solver_options = solver_options
            self.backgrounds = backgrounds
            self.rng_seed = rng_seed
            if self.DA_poinc:
                if nconvergence_points is None or nconvergence_points == 1:
                    self.nconvergence_points = 1
                    self.WBA_transit_steps = [Nmaps - 1]
                else:
                    self.nconvergence_points = nconvergence_points
                    # set list of transits for each WBA evaluation
                    transits_per_average = int(Nmaps / (nconvergence_points))
                    self.WBA_transit_steps = np.linspace(
                        transits_per_average,
                        Nmaps - 1,
                        num=nconvergence_points,
                        dtype=int,
                    ).tolist()
            else:
                self.nconvergence_points = 1
                self.WBA_transit_steps = [Nmaps - 1]
            return s_flat, thetas_flat

        s_flat, thetas_flat = _mpi_checked(
            self.comm, _prepare, label="PassingPoincare constructor"
        )
        self.vpars_init, self.s_init, self.thetas_init = self.initialize_passing_map(
            s_flat, thetas_flat
        )
        (
            self.s_all,
            self.thetas_all,
            self.vpars_all,
            self.t_all,
            self.peta_all,
            self.DA_all,
            self.DA_times,
        ) = self.compute_passing_map()

    def initialize_passing_map(self, s_flat, thetas_flat):
        r"""
        Given a :class:`BoozerMagneticField` instance, this function generates
        initial positions for the passing Poincare return map. Particles are
        initialized on the zeta = 0 plane such that the parallel velocity is
        consistent with the prescribed total energy and pitch-angle
        variable, :math:`\lambda = v_\perp^2/(v^2 B)`.

        Returns:
            vpars_init : List of initial parallel velocities for the Poincare map.
            s_init : List of initial s coordinates for the Poincare map.
            thetas_init : List of initial theta coordinates for the Poincare map.
        """
        _sync_and_warm_mpi_interp(
            self.comm, self.field, ("status_modB",), "PassingPoincare initialization"
        )

        def _seed_local():
            vtotal = np.sqrt(2 * self.Ekin / self.mass)
            first, last = parallel_loop_bounds(self.comm, len(s_flat))
            vpars_init = []
            s_init = []
            thetas_init = []
            for i in range(first, last):
                radius, theta = s_flat[i], thetas_flat[i]
                point = np.array([[radius, theta, 0.0]], dtype=np.float64)
                with field_eval_lock(self.field):
                    self.field.set_points(point)
                    modB = self.field.modB()[0, 0]
                pitch_factor = 1 - self.lam * modB
                if pitch_factor < 0:
                    continue
                vpars_init.append(self.sign_vpar * vtotal * np.sqrt(pitch_factor))
                s_init.append(radius)
                thetas_init.append(theta)
            return vpars_init, s_init, thetas_init

        local = _mpi_checked(
            self.comm, _seed_local, label="PassingPoincare initial conditions"
        )
        return _gather_map_initial_conditions(self.comm, *local)

    def passing_map(self, point, Ekin=None, rng_seed=None):
        r"""
        Given the coordinates (s,theta,vpar) at zeta = 0, integrates the guiding
        center equations until the trajectory returns to the zeta = 0 plane.
        We assume that the particle is passing, so if vpar crosses through 0
        along the trajectory, a RuntimeError is raised. A RuntimeError is also
        raised if the particle leaves the s = 1 surface. The coordinates (s,theta,vpar)
        for the return map are returned.

        Args:
            point : A numpy array of shape (3,) containing the initial coordinates
                (s,theta,vpar).
            Ekin : Optional kinetic energy for this segment; used only with
                collisions, where the energy changes between segments.
            rng_seed : Optional collision RNG seed for this segment.

        Returns:
            point : A numpy array of shape (3,) containing the coordinates
                (s,theta,vpar) when the trajectory returns to the zeta = 0 plane.
            time : The time taken to return to the zeta = 0 plane.
            peta : A numpy array of shape (N, 2) containing trajectory time and
                the canonical momentum p_eta if the map was initialized with
                helicity_M and helicity_N; otherwise an empty list.
        """

        points = np.zeros((1, 3))
        points[:, 0] = point[0]
        points[:, 1] = point[1]
        points[:, 2] = 0
        # Set solver options needed for passing map
        if self.backgrounds is None:
            res_tys, res_hits = trace_particles_boozer(
                self.field,
                points,
                [point[2]],
                tmax=self.tmax,
                mass=self.mass,
                charge=self.charge,
                Ekin=self.Ekin,
                vpars=[0.0],
                phases=[0.0],
                n_zetas=[1.0],
                m_thetas=[0.0],
                omegas=[0.0],
                stopping_criteria=[
                    MaxToroidalFluxStoppingCriterion(0.99),
                ],
                forget_exact_path=False,
                vpars_stop=True,
                phases_stop=True,
                **self.solver_options,
            )
        else:
            res_tys, res_hits = trace_particles_boozer_with_collisions(
                self.field,
                points,
                [point[2]],
                self.backgrounds,
                tmax=self.tmax,
                mass=self.mass,
                charge=self.charge,
                Ekin=self.Ekin if Ekin is None else Ekin,
                vpars=[0.0],
                phases=[0.0],
                n_zetas=[1.0],
                m_thetas=[0.0],
                omegas=[0.0],
                stopping_criteria=[
                    MaxToroidalFluxStoppingCriterion(0.99),
                ],
                vpars_stop=True,
                phases_stop=True,
                axis=_effective_axis(self.solver_options),
                rng_seed=0 if rng_seed is None else int(rng_seed),
                **_cpu_collision_options(self.solver_options, allow_axis=True),
            )
        if len(res_hits[0]) == 0:
            raise _SegmentStoppedError("No stopping criterion reached in passing_map.")

        res_hit = res_hits[0][0, :]  # Only check the first hit or stopping criterion
        if self.backgrounds is not None:
            self._last_collision_hit = res_hit.copy()
        time_momentum = res_tys[0][:, 0]

        points_traj = np.zeros((res_tys[0].shape[0], 3))
        points_traj[:, 0] = res_tys[0][:, 1]
        points_traj[:, 1] = res_tys[0][:, 2]
        points_traj[:, 2] = res_tys[0][:, 3]
        vpar_path = res_tys[0][:, 4]
        if self.peta_profile:
            peta = compute_peta(
                self.field,
                points_traj,
                vpar_path,
                self.mass,
                self.charge,
                self.helicity_M,
                self.helicity_N,
                helicity_Mp=self.helicity_Mp,
                helicity_Np=self.helicity_Np,
            )
            peta = np.column_stack((time_momentum, peta))

        if res_hit[1] == 0:  # Check that the zetas=[0] plane was hit
            if float(res_hit[0]) > self.tmax:
                raise _SegmentStoppedError(
                    "Poincare crossing exceeded tmax in passing_map."
                )
            point[0] = res_hit[2]
            point[1] = res_hit[3]
            point[2] = res_hit[5]
            time = res_hit[0]
            if self.peta_profile:
                return point, time, peta
            else:
                return point, time, []
        else:
            raise _SegmentStoppedError(
                "Alternative stopping criterion reached in passing_map."
            )

    def _compute_passing_map_gpu(self, Ntrj):
        """Evaluate all return maps in one batched GPU Poincare launch."""
        backend = get_gpu_backend()
        gpu_tol, mode, solver = _prepare_gpu_poincare_options(
            self.solver_options,
            chaos_detection=self.DA_poinc,
            comm=self.comm,
            allow_axis=True,
            allow_lowercase_ode_solver=self.backgrounds is not None,
            allow_dt_save=True,
            backgrounds=self.backgrounds,
            mass=self.mass,
            charge=self.charge,
        )
        sympl_horizon = None
        if solver == "symplectic":
            sympl_horizon = _mpi_checked(
                self.comm,
                lambda: _validate_symplectic_poincare_horizon(
                    self.Nmaps, self.tmax, factor=1
                ),
                label="GPU passing Poincare symplectic horizon validation",
                check_equal=lambda r: r[0] > 0,
            )
        if self.DA_poinc and self.Nmaps > 0:
            hM, hN, hMp, hNp = _mpi_checked(
                self.comm,
                lambda: _validate_wba_helicity(
                    self.helicity_M,
                    self.helicity_N,
                    self.helicity_Mp,
                    self.helicity_Np,
                ),
                label="GPU passing Poincare helicity validation",
            )
        table_mode = (
            "gc_nok"
            if solver == "symplectic"
            and mode == "gc_vac"
            and getattr(self.field, "field_type", "vac") != "vac"
            else mode
        )
        cfield = _mpi_checked(
            self.comm,
            lambda: get_catapult_boozer_field(
                self.field, mode=table_mode, precision="double", comm=self.comm
            ),
            label="GPU Poincare field setup",
        )
        if self.DA_poinc and self.Nmaps > 0:
            _warm_wba_radial_cells(
                cfield,
                self.comm,
                perturbed=False,
                need_I=(hN != 0),
                label="GPU passing Poincare WBA radial setup",
            )
        elif solver == "symplectic":
            _warm_wba_radial_cells(
                cfield,
                self.comm,
                perturbed=False,
                need_I=False,
                label="GPU passing Poincare symplectic radial setup",
            )
        _sync_and_warm_mpi_interp(
            self.comm,
            self.field,
            ("status_I", "status_psip") if self.peta_profile else (),
            "GPU passing Poincare peta setup",
        )
        def _run_launch():
            # Pack the local shard inside the wrapped callback so a rank-local
            # failure is reported before any peer enters a GPU launch.
            first, last = parallel_loop_bounds(self.comm, Ntrj)
            n_local = last - first
            s_local = np.asarray(self.s_init[first:last], dtype=np.float64)
            th_local = np.asarray(self.thetas_init[first:last], dtype=np.float64)
            vp_local = np.asarray(self.vpars_init[first:last], dtype=np.float64)
            stz_inits = np.column_stack(
                (s_local, th_local, np.zeros(n_local, dtype=np.float64))
            )
            if self.Nmaps > 0 and n_local > 0:
                if solver == "symplectic":
                    _, total_hits, total_tmax = sympl_horizon
                    dt_save_val = (
                        1e-6
                        if "dt_save" not in self.solver_options
                        else _symplectic_finite_float(
                            "dt_save",
                            self.solver_options["dt_save"],
                            positive=True,
                        )
                    )
                    _, sympl_hits = backend.trace_particles_boozer_symplectic_gpu(
                        cfield,
                        stz_inits,
                        vp_local,
                        tmax=total_tmax,
                        mass=self.mass,
                        charge=self.charge,
                        Ekin=self.Ekin,
                        dt=(
                            1e-7
                            if self.solver_options.get("dt") is None
                            else self.solver_options["dt"]
                        ),
                        roottol=(
                            gpu_tol
                            if self.solver_options.get("roottol") is None
                            else self.solver_options["roottol"]
                        ),
                        dt_save=dt_save_val,
                        forget_exact_path=True,
                        predictor_step=(
                            True
                            if self.solver_options.get("predictor_step") is None
                            else self.solver_options["predictor_step"]
                        ),
                        phases=[0.0],
                        n_zetas=[1.0],
                        m_thetas=[0.0],
                        omegas=[0.0],
                        vpars=[0.0],
                        max_hits=total_hits,
                        s_min=0.0,
                        s_max=0.99,
                        phases_stop=False,
                        vpars_stop=True,
                        stop_on_max_hits=True,
                    )
                    return (
                        n_local,
                        s_local,
                        th_local,
                        vp_local,
                        sympl_hits,
                        None,
                        None,
                    )
                if self.DA_poinc:
                    wba = backend.trace_wba_boozer_gpu(
                        cfield,
                        stz_inits,
                        vp_local,
                        tmax=float(self.Nmaps) * float(self.tmax),
                        dt_save=float(self.solver_options.get("dt_save", 1e-6)),
                        helicity_M=hM,
                        helicity_N=hN,
                        helicity_Mp=hMp,
                        helicity_Np=hNp,
                        eval_mode=1,
                        eval_indices=self.WBA_transit_steps,
                        hits_per_map=1,
                        seg_tmax=self.tmax,
                        record_energy=False,
                        mass=self.mass,
                        charge=self.charge,
                        Ekin=self.Ekin,
                        tol=gpu_tol,
                        phases=[0.0],
                        n_zetas=[1.0],
                        m_thetas=[0.0],
                        omegas=[0.0],
                        vpars=[0.0],
                        max_hits=int(self.Nmaps),
                        s_min=0.0,
                        s_max=0.99,
                        phases_stop=False,
                        vpars_stop=True,
                        vram_budget_bytes=self.solver_options.get("vram_budget_bytes"),
                    )
                    return (
                        n_local,
                        s_local,
                        th_local,
                        vp_local,
                        wba[1],
                        wba[2],
                        wba,
                    )
                _, h, c = backend.trace_poincare_boozer_gpu(
                    cfield,
                    stz_inits,
                    vp_local,
                    tmax=float(self.Nmaps) * float(self.tmax),
                    mass=self.mass,
                    charge=self.charge,
                    Ekin=self.Ekin,
                    tol=gpu_tol,
                    phases=[0.0],
                    n_zetas=[1.0],
                    m_thetas=[0.0],
                    omegas=[0.0],
                    vpars=[0.0],
                    max_hits=int(self.Nmaps),
                    s_min=0.0,
                    s_max=0.99,
                    phases_stop=False,
                    vpars_stop=True,
                    backgrounds=self.backgrounds,
                    rng_seed=int(self.rng_seed) + first,
                )
                return n_local, s_local, th_local, vp_local, h, c, None
            return n_local, s_local, th_local, vp_local, None, None, None

        (
            n_local,
            s_local,
            th_local,
            vp_local,
            hits,
            counts,
            wba,
        ) = _mpi_checked(
            self.comm, _run_launch, label="GPU passing Poincare launch"
        )

        wrap_theta = (solver != "symplectic") and (
            _effective_axis(self.solver_options) != 0
        )

        def _build_local():
            s_all = []
            thetas_all = []
            vpars_all = []
            t_all = []
            peta_all = []
            DA_all = []
            DA_times = []
            da_values = None if wba is None else wba[5]
            for i in range(n_local):
                s0 = float(s_local[i])
                th0 = float(th_local[i])
                vp0 = float(vp_local[i])
                s_traj = [s0]
                thetas_traj = [th0]
                vpars_traj = [vp0]
                t_traj = [0]
                if hits is not None:
                    theta_shift = (
                        0.0
                        if solver == "symplectic"
                        else _gpu_theta_shift(s0, th0)
                    )
                    prev_t = 0.0
                    particle_rows = (
                        hits[i]
                        if counts is None
                        else hits[i, : int(counts[i])]
                    )
                    for row in particle_rows:
                        if row[1] != 0.0:
                            break
                        dt_seg = float(row[0] - prev_t)
                        if dt_seg > self.tmax:
                            break
                        s_traj.append(float(row[2]))
                        th_hit = (
                            _wrap_theta(row[3])
                            if wrap_theta
                            else float(row[3] + theta_shift)
                        )
                        thetas_traj.append(th_hit)
                        vpars_traj.append(float(row[5]))
                        t_traj.append(dt_seg)
                        prev_t = float(row[0])
                if self.peta_profile:
                    points = np.column_stack(
                        (
                            s_traj,
                            thetas_traj,
                            np.zeros(len(s_traj), dtype=np.float64),
                        )
                    )
                    with field_eval_lock(self.field):
                        peta = compute_peta(
                            self.field,
                            points,
                            np.asarray(vpars_traj, dtype=np.float64),
                            self.mass,
                            self.charge,
                            self.helicity_M,
                            self.helicity_N,
                            helicity_Mp=self.helicity_Mp,
                            helicity_Np=self.helicity_Np,
                        )
                    peta_all.append(peta.tolist())
                s_all.append(s_traj)
                thetas_all.append(thetas_traj)
                vpars_all.append(vpars_traj)
                t_all.append(t_traj)
                particle_DAs = []
                particle_DA_times = []
                if self.DA_poinc and da_values is not None:
                    n_valid_maps = len(s_traj) - 1
                    for eval_col, step in enumerate(self.WBA_transit_steps):
                        if step >= n_valid_maps:
                            break
                        particle_DAs.append(float(da_values[i, eval_col]))
                        particle_DA_times.append(step)
                DA_all.append(particle_DAs)
                DA_times.append(particle_DA_times)
            return s_all, thetas_all, vpars_all, t_all, peta_all, DA_all, DA_times

        local_lists = _mpi_checked(
            self.comm, _build_local, label="GPU passing Poincare post-processing"
        )
        return _gather_gpu_poincare_results(self.comm, local_lists)

    def compute_passing_map(self):
        r"""
        Evaluates the passing Poincare return map for the initialized particle
        positions.

        Returns:
            s_all : List of s coordinate lists, one per trajectory.
            thetas_all : List of theta coordinate lists, one per trajectory.
            vpars_all : List of parallel velocity lists, one per trajectory.
            t_all : List of cumulative transit time lists, one per trajectory.
            peta_all : List of canonical momentum lists (empty if peta_profile
                is False).
            DA_all : List of WBA digit-accuracy lists, one per trajectory.
            DA_times : List of transit indices at which DA was evaluated.
        """
        Ntrj = len(self.s_init)
        if is_gpu():
            return self._compute_passing_map_gpu(Ntrj)
        if self.backgrounds is not None:
            _validate_cpu_collisional_setup(
                self.backgrounds,
                self.solver_options,
                mass=self.mass,
                charge=self.charge,
                chaos_detection=self.DA_poinc,
                allow_axis=True,
                comm=self.comm,
                label="CPU collisional passing Poincare validation",
            )
        else:
            _mpi_checked(
                self.comm,
                lambda: _validate_cpu_solver_options(
                    self.solver_options, allow_axis=True
                ),
                label="CPU passing Poincare option validation",
            )

        first, last = parallel_loop_bounds(self.comm, Ntrj)

        def _run_local():
            s_all = []
            peta_all = []
            thetas_all = []
            vpars_all = []
            DA_all = []
            DA_times = []
            t_all = []
            for itrj in range(first, last):
                tr = [
                    self.s_init[itrj],
                    self.thetas_init[itrj],
                    self.vpars_init[itrj],
                ]
                s_traj = [tr[0]]
                points_traj = np.zeros((1, 3))
                points_traj[:, 0] = self.s_init[itrj]
                points_traj[:, 1] = self.thetas_init[itrj]
                points_traj[:, 2] = 0

                if self.peta_profile:
                    peta = compute_peta(
                        self.field,
                        points_traj,
                        self.vpars_init[itrj],
                        self.mass,
                        self.charge,
                        self.helicity_M,
                        self.helicity_N,
                        helicity_Mp=self.helicity_Mp,
                        helicity_Np=self.helicity_Np,
                    )
                    peta_traj = [peta[0]]
                    Peta = np.array([[0, peta[0]]])
                else:
                    peta_traj = []

                thetas_traj = [tr[1]]
                vpars_traj = [tr[2]]
                particle_DAs = []
                particle_DA_times = []
                t_traj = [0]
                Ekin_cur = self.Ekin
                seed = int(self.rng_seed) + itrj * max(int(self.Nmaps), 1)
                for _jj in range(self.Nmaps):
                    try:
                        if self.backgrounds is None:
                            tr, time, Peta_iter = self.passing_map(tr)
                        else:
                            tr, time, Peta_iter = self.passing_map(
                                tr, Ekin=Ekin_cur, rng_seed=seed + _jj
                            )
                            Ekin_cur = (
                                0.5 * self.mass * self._last_collision_hit[6] ** 2
                            )

                        if self.peta_profile:
                            peta_traj.append(Peta_iter[-1, 1])
                            # shift time column by orbit time
                            Peta_iter[:, 0] += Peta[-1, 0]
                            Peta = np.vstack((Peta, Peta_iter[1:, :]))
                        else:
                            peta_traj.append(np.nan)

                        t_traj.append(time)
                        s_traj.append(tr[0])

                        thetas_traj.append(tr[1])
                        vpars_traj.append(tr[2])
                        if self.DA_poinc and _jj in self.WBA_transit_steps:
                            time_at_evaluation, DA_at_evaluation = return_DA(Peta)
                            particle_DAs.append(DA_at_evaluation)
                            particle_DA_times.append(_jj)
                    except _SegmentStoppedError:
                        break
                if self.peta_profile:
                    peta_all.append(peta_traj)
                s_all.append(s_traj)
                thetas_all.append(thetas_traj)
                vpars_all.append(vpars_traj)
                t_all.append(t_traj)
                DA_all.append(particle_DAs)
                DA_times.append(particle_DA_times)
            return s_all, thetas_all, vpars_all, t_all, peta_all, DA_all, DA_times

        local_lists = _mpi_checked(
            self.comm, _run_local, label="CPU passing Poincare tracing"
        )
        return _gather_rank_lists(self.comm, *local_lists)

    def compute_frequencies(self, s_profile=True):
        """
        Compute the passing particle poloidal and toroidal transit frequencies
        and mean radial position.
        The frequency is only computed if the trajectory has completed at least
        one full Poincare return map before the trajectory is terminated due to
        a time limit or stopping criterion. Since the frequency will depend on
        field-line label and trapping well in a general 3D field, an average is
        taken over all trajectories initialized on the same flux surface and
        all Poincare return maps along each trajectory.
        Since the frequency profile will flatten in a phase-space island, it is
        sometimes easier to interpret the frequency profile in a field with
        enforced quasisymmetry (i.e., initialize BoozerRadialInterpolant with N
        prescribed).

        Args:
            s_profile : If True, return frequencies as a function of field-line
                label s (averaging over trajectories with the same initial s).
                If False, return frequencies as a function of canonical momentum
                p_eta.

        Returns:
            When s_profile is True:
                omega_theta_prof : Array of mean poloidal transit frequencies
                    per surface.
                omega_zeta_prof : Array of mean toroidal transit frequencies
                    per surface.
                s_prof : Array of unique flux-surface labels.
            When s_profile is False:
                omega_theta_prof : Array of mean poloidal transit frequencies per p_eta.
                omega_zeta_prof : Array of mean toroidal transit frequencies per p_eta.
                peta_prof : Array of unique canonical-momentum values.
                s_prof : Array of mean s values corresponding to each p_eta.
        """
        if _effective_axis(self.solver_options) != 0:
            raise ValueError(
                'ODE solver must integrate with solver_options["axis"]=0 to '
                "compute passing frequencies."
            )

        warm_mpi_collective_quantities(self.field, ("status_G",))
        with field_eval_lock(self.field):
            self.field.set_points(np.array([[1], [0], [0]]).T)
            sign_G = np.sign(self.field.G()[0])

        omega_theta = []
        omega_zeta = []
        init_s = []
        init_peta = []

        if not s_profile:
            for s_traj, theta_traj, _vpar_traj, t_traj, peta_traj in zip(
                self.s_all, self.thetas_all, self.vpars_all, self.t_all, self.peta_all
            ):
                if (
                    len(s_traj) < 2
                ):  # Need at least one full Poincare return maps to compute frequency
                    continue
                delta_theta = np.array(theta_traj[1:]) - np.array(theta_traj[0:-1])

                delta_t = t_traj[1::]
                delta_zeta = 2 * np.pi * self.sign_vpar * sign_G

                # Average over wells along one field line
                freq_theta = np.mean(delta_theta) / np.mean(delta_t)
                freq_zeta = delta_zeta / np.mean(delta_t)

                omega_theta.append(freq_theta)
                omega_zeta.append(freq_zeta)
                init_s.append(np.mean(s_traj))
                init_peta.append(np.mean(peta_traj))
        else:
            for s_traj, theta_traj, _vpar_traj, t_traj in zip(
                self.s_all, self.thetas_all, self.vpars_all, self.t_all
            ):
                if (
                    len(s_traj) < 2
                ):  # Need at least one full Poincare return maps to compute frequency
                    continue
                delta_theta = np.array(theta_traj[1:]) - np.array(theta_traj[0:-1])

                delta_t = t_traj[1::]
                delta_zeta = 2 * np.pi * self.sign_vpar * sign_G

                # Average over wells along one field line
                freq_theta = np.mean(delta_theta) / np.mean(delta_t)
                freq_zeta = delta_zeta / np.mean(delta_t)

                omega_theta.append(freq_theta)
                omega_zeta.append(freq_zeta)
                init_s.append(np.mean(s_traj))

        omega_theta = np.array(omega_theta)
        omega_zeta = np.array(omega_zeta)
        init_s = np.array(init_s)
        init_peta = np.array(init_peta)

        s_prof = np.unique(init_s)
        peta_prof = np.unique(init_peta)

        if s_profile:
            # Average over field-line label
            omega_theta_prof = np.zeros((len(s_prof),))
            omega_zeta_prof = np.zeros((len(s_prof),))
            for i, s in enumerate(s_prof):
                omega_theta_prof[i] = np.mean(omega_theta[np.where(init_s == s)])
                omega_zeta_prof[i] = np.mean(omega_zeta[np.where(init_s == s)])
            return omega_theta_prof, omega_zeta_prof, s_prof
        else:
            # else, average over p_eta
            omega_theta_prof = np.zeros((len(peta_prof),))
            omega_zeta_prof = np.zeros((len(peta_prof),))
            s_prof = np.zeros((len(peta_prof),))
            for i, s in enumerate(peta_prof):
                omega_theta_prof[i] = np.mean(omega_theta[np.where(init_peta == s)])
                omega_zeta_prof[i] = np.mean(omega_zeta[np.where(init_peta == s)])
                s_prof[i] = np.mean(init_s[np.where(init_peta == s)])

            sort_idx = np.argsort(peta_prof)
            peta_prof = peta_prof[sort_idx]
            omega_theta_prof = omega_theta_prof[sort_idx]
            omega_zeta_prof = omega_zeta_prof[sort_idx]
            s_prof = s_prof[sort_idx]
            return omega_theta_prof, omega_zeta_prof, peta_prof, s_prof

    def get_poincare_data(self):
        """
        Return the Poincare map data.

        Returns:
            s_all, thetas_all, vpars_all, t_all : Lists of trajectory data.
        """
        return self.s_all, self.thetas_all, self.vpars_all, self.t_all

    def plot_poincare(
        self,
        ax=None,
        plot_fluxsurface=True,
        filename="passing_poincare.pdf",
        colorbar=True,
        DA_max=7,
        title="",
    ):
        r"""
        Plot the passing Poincare map and save to a file. It is recommended to only
        call this function on MPI rank 0.

        Args:
            ax : Matplotlib axis to plot on. If None, a new figure and axis are
                 created. A figure created here is closed before returning, so
                 that repeated calls do not accumulate figures in pyplot's
                 global registry. A figure supplied by the caller is left open.
            plot_fluxsurface : If True (default), plot s on the y axis. If False, plot
                          p_eta on the y axis (requires helicity_M and helicity_N
                          to have been provided at construction).
            filename : Name of the file to save the plot
                       (default: 'passing_poincare.pdf').
            colorbar : If True, include a colorbar indicating the digit accuracy of the
                          Weighted Birkhoff Average if chaos_detection=True
                          (default: True). Will not error if WBA is not computed.
            DA_max : Maximum digit accuracy to display on the colorbar if colorbar=True
             (default: 7).
            title : Title for the plot (default: "").
        Returns:
            ax : The Matplotlib axis containing the plot.
        """

        mpl.use("Agg")  # Don't use interactive backend
        cmap = _MAP_COLORMAP

        created_fig = None
        if ax is None:
            created_fig, ax = plt.subplots()
        fig = ax.get_figure()

        if not plot_fluxsurface and not self.peta_profile:
            raise ValueError(
                "To plot with p_eta as y axis, the Poincare map "
                "must be initialized with helicity_M and helicity_N "
                "to compute p_eta along the trajectory."
            )

        def normalize(numbers):
            if not numbers:
                return []
            min_val, max_val = 0, DA_max
            normalized_numbers = [(x - min_val) / (max_val - min_val) for x in numbers]
            return normalized_numbers

        y_coordinate = self.s_all if plot_fluxsurface else self.peta_all

        convergence_test_indicies = list(range(len(y_coordinate)))
        if self.DA_poinc and self.nconvergence_points > 1:
            radial_itrj_map = {}
            for itrj in convergence_test_indicies:
                radial_itrj_map[itrj] = y_coordinate[itrj][0]

            min_radial = min(list(radial_itrj_map.values()))
            max_radial = max(list(radial_itrj_map.values()))
            radial_lst_true = list(radial_itrj_map.values())
            color_space = len(radial_lst_true) ** 2
            cmap_radial = mpl.colormaps["copper"].resampled(color_space)

        ax.set_xlabel(r"$\theta$")
        if plot_fluxsurface:
            ax.set_ylabel(r"$s$")
        else:
            ax.set_ylabel(r"$p_\eta$")
        ax.set_xlim([0, 2 * np.pi])
        if plot_fluxsurface:
            ax.set_ylim([0, 1])

        if self.DA_poinc:
            final_DAs = []
            # retrieve final DA for each trajectory if the particle is not lost
            # put it into a list
            for elem in self.DA_all:
                if len(elem) == self.nconvergence_points:
                    final_DAs.append(elem[self.nconvergence_points - 1])
                else:
                    final_DAs.append(np.nan)
            # normalized DA values for colormap
            DA_norm_all = normalize(final_DAs)
            cmap_object = mpl.colormaps[cmap].resampled(len(self.DA_all) ** 2)

        if self.DA_poinc:
            for i in range(len(self.thetas_all)):
                ax.scatter(
                    np.mod(self.thetas_all[i], 2 * np.pi),
                    self.s_all[i] if plot_fluxsurface else self.peta_all[i],
                    marker="o",
                    s=0.5,
                    c=cmap_object(DA_norm_all[i]),
                    edgecolors="none",
                )
            if colorbar:
                fig.colorbar(
                    ScalarMappable(
                        norm=plt.Normalize(0, DA_max), cmap=mpl.colormaps[cmap]
                    ),
                    ax=ax,
                    orientation="vertical",
                    label="Digit Accuracy",
                )
        else:
            for i in range(len(self.thetas_all)):
                ax.scatter(
                    np.mod(self.thetas_all[i], 2 * np.pi),
                    self.s_all[i] if plot_fluxsurface else self.peta_all[i],
                    marker="o",
                    s=0.5,
                    edgecolors="none",
                )
        if title != "":
            ax.set_title(title)
        fig.tight_layout()
        fig.savefig(filename, dpi=300)

        if self.DA_poinc and self.nconvergence_points > 1:
            fig_convergence, ax2 = plt.subplots(1, 1)
            ax2.set_ylabel(r"Digit Accuracy")
            ax2.set_xlabel(r"Toroidal Periods")

            for itrj in radial_itrj_map:
                ax2.plot(
                    self.DA_times[itrj],
                    self.DA_all[itrj],
                    color=cmap_radial(
                        (radial_itrj_map[itrj] - min_radial) / (max_radial - min_radial)
                    ),
                    alpha=0.75,
                    label=f"{radial_itrj_map[itrj]}",
                )
            norm = plt.Normalize(min(radial_lst_true), max(radial_lst_true))
            fig_convergence.colorbar(
                ScalarMappable(norm=norm, cmap=cmap_radial),
                ax=ax2,
                orientation="vertical",
                label=r"$s$" if plot_fluxsurface else r"$P_\eta$",
            )

            fig_convergence.tight_layout()
            fig_convergence.savefig(filename[:-4] + "_convergence.pdf")
            plt.close(fig_convergence)

        if created_fig is not None:
            plt.close(created_fig)

        return ax


class TrappedPoincare:
    """
    Class to compute and store trapped Poincare maps and related quantities
    for a given BoozerMagneticField.
    """

    def __init__(
        self,
        field,
        helicity_M,
        helicity_N,
        mass,
        charge,
        Ekin,
        s_mirror=None,
        theta_mirror=None,
        zeta_mirror=None,
        lam=None,
        ns_poinc=None,
        neta_poinc=None,
        s_init=None,
        etas_init=None,
        Nmaps=500,
        comm=None,
        tmax=1e-2,
        helicity_Mp=None,
        helicity_Np=None,
        chaos_detection=False,
        nconvergence_points=None,
        solver_options=None,
    ):
        r"""
        Initialize and compute the trapped Poincare map, evaluated by
        integrating the guiding center equations from the v_{\|} = 0 plane
        until the trajectory returns to the v_{\|} = 0 plane.
        The field strength contours are assumed to have helicity (M,N) in
        Boozer coordinates. The mapping coordinate, eta, is chosen based on
        the helicity of the field strength contours: if M = 0 (e.g., QP or
        OP), then eta=theta is used, if N = 0 (e.g., QA/OA, QH/OA), then
        eta = nfp*zeta is used.

        The particle mu is selected by providing a single mirror point,
        (s_mirror, theta_mirror, zeta_mirror), where the parallel velocity is
        zero. The pitch-angle variable, :math:`\lambda = v_\perp^2/(v^2 B)`,
        is computed and held fixed for all trajectories.

        Args:
            field : The :class:`BoozerMagneticField` instance.
            helicity_M : Approximate poloidal helicity of the field strength for
                         classifying ripple and barely-trapped particles.
            helicity_N : Approximate toroidal helicity of the field strength for
                         classifying ripple and barely-trapped particles.
            mass : Particle mass.
            charge : Particle charge.
            Ekin : Particle total energy.
            s_mirror : Initial s coordinate for the mirror point. If None, the
                       pitch-angle variable lam is used to find the mirror point.
            theta_mirror : Initial theta coordinate for the mirror point. If None
                           when lam is provided, the default value of chi = pi/2 is
                           used as an initial guess for the mirror point.
            zeta_mirror : Initial zeta coordinate for the mirror point. If None
                           when lam is provided, the default value of chi = pi/2 is
                           used as an initial guess for the mirror point.
            lam : Pitch-angle variable :math:`\lambda = v_\perp^2/(v^2 B)`.
                  If s_mirror, theta_mirror, zeta_mirror and lam are all provided,
                  then lam is used to find the mirror point, but s_mirror,
                  theta_mirror, zeta_mirror are still used to specify an initial
                  guess for the root solve to find the mirror point.
            ns_poinc : Number of initial conditions in s for Poincare plot
                       (default: 120).
            neta_poinc : Number of initial conditions in eta for Poincare plot
                         (default: 2).
            s_init : List of initial s coordinates for the Poincare map.
                     (default: None, ns_poinc is used instead)
            etas_init : List of initial eta coordinates for the Poincare map.
                        (default: None, neta_poinc is used instead)
            Nmaps : Number of Poincare return maps to compute for each initial
                    condition (default: 500).
            comm : MPI communicator for parallel execution (default: None).
            tmax : Maximum integration time for each segment of the Poincare
                   map (default: 1e-2 s).
            helicity_Mp : Poloidal helicity of the mapping coordinate eta.
                          If None, determined automatically from helicity_M.
            helicity_Np : Toroidal helicity of the mapping coordinate eta.
                          If None, determined automatically from helicity_N.
            solver_options : Dictionary of options to pass to the ODE solver
                             (default: {}).
            chaos_detection : If True, compute the Weighted Birkhoff Average
                              (WBA) digit accuracy along each trajectory
                              (default: False).
            nconvergence_points : Number of WBA evaluations per trajectory used
                                  to assess convergence of the chaos detection
                                  metric. If None and chaos_detection=True, a
                                  single evaluation at the end of the trajectory
                                  is used.
        """
        self.comm = comm
        solver_options = {} if solver_options is None else solver_options

        def _prepare():
            if get_gpu_backend().is_catapult_boozer_field(field):
                raise TypeError(
                    "TrappedPoincare expects a BoozerMagneticField, not "
                    f"{type(field).__name__}; call "
                    "firm3d.set_device('gpu', precision='double') to run on the GPU."
                )
            self.field = field

            Mp, Np = helicity_Mp, helicity_Np
            if Mp is None or Np is None:
                Mp, Np = (1, 0) if helicity_M == 0 else (0, field.nfp)
            (
                self.helicity_M, self.helicity_N, self.helicity_Mp, self.helicity_Np
            ) = _validate_wba_helicity(helicity_M, helicity_N, Mp, Np)

            if lam is not None:
                if lam <= 0:
                    raise ValueError("lam must be positive.")
                self.lam = lam
                self.modBcrit = 1 / lam
            elif s_mirror is None or theta_mirror is None or zeta_mirror is None:
                raise ValueError(
                    "Either lam or s_mirror, theta_mirror, zeta_mirror "
                    "must be provided."
                )

            if theta_mirror is None or zeta_mirror is None:
                self.chi_mirror = np.pi / 2
            else:
                self.chi_mirror = chi(
                    theta_mirror, zeta_mirror, self.helicity_M, self.helicity_N
                )

            self.mass = mass
            self.charge = charge
            self.Ekin = Ekin
            if s_init is not None and etas_init is not None:
                self.s_init = s_init
                self.etas_init = etas_init
            else:
                self.ns_poinc = 120 if ns_poinc is None else ns_poinc
                self.neta_poinc = 2 if neta_poinc is None else neta_poinc
            self.Nmaps = Nmaps
            self.tmax = tmax
            self.solver_options = solver_options

            denom = (
                self.helicity_Np * self.helicity_M - self.helicity_N * self.helicity_Mp
            )
            self.dtheta_dchi = self.helicity_Np / denom
            self.dzeta_dchi = self.helicity_Mp / denom

            self.DA_poinc = chaos_detection
            # On GPU, WBA samples p_eta continuously on the uniform k * dt_save grid
            # from t = 0 rather than stitching separate per-bounce CPU segments.
            if self.DA_poinc:
                if nconvergence_points is None or nconvergence_points == 1:
                    self.nconvergence_points = 1
                    self.WBA_transit_steps = [Nmaps - 1]
                else:
                    self.nconvergence_points = nconvergence_points
                    # set list of transits for each WBA evaluation
                    transits_per_average = int(Nmaps / (nconvergence_points))
                    self.WBA_transit_steps = np.linspace(
                        transits_per_average,
                        Nmaps - 1,
                        num=nconvergence_points,
                        dtype=int,
                    ).tolist()
            else:
                self.nconvergence_points = 1
                self.WBA_transit_steps = [Nmaps - 1]

        _mpi_checked(self.comm, _prepare, label="TrappedPoincare constructor")
        _sync_and_warm_mpi_interp(
            self.comm, field, ("status_modB",), "TrappedPoincare mirror setup"
        )

        def _read_mirror():
            if lam is None:
                point = np.array(
                    [[s_mirror, theta_mirror, zeta_mirror]], dtype=np.float64
                )
                with field_eval_lock(field):
                    field.set_points(point)
                    self.modBcrit = field.modB()[0, 0]
                self.lam = 1 / self.modBcrit

        _mpi_checked(self.comm, _read_mirror, label="TrappedPoincare mirror setup")

        (
            self.s_all,
            self.chis_all,
            self.etas_all,
            self.t_all,
            self.DA_all,
            self.DA_times,
        ) = self.compute_trapped_map()

    def trapped_map(self, point):
        r"""
        Integrates the gc equations from one mirror point to the next mirror point.
        point contains the [s, theta, zeta] coordinates and returns the same coordinates
        after mapping.

        Args:
            point : A numpy array of shape (3,) containing the initial coordinates
                (s,theta,zeta).
        Returns:
            point : A numpy array of shape (3,) containing the coordinates
                (s,theta,zeta) when the trajectory returns to the vpar = 0 plane.
            time : The time taken to return to the vpar = 0 plane.
            peta : A numpy array of shape (N, 2) containing trajectory time and peta.
        """
        theta, zeta = chi_eta_to_theta_zeta(
            point[1],
            point[2],
            self.helicity_M,
            self.helicity_N,
            self.helicity_Mp,
            self.helicity_Np,
        )
        points = np.zeros((1, 3))
        points[:, 0] = point[0]
        points[:, 1] = theta
        points[:, 2] = zeta

        # Set solver options needed for passing map
        res_tys, res_hits = trace_particles_boozer(
            self.field,
            points,
            [0],
            tmax=self.tmax,
            mass=self.mass,
            charge=self.charge,
            Ekin=self.Ekin,
            vpars=[0],
            stopping_criteria=[
                MinToroidalFluxStoppingCriterion(0.01),
                MaxToroidalFluxStoppingCriterion(0.99),
            ],
            forget_exact_path=False,
            vpars_stop=True,
            **self.solver_options,
        )

        if len(res_hits[0]) == 0:
            raise _SegmentStoppedError("No stopping criterion reached in trapped_map.")

        res_hit = res_hits[0][0, :]  # Only check the first hit or stopping criterion

        if res_hit[1] == 0:  # Check that the vpars=[0] plane was hit
            if float(res_hit[0]) > self.tmax:
                raise _SegmentStoppedError(
                    "Bounce crossing exceeded tmax in trapped_map."
                )
            point[0] = res_hit[2]
            point[1] = chi(res_hit[3], res_hit[4], self.helicity_M, self.helicity_N)
            point[2] = eta(res_hit[3], res_hit[4], self.helicity_Mp, self.helicity_Np)
            time = res_hit[0]
        else:
            raise _SegmentStoppedError(
                "Alternative stopping criterion reached in passing_map."
            )

        if not self.DA_poinc:
            return point, time

        # define trajectories
        time_momentum = res_tys[0][:, 0]
        s_path = res_tys[0][:, 1]
        theta_path = res_tys[0][:, 2]
        zeta_path = res_tys[0][:, 3]
        vpar_path = res_tys[0][:, 4]

        # set points for trajectories:
        points_traj = np.zeros((len(time_momentum), 3))
        points_traj[:, 0] = s_path
        points_traj[:, 1] = theta_path
        points_traj[:, 2] = zeta_path

        peta = compute_peta(
            self.field,
            points_traj,
            vpar_path,
            self.mass,
            self.charge,
            self.helicity_M,
            self.helicity_N,
            self.helicity_Mp,
            self.helicity_Np,
        )
        peta = np.column_stack((time_momentum, peta))
        return point, time, peta

    def initialize_trapped_map(self):
        r"""
        For the given :class:`BoozerMagneticField` instance, this function
        generates initial positions for the trapped Poincare return map.
        Particles are initialized on the vpar = 0 plane such that the parallel
        velocity is consistent with the prescribed total energy and pitch-angle
        variable, :math:`\lambda = v_\perp^2/(v^2 B)` (i.e., all points are
        mirror points).

        Returns:
            s_init : List of initial s coordinates for the Poincare map.
            thetas_init : List of initial theta coordinates for the Poincare map.
            zetas_init : List of initial zeta coordinates for the Poincare map.
        """

        # We now compute all of the chi mirror points for each s and eta
        def chi_mirror_func(s, eta):
            point = np.zeros((1, 3))
            point[:, 0] = s

            # Peform root solve to find bounce point
            def diffmodB(chi):
                return modB_func(chi) - self.modBcrit

            def graddiffmodB(chi):
                theta, zeta = chi_eta_to_theta_zeta(
                    chi,
                    eta,
                    self.helicity_M,
                    self.helicity_N,
                    self.helicity_Mp,
                    self.helicity_Np,
                )
                point[:, 1] = theta
                point[:, 2] = zeta
                with field_eval_lock(self.field):
                    self.field.set_points(point)
                    return (
                        self.field.dmodBdtheta()[0, 0] * self.dtheta_dchi
                        + self.field.dmodBdzeta()[0, 0] * self.dzeta_dchi
                    )

            def modB_func(chi):
                theta, zeta = chi_eta_to_theta_zeta(
                    chi,
                    eta,
                    self.helicity_M,
                    self.helicity_N,
                    self.helicity_Mp,
                    self.helicity_Np,
                )
                point[:, 1] = theta
                point[:, 2] = zeta
                with field_eval_lock(self.field):
                    self.field.set_points(point)
                    return self.field.modB()[0, 0]

            try:
                sol = optimize.root_scalar(
                    diffmodB,
                    fprime=graddiffmodB,
                    x0=self.chi_mirror,
                    method="toms748",
                    bracket=[0, np.pi],
                )
            except Exception as err:
                raise RuntimeError(
                    f"Root solve for chi_mirror failed! s = {s}, "
                    f"eta/(2*pi) = {eta / (2 * np.pi)}"
                ) from err
            if not sol.converged:
                raise RuntimeError(
                    f"Root solve for chi_mirror did not converge! s = {s}, "
                    f"eta/(2*pi) = {eta / (2 * np.pi)}"
                )
            return sol.root

        _sync_and_warm_mpi_interp(
            self.comm,
            self.field,
            ("status_modB", "status_modB_derivs"),
            "TrappedPoincare initialization",
        )

        def _seed_local():
            # Create mesh grid if not provided directly
            if not hasattr(self, "s_init") or not hasattr(self, "etas_init"):
                etas = np.linspace(0, 2 * np.pi, self.neta_poinc, endpoint=False)
                s = np.linspace(0, 1.0, self.ns_poinc + 1, endpoint=False)[1::]
                etas2d, s2d = np.meshgrid(etas, s)
                etas2d = etas2d.flatten()
                s2d = s2d.flatten()
            else:
                s2d = self.s_init
                etas2d = self.etas_init

            s_init = []
            chis_init = []
            etas_init = []
            first, last = parallel_loop_bounds(self.comm, len(etas2d))
            # For each point, find the mirror point in chi
            for i in range(first, last):
                try:
                    chi = chi_mirror_func(s2d[i], etas2d[i])
                    s_init.append(s2d[i])
                    chis_init.append(chi)
                    etas_init.append(etas2d[i])
                except RuntimeError:
                    warn(
                        f"Root solve for chi_mirror failed! s = {s2d[i]}, "
                        f"eta/(2*pi) = {etas2d[i] / (2 * np.pi)}",
                        stacklevel=2,
                    )

            return s_init, chis_init, etas_init

        local = _mpi_checked(
            self.comm, _seed_local, label="TrappedPoincare initial conditions"
        )
        return _gather_map_initial_conditions(self.comm, *local)

    def _compute_trapped_map_gpu(self):
        """Evaluate all bounce maps in one batched GPU Poincare launch."""
        Ntrj = len(self.s_init)
        backend = get_gpu_backend()
        gpu_tol, mode, solver = _prepare_gpu_poincare_options(
            self.solver_options,
            chaos_detection=self.DA_poinc,
            comm=self.comm,
            allow_axis=True,
            allow_lowercase_ode_solver=False,
            allow_dt_save=True,
        )
        sympl_horizon = None
        if solver == "symplectic":
            sympl_horizon = _mpi_checked(
                self.comm,
                lambda: _validate_symplectic_poincare_horizon(
                    self.Nmaps, self.tmax, factor=2
                ),
                label="GPU trapped Poincare symplectic horizon validation",
                check_equal=lambda r: r[0] > 0,
            )
        if self.DA_poinc and self.Nmaps > 0:
            hM, hN, hMp, hNp = _mpi_checked(
                self.comm,
                lambda: _validate_wba_helicity(
                    self.helicity_M,
                    self.helicity_N,
                    self.helicity_Mp,
                    self.helicity_Np,
                ),
                label="GPU trapped Poincare helicity validation",
            )
        table_mode = (
            "gc_nok"
            if solver == "symplectic"
            and mode == "gc_vac"
            and getattr(self.field, "field_type", "vac") != "vac"
            else mode
        )
        cfield = _mpi_checked(
            self.comm,
            lambda: get_catapult_boozer_field(
                self.field, mode=table_mode, precision="double", comm=self.comm
            ),
            label="GPU trapped Poincare field setup",
        )
        if self.DA_poinc and self.Nmaps > 0:
            _warm_wba_radial_cells(
                cfield,
                self.comm,
                perturbed=False,
                need_I=(hN != 0),
                label="GPU trapped Poincare WBA radial setup",
            )
        elif solver == "symplectic":
            _warm_wba_radial_cells(
                cfield,
                self.comm,
                perturbed=False,
                need_I=False,
                label="GPU trapped Poincare symplectic radial setup",
            )
        def _run_launch():
            # Pack the local shard inside the wrapped callback so a rank-local
            # failure is reported before any peer enters a GPU launch.
            first, last = parallel_loop_bounds(self.comm, Ntrj)
            n_local = last - first
            s_local = np.asarray(self.s_init[first:last], dtype=np.float64)
            chi_local = np.asarray(self.chis_init[first:last], dtype=np.float64)
            eta_local = np.asarray(self.etas_init[first:last], dtype=np.float64)
            theta0, zeta0 = chi_eta_to_theta_zeta(
                chi_local,
                eta_local,
                self.helicity_M,
                self.helicity_N,
                self.helicity_Mp,
                self.helicity_Np,
            )
            stz_inits = np.column_stack((s_local, theta0, zeta0))
            if self.Nmaps > 0 and n_local > 0:
                if solver == "symplectic":
                    _, total_hits, total_tmax = sympl_horizon
                    dt_save_val = (
                        1e-6
                        if "dt_save" not in self.solver_options
                        else _symplectic_finite_float(
                            "dt_save",
                            self.solver_options["dt_save"],
                            positive=True,
                        )
                    )
                    _, sympl_hits = backend.trace_particles_boozer_symplectic_gpu(
                        cfield,
                        stz_inits,
                        np.zeros(n_local, dtype=np.float64),
                        tmax=total_tmax,
                        mass=self.mass,
                        charge=self.charge,
                        Ekin=self.Ekin,
                        dt=(
                            1e-7
                            if self.solver_options.get("dt") is None
                            else self.solver_options["dt"]
                        ),
                        roottol=(
                            gpu_tol
                            if self.solver_options.get("roottol") is None
                            else self.solver_options["roottol"]
                        ),
                        dt_save=dt_save_val,
                        forget_exact_path=True,
                        predictor_step=(
                            True
                            if self.solver_options.get("predictor_step") is None
                            else self.solver_options["predictor_step"]
                        ),
                        phases=[],
                        n_zetas=[],
                        m_thetas=[],
                        omegas=[],
                        vpars=[0.0],
                        max_hits=total_hits,
                        s_min=0.01,
                        s_max=0.99,
                        phases_stop=False,
                        vpars_stop=False,
                        stop_on_max_hits=True,
                    )
                    return (
                        n_local,
                        s_local,
                        chi_local,
                        eta_local,
                        theta0,
                        sympl_hits,
                        None,
                        None,
                    )
                if self.DA_poinc:
                    wba = backend.trace_wba_boozer_gpu(
                        cfield,
                        stz_inits,
                        np.zeros(n_local, dtype=np.float64),
                        tmax=float(2 * self.Nmaps) * float(self.tmax),
                        dt_save=float(self.solver_options.get("dt_save", 1e-6)),
                        helicity_M=hM,
                        helicity_N=hN,
                        helicity_Mp=hMp,
                        helicity_Np=hNp,
                        eval_mode=1,
                        eval_indices=self.WBA_transit_steps,
                        hits_per_map=2,
                        seg_tmax=self.tmax,
                        record_energy=False,
                        mass=self.mass,
                        charge=self.charge,
                        Ekin=self.Ekin,
                        tol=gpu_tol,
                        phases=[],
                        n_zetas=[],
                        m_thetas=[],
                        omegas=[],
                        vpars=[0.0],
                        max_hits=int(2 * self.Nmaps),
                        s_min=0.01,
                        s_max=0.99,
                        phases_stop=False,
                        vpars_stop=False,
                        vram_budget_bytes=self.solver_options.get("vram_budget_bytes"),
                    )
                    return (
                        n_local,
                        s_local,
                        chi_local,
                        eta_local,
                        theta0,
                        wba[1],
                        wba[2],
                        wba,
                    )
                _, h, c = backend.trace_poincare_boozer_gpu(
                    cfield,
                    stz_inits,
                    np.zeros(n_local, dtype=np.float64),
                    tmax=float(2 * self.Nmaps) * float(self.tmax),
                    mass=self.mass,
                    charge=self.charge,
                    Ekin=self.Ekin,
                    tol=gpu_tol,
                    phases=[],
                    n_zetas=[],
                    m_thetas=[],
                    omegas=[],
                    vpars=[0.0],
                    max_hits=int(2 * self.Nmaps),
                    s_min=0.01,
                    s_max=0.99,
                    phases_stop=False,
                    vpars_stop=False,
                )
                return (
                    n_local,
                    s_local,
                    chi_local,
                    eta_local,
                    theta0,
                    h,
                    c,
                    None,
                )
            return (
                n_local,
                s_local,
                chi_local,
                eta_local,
                theta0,
                None,
                None,
                None,
            )

        (
            n_local,
            s_local,
            chi_local,
            eta_local,
            theta0,
            hits,
            counts,
            wba,
        ) = _mpi_checked(
            self.comm, _run_launch, label="GPU trapped Poincare launch"
        )

        wrap_theta = (solver != "symplectic") and (
            _effective_axis(self.solver_options) != 0
        )

        def _build_local():
            s_all = []
            chis_all = []
            etas_all = []
            t_all = []
            DA_all = []
            DA_times = []
            da_values = None if wba is None else wba[5]
            for i in range(n_local):
                s0 = float(s_local[i])
                chi0 = float(chi_local[i])
                eta0 = float(eta_local[i])
                s_traj = [s0]
                chis_traj = [chi0]
                etas_traj = [eta0]
                t_traj = [0]
                broken = False
                if hits is not None:
                    particle_rows = (
                        hits[i]
                        if counts is None
                        else hits[i, : int(counts[i])]
                    )
                    n_hits = len(particle_rows)
                    theta_shift = (
                        0.0
                        if solver == "symplectic"
                        else _gpu_theta_shift(s0, theta0[i])
                    )
                    prev_t = 0.0
                    for jj in range(self.Nmaps):
                        if 2 * jj + 1 >= n_hits:
                            broken = True
                            break
                        r1 = particle_rows[2 * jj]
                        r2 = particle_rows[2 * jj + 1]
                        if r1[1] != 0.0 or r2[1] != 0.0:
                            broken = True
                            break
                        if (r1[0] - prev_t) > self.tmax or (
                            r2[0] - r1[0]
                        ) > self.tmax:
                            broken = True
                            break
                        th_hit = (
                            _wrap_theta(r2[3])
                            if wrap_theta
                            else float(r2[3] + theta_shift)
                        )
                        chi_new = chi(
                            th_hit,
                            r2[4],
                            self.helicity_M,
                            self.helicity_N,
                        )
                        eta_new = eta(
                            th_hit,
                            r2[4],
                            self.helicity_Mp,
                            self.helicity_Np,
                        )
                        if np.abs(chi_new - chis_traj[-1]) > 2 * np.pi:
                            warn(
                                "Barely trapped particle detected in trapped_map.",
                                stacklevel=2,
                            )
                            broken = True
                            break
                        s_traj.append(float(r2[2]))
                        chis_traj.append(chi_new)
                        etas_traj.append(eta_new)
                        t_traj.append(float(r2[0] - prev_t))
                        prev_t = float(r2[0])
                if not broken:
                    s_all.append(s_traj)
                    chis_all.append(chis_traj)
                    etas_all.append(etas_traj)
                    t_all.append(t_traj)
                    particle_DAs = []
                    particle_DA_times = []
                    if self.DA_poinc and da_values is not None:
                        n_valid_maps = len(s_traj) - 1
                        for eval_col, step in enumerate(self.WBA_transit_steps):
                            if step >= n_valid_maps:
                                break
                            particle_DAs.append(float(da_values[i, eval_col]))
                            particle_DA_times.append(step)
                    DA_all.append(particle_DAs)
                    DA_times.append(particle_DA_times)
            return s_all, chis_all, etas_all, t_all, DA_all, DA_times

        local_lists = _mpi_checked(
            self.comm, _build_local, label="GPU trapped Poincare post-processing"
        )
        return _gather_gpu_poincare_results(self.comm, local_lists)

    def compute_trapped_map(self):
        r"""
        Evaluates the trapped Poincare return map for the initialized particle
        positions.

        Returns:
            s_all : List of s coordinate lists, one per trajectory.
            chis_all : List of helical angle chi lists, one per trajectory.
            etas_all : List of mapping angle eta lists, one per trajectory.
            t_all : List of cumulative bounce-period time lists, one per trajectory.
            DA_all : List of WBA digit-accuracy lists, one per trajectory.
            DA_times : List of bounce indices at which DA was evaluated.
        """
        self.s_init, self.chis_init, self.etas_init = self.initialize_trapped_map()
        Ntrj = len(self.s_init)
        if is_gpu():
            return self._compute_trapped_map_gpu()
        _mpi_checked(
            self.comm,
            lambda: _validate_cpu_solver_options(self.solver_options, allow_axis=True),
            label="CPU trapped Poincare option validation",
        )

        first, last = parallel_loop_bounds(self.comm, Ntrj)

        def _run_local():
            s_all = []
            chis_all = []
            etas_all = []
            DA_all = []
            DA_times = []
            t_all = []
            for itrj in range(first, last):
                tr = [
                    self.s_init[itrj],
                    self.chis_init[itrj],
                    self.etas_init[itrj],
                ]
                s_traj = [tr[0]]
                chis_traj = [tr[1]]
                etas_traj = [tr[2]]
                t_traj = [0]
                broken = False
                particle_DAs = []
                particle_DA_times = []
                for jj in range(self.Nmaps):
                    try:
                        if self.DA_poinc:
                            if jj == 0:
                                tr, time1, Peta = self.trapped_map(tr)
                            else:
                                tr, time1, Peta_iter = self.trapped_map(tr)
                                Peta_iter[:, 0] += Peta[-1, 0]
                                Peta = np.vstack((Peta, Peta_iter[1:, :]))

                            tr, time2, Peta_iter = self.trapped_map(tr)
                            Peta_iter[:, 0] += Peta[-1, 0]
                            Peta = np.vstack((Peta, Peta_iter[1:, :]))
                        else:
                            # Apply trapped map twice to return to same vpar = 0 plane
                            tr, time1 = self.trapped_map(tr)
                            tr, time2 = self.trapped_map(tr)
                        if np.abs(tr[1] - chis_traj[-1]) > 2 * np.pi:
                            warn(
                                "Barely trapped particle detected in trapped_map.",
                                stacklevel=2,
                            )
                            broken = True
                            break
                        s_traj.append(tr[0])
                        chis_traj.append(tr[1])
                        etas_traj.append(tr[2])
                        t_traj.append(time1 + time2)
                        if self.DA_poinc and jj in self.WBA_transit_steps:
                            time_at_evaluation, DA_at_evaluation = return_DA(Peta)
                            particle_DAs.append(DA_at_evaluation)
                            particle_DA_times.append(jj)
                    except _SegmentStoppedError:
                        broken = True
                        # @NOTE: not returning DA
                        break
                if not broken:
                    s_all.append(s_traj)
                    chis_all.append(chis_traj)
                    etas_all.append(etas_traj)
                    t_all.append(t_traj)
                    DA_all.append(particle_DAs)
                    DA_times.append(particle_DA_times)
            return s_all, chis_all, etas_all, t_all, DA_all, DA_times

        local_lists = _mpi_checked(
            self.comm, _run_local, label="CPU trapped Poincare tracing"
        )
        return _gather_rank_lists(self.comm, *local_lists)

    def plot_poincare(
        self,
        ax=None,
        filename="trapped_poincare.pdf",
        convergence_test_indicies=None,
        DA_max=None,
    ):
        r"""
        Plot the trapped Poincare map and save to a file. It is recommended to only
        call this function on MPI rank 0.

        Args:
            ax : Matplotlib axis to plot on. If None, a new figure and axis are
                 created. A figure created here is closed before returning, so
                 that repeated calls do not accumulate figures in pyplot's
                 global registry. A figure supplied by the caller is left open.
            filename : Name of the file to save the plot
                       (default: 'trapped_poincare.pdf').
            convergence_test_indicies : List of trajectory indices to include in
                the plot. If None, all trajectories are plotted.
            DA_max : Maximum digit accuracy to display on the colorbar. If None
                     and chaos_detection=True, defaults to 7.
        Returns:
            ax : The Matplotlib axis containing the plot.
        """

        mpl.use("Agg")  # Don't use interactive backend

        cmap = _MAP_COLORMAP

        created_fig = None
        if ax is None:
            created_fig, ax = plt.subplots()
        fig = ax.get_figure()

        if convergence_test_indicies is None:
            convergence_test_indicies = list(range(len(self.s_all)))

        if self.DA_poinc:
            final_DAs = []
            # retrieve final DA for each trajectory if the particle is not lost
            # put it into a list
            for elem in self.DA_all:
                if len(elem) == self.nconvergence_points:
                    final_DAs.append(elem[self.nconvergence_points - 1])
                else:
                    final_DAs.append(np.nan)
            # normalized DA values for colormap
            if DA_max is None:
                DA_max = 7  # np.nanmax(final_DAs)

        def normalize(numbers):
            if not numbers:
                return []
            min_val, max_val = 0, DA_max
            normalized_numbers = [(x - min_val) / (max_val - min_val) for x in numbers]
            return normalized_numbers

        if self.DA_poinc:
            DA_norm_all = normalize(final_DAs)
            cmap_object = mpl.colormaps[cmap].resampled(len(self.DA_all) ** 2)

        ax.set_xlabel(r"$\eta$")
        ax.set_ylabel(r"$s$")
        ax.set_xlim([0, 2 * np.pi])
        ax.set_ylim([0, 1])
        for i in range(len(self.etas_all)):
            if self.DA_poinc:
                ax.scatter(
                    np.mod(self.etas_all[i], 2 * np.pi),
                    self.s_all[i],
                    marker="o",
                    s=0.5,
                    c=cmap_object(DA_norm_all[i]),
                    edgecolors="none",
                )
            else:
                ax.scatter(
                    np.mod(self.etas_all[i], 2 * np.pi),
                    self.s_all[i],
                    marker="o",
                    s=0.5,
                    edgecolors="none",
                )
        if self.DA_poinc:
            # make colorbar for DA values
            max_val = DA_max
            norm = plt.Normalize(0, max_val)
            fig.colorbar(
                ScalarMappable(norm=norm, cmap=mpl.colormaps[cmap]),
                ax=ax,
                orientation="vertical",
                label="Digit Accuracy",
            )
        fig.savefig(filename)

        if created_fig is not None:
            plt.close(created_fig)

        return ax

    def get_poincare_data(self):
        """
        Return the Poincare map data.

        Returns:
            s_all, chis_all, etas_all, t_all : Lists of trajectory data.
        """
        return self.s_all, self.chis_all, self.etas_all, self.t_all

    def compute_frequencies(self):
        """
        Compute the trapped particle eta and bounce frequencies and mean
        radial position.
        The frequency is only computed if the trajectory has completed at least
        one full Poincare return map before the trajectory is terminated due to
        a time limit or stopping criterion. Since the frequency will depend on
        field-line label and trapping well in a general 3D field, an average is
        taken over all trajectories initialized on the same flux surface and
        all Poincare return maps along each trajectory.
        Since the frequency profile will flatten in a phase-space island, it is
        sometimes easier to interpret the frequency profile in a field with
        enforced quasisymmetry (i.e., initialize BoozerRadialInterpolant with N
        prescribed).

        Returns:
            omega_eta : List of mapping angle eta frequencies.
            omega_b : List of bounce frequencies.
            init_s : List of initial s values for each trajectory.
        """
        if self.solver_options["axis"] != 0:
            raise ValueError(
                'ODE solver must integrate with solver_options["axis"]=0 to '
                "compute trapped frequencies."
            )

        omega_eta = []
        omega_b = []
        init_s = []
        for s_traj, _chi_traj, eta_traj, t_traj in zip(
            self.s_all, self.chis_all, self.etas_all, self.t_all
        ):
            if (
                len(s_traj) < 2
            ):  # Need at least one full Poincare return maps to compute frequency
                continue
            delta_eta = np.array(eta_traj[1::]) - np.array(eta_traj[0:-1])
            delta_t = t_traj[1::]

            # Average over wells along one field line
            omega_eta.append(np.mean(delta_eta) / np.mean(delta_t))
            omega_b.append(2 * np.pi / np.mean(delta_t))  # bounce frequency
            init_s.append(np.mean(s_traj))

        omega_eta = np.array(omega_eta)
        omega_b = np.array(omega_b)
        init_s = np.array(init_s)

        s_prof = np.unique(init_s)
        omega_eta_prof = np.zeros((len(s_prof),))
        omega_b_prof = np.zeros((len(s_prof),))

        # Average over field-line label
        for i, s in enumerate(s_prof):
            omega_eta_prof[i] = np.mean(omega_eta[np.where(init_s == s)])
            omega_b_prof[i] = np.mean(omega_b[np.where(init_s == s)])

        return omega_eta_prof, omega_b_prof, s_prof


class PassingPerturbedPoincare:
    def __init__(
        self,
        saw,
        sign_vpar,
        mass,
        charge,
        helicity_M,
        helicity_N,
        helicity_Mp=None,
        helicity_Np=None,
        Eprime=None,
        mu=None,
        Ekin=None,
        p0=None,
        lam=None,
        ns_poinc=None,
        nchi_poinc=None,
        chaos_detection=False,
        nconvergence_points=None,
        s_init=None,
        chis_init=None,
        Nmaps=500,
        comm=None,
        tmax=1e-2,
        dt_save=1e-6,
        solver_options=None,
        backgrounds=None,
        rng_seed=0,
    ):
        """
        Initialize the PassingPerturbedPoincare class, which computes the
        Poincare return map for passing particles in a ShearAlfvenHarmonic
        magnetic field.

        The field strength contours are assumed to have helicity (M,N) in
        Boozer coordinates such that the field strength can be expressed as
        B(s,chi), where chi = M*theta - N*zeta is the helical angle.
        The mapping coordinate, eta, is chosen based on the helicity of the
        field strength contours: if M = 0 (e.g., QP or OP), then eta=theta is
        used, if N = 0 (e.g., QA/OA, QH/OA), then eta = zeta is used.

        The ShearAlfvenHarmonic can then be expressed in terms of the mapping
        coordinates with phase, m'*chi - n'*eta + omega * t.

        The map is evaluated by integrating the guiding center equations from
        the eta - omega/n' * t = 0 plane until the trajectory returns to the
        same plane.

        The map is well-defined (i.e., trajectories don't cross in the
        (s,chi=M*theta - N*zeta) plane) if the unperturbed field is
        quasisymmetric with helicity (M,N). However, the map can still be
        computed for a non-quasisymmetric field, but the trajectories may
        cross in the (s,chi) plane.

        The constants of motion are the magnetic moment, mu = vperp^2/(2 B),
        and the shifted energy, Eprime = n' * E - omega * p_eta, E is the
        total energy, and p_eta is the canonical momentum.

        These constants of motion can be prescribed directly with the Eprime
        and mu parameters. Alternatively, they can be computed from the
        prescribed pitch-angle variable, lam = vperp^2/(v^2 B), total
        unperturbed kinetic energy, Ekin, and a given point p0 in Boozer
        coordinates.

        Args:
            saw : An instance of ShearAlfvenHarmonic or ShearAlfvenWavesSuperposition.
            sign_vpar : Sign of the parallel velocity, either -1 or +1.
            mass : Mass of the particle.
            charge : Charge of the particle.
            helicity_M : Poloidal helicity of the magnetic field.
            helicity_N : Toroidal helicity of the magnetic field.
            helicity_Mp : Poloidal helicity of the phase variable eta.
            Defaults to None. If no value is given, Mp and Np are determined
            by field helicity.
            helicity_Np : Toroidal helicity of the phase variable eta.
            Defaults to None. If no value is given, Mp and Np are determined by field
            helicity.
            Eprime: Shifted energy, Eprime = n' * E - omega * p_eta.
            mu: Magnetic moment, mu = vperp^2/(2 B).
            Ekin: Total unperturbed kinetic energy of the particle, used to
                compute Eprime if not provided.
            p0: Initial point in Boozer coordinates for evaluation of Eprime.
            lam: Pitch angle variable, lambda = vperp^2/(v^2 B), used to
                compute mu if not provided.
            s_init : List of initial s coordinates for the Poincare map.
                (default: None, ns_poinc is used instead)
            chis_init : List of initial chi coordinates for the Poincare map.
                (default: None, nchi_poinc is used instead)
            ns_poinc : Number of initial conditions in s for Poincare plot
                (default: 120).
            nchi_poinc : Number of initial conditions in chi for Poincare plot
                (default: 2).
            Nmaps : Number of Poincare return maps to compute for each initial
                condition (default: 500).
            chaos_detection : If True, compute the Weighted Birkhoff Average
                (WBA) digit accuracy along each trajectory (default: False).
            nconvergence_points : Integer value indicating the number of Weighted
                Birkhoff Average evaluations to assess convergence.
            comm : MPI communicator for parallel execution (default: None).
            tmax : Maximum integration time for each segment of the Poincare
                map (default: 1e-2 s).
            dt_save : Save interval for the ODE solver along each trajectory
                (default: 1e-6 s).
            solver_options : Dictionary of options to pass to the ODE solver
                (default: {}).
            backgrounds : Optional thermal background or list of them for
                Monte Carlo Coulomb collisions (default: None).
            rng_seed : Base collision RNG seed (default: 0).

        Notes:
            When GPU tracing is active via
            ``firm3d.set_device("gpu", precision="double")``, harmonics may use
            distinct finite non-zero ``omega`` values and arbitrary finite
            initial ``phase`` offsets, and ``chaos_detection=True`` samples
            ``p_eta`` on one continuous uniform ``k * dt_save`` grid from
            ``t = 0`` rather than stitching separate per-map CPU segments.
        """
        self.comm = comm
        solver_options = {} if solver_options is None else solver_options

        def _prepare():
            if get_gpu_backend().is_catapult_perturbed_field(saw):
                raise TypeError(
                    "PassingPerturbedPoincare expects a ShearAlfvenHarmonic or "
                    f"ShearAlfvenWavesSuperposition, not {type(saw).__name__}; call "
                    "firm3d.set_device('gpu', precision='double') to run on the GPU."
                )
            if not isinstance(saw, _SAW_HARMONIC_TYPES) and not isinstance(
                saw, ShearAlfvenWavesSuperposition
            ):
                raise TypeError(
                    "Expected saw to be an instance of ShearAlfvenHarmonic "
                    "or ShearAlfvenWavesSuperposition"
                )

            if not isinstance(saw, _SAW_HARMONIC_TYPES):
                dominant_saw = _saw_waves(saw)[0]
                warn(
                    "Expected saw to be an instance of ShearAlfvenHarmonic - "
                    "Perturbed Energy Invariant may not be valid.",
                    stacklevel=2,
                )
            else:
                dominant_saw = None
            if sign_vpar not in [-1, 1]:
                raise ValueError("sign_vpar should be either -1 or +1")

            self.saw = saw
            self.B0 = saw.B0
            self._orig_saw_phases = [float(wave.phase) for wave in _saw_waves(saw)]
            (
                self.helicity_M, self.helicity_N, self.helicity_Mp, self.helicity_Np
            ) = _validate_wba_helicity(helicity_M, helicity_N, helicity_Mp, helicity_Np)
            self.mass = mass
            self.charge = charge
            self.sign_vpar = sign_vpar

            self.chaos_detection = chaos_detection
            if chaos_detection:
                if nconvergence_points is None or nconvergence_points == 1:
                    self.nconvergence_points = 1
                    self.WBA_transit_steps = [Nmaps - 1]
                else:
                    self.nconvergence_points = nconvergence_points
                    # set list of transits for each WBA evaluation
                    transits_per_average = int(Nmaps / (nconvergence_points))
                    self.WBA_transit_steps = np.linspace(
                        transits_per_average,
                        Nmaps - 1,
                        num=nconvergence_points,
                        dtype=int,
                    ).tolist()
            else:
                self.nconvergence_points = 1
                self.WBA_transit_steps = [0]

            if s_init is not None and chis_init is not None:
                self.s_init = s_init
                self.chis_init = chis_init
            else:
                self.ns_poinc = 120 if ns_poinc is None else ns_poinc
                self.nchi_poinc = 2 if nchi_poinc is None else nchi_poinc
            self.Nmaps = Nmaps
            self.tmax = tmax
            self.dt_save = dt_save
            self.solver_options = solver_options
            self.backgrounds = backgrounds
            self.rng_seed = rng_seed

            # if using a ShearAlfvenWavesSuperposition, use the test_saw for
            # computing Eprime, Phin, Phim, and omega as the largest mode
            # this does not produce a poincare plot in the strict sense,
            # but you will be unable to visualize surfaces
            if dominant_saw is None:
                self.Phin = saw.Phin
                self.Phim = saw.Phim
                self.omega = saw.omega
            else:
                self.Phin = dominant_saw.Phin
                self.Phim = dominant_saw.Phim
                self.omega = dominant_saw.omega

            denom = (
                self.helicity_Np * self.helicity_M - self.helicity_N * self.helicity_Mp
            )
            self.nprime = (
                self.Phim * self.helicity_N - self.Phin * self.helicity_M
            ) / denom

            if Eprime is not None and mu is not None:
                self.Eprime = Eprime
                self.mu = mu
                self.Ekin = None
                self._ekin_provided = False
                return None
            if Ekin is None or lam is None or p0 is None:
                raise ValueError(
                    "Either Eprime and mu must be provided, or Ekin, lam, and p0 "
                    "must be provided."
                )

            point = np.asarray(p0, dtype=np.float64)
            if point.shape not in ((1, 3), (1, 4)):
                raise ValueError("p0 must contain a single (s, theta, zeta) point.")
            self.v0 = np.sqrt(2 * Ekin / mass)
            self.mu = 0.5 * lam * self.v0**2
            self.Ekin = Ekin
            self._ekin_provided = True
            return point

        point = _mpi_checked(
            self.comm, _prepare, label="PassingPerturbedPoincare constructor"
        )
        _sync_and_warm_mpi_interp(
            self.comm, self.B0, _PETA_STATUS, "PassingPerturbedPoincare energy setup"
        )

        def _set_initial_energy():
            if point is None:
                return
            with field_eval_lock(self.B0):
                self.B0.set_points(point[:, :3])
                modB = self.B0.modB()[0, 0]
                pitch_factor = 1 - lam * modB
                if pitch_factor < 0:
                    raise ValueError(
                        "Invalid parameter p0: 1 - lambda * modB must be non-negative."
                    )
                vpar = sign_vpar * self.v0 * np.sqrt(pitch_factor)
                Peta0 = compute_peta(
                    self.B0, point, vpar, mass, charge, self.helicity_M, self.helicity_N
                )
            Peta0_arr = np.asarray(Peta0)
            if Peta0_arr.size != 1:
                raise ValueError(
                    f"Peta0 must be scalar-like (size 1), got shape "
                    f"{Peta0_arr.shape} and size {Peta0_arr.size}"
                )
            self.Eprime = float(self.nprime * Ekin - self.omega * Peta0_arr.item())

        _mpi_checked(
            self.comm,
            _set_initial_energy,
            label="PassingPerturbedPoincare energy setup",
        )

        # Initialize the passing map
        self.s_init, self.chis_init, self.vpars_init = self.initialize_passing_map()
        # If Ekin is not provided, compute it from the initial parallel velocity
        # this is only used for computing maximum time step in the ODE solver
        if self.Ekin is None and len(self.vpars_init) > 0:
            self.Ekin = 0.5 * self.mass * self.vpars_init[0] ** 2

        (
            self.s_all,
            self.chis_all,
            self.etas_all,
            self.vpars_all,
            self.t_all,
            self.DA_all,
            self.DA_times,
        ) = self.compute_passing_map()

    def initialize_passing_map(self):
        """
        Generate initial conditions (s, chi, vpar) on the eta = 0 plane such
        that the shifted energy invariant equals self.Eprime.

        Returns:
            s_init : List of initial s coordinates.
            chis_init : List of initial chi = M*theta - N*zeta coordinates.
            vpars_init : List of initial parallel velocities.
        """

        _sync_and_warm_mpi_interp(
            self.comm,
            self.B0,
            _perturbed_seed_status(self.B0),
            "PassingPerturbedPoincare initialization",
        )

        def _seed_local():
            # Create mesh grid if not provided directly
            if not hasattr(self, "s_init") or not hasattr(self, "chis_init"):
                s = np.linspace(0, 1, self.ns_poinc + 1, endpoint=False)[1::]
                chis = np.linspace(0, 2 * np.pi, self.nchi_poinc)
                s, chis = np.meshgrid(s, chis)
                s = s.flatten()
                chis = chis.flatten()
            else:
                s = self.s_init
                chis = self.chis_init

            first, last = parallel_loop_bounds(self.comm, len(s))
            # For each point, find value of vpar such that lambda = vperp^2/(v^2 B)
            s_init = []
            chis_init = []
            vpars_init = []
            with field_eval_lock(self.B0):
                for i in range(first, last):
                    theta, zeta = chi_eta_to_theta_zeta(
                        chis[i],
                        0,
                        self.helicity_M,
                        self.helicity_N,
                        self.helicity_Mp,
                        self.helicity_Np,
                    )
                    point = np.array([s[i], theta, zeta])
                    vpar = _solve_vpar_perturbed(
                        self.B0,
                        self.saw,
                        point,
                        self.helicity_M,
                        self.helicity_N,
                        self.helicity_Np,
                        self.helicity_Mp,
                        self.mass,
                        self.nprime,
                        self.omega,
                        self.charge,
                        self.Eprime,
                        self.mu,
                        self.sign_vpar,
                    )
                    if np.isnan(vpar):
                        continue
                    s_init.append(s[i])
                    chis_init.append(chis[i])
                    vpars_init.append(float(vpar))

            return s_init, chis_init, vpars_init

        local = _mpi_checked(
            self.comm, _seed_local, label="PassingPerturbedPoincare initial conditions"
        )
        return _gather_map_initial_conditions(self.comm, *local)

    def passing_map(self, point, t, eta0, mu=None, rng_seed=None):
        r"""
        Integrates the GC equations from the provided point on the eta -
        omega/n' * t plane to the next intersection with this plane. An
        assumption is made that the particle is passing, so a RuntimeError
        is raised if the particle mirrors.

        Since the phase of the ShearAlfvenWave depends on time, the initial
        time, t, is passed as an argument.

        Args:
            point : A numpy array of shape (3,) containing the initial
                coordinates (s,chi,vpar).
            t : Initial time at which the map is evaluated
            eta0 : Initial eta coordinate at which the map is evaluated
            mu : Optional magnetic moment for this segment; used only with
                collisions, where mu changes between segments.
            rng_seed : Optional collision RNG seed for this segment.
        Returns:
            point : A numpy array of shape (3,) containing the coordinates
                (s,chi,vpar).
            time : The time at which the trajectory returns to the eta -
                omega/n' * t plane.
            eta : The eta coordinate when the trajectory returns to the plane.
            Peta : Only returned when self.chaos_detection is True. A numpy array
                of shape (N, 2) containing trajectory time and the canonical
                momentum p_eta along the trajectory.
        """
        local_saw = _saw_at_time(self.saw, t, self._orig_saw_phases)
        theta, zeta = chi_eta_to_theta_zeta(
            point[1],
            eta0,
            self.helicity_M,
            self.helicity_N,
            self.helicity_Mp,
            self.helicity_Np,
        )
        points = np.zeros((1, 3))
        points[:, 0] = point[0]
        points[:, 1] = theta
        points[:, 2] = zeta

        if self.helicity_M != 0:
            phases = [zeta * self.nprime]
            n_zetas = [self.nprime]
            m_thetas = [0]
            omegas = [self.omega]
        else:
            phases = [theta * self.nprime]
            n_zetas = [0]
            m_thetas = [self.nprime]
            omegas = [self.omega]
        if self.backgrounds is None:
            res_tys, res_hits = trace_particles_boozer_perturbed(
                perturbed_field=local_saw,
                stz_inits=points,
                parallel_speeds=[point[2]],
                mus=[self.mu if mu is None else mu],
                tmax=self.tmax,
                mass=self.mass,
                charge=self.charge,
                Ekin=self.Ekin if self._ekin_provided else None,
                dt_save=self.dt_save,
                phases=phases,
                n_zetas=n_zetas,
                m_thetas=m_thetas,
                omegas=omegas,
                vpars=[0],
                axis=0,
                stopping_criteria=[
                    MinToroidalFluxStoppingCriterion(0.01),
                    MaxToroidalFluxStoppingCriterion(0.99),
                ],
                forget_exact_path=not self.chaos_detection,
                vpars_stop=True,
                phases_stop=True,
                **self.solver_options,
            )
        else:
            res_tys, res_hits = trace_particles_boozer_perturbed_with_collisions(
                local_saw,
                points,
                [point[2]],
                [self.mu if mu is None else mu],
                self.backgrounds,
                tmax=self.tmax,
                mass=self.mass,
                charge=self.charge,
                phases=phases,
                n_zetas=n_zetas,
                m_thetas=m_thetas,
                omegas=omegas,
                vpars=[0],
                axis=0,
                stopping_criteria=[
                    MinToroidalFluxStoppingCriterion(0.01),
                    MaxToroidalFluxStoppingCriterion(0.99),
                ],
                vpars_stop=True,
                phases_stop=True,
                rng_seed=0 if rng_seed is None else int(rng_seed),
                **_cpu_collision_options(
                    self.solver_options,
                    allow_axis=False,
                    perturbed_field_type=self.B0.field_type,
                ),
            )
        if len(res_hits[0]) == 0:
            raise _SegmentStoppedError("No stopping criterion reached in passing_map.")

        res_hit = res_hits[0][0, :]  # Only check the first hit or stopping criterion
        if self.backgrounds is not None:
            self._last_collision_hit = res_hit.copy()

        # Check that the phases plane was hit (index 0 for first phase)
        if res_hit[1] == 0:
            if float(res_hit[0]) > self.tmax:
                raise _SegmentStoppedError(
                    "Poincare crossing exceeded tmax in passing_map."
                )
            point[0] = res_hit[2]
            point[1] = chi(res_hit[3], res_hit[4], self.helicity_M, self.helicity_N)
            point[2] = res_hit[5]
        else:
            raise _SegmentStoppedError(
                "Alternative stopping criterion reached in passing_map."
            )

        if not self.chaos_detection:
            return (
                point,
                res_hit[0] + t,
                eta(res_hit[3], res_hit[4], self.helicity_Mp, self.helicity_Np),
            )
        else:
            # define trajectories
            time_momentum = res_tys[0][:, 0]
            s_path = res_tys[0][:, 1]
            theta_path = res_tys[0][:, 2]
            zeta_path = res_tys[0][:, 3]
            vpar_path = res_tys[0][:, 4]

            # set points for trajectories:
            points_traj = np.zeros((len(time_momentum), 4))
            points_traj[:, 0] = s_path
            points_traj[:, 1] = theta_path
            points_traj[:, 2] = zeta_path
            points_traj[:, 3] = time_momentum

            Peta = compute_peta(
                local_saw,
                points_traj,
                vpar_path,
                self.mass,
                self.charge,
                self.helicity_M,
                self.helicity_N,
                helicity_Mp=self.helicity_Mp,
                helicity_Np=self.helicity_Np,
            )
            Peta = np.column_stack((time_momentum, Peta))
            return (
                point,
                res_hit[0] + t,
                eta(res_hit[3], res_hit[4], self.helicity_Mp, self.helicity_Np),
                Peta,
            )

    def _compute_passing_map_gpu(self):
        """Evaluate all perturbed return maps in one batched GPU launch."""
        Ntrj = len(self.s_init)
        backend = get_gpu_backend()
        gpu_tol, mode, _ = _prepare_gpu_poincare_options(
            self.solver_options,
            chaos_detection=self.chaos_detection,
            comm=self.comm,
            allow_axis=False,
            allow_lowercase_ode_solver=self.backgrounds is not None,
            backgrounds=self.backgrounds,
            mass=self.mass,
            charge=self.charge,
            perturbed_field_type=self.B0.field_type,
            perturbed=True,
        )
        if self.chaos_detection and self.Nmaps > 0:
            hM, hN, hMp, hNp = _mpi_checked(
                self.comm,
                lambda: _validate_wba_helicity(
                    self.helicity_M,
                    self.helicity_N,
                    self.helicity_Mp,
                    self.helicity_Np,
                ),
                label="GPU perturbed Poincare helicity validation",
            )
        cfield = _mpi_checked(
            self.comm,
            lambda: get_catapult_perturbed_field(
                self.saw, mode=mode, precision="double", comm=self.comm
            ),
            label="GPU perturbed Poincare field setup",
        )
        if self.chaos_detection and self.Nmaps > 0:
            _warm_wba_radial_cells(
                cfield,
                self.comm,
                perturbed=True,
                need_I=(hN != 0),
                label="GPU perturbed Poincare WBA radial setup",
            )
        def _phase_plane():
            # Pack the phase-plane reference and the Cartesian scratch arrays
            # inside the wrapped callback so a rank-local failure cannot strand
            # peers in the later launch collective.
            s_all_arr = np.asarray(self.s_init, dtype=np.float64)
            theta_all, zeta_all = chi_eta_to_theta_zeta(
                np.asarray(self.chis_init, dtype=np.float64),
                np.zeros(Ntrj, dtype=np.float64),
                self.helicity_M,
                self.helicity_N,
                self.helicity_Mp,
                self.helicity_Np,
            )
            if self.helicity_M != 0:
                ref = float(zeta_all[0]) if Ntrj > 0 else 0.0
                if Ntrj > 0 and not np.all(zeta_all == ref):
                    raise NotImplementedError(
                        "GPU perturbed Poincare tracing needs every "
                        "particle to start on the exact same zeta phase plane."
                    )
                return (
                    [ref * self.nprime],
                    [float(self.nprime)],
                    [0.0],
                    theta_all,
                    zeta_all,
                )
            if Ntrj > 0:
                s_pos = np.maximum(s_all_arr, 0.0)
                theta_kernel = np.arctan2(
                    s_pos * np.sin(theta_all), s_pos * np.cos(theta_all)
                )
                ref_kernel = float(theta_kernel[0])
                if not np.all(theta_kernel == ref_kernel):
                    raise NotImplementedError(
                        "GPU perturbed Poincare tracing needs every particle "
                        "to start on the exact same theta phase plane."
                    )
            else:
                ref_kernel = 0.0
            return (
                [ref_kernel * self.nprime],
                [0.0],
                [float(self.nprime)],
                theta_all,
                zeta_all,
            )

        phases, n_zetas, m_thetas, theta_all, zeta_all = _mpi_checked(
            self.comm, _phase_plane, label="GPU perturbed Poincare phase plane"
        )

        def _run_launch():
            # Pack the local shard inside the wrapped callback so a rank-local
            # failure is reported before any peer enters a GPU launch.
            omegas = [float(self.omega)]
            first, last = parallel_loop_bounds(self.comm, Ntrj)
            n_local = last - first
            s_local = np.asarray(self.s_init[first:last], dtype=np.float64)
            chi_local = np.asarray(self.chis_init[first:last], dtype=np.float64)
            vp_local = np.asarray(self.vpars_init[first:last], dtype=np.float64)
            theta0 = np.asarray(theta_all[first:last], dtype=np.float64)
            zeta0 = np.asarray(zeta_all[first:last], dtype=np.float64)
            stz_inits = np.column_stack((s_local, theta0, zeta0))
            if self.Nmaps > 0 and n_local > 0:
                if self.chaos_detection:
                    wba = backend.trace_wba_boozer_perturbed_gpu(
                        cfield,
                        stz_inits,
                        vp_local,
                        np.full(n_local, self.mu, dtype=np.float64),
                        tmax=float(self.Nmaps) * float(self.tmax),
                        dt_save=self.dt_save,
                        helicity_M=hM,
                        helicity_N=hN,
                        helicity_Mp=hMp,
                        helicity_Np=hNp,
                        eval_mode=1,
                        eval_indices=self.WBA_transit_steps,
                        hits_per_map=1,
                        seg_tmax=self.tmax,
                        record_energy=False,
                        mass=self.mass,
                        charge=self.charge,
                        Ekin=self.Ekin if self._ekin_provided else None,
                        tol=gpu_tol,
                        phases=phases,
                        n_zetas=n_zetas,
                        m_thetas=m_thetas,
                        omegas=omegas,
                        vpars=[0.0],
                        max_hits=int(self.Nmaps),
                        s_min=0.01,
                        s_max=0.99,
                        phases_stop=False,
                        vpars_stop=True,
                        vram_budget_bytes=self.solver_options.get("vram_budget_bytes"),
                    )
                    return (
                        n_local,
                        s_local,
                        chi_local,
                        vp_local,
                        theta0,
                        wba[1],
                        wba[2],
                        wba,
                    )
                _, h, c = backend.trace_poincare_boozer_perturbed_gpu(
                    cfield,
                    stz_inits,
                    vp_local,
                    np.full(n_local, self.mu, dtype=np.float64),
                    tmax=float(self.Nmaps) * float(self.tmax),
                    mass=self.mass,
                    charge=self.charge,
                    Ekin=self.Ekin if self._ekin_provided else None,
                    tol=gpu_tol,
                    phases=phases,
                    n_zetas=n_zetas,
                    m_thetas=m_thetas,
                    omegas=omegas,
                    vpars=[0.0],
                    max_hits=int(self.Nmaps),
                    s_min=0.01,
                    s_max=0.99,
                    phases_stop=False,
                    vpars_stop=True,
                    backgrounds=self.backgrounds,
                    rng_seed=int(self.rng_seed) + first,
                )
                return (
                    n_local,
                    s_local,
                    chi_local,
                    vp_local,
                    theta0,
                    h,
                    c,
                    None,
                )
            return (
                n_local,
                s_local,
                chi_local,
                vp_local,
                theta0,
                None,
                None,
                None,
            )

        (
            n_local,
            s_local,
            chi_local,
            vp_local,
            theta0,
            hits,
            counts,
            wba,
        ) = _mpi_checked(
            self.comm, _run_launch, label="GPU perturbed Poincare launch"
        )

        def _build_local():
            s_all = []
            chis_all = []
            etas_all = []
            vpars_all = []
            t_all = []
            DA_all = []
            DA_times = []
            da_values = None if wba is None else wba[5]
            for i in range(n_local):
                s0 = float(s_local[i])
                chi0 = float(chi_local[i])
                vp0 = float(vp_local[i])
                s_traj = [s0]
                chis_traj = [chi0]
                eta_traj = [0]
                vpars_traj = [vp0]
                t_traj = [0]
                if hits is not None:
                    theta_shift = _gpu_theta_shift(s0, theta0[i])
                    prev_t = 0.0
                    particle_rows = (
                        hits[i]
                        if counts is None
                        else hits[i, : int(counts[i])]
                    )
                    for row in particle_rows:
                        if row[1] != 0.0:
                            break
                        if float(row[0] - prev_t) > self.tmax:
                            break
                        th_hit = float(row[3] + theta_shift)
                        ze_hit = float(row[4])
                        s_traj.append(float(row[2]))
                        chis_traj.append(
                            chi(th_hit, ze_hit, self.helicity_M, self.helicity_N)
                        )
                        eta_traj.append(
                            eta(th_hit, ze_hit, self.helicity_Mp, self.helicity_Np)
                        )
                        vpars_traj.append(float(row[5]))
                        t_traj.append(float(row[0]))
                        prev_t = float(row[0])
                s_all.append(s_traj)
                chis_all.append(chis_traj)
                etas_all.append(eta_traj)
                vpars_all.append(vpars_traj)
                t_all.append(t_traj)
                particle_DAs = []
                particle_DA_times = []
                if self.chaos_detection and da_values is not None:
                    n_valid_maps = len(s_traj) - 1
                    for eval_col, step in enumerate(self.WBA_transit_steps):
                        if step >= n_valid_maps:
                            break
                        particle_DAs.append(float(da_values[i, eval_col]))
                        particle_DA_times.append(step)
                    if n_valid_maps < self.Nmaps:
                        particle_DAs.append(np.nan)
                        particle_DA_times.append(np.nan)
                DA_all.append(particle_DAs)
                DA_times.append(particle_DA_times)
            return s_all, chis_all, etas_all, vpars_all, t_all, DA_all, DA_times

        local_lists = _mpi_checked(
            self.comm,
            _build_local,
            label="GPU perturbed Poincare post-processing",
        )
        return _gather_gpu_poincare_results(self.comm, local_lists)

    def compute_passing_map(self):
        r"""
        Evaluates the passing Poincare return map for the initialized particle
        positions.

        Returns:
            s_all : List of s coordinate lists, one per trajectory.
            chis_all : List of chi coordinate lists, one per trajectory.
            etas_all : List of eta coordinate lists, one per trajectory.
            vpars_all : List of parallel velocity lists, one per trajectory.
            t_all : List of cumulative transit time lists, one per trajectory.
            DA_all : List of WBA digit-accuracy lists, one per trajectory.
            DA_times : List of transit indices at which DA was evaluated.
        """
        Ntrj = len(self.s_init)
        if is_gpu():
            return self._compute_passing_map_gpu()
        if self.backgrounds is not None:
            _validate_cpu_collisional_setup(
                self.backgrounds,
                self.solver_options,
                mass=self.mass,
                charge=self.charge,
                chaos_detection=self.chaos_detection,
                allow_axis=False,
                comm=self.comm,
                label="CPU collisional perturbed passing Poincare validation",
                perturbed_field_type=self.B0.field_type,
            )
        else:
            _mpi_checked(
                self.comm,
                lambda: _validate_cpu_solver_options(
                    self.solver_options, allow_axis=False
                ),
                label="CPU perturbed passing Poincare option validation",
            )

        first, last = parallel_loop_bounds(self.comm, Ntrj)

        def _run_local():
            s_all = []
            chis_all = []
            etas_all = []
            vpars_all = []
            t_all = []
            DA_all = []
            DA_times = []
            for itrj in range(first, last):
                tr = [
                    self.s_init[itrj],
                    self.chis_init[itrj],
                    self.vpars_init[itrj],
                ]
                s_traj = [tr[0]]
                chis_traj = [tr[1]]
                eta_traj = [0]
                vpars_traj = [tr[2]]
                t_traj = [0]
                particle_DAs = []
                particle_DA_times = []
                mu_cur = self.mu
                seed = int(self.rng_seed) + itrj * max(int(self.Nmaps), 1)
                for jj in range(self.Nmaps):
                    try:
                        if self.backgrounds is None:
                            if self.chaos_detection:
                                if jj == 0:
                                    tr, time, eta, Peta = self.passing_map(
                                        tr, t_traj[-1], eta_traj[-1]
                                    )
                                else:
                                    tr, time, eta, Peta_iter = self.passing_map(
                                        tr, t_traj[-1], eta_traj[-1]
                                    )
                                    Peta_iter[:, 0] += Peta[-1, 0]
                                    Peta = np.vstack((Peta, Peta_iter[1:, :]))
                            else:
                                tr, time, eta = self.passing_map(
                                    tr, t_traj[-1], eta_traj[-1]
                                )
                        else:
                            tr, time, eta = self.passing_map(
                                tr,
                                t_traj[-1],
                                eta_traj[-1],
                                mu=mu_cur,
                                rng_seed=seed + jj,
                            )
                            hit = self._last_collision_hit
                            with field_eval_lock(self.B0):
                                self.B0.set_points(
                                    np.array(
                                        [[hit[2], hit[3], hit[4]]], dtype=np.float64
                                    )
                                )
                                modB = abs(self.B0.modB()[0, 0])
                            mu_cur = max(hit[6] ** 2 - hit[5] ** 2, 0.0) / (
                                2.0 * modB
                            )
                        s_traj.append(tr[0])
                        chis_traj.append(tr[1])
                        vpars_traj.append(tr[2])
                        t_traj.append(time)
                        eta_traj.append(eta)
                        if self.chaos_detection and jj in self.WBA_transit_steps:
                            time_at_evaluation, DA_at_evaluation = return_DA(Peta)
                            particle_DAs.append(DA_at_evaluation)
                            particle_DA_times.append(jj)
                    except _SegmentStoppedError:
                        if self.chaos_detection:
                            particle_DAs.append(np.nan)
                            particle_DA_times.append(np.nan)
                        break
                DA_all.append(particle_DAs)
                DA_times.append(particle_DA_times)
                s_all.append(s_traj)
                chis_all.append(chis_traj)
                etas_all.append(eta_traj)
                vpars_all.append(vpars_traj)
                t_all.append(t_traj)
            return s_all, chis_all, etas_all, vpars_all, t_all, DA_all, DA_times

        local_lists = _mpi_checked(
            self.comm, _run_local, label="CPU perturbed passing Poincare tracing"
        )
        return _gather_rank_lists(self.comm, *local_lists)

    def convergence_plot(
        self,
        ax=None,
        convergence_test_indicies=None,
        DA_max=7,
        filename="DA_convergence.pdf",
    ):
        r"""
        Plot the convergence of the Weighted Birkhoff Average for the trajectories
        specified by `convergence_test_indicies` and save to a file. It is recommended
        to only call this function on MPI rank 0.
        Args:
            convergence_test_indicies : Indices of initial conditions to show in DA
                convergence plot.
            DA_max : Maximum value of Digit Accuracy to show on colorbar
            filename : Name of the file to save the plot (default: 'DA_convergence.pdf
        Returns:
            fig, ax : The Matplotlib figure and axis containing the plot.
        """
        if not self.chaos_detection or self.nconvergence_points <= 1:
            raise ValueError(
                "Convergence plot is only meaningful if chaos_detection is True and "
                "nconvergence_points is greater than 1."
            )

        mpl.use("Agg")  # Don't use interactive backend

        if convergence_test_indicies is None:
            convergence_test_indicies = list(range(len(self.s_all)))

        created_fig = None
        if ax is None:
            created_fig, ax = plt.subplots()
        fig = ax.get_figure()

        if self.chaos_detection and self.nconvergence_points > 1:
            s_itrj_map = {}
            for itrj in convergence_test_indicies:
                s_itrj_map[itrj] = self.s_all[itrj][0]

            min_s = min(list(s_itrj_map.values()))
            max_s = max(list(s_itrj_map.values()))
            s_lst_true = list(s_itrj_map.values())
            cmap_s = mpl.colormaps["copper"].resampled(len(s_lst_true) ** 2)

        ax.set_ylabel(r"Digit Accuracy")
        ax.set_xlabel(r"Toroidal Periods")

        for itrj in s_itrj_map:
            ax.plot(
                self.DA_times[itrj],
                self.DA_all[itrj],
                color=cmap_s((s_itrj_map[itrj] - min_s) / (max_s - min_s)),
                alpha=0.75,
                label=f"{s_itrj_map[itrj]}",
            )
        norm = plt.Normalize(min(s_lst_true), max(s_lst_true))
        fig.colorbar(
            ScalarMappable(norm=norm, cmap=cmap_s),
            ax=ax,
            orientation="vertical",
            label="$s$",
        )

        fig.tight_layout()
        fig.savefig(filename[:-4] + "_convergence.pdf")

        if created_fig is not None:
            plt.close(created_fig)

        return ax

    def plot_poincare(
        self,
        ax=None,
        filename="passing_poincare.pdf",
        convergence_test_indicies=None,
        DA_max=7,
        resonance_lines=None,
        line_plotting_kwargs=None,
        ylims=(0, 1),
        DA_colorbar=True,
        plot_legend=True,
        bg_field=None,
        s_axis_label=True,
    ):
        r"""
        Plot the passing Poincare map and save to a file. It is recommended to only
        call this function on MPI rank 0.
        Args:
            ax : Matplotlib axis to plot on. If None, a new figure and axis are
                 created. A figure created here is closed before returning, so
                 that repeated calls do not accumulate figures in pyplot's
                 global registry. A figure supplied by the caller is left open.
            filename : Name of the file to save the plot
                (default: 'passing_poincare.pdf').
            convergence_test_indicies : Indices of initial conditions to show
                in DA convergence plot.
            DA_max : Maximum value of Digit Accuracy to show on colorbar
            resonance_lines : List of resonance lines to plot on Poincare map.
                Each element should be a s value.
            line_plotting_kwargs : List of dictionaries of keyword arguments for
                plotting resonance lines. Should be the same length as
                `resonance_lines`.
            ylims : Tuple specifying y-axis limits for the Poincare plot.
            DA_colorbar : Boolean indicating for DA colorbar inclusion.
            plot_legend : Boolean indicating whether to include a legend for the
                resonance lines.
            bg_field : Magnetic field to use for plotting resonance lines. Should
                be the background field of the pertubation with perfect QS enforced.
                If None, the unperturbed field, B0, is used.
            s_axis_label : Boolean for s-axis label. True by default.
        Returns:
            ax : The Matplotlib axis containing the plot.
        """


        mpl.use("Agg")  # Don't use interactive backend

        cmap = _MAP_COLORMAP

        star_ICs = False

        if convergence_test_indicies is None:
            convergence_test_indicies = list(range(len(self.s_all)))
        else:
            star_ICs = True

        created_fig = None
        if ax is None:
            created_fig, ax = plt.subplots()
        fig = ax.get_figure()

        if bg_field is None:
            bg_field = self.B0

        if line_plotting_kwargs is None and resonance_lines is not None:
            line_plotting_kwargs = [
                {} for _ in resonance_lines if resonance_lines is not None
            ]

        if self.chaos_detection and self.nconvergence_points > 1:
            s_itrj_map = {}
            for itrj in convergence_test_indicies:
                s_itrj_map[itrj] = self.s_all[itrj][0]

            min_s = min(list(s_itrj_map.values()))
            max_s = max(list(s_itrj_map.values()))
            s_lst_true = list(s_itrj_map.values())
            cmap_s = mpl.colormaps["copper"].resampled(len(s_lst_true) ** 2)

        def normalize(numbers):
            if not numbers:
                return []
            min_val, max_val = 0, DA_max
            normalized_numbers = [(x - min_val) / (max_val - min_val) for x in numbers]
            return normalized_numbers

        if self.chaos_detection:
            final_DAs = []
            # retrieve final DA for each trajectory if the particle is not lost
            # put it into a list
            for elem in self.DA_all:
                if len(elem) == self.nconvergence_points:
                    final_DAs.append(elem[self.nconvergence_points - 1])
                else:
                    final_DAs.append(np.nan)
            # normalized DA values for colormap
            DA_norm_all = normalize(final_DAs)
            cmap_object = mpl.colormaps[cmap].resampled(len(self.DA_all) ** 2)

        ax.set_xlabel(r"$\chi$")
        if s_axis_label:
            ax.set_ylabel(r"$s$")
        ax.set_xlim([0, 2 * np.pi])
        ax.set_ylim([ylims[0], ylims[1]])

        for i in range(len(self.chis_all)):
            # if particle completeled less than 10%
            # than their perscribed transits, skip
            if len(self.chis_all[i]) < int(self.Nmaps * 0.1):
                continue
            if self.chaos_detection:
                ax.scatter(
                    np.mod(self.chis_all[i], 2 * np.pi),
                    self.s_all[i],
                    marker="o",
                    s=2,
                    c=cmap_object(DA_norm_all[i]),
                    edgecolors="none",
                )
            else:
                ax.scatter(
                    np.mod(self.chis_all[i], 2 * np.pi),
                    self.s_all[i],
                    marker="o",
                    s=2,
                    edgecolors="none",
                )

        if star_ICs:
            # scatter initial conditions observed in convergence plot onto poincare plot
            for i in s_itrj_map:
                s_norm = (s_itrj_map[i] - min_s) / (max_s - min_s)
                ax.scatter(
                    np.mod(self.chis_all[i][0], 2 * np.pi),
                    self.s_all[i][0],
                    marker="*",
                    s=25,
                    color=cmap_s(s_norm),
                    edgecolors="magenta",
                )

        if self.chaos_detection:
            # make colorbar for DA values
            max_val = DA_max
            norm = plt.Normalize(0, max_val)
            if DA_colorbar:
                fig.colorbar(
                    ScalarMappable(norm=norm, cmap=mpl.colormaps[cmap]),
                    ax=ax,
                    orientation="vertical",
                    label="Digit Accuracy",
                )

        lines_2 = []
        if resonance_lines is not None:
            cmap = plt.get_cmap("Wistia")
            n_lines = len(resonance_lines)
            for i, arr in enumerate(resonance_lines):
                if "color" not in line_plotting_kwargs[i]:
                    line_plotting_kwargs[i]["color"] = cmap(i / max(n_lines - 1, 1))
                lines_2.append((arr, line_plotting_kwargs[i]["color"]))
                theta = np.pi / 2

                chi_val = chi(theta, 0, self.helicity_M, self.helicity_N)
                theta_vp, zeta_vp = chi_eta_to_theta_zeta(
                    chi_val,
                    0,
                    self.helicity_M,
                    self.helicity_N,
                    self.helicity_Mp,
                    self.helicity_Np,
                )
                point = np.array([arr, theta_vp, zeta_vp])
                warm_mpi_collective_quantities(
                    self.B0, _perturbed_seed_status(self.B0)
                )
                with field_eval_lock(self.B0):
                    vp = _solve_vpar_perturbed(
                        self.B0,
                        self.saw,
                        point,
                        self.helicity_M,
                        self.helicity_N,
                        self.helicity_Np,
                        self.helicity_Mp,
                        self.mass,
                        self.nprime,
                        self.omega,
                        self.charge,
                        self.Eprime,
                        self.mu,
                        self.sign_vpar,
                    )
                if np.isnan(vp):
                    raise RuntimeError(
                        "No solution for vpar found! Check the parameters and "
                        "initial conditions."
                    )
                vp = float(vp)
                point = np.zeros((1, 3))
                point[:, 0] = arr
                point[:, 1] = theta
                point[:, 2] = 0
                warm_mpi_collective_quantities(bg_field, ("status_modB",))
                with field_eval_lock(bg_field):
                    bg_field.set_points(point)
                    modB = bg_field.modB()[0, 0]
                lam = (self.v0**2 - vp**2) / (self.v0**2 * modB)
                unperturbed_path_map = PassingPoincare(
                    field=bg_field,
                    lam=lam,
                    sign_vpar=self.sign_vpar,
                    mass=self.mass,
                    charge=self.charge,
                    Ekin=self.Ekin,
                    s_init=[arr],
                    comm=None,
                    Nmaps=100,
                    helicity_N=self.helicity_N,
                    helicity_M=self.helicity_M,
                    helicity_Mp=self.helicity_Mp,
                    helicity_Np=self.helicity_Np,
                    thetas_init=[theta],
                    solver_options={"axis": 0},
                )

                s_upt, theta_upt, vpar_upt, t_upt = (
                    unperturbed_path_map.get_poincare_data()
                )
                chis = chi(
                    np.array(theta_upt[0]),
                    np.array([2 * np.pi * i for i in range(len(theta_upt[0]))]),
                    self.helicity_M,
                    self.helicity_N,
                )
                s_upt = np.array(s_upt[0])
                pa_data = np.column_stack((chis, s_upt))
                pa_data[:, 0] = np.mod(pa_data[:, 0], (2 * np.pi))
                pa_data = pa_data[pa_data[:, 0].argsort()]
                ax.plot(
                    pa_data[:, 0],
                    pa_data[:, 1],
                    **line_plotting_kwargs[i],
                )
            if plot_legend:
                ax.legend()
        fig.tight_layout()
        fig.savefig(filename[:-4] + ".pdf")

        # convergence plot - change in DA with number of transit evaluations
        # histogram of final DA values
        if star_ICs:
            self.convergence_plot(
                convergence_test_indicies=convergence_test_indicies, DA_max=DA_max
            )

        if created_fig is not None:
            plt.close(created_fig)

        return ax, lines_2

    def get_poincare_data(self):
        """
        Return the Poincare map data.

        Returns:
            s_all, chis_all, etas_all, vpars_all, t_all, DA_all, DA_times :
                Lists of trajectory data.
        """
        return (
            self.s_all,
            self.chis_all,
            self.etas_all,
            self.vpars_all,
            self.t_all,
            self.DA_all,
            self.DA_times,
        )


def compute_rotational_profile(
    field,
    pitch,
    sgn,
    mass,
    charge,
    Ekin,
    helicity_M,
    helicity_N,
    helicity_Mp,
    helicity_Np,
    comm,
    ns_poinc=100,
    Nmaps=75,
    s_profile=False,
    tmax=1e-2,
    solver_options=None,
):
    r"""
    Compute the rotational-transform and orbit-helicity profile from a
    passing-particle Poincare map at a fixed pitch angle.

    Args:
        field : The (unperturbed) BoozerMagneticField instance to trace in.
        pitch : Pitch angle variable, lambda = vperp^2 / (v^2 B).
        sgn : Desired sign of the parallel velocity (+1 or -1).
        mass : Particle mass.
        charge : Particle charge.
        Ekin : Total kinetic energy.
        helicity_M : Poloidal helicity of the field strength.
        helicity_N : Toroidal helicity of the field strength.
        helicity_Mp : Poloidal helicity of the mapping coordinate eta.
        helicity_Np : Toroidal helicity of the mapping coordinate eta.
        comm : MPI communicator.
        ns_poinc : Number of initial flux-surface labels for the Poincare map
                   (default: 100).
        Nmaps : Number of Poincare return maps to compute (default: 75).
        s_profile : If True, average over flux-surface label instead of
                    initial condition (default: False).
        tmax : Maximum integration time (default: 1e-2).
        solver_options : Dict of solver options passed to PassingPoincare. If
                          None, defaults to {"axis": 0}.

    Returns:
        profiles : Array of shape (npoints, 4) containing, for each initial
                   condition and sorted by radial coordinate, the columns
                   (radial_position, omega_theta, omega_zeta, orbit_helicity).
    """
    if solver_options is None:
        solver_options = {"axis": 0}
    poinc = PassingPoincare(
        field,
        np.abs(pitch),
        sgn,
        mass,
        charge,
        Ekin,
        ns_poinc=ns_poinc,
        ntheta_poinc=1,
        Nmaps=Nmaps,
        comm=comm,
        tmax=tmax,
        solver_options=solver_options,
        helicity_M=helicity_M,
        helicity_N=helicity_N,
        helicity_Mp=helicity_Mp,
        helicity_Np=helicity_Np,
    )
    data = poinc.compute_frequencies(s_profile=s_profile)
    # returns omega_theta_prof, omega_zeta_prof, peta_prof, s_prof
    # or omega_theta_prof, omega_zeta_prof, s_prof if s_profile is True
    data = np.column_stack(
        [
            data[2],
            data[0],
            data[1],
            [data[0][i] / data[1][i] for i in range(len(data[0]))],
        ]
    )
    profiles = data[data[:, 0].argsort()]
    # sort by radial coordinate
    return profiles


def accumulate_resonance_crossings(
    harmonics,
    profile,
    pitch_angle,
    mode_numbers,
    helicity_M,
    helicity_N,
    omega,
    max_ell,
):
    r"""
    Update harmonics in place with the resonance crossings found in profile
    at the given pitch angle, for each mode and ell in range(-max_ell,
    max_ell + 1).

    Args:
        harmonics : Dict of the form {h: {}} to populate (h indexes into
                    mode_numbers). On return, harmonics[h][ell] is a list of
                    the form [[pitch_angles], [radii]], one entry per
                    distinct crossing line found across calls.
        profile : Rotational-transform profile as returned by
                  compute_rotational_profile, with columns
                  (radial_position, omega_theta, omega_zeta, orbit_helicity).
        pitch_angle : Pitch angle at which profile was computed.
        mode_numbers : Dict {h: (Phim_h, Phin_h)} of poloidal/toroidal mode
                       numbers to search for resonances.
        helicity_M : Poloidal helicity of the field strength.
        helicity_N : Toroidal helicity of the field strength.
        omega : Frequency of the perturbation.
        max_ell : Resonances are searched for ell in
                  range(-max_ell, max_ell + 1).
    """
    drift_helicity = profile[:, 3]
    radial_position = profile[:, 0]
    for h, (Phim_h, Phin_h) in mode_numbers.items():
        for ell in range(-max_ell, max_ell + 1):
            h_res = calculate_QS_resonance(
                Phim_h,
                Phin_h,
                helicity_M,
                helicity_N,
                omega,
                np.mean(profile[:, 2]),
                ell=ell,
            )
            crossings = calculate_crossings(drift_helicity, h_res, radial_position)

            for crossing_index, radius in enumerate(crossings):
                if ell in harmonics[h]:
                    # if the resonance location intercepts the rotational
                    # profile multiple times, we want to store all of the
                    # crossing locations. if this is the first entry, start
                    # empty lists
                    if crossing_index > (len(harmonics[h][ell]) - 1):
                        harmonics[h][ell].append([[], []])
                    harmonics[h][ell][crossing_index][0].append(pitch_angle)
                    harmonics[h][ell][crossing_index][1].append(radius)
                else:
                    harmonics[h][ell] = [[[pitch_angle], [radius]]]
