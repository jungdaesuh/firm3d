__all__ = [
    "trace_particles_boozer_gpu",
    "trace_particles_boozer_perturbed_gpu",
    "trace_particles_boozer_symplectic_gpu",
    "trace_particles_boozer_perturbed_with_collisions_gpu",
    "trace_particles_boozer_with_collisions_gpu",
    "trace_particles_cartesian_gpu",
    "trace_particles_cartesian_with_collisions_gpu",
    "trace_poincare_boozer_gpu",
    "trace_poincare_boozer_perturbed_gpu",
    "trace_wba_boozer_gpu",
    "trace_wba_boozer_perturbed_gpu",
    "save_trajectories_boozer_gpu",
    "save_trajectories_cartesian_gpu",
]

from numbers import Real
from warnings import warn

import numpy as np

import firm3dpp
from firm3d._core.device import mark_cuda_initialized
from firm3d.catapult.field import (
    CatapultBoozerField,
    CatapultCartesianField,
    CatapultPerturbedBoozerField,
)
from firm3d.catapult.utils import field_eval_lock
from firm3d.field.collisions import (
    ThermalBackground,
    _validate_coulomb_log,
    _validate_species_count,
)
from firm3d.field.tracing_helpers import _validate_parallel_speeds
from firm3d.util.constants import (
    ALPHA_PARTICLE_CHARGE,
    ALPHA_PARTICLE_MASS,
    FUSION_ALPHA_PARTICLE_ENERGY,
)


def _check_per_particle(nparticles, **arrays):
    """
    Refuse a per-particle array of the wrong length, which the kernel would
    read past its end, or holding a NaN or infinity, which breaks its grid
    indexing and ends in an illegal memory access instead of an exception.
    """
    for name, value in arrays.items():
        if value.shape != (nparticles,):
            raise ValueError(
                f"{name} must have one entry per particle, shape ({nparticles},), "
                f"got {value.shape}"
            )
        if not np.all(np.isfinite(value)):
            raise ValueError(f"{name} contains NaN or infinite values")


def _check_finite_scalar(name, value):
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive, got {value}")


def _launch_boozer(
    cfield, x_inits, parallel_speeds, tmax, dt, mu, mass, charge, vtotal, tol
):
    """
    One CATAPULT launch in a CatapultBoozerField or a
    CatapultPerturbedBoozerField, from pseudo-Cartesian initial conditions
    x_inits of shape (nparticles, 3). Every T-typed array is cast to the
    field's dtype, which the bindings require, and the arguments are checked
    before a binding is looked up, so that a malformed call fails the same way
    with or without the GPU bindings. Returns the (nparticles, 7) array
    (t, x1, x2, zeta, vpar, dt, mu) in that dtype.
    """
    dtype = cfield.dtype
    x_inits = np.ascontiguousarray(x_inits, dtype=dtype)
    if x_inits.ndim != 2 or x_inits.shape[1] != 3:
        raise ValueError(
            f"initial positions must have shape (nparticles, 3), got {x_inits.shape}"
        )
    if not np.all(np.isfinite(x_inits)):
        raise ValueError("initial positions contain NaN or infinite values")
    _check_finite_scalar("vtotal", vtotal)
    nparticles = x_inits.shape[0]
    parallel_speeds = np.ascontiguousarray(parallel_speeds, dtype=dtype)
    tmax = np.ascontiguousarray(tmax, dtype=np.float64)
    dt = np.ascontiguousarray(dt, dtype=dtype)
    mu = np.ascontiguousarray(mu, dtype=dtype)
    _check_per_particle(
        nparticles, parallel_speeds=parallel_speeds, tmax=tmax, dt=dt, mu=mu
    )
    # a sentinel mu leaves the kernel to derive it from vtotal and the
    # parallel speed, where |vpar| > vtotal would make it negative
    if np.any(mu < 0):
        _validate_parallel_speeds(parallel_speeds, vtotal)
    kwargs = {
        "quad_pts": None,
        "srange": cfield.srange,
        "trange": cfield.trange,
        "zrange": cfield.zrange,
        "stz_init": x_inits,
        "m": mass,
        "q": charge,
        "vtotal": vtotal,
        "vtang": parallel_speeds,
        "tmax": tmax,
        "tol": tol,
        "dt_in": dt,
        "mu_in": mu,
        "psi0": cfield.psi0,
        "nparticles": nparticles,
    }
    # the waves are extra arguments to their own kernels; an equilibrium field
    # instead tells the one kernel whether to assume a vacuum
    if isinstance(cfield, CatapultPerturbedBoozerField):
        kwargs.update(
            saw_omega=cfield.saw_omegas,
            saw_phases=cfield.saw_phases,
            saw_srange=cfield.saw_srange,
            saw_m=cfield.saw_m,
            saw_n=cfield.saw_n,
            saw_phihats=cfield.saw_phihats,
            saw_nharmonics=cfield.saw_nharmonics,
        )
        trace = (
            firm3dpp.boozer_saw_gpu_tracing
            if cfield.vacuum
            else firm3dpp.boozer_saw_nok_gpu_tracing
        )
    else:
        kwargs["vacuum"] = cfield.vacuum
        trace = firm3dpp.boozer_gpu_tracing
    mark_cuda_initialized()
    # hold the cache lock for the whole launch, so a concurrent replacement or
    # release cannot free the table under the running kernel
    with cfield._launch_quad_pts() as quad_pts:
        kwargs["quad_pts"] = quad_pts
        return np.asarray(trace(**kwargs), dtype=dtype).reshape(nparticles, 7)


def _launch_cartesian(
    cfield, xyz_inits, parallel_speeds, tmax, dt, mu, mass, charge, vtotal, tol
):
    """
    One CATAPULT launch in a CatapultCartesianField. Returns the
    (nparticles, 7) array (t, x, y, z, vpar, dt, mu) in the field's dtype.
    """
    if getattr(cfield, "has_flux_label", False):
        raise ValueError(
            "the collisionless kernel reads the table without the flux label "
            "column, so the field must be built without a flux_label; use "
            "trace_particles_cartesian_with_collisions_gpu for a collisional "
            "trace"
        )
    dtype = cfield.dtype
    xyz_inits = np.ascontiguousarray(xyz_inits, dtype=dtype)
    if xyz_inits.ndim != 2 or xyz_inits.shape[1] != 3:
        raise ValueError(
            f"initial positions must have shape (nparticles, 3), got {xyz_inits.shape}"
        )
    if not np.all(np.isfinite(xyz_inits)):
        raise ValueError("initial positions contain NaN or infinite values")
    _check_finite_scalar("vtotal", vtotal)
    nparticles = xyz_inits.shape[0]
    parallel_speeds = np.ascontiguousarray(parallel_speeds, dtype=dtype)
    tmax = np.ascontiguousarray(tmax, dtype=np.float64)
    dt = np.ascontiguousarray(dt, dtype=dtype)
    mu = np.ascontiguousarray(mu, dtype=dtype)
    _check_per_particle(
        nparticles, parallel_speeds=parallel_speeds, tmax=tmax, dt=dt, mu=mu
    )
    # a sentinel mu leaves the kernel to derive it from vtotal and the
    # parallel speed, where |vpar| > vtotal would make it negative
    if np.any(mu < 0):
        _validate_parallel_speeds(parallel_speeds, vtotal)
    mark_cuda_initialized()
    with cfield._launch_quad_pts() as quad_pts:
        out = firm3dpp.cartesian_gpu_tracing(
            quad_pts=quad_pts,
            rrange=cfield.rrange,
            phirange=cfield.phirange,
            zrange=cfield.zrange,
            xyz_init=xyz_inits,
            m=mass,
            q=charge,
            vtotal=vtotal,
            vtang=parallel_speeds,
            tmax=tmax,
            tol=tol,
            dt_in=dt,
            mu_in=mu,
            nparticles=nparticles,
        )
        return np.asarray(out, dtype=dtype).reshape(nparticles, 7)


def _per_particle(value, nparticles, dtype, default):
    """A per-particle array from a scalar, an array, or None (the default)."""
    if value is None:
        return np.full(nparticles, default, dtype=dtype)
    if np.ndim(value) == 0:
        return np.full(nparticles, value, dtype=dtype)
    return np.ascontiguousarray(value, dtype=dtype)


def _to_pseudo_cartesian(stz_inits, dtype):
    """
    A copy of (s, theta, zeta) initial conditions as (s cos theta, s sin theta,
    zeta), the coordinates CATAPULT integrates in, in the given dtype.
    """
    x_inits = np.array(stz_inits, dtype=dtype, order="C")
    s = x_inits[:, 0].copy()
    theta = x_inits[:, 1].copy()
    x_inits[:, 0] = s * np.cos(theta)
    x_inits[:, 1] = s * np.sin(theta)
    return x_inits


def _to_boozer(result):
    """Turn columns 1 and 2 of a kernel result from (x1, x2) into (s, theta)."""
    x1 = result[:, 1].copy()
    x2 = result[:, 2].copy()
    result[:, 1] = np.hypot(x1, x2)
    result[:, 2] = np.arctan2(x2, x1)
    return result


def _collision_columns(result):
    """
    The collisional entry points' (nparticles, 7) rows
    (t, x1, x2, x3, vpar, v, dt) from the kernel's (nparticles, 8)
    (t, x1, x2, x3, vpar, dt, mu, v): mu is dropped, since collisions leave it
    recoverable from v, vpar and |B| at the returned position, and v takes the
    column before dt as it does for the CPU entry point.
    """
    return np.column_stack((result[:, :5], result[:, 7], result[:, 5]))


def _perturbed_collision_format(stz_inits, parallel_speeds, v0, final, tmax):
    """The CPU perturbed-collision (res_tys, res_hits) layout from a GPU run."""
    final = _collision_columns(_to_boozer(final))
    res_tys = []
    res_hits = []
    for j in range(final.shape[0]):
        init = np.array(
            [[0.0, *stz_inits[j], parallel_speeds[j], v0[j]]],
            dtype=np.float64,
        )
        res_tys.append(np.vstack((init, final[j : j + 1, :6])))
        lost = final[j, 0] < tmax[j] * (1.0 - 1e-6) or final[j, 1] >= 1.0
        if lost:
            res_hits.append(
                np.array([[final[j, 0], -1.0, *final[j, 1:6]]], dtype=np.float64)
            )
        else:
            res_hits.append(np.asarray([]))
    return res_tys, res_hits


def _save_trajectories(
    trace_chunk,
    inits,
    parallel_speeds,
    tmax,
    dt_save,
    dt=None,
    mu=None,
    is_lost=None,
):
    """
    Trace particles in chunks of dt_save, recording the state at the end of
    each chunk. This is the field-type-independent trajectory-saving loop
    shared by save_trajectories_boozer_gpu and save_trajectories_cartesian_gpu.

    trace_chunk(inits, parallel_speeds, tmax, dt, mu) must trace the given
    particles from t=0 for up to tmax (per particle) and return an
    (nparticles, 7) array (t, x1, x2, x3, vpar, dt, mu); the wrappers in this
    module do that once their interpolant is prebuilt.

    Between chunks the returned dt and mu are fed back in, so the chunked
    integration continues the same adaptive step sequence as a single
    uninterrupted trace. The kernel does not shorten a step to land exactly
    on a save time: it stops at the first step boundary at or after it. Each
    saved row is therefore the state at that boundary, its time up to one
    step past the multiple of dt_save it stands for, and a save interval
    that falls entirely inside one step produces no row. Lost particles are
    dropped from later chunks, with their original index remembered so the
    returned list lines up with the input.
    """
    nparticles = inits.shape[0]
    dtype = inits.dtype
    if tmax <= 0.0:
        return [np.empty((0, 7), dtype=dtype) for _ in range(nparticles)]
    trajectories = [[] for _ in range(nparticles)]
    ids = np.arange(nparticles)
    current_time = np.zeros(nparticles)
    dt = _per_particle(dt, nparticles, dtype, -1.0)
    mu = _per_particle(mu, nparticles, dtype, -1.0)

    # ceil of the ratio, but tolerant of float rounding in an exact multiple
    # (1e-3 / 1e-6 evaluates to 1000.0000000000001, which must give 1000 chunks)
    nsteps = max(int(np.ceil((tmax / dt_save) * (1 - 1e-12))), 1)
    for step in range(nsteps):
        # each particle advances to the end of this chunk; the tracer starts
        # every call at t=0, so pass the remaining time for this chunk
        chunk_end = min((step + 1) * dt_save, tmax)
        local_tmax = np.maximum(chunk_end - current_time, 0.0)

        step_data = trace_chunk(inits, parallel_speeds, local_tmax, dt, mu)
        step_data[:, 0] += current_time
        current_time = step_data[:, 0]

        for i, idx in enumerate(ids):
            # a particle that overshot this save time in an earlier chunk was
            # traced for zero time and has nothing new to record
            if local_tmax[i] > 0.0:
                trajectories[idx].append(step_data[i, :])

        # a particle whose chunk ended early (or crossed the boundary) was lost
        keep = current_time >= 0.999 * chunk_end
        if is_lost is not None:
            keep = keep & (~is_lost(step_data))
        inits = np.ascontiguousarray(step_data[keep, 1:4], dtype=dtype)
        parallel_speeds = np.ascontiguousarray(step_data[keep, 4], dtype=dtype)
        dt = np.ascontiguousarray(step_data[keep, 5], dtype=dtype)
        mu = np.ascontiguousarray(step_data[keep, 6], dtype=dtype)
        ids = ids[keep]
        current_time = current_time[keep]
        if ids.size == 0:
            break

    return [
        np.array(traj, dtype=dtype) if traj else np.empty((0, 7), dtype=dtype)
        for traj in trajectories
    ]


def save_trajectories_boozer_gpu(
    field,
    stz_inits,
    parallel_speeds,
    tmax,
    dt_save,
    mass,
    charge,
    vtotal,
    tol,
    dt=None,
    mu=None,
):
    """
    Trace particles in Boozer coordinates using CATAPULT, saving the
    trajectory of each particle every dt_save.

    This is how trace_particles_boozer_gpu saves a trajectory; it returns the
    kernel's own rows rather than the CPU tracers' format. Arguments are as
    for trace_particles_boozer_gpu, plus dt_save, the interval at which to
    record the state, and dt and mu, the step and the magnetic moment to
    start from, which continue a run that an earlier call stopped.

    Equilibrium fields only: the kernel restarts time at each chunk, which a
    wave's phase cannot follow, so a CatapultPerturbedBoozerField is refused.

    Returns:
        A list with one entry per particle: an array of shape (nsaved, 7)
        whose rows are (t, s, theta, zeta, vpar, dt, mu), one for each
        multiple of dt_save the particle reached. The kernel does not shorten
        a step to land on a save time, so t is that of the first step
        boundary at or after the multiple of dt_save, up to one step late,
        and no row is written for a save time that a single step jumped
        over; choose dt_save above the step size (at most the quarter
        transit time (G/|B|) pi/2 / v) for a regular cadence. A lost particle
        has fewer rows. zeta is wrapped to [0, 2 pi).
    """
    if not isinstance(field, CatapultBoozerField):
        raise TypeError(
            f"field must be a CatapultBoozerField, got {type(field).__name__}; "
            "a field with waves is traced by trace_particles_boozer_perturbed_gpu"
        )
    dtype = field.dtype

    # the loop works in the pseudo-Cartesian coordinates CATAPULT integrates
    # in, so a chunk's output feeds the next chunk's input directly
    inits = _to_pseudo_cartesian(stz_inits, dtype)
    parallel_speeds = np.ascontiguousarray(parallel_speeds, dtype=dtype)

    def trace_chunk(inits, parallel_speeds, local_tmax, dt, mu):
        return _launch_boozer(
            field,
            inits,
            parallel_speeds,
            local_tmax,
            dt,
            mu,
            mass,
            charge,
            vtotal,
            tol,
        )

    trajectories = _save_trajectories(
        trace_chunk,
        inits,
        parallel_speeds,
        tmax,
        dt_save,
        dt,
        mu,
        is_lost=lambda step_data: np.hypot(step_data[:, 1], step_data[:, 2]) >= 1.0,
    )
    return [_to_boozer(traj) for traj in trajectories]


def save_trajectories_cartesian_gpu(
    field,
    xyz_inits,
    parallel_speeds,
    tmax,
    dt_save,
    mass,
    charge,
    vtotal,
    tol,
    dt=None,
    mu=None,
):
    """
    Trace particles in Cartesian coordinates using CATAPULT, saving the
    trajectory of each particle every dt_save.

    This is how trace_particles_cartesian_gpu saves a trajectory; it returns
    the kernel's own rows rather than the CPU tracers' format. Arguments are
    as for trace_particles_cartesian_gpu, plus dt_save, the interval at which
    to record the state, and dt and mu, the step and the magnetic moment to
    start from, which continue a run that an earlier call stopped.

    Returns:
        A list with one entry per particle: an array of shape (nsaved, 7)
        whose rows are (t, x, y, z, vpar, dt, mu), one for each multiple of
        dt_save the particle reached. As for save_trajectories_boozer_gpu, t
        is that of the first step boundary at or after the multiple of
        dt_save (up to one step late, at most the quarter transit time
        r pi/2 / v), and a save time that a single step jumped over gets no
        row. A lost particle has fewer rows.
    """
    if not isinstance(field, CatapultCartesianField):
        raise TypeError(
            f"field must be a CatapultCartesianField, got {type(field).__name__}"
        )
    dtype = field.dtype
    inits = np.ascontiguousarray(xyz_inits, dtype=dtype)
    parallel_speeds = np.ascontiguousarray(parallel_speeds, dtype=dtype)

    def trace_chunk(inits, parallel_speeds, local_tmax, dt, mu):
        return _launch_cartesian(
            field,
            inits,
            parallel_speeds,
            local_tmax,
            dt,
            mu,
            mass,
            charge,
            vtotal,
            tol,
        )

    return _save_trajectories(
        trace_chunk, inits, parallel_speeds, tmax, dt_save, dt, mu
    )


def _one_tmax(tmax):
    """The single tmax trajectory saving needs; per-particle values are refused."""
    if np.ptp(tmax) != 0:
        raise NotImplementedError(
            "trajectories are saved to one tmax for all particles; pass a scalar "
            "tmax, or forget_exact_path=True for per-particle values"
        )
    return float(tmax[0])


def _vtotal(Ekin, mass):
    """The speed for a kinetic energy, which CATAPULT takes once for all particles."""
    if np.ndim(Ekin) != 0:
        raise ValueError(
            "CATAPULT takes one kinetic energy for all particles; pass a scalar Ekin"
        )
    return float(np.sqrt(2 * Ekin / mass))


def _cpu_format(inits, parallel_speeds, bodies, tmax, *, boozer=False):
    """
    Assemble the CPU tracers' (res_tys, res_hits) from GPU results.

    inits, parallel_speeds: the initial conditions, for the t = 0 row.
    bodies: per particle, the rows (t, x1, x2, x3, vpar, ...) after t = 0:
        the saved trajectory, or just the final state.
    tmax: per particle, to decide who was lost.

    res_tys[i] has rows (t, x1, x2, x3, vpar): the initial state, then the
    rows of bodies[i]. res_hits[i] is a single row (t, -1, x1, x2, x3, vpar)
    at the final state of a lost particle, as the CPU tracer records a hit on
    its first stopping criterion, and an empty array otherwise. Everything is
    returned in float64.
    """
    nparticles = inits.shape[0]
    first = np.column_stack(
        (np.zeros(nparticles), np.asarray(inits, dtype=np.float64), parallel_speeds)
    )
    res_tys = []
    res_hits = []
    for i in range(nparticles):
        body = np.asarray(bodies[i], dtype=np.float64).reshape(-1, 7)[:, :5]
        if body.shape[0] == 0:
            res_tys.append(first[i : i + 1].copy())
            res_hits.append(np.asarray([]))
            continue
        res_tys.append(np.vstack((first[i], body)))
        # the kernel stops at t >= tmax in the field's precision, so allow
        # for tmax's own rounding to float32 before calling a particle lost;
        # in Boozer coordinates, also detect boundary crossings on the last step
        lost = body[-1, 0] < tmax[i] * (1 - 1e-6) or (boozer and body[-1, 1] >= 1.0)
        if lost:
            res_hits.append(np.array([[body[-1, 0], -1.0, *body[-1, 1:5]]]))
        else:
            res_hits.append(np.asarray([]))
    return res_tys, res_hits


def _validate_mus_array(mus, nparticles, dtype, *, required, allow_negative=False):
    """Validate optional/required per-particle mu/mass array for callers.

    Rejects boolean arrays and sequence/object bool elements with
    ``ValueError`` so ``True``/``False`` cannot silently coerce to
    ``1.0``/``0.0`` across its callers (equilibrium, symplectic, Poincare,
    and WBA GPU tracers).
    """
    if mus is None:
        if required:
            raise ValueError("mus must be provided for perturbed GPU tracing")
        return None
    if isinstance(mus, (list, tuple)) and any(
        isinstance(item, (bool, np.bool_)) for item in mus
    ):
        raise ValueError("mus must contain numeric values, not bool")
    raw = np.asarray(mus)
    if raw.dtype == np.bool_ or (
        raw.dtype == np.object_
        and any(isinstance(item, (bool, np.bool_)) for item in raw.flat)
    ):
        raise ValueError("mus must contain numeric values, not bool")
    mu_arr = np.ascontiguousarray(raw, dtype=dtype)
    if mu_arr.shape != (nparticles,):
        raise ValueError(
            f"mus must have shape ({nparticles},), got {mu_arr.shape}"
        )
    if nparticles > 0 and (
        not np.all(np.isfinite(mu_arr))
        or (not allow_negative and np.any(mu_arr < 0.0))
    ):
        raise ValueError(
            "mus must contain finite values"
            if allow_negative
            else "mus must contain finite non-negative values"
        )
    return mu_arr


def trace_particles_boozer_gpu(
    field,
    stz_inits,
    parallel_speeds,
    tmax=1e-4,
    mass=ALPHA_PARTICLE_MASS,
    charge=ALPHA_PARTICLE_CHARGE,
    Ekin=FUSION_ALPHA_PARTICLE_ENERGY,
    tol=1e-9,
    dt_save=1e-6,
    forget_exact_path=False,
    mus=None,
):
    """
    Trace particles in an equilibrium field in Boozer coordinates using
    CATAPULT. The arguments and the result follow trace_particles_boozer,
    where CATAPULT has the same option.

    field: a CatapultBoozerField, holding the field tabulated at the
        resolution and precision to trace in
    stz_inits: initial positions, shape (nparticles, 3), in (s, theta, zeta)
    parallel_speeds: initial parallel speeds of the particles
    tmax: maximum time to trace particles, either a scalar applied to every
        particle or a per-particle array of shape (nparticles,)
    mass: mass of each particle
    charge: charge of each particle
    Ekin: kinetic energy in Joule, one value for all particles
    tol: tolerance for the ODE solver, used as both the absolute and the
        relative tolerance
    dt_save: interval at which to record the trajectory when
        forget_exact_path is False
    forget_exact_path: if True, keep only the initial and final state of each
        particle, in a single launch; if False, save the trajectory every
        dt_save (see save_trajectories_boozer_gpu for how the save times
        relate to the kernel's steps)
    mus: optional per-particle magnetic moment divided by mass,
        ``vperp^2 / (2 |B|)``. Boolean arrays are rejected with
        ``ValueError``. If omitted, the kernel derives it from Ekin and
        the parallel speed. Supplying it preserves a per-particle mu when the
        particles do not share one Ekin.

    Returns: 2 element tuple containing
        - res_tys: a list with one (ntimesteps, 5) array per particle of rows
          (t, s, theta, zeta, vpar); the first row is the initial state at
          t = 0 and the last the state where tracing stopped. Unlike the CPU
          tracer, the last row of a lost particle is the state at or just
          past the s = 1 crossing rather than the last state inside it, a
          survivor's final time can exceed tmax by up to one step, theta is
          in (-pi, pi], and zeta is wrapped to [0, 2 pi).
        - res_hits: a list with one array per particle: a single row
          (t, -1, s, theta, zeta, vpar) at the final state of a lost
          particle, or an empty array. The kernel stops particles at s = 1
          and nowhere else, which is the CPU tracer's
          MaxToroidalFluxStoppingCriterion(1.0), so the row's index is -1 as
          for a hit on the CPU's first stopping criterion; there is no
          stopping_criteria argument.
    """
    if not isinstance(field, CatapultBoozerField):
        raise TypeError(
            f"field must be a CatapultBoozerField, got {type(field).__name__}; "
            "a field with waves is traced by trace_particles_boozer_perturbed_gpu"
        )
    dtype = field.dtype
    nparticles = stz_inits.shape[0]
    tmax = _per_particle(tmax, nparticles, np.float64, None)
    mu_input = _validate_mus_array(mus, nparticles, dtype, required=False)
    kwargs = {
        "mass": mass,
        "charge": charge,
        "vtotal": _vtotal(Ekin, mass),
        "tol": tol,
    }
    if forget_exact_path:
        # one launch, in the pseudo-Cartesian coordinates the kernel
        # integrates in, and back. Unless mus is supplied, the step and the
        # magnetic moment are the kernel's to choose: mu follows from Ekin and
        # the parallel speed, as it does for trace_particles_boozer.
        final = _launch_boozer(
            field,
            _to_pseudo_cartesian(stz_inits, dtype),
            parallel_speeds,
            tmax,
            _per_particle(None, nparticles, dtype, -1.0),
            (
                _per_particle(None, nparticles, dtype, -1.0)
                if mu_input is None
                else mu_input
            ),
            mass,
            charge,
            kwargs["vtotal"],
            tol,
        )
        bodies = _to_boozer(final)[:, None, :]
    else:
        bodies = save_trajectories_boozer_gpu(
            field,
            stz_inits,
            parallel_speeds,
            _one_tmax(tmax),
            dt_save,
            mu=mu_input,
            **kwargs,
        )
    return _cpu_format(stz_inits, parallel_speeds, bodies, tmax, boozer=True)


def trace_particles_boozer_perturbed_gpu(
    perturbed_field,
    stz_inits,
    parallel_speeds,
    mus,
    tmax=1e-4,
    mass=ALPHA_PARTICLE_MASS,
    charge=ALPHA_PARTICLE_CHARGE,
    Ekin=None,
    tol=1e-9,
    forget_exact_path=True,
):
    """
    Trace particles in a field with shear Alfven waves in Boozer coordinates
    using CATAPULT, returning what trace_particles_boozer_perturbed returns.
    The arguments follow it: the waves do work on the particles, so the
    magnetic moment, which they conserve, is given per particle and the
    energy is not.

    perturbed_field: a CatapultPerturbedBoozerField, holding the equilibrium
        tabulated at the resolution to trace in, and the waves
    stz_inits: initial positions, shape (nparticles, 3), in (s, theta, zeta)
    parallel_speeds: initial parallel speeds of the particles
    mus: magnetic moment of each particle, shape (nparticles,)
    tmax: maximum time to trace particles, either a scalar applied to every
        particle or a per-particle array of shape (nparticles,)
    mass: mass of each particle
    charge: charge of each particle
    Ekin: kinetic energy in Joule setting the speed the kernel scales its
        maximum step and tolerances by; if None, the initial energy of the
        first particle is used, as in trace_particles_boozer_perturbed
    tol: tolerance for the ODE solver
    forget_exact_path: must be True. The kernel starts every launch at t = 0
        of the waves' phase, so trajectories cannot yet be saved in chunks
        as they are for equilibrium fields; the default differs from the CPU
        tracer's for that reason.

    Returns:
        (res_tys, res_hits) as for trace_particles_boozer_gpu, each res_tys
        entry holding the initial and final state.
    """
    if not forget_exact_path:
        raise NotImplementedError(
            "trajectories in a perturbed field cannot be saved in chunks, since "
            "the kernel restarts the waves' phase at each launch; pass "
            "forget_exact_path=True"
        )
    if not isinstance(perturbed_field, CatapultPerturbedBoozerField):
        raise TypeError(
            "perturbed_field must be a CatapultPerturbedBoozerField, got "
            f"{type(perturbed_field).__name__}; an equilibrium field is traced "
            "by trace_particles_boozer_gpu"
        )
    dtype = perturbed_field.dtype
    nparticles = stz_inits.shape[0]
    tmax = _per_particle(tmax, nparticles, np.float64, None)
    mus = np.ascontiguousarray(mus, dtype=dtype)
    if mus.shape != (nparticles,):
        raise ValueError(f"mus must have shape ({nparticles},), got {mus.shape}")

    if Ekin is None:
        # the speed the kernel normalizes by, from the first particle's
        # energy at its birth point in the equilibrium
        stz0 = np.asarray(stz_inits[:1], dtype=np.float64)
        with field_eval_lock(perturbed_field.B0):
            perturbed_field.B0.set_points(stz0)
            modB = perturbed_field.B0.modB()[0, 0]
        v2 = parallel_speeds[0] ** 2 + 2 * mus[0] * modB
        if not np.isfinite(v2) or v2 <= 0:
            raise ValueError(
                "could not derive a speed from the first particle's vpar, mu and "
                f"|B| = {modB}; pass Ekin"
            )
        vtotal = float(np.sqrt(v2))
    else:
        vtotal = float(np.sqrt(2 * Ekin / mass))

    final = _launch_boozer(
        perturbed_field,
        _to_pseudo_cartesian(stz_inits, dtype),
        parallel_speeds,
        tmax,
        _per_particle(None, nparticles, dtype, -1.0),
        mus,
        mass,
        charge,
        vtotal,
        tol,
    )
    return _cpu_format(
        stz_inits, parallel_speeds, _to_boozer(final)[:, None, :], tmax, boozer=True
    )


def trace_particles_cartesian_gpu(
    field,
    xyz_inits,
    parallel_speeds,
    tmax=1e-4,
    mass=ALPHA_PARTICLE_MASS,
    charge=ALPHA_PARTICLE_CHARGE,
    Ekin=FUSION_ALPHA_PARTICLE_ENERGY,
    tol=1e-9,
    dt_save=1e-6,
    forget_exact_path=False,
):
    """
    Trace particles in Cartesian coordinates using CATAPULT. The arguments
    and the result follow simsopt's trace_particles, where CATAPULT has the
    same option.

    field: a CatapultCartesianField, built without a flux_label, holding the
        field and the surface classifier tabulated at the precision to trace
        in; particles are stopped when they cross that surface
    xyz_inits: initial positions, shape (nparticles, 3), in (x, y, z)
    parallel_speeds: initial parallel speeds of the particles
    tmax: maximum time to trace particles, either a scalar applied to every
        particle or a per-particle array of shape (nparticles,)
    mass: mass of each particle
    charge: charge of each particle
    Ekin: kinetic energy in Joule, one value for all particles
    tol: tolerance for the ODE solver, used as both the absolute and the
        relative tolerance
    dt_save, forget_exact_path: as for trace_particles_boozer_gpu

    Returns: 2 element tuple containing
        - res_tys: a list with one (ntimesteps, 5) array per particle of rows
          (t, x, y, z, vpar), from the initial state at t = 0 to the state
          where tracing stopped
        - res_hits: a list with one array per particle: a single row
          (t, -1, x, y, z, vpar) at the final state of a particle that
          crossed the surface, or an empty array
    """
    if not isinstance(field, CatapultCartesianField):
        raise TypeError(
            f"field must be a CatapultCartesianField, got {type(field).__name__}"
        )
    dtype = field.dtype
    nparticles = xyz_inits.shape[0]
    tmax = _per_particle(tmax, nparticles, np.float64, None)
    kwargs = {
        "mass": mass,
        "charge": charge,
        "vtotal": _vtotal(Ekin, mass),
        "tol": tol,
    }
    if forget_exact_path:
        bodies = _launch_cartesian(
            field,
            xyz_inits,
            parallel_speeds,
            tmax,
            _per_particle(None, nparticles, dtype, -1.0),
            _per_particle(None, nparticles, dtype, -1.0),
            mass,
            charge,
            kwargs["vtotal"],
            tol,
        )[:, None, :]
    else:
        bodies = save_trajectories_cartesian_gpu(
            field, xyz_inits, parallel_speeds, _one_tmax(tmax), dt_save, **kwargs
        )
    return _cpu_format(xyz_inits, parallel_speeds, bodies, tmax)


def _prepare_backgrounds(backgrounds, mass, charge, collisionless_entry_point):
    """
    Normalize the backgrounds argument to the list of C++ views the kernel
    takes, refusing the cases the kernel cannot express.
    """
    if isinstance(backgrounds, ThermalBackground):
        backgrounds = [backgrounds]
    if len(backgrounds) == 0:
        hint = (
            "pass backgrounds=None"
            if collisionless_entry_point is None
            else f"use {collisionless_entry_point}"
        )
        raise ValueError(f"backgrounds is empty; {hint} for a collisionless trace")
    _validate_species_count(backgrounds)
    cpp_backgrounds = [b._to_cpp() for b in backgrounds]
    _validate_coulomb_log(cpp_backgrounds, float(mass), float(charge))
    return cpp_backgrounds


def _check_poincare_inputs(
    stz_inits, parallel_speeds, tmax, mass, charge, tol, max_hits
):
    """Validate the arguments shared by the batched Poincare helpers."""
    stz = np.ascontiguousarray(stz_inits, dtype=np.float64)
    if stz.ndim != 2 or stz.shape[1] != 3:
        raise ValueError(
            f"initial positions must have shape (nparticles, 3), got {stz.shape}"
        )
    if stz.size > 0 and not np.all(np.isfinite(stz)):
        raise ValueError("initial positions contain NaN or infinite values")
    nparticles = stz.shape[0]
    if nparticles > 0 and np.any(stz[:, 0] < 0.0):
        raise ValueError("initial s coordinates must be non-negative")
    vpar = np.ascontiguousarray(parallel_speeds, dtype=np.float64)
    if vpar.shape != (nparticles,):
        raise ValueError(
            f"parallel_speeds must have shape ({nparticles},), got {vpar.shape}"
        )
    if vpar.size > 0 and not np.all(np.isfinite(vpar)):
        raise ValueError("parallel_speeds contains NaN or infinite values")
    if np.ndim(tmax) == 0:
        tmax_scalar = float(tmax)
        if not np.isfinite(tmax_scalar) or tmax_scalar < 0.0:
            raise ValueError(f"tmax must be finite and non-negative, got {tmax}")
    tmax_arr = np.ascontiguousarray(
        _per_particle(tmax, nparticles, np.float64, None), dtype=np.float64
    )
    if tmax_arr.shape != (nparticles,):
        raise ValueError(
            f"tmax must be a scalar or have shape ({nparticles},), "
            f"got {tmax_arr.shape}"
        )
    if nparticles > 0 and (
        not np.all(np.isfinite(tmax_arr)) or np.any(tmax_arr < 0.0)
    ):
        raise ValueError("tmax must contain finite non-negative values")
    _check_finite_scalar("mass", mass)
    if not np.isfinite(charge) or charge == 0.0:
        raise ValueError(f"charge must be finite and non-zero, got {charge}")
    _check_finite_scalar("tol", tol)
    if isinstance(max_hits, bool) or not isinstance(max_hits, (int, np.integer)):
        raise TypeError(f"max_hits must be an integer, got {type(max_hits).__name__}")
    max_hits = int(max_hits)
    if max_hits < 0:
        raise ValueError(f"max_hits must be non-negative, got {max_hits}")
    if max_hits > _INT32_MAX:
        raise ValueError(
            f"max_hits must be at most {_INT32_MAX} (32-bit int limit), "
            f"got {max_hits}"
        )
    return stz, vpar, tmax_arr, nparticles, max_hits


def _launch_poincare(
    cfield,
    x_inits,
    parallel_speeds,
    tmax,
    mass,
    charge,
    vtotal,
    tol,
    phases,
    n_zetas,
    m_thetas,
    omegas,
    vpars,
    max_hits,
    s_min,
    s_max,
    phases_stop,
    vpars_stop,
    mu_in,
    backgrounds,
    rng_seed,
):
    """
    One batched Poincare launch in an equilibrium or perturbed field, from
    pseudo-Cartesian initial conditions. Returns the kernel's
    (endpoints, hits, hit_counts) as numpy arrays; the batch is passed through
    even when empty so the C++ side still validates the crossing configuration.
    """
    _check_finite_scalar("vtotal", vtotal)
    nparticles = x_inits.shape[0]
    kwargs = {
        "quad_pts": None,
        "srange": cfield.srange,
        "trange": cfield.trange,
        "zrange": cfield.zrange,
        "stz_init": x_inits,
        "m": mass,
        "q": charge,
        "vtotal": vtotal,
        "vtang": parallel_speeds,
        "tmax": tmax,
        "tol": tol,
        "dt_in": _per_particle(None, nparticles, np.float64, -1.0),
        "psi0": cfield.psi0,
        "nparticles": nparticles,
        "phases": [float(p) for p in phases],
        "n_zetas": [float(v) for v in n_zetas],
        "m_thetas": [float(v) for v in m_thetas],
        "omegas": [float(v) for v in omegas],
        "vpars": [float(v) for v in vpars],
        "max_hits": int(max_hits),
        "s_min": float(s_min),
        "s_max": float(s_max),
        "phases_stop": bool(phases_stop),
        "vpars_stop": bool(vpars_stop),
    }
    if isinstance(cfield, CatapultPerturbedBoozerField):
        kwargs.update(
            saw_omega=cfield.saw_omegas,
            saw_phases=cfield.saw_phases,
            saw_srange=cfield.saw_srange,
            saw_m=cfield.saw_m,
            saw_n=cfield.saw_n,
            saw_phihats=cfield.saw_phihats,
            saw_nharmonics=cfield.saw_nharmonics,
            mu_in=mu_in,
        )
        if backgrounds is None:
            trace = (
                firm3dpp.boozer_saw_poincare_gpu_tracing
                if cfield.vacuum
                else firm3dpp.boozer_saw_nok_poincare_gpu_tracing
            )
        else:
            kwargs["backgrounds"] = backgrounds
            kwargs["rng_seed"] = int(rng_seed)
            trace = (
                firm3dpp.boozer_saw_collision_poincare_gpu_tracing
                if cfield.vacuum
                else firm3dpp.boozer_saw_nok_collision_poincare_gpu_tracing
            )
    elif backgrounds is None:
        kwargs["mu_in"] = mu_in
        kwargs["vacuum"] = cfield.vacuum
        trace = firm3dpp.boozer_poincare_gpu_tracing
    else:
        kwargs["backgrounds"] = backgrounds
        kwargs["vacuum"] = cfield.vacuum
        kwargs["rng_seed"] = int(rng_seed)
        trace = firm3dpp.boozer_collision_poincare_gpu_tracing
    mark_cuda_initialized()
    with cfield._launch_quad_pts() as quad_pts:
        kwargs["quad_pts"] = quad_pts
        endpoints, hits, counts = trace(**kwargs)
    return (
        _to_boozer(np.array(endpoints, dtype=np.float64, copy=True)),
        np.asarray(hits, dtype=np.float64),
        np.asarray(counts, dtype=np.int32),
    )


_MAX_EXACT_FLOAT64_INT = 1 << 53


def _wba_integer(name, value):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return int(value)


def _wba_finite_float(name, value):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number, got {value!r}")
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be representable in float64") from exc
    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return value


def _wba_helicities(helicity_M, helicity_N, helicity_Mp, helicity_Np):
    """Resolve the WBA mapping helicities exactly as ``compute_peta`` does."""
    if helicity_M is None or helicity_N is None:
        raise ValueError("helicity_M and helicity_N are required for WBA tracing.")

    def _integer(name, value):
        value = _wba_integer(name, value)
        if abs(value) > _MAX_EXACT_FLOAT64_INT:
            raise ValueError(f"{name} must have magnitude at most 2**53, got {value}")
        return value

    helicity_M = _integer("helicity_M", helicity_M)
    helicity_N = _integer("helicity_N", helicity_N)
    if helicity_Mp is None and helicity_Np is None:
        if helicity_M == 0:
            helicity_Mp, helicity_Np = 1, 0
        else:
            helicity_Mp, helicity_Np = 0, -1
    elif helicity_Mp is None or helicity_Np is None:
        raise ValueError(
            "helicity_Mp and helicity_Np must both be provided or both be None."
        )
    else:
        helicity_Mp = _integer("helicity_Mp", helicity_Mp)
        helicity_Np = _integer("helicity_Np", helicity_Np)
    det = helicity_Np * helicity_M - helicity_N * helicity_Mp
    if det == 0 or not np.isfinite(1.0 / float(det)):
        raise ValueError(
            "Chosen helicities (N, M, N', M') do not create a well defined "
            "Jacobian."
        )
    return helicity_M, helicity_N, helicity_Mp, helicity_Np


def _wba_eval_indices(eval_mode, eval_indices):
    eval_mode = _wba_integer("eval_mode", eval_mode)
    if eval_mode not in (0, 1):
        raise ValueError(f"eval_mode must be 0 or 1, got {eval_mode}")
    indices = []
    for value in eval_indices:
        value = _wba_integer("eval_indices entries", value)
        if value < 0 and not (eval_mode == 0 and value == -1):
            raise ValueError(
                f"eval_indices must be non-negative in eval_mode={eval_mode}, "
                f"got {value}"
            )
        if value > _INT32_MAX:
            raise ValueError(
                f"eval_indices entries must be at most {_INT32_MAX} "
                f"(32-bit int limit), got {value}"
            )
        indices.append(value)
    return eval_mode, indices


def _wba_common_options(
    *,
    eval_mode,
    eval_indices,
    hits_per_map,
    seg_tmax,
    max_hits,
    phases,
    n_zetas,
    m_thetas,
    omegas,
    vpars,
    s_min,
    s_max,
    phases_stop,
    vpars_stop,
    record_energy,
    max_samples,
    dt_save,
):
    """Validate the arguments shared by the two WBA entry points."""
    eval_mode, eval_indices = _wba_eval_indices(eval_mode, eval_indices)
    hits_per_map = _wba_integer("hits_per_map", hits_per_map)
    if not 1 <= hits_per_map <= _INT32_MAX:
        raise ValueError(
            f"hits_per_map must be in [1, {_INT32_MAX}], got {hits_per_map}"
        )
    max_hits = _wba_integer("max_hits", max_hits)
    if not 0 <= max_hits <= _INT32_MAX:
        raise ValueError(f"max_hits must be in [0, {_INT32_MAX}], got {max_hits}")
    dt_save = _wba_finite_float("dt_save", dt_save)
    _check_finite_scalar("dt_save", dt_save)
    if seg_tmax is None and eval_mode == 0:
        seg_tmax = 0.0
    seg_tmax = _wba_finite_float("seg_tmax", seg_tmax)
    if eval_mode == 1 and seg_tmax <= 0.0:
        raise ValueError("seg_tmax must be positive when eval_mode == 1")
    if seg_tmax < 0.0:
        raise ValueError("seg_tmax must be non-negative when eval_mode == 0")
    if max_samples is not None:
        max_samples = _wba_integer("max_samples", max_samples)
        if not 1 <= max_samples <= _INT32_MAX:
            raise ValueError(
                f"max_samples must be in [1, {_INT32_MAX}], got {max_samples}"
            )
    s_min = _wba_finite_float("s_min", s_min)
    s_max = _wba_finite_float("s_max", s_max)
    if s_max > 1.0:
        raise ValueError("s_max must not exceed 1.0")
    effective_s_max = s_max if s_max > 0.0 else 1.0
    if s_min > 0.0 and s_min >= effective_s_max:
        raise ValueError("s_min must be smaller than the effective s_max")
    phase_arrays = (
        ("phases", phases), ("n_zetas", n_zetas),
        ("m_thetas", m_thetas), ("omegas", omegas),
    )
    planes = {
        name: [_wba_finite_float(f"{name} entries", value) for value in values]
        for name, values in (*phase_arrays, ("vpars", vpars))
    }
    if len({len(planes[name]) for name, _ in phase_arrays}) != 1:
        raise ValueError(
            "phases, n_zetas, m_thetas and omegas must have matching lengths"
        )
    if len(planes["phases"]) > 4:
        raise ValueError("at most 4 phase planes are supported")
    if len(planes["vpars"]) > 2:
        raise ValueError("at most 2 vpar planes are supported")
    return {
        "eval_mode": eval_mode,
        "eval_indices": eval_indices,
        "hits_per_map": hits_per_map,
        "seg_tmax": seg_tmax,
        "max_hits": max_hits,
        "phases": planes["phases"],
        "n_zetas": planes["n_zetas"],
        "m_thetas": planes["m_thetas"],
        "omegas": planes["omegas"],
        "vpars": planes["vpars"],
        "s_min": s_min,
        "s_max": s_max,
        "phases_stop": bool(phases_stop),
        "vpars_stop": bool(vpars_stop),
        "record_energy": bool(record_energy),
        "max_samples": max_samples,
        "dt_save": dt_save,
    }


_DEFAULT_WBA_FALLBACK_BUDGET = 512 * 1024 * 1024
_DEFAULT_WBA_MAX_BUDGET = 8 * 1024 * 1024 * 1024
_INT32_MAX = 2**31 - 1


def _resolve_wba_vram_budget(vram_budget_bytes):
    """Validate an explicit VRAM budget or size default from free device memory."""
    if vram_budget_bytes is not None:
        if isinstance(vram_budget_bytes, bool) or not isinstance(
            vram_budget_bytes, (int, np.integer)
        ):
            raise TypeError(
                "vram_budget_bytes must be a positive integer or None, "
                f"got {type(vram_budget_bytes).__name__}"
            )
        budget = int(vram_budget_bytes)
        if budget <= 0:
            raise ValueError(
                f"vram_budget_bytes must be positive, got {vram_budget_bytes!r}"
            )
        return budget
    if hasattr(firm3dpp, "cuda_mem_get_info"):
        try:
            free_bytes, _ = firm3dpp.cuda_mem_get_info()
            mark_cuda_initialized()
            # Use half of free VRAM (capped at 8 GiB) and never exceed free_bytes.
            return min(_DEFAULT_WBA_MAX_BUDGET, max(0, int(free_bytes) // 2))
        except RuntimeError:
            pass
    return _DEFAULT_WBA_FALLBACK_BUDGET


def _sympl_bool(name, value):
    """Require a real Python bool (not ``np.bool_`` or a truthy object)."""
    if type(value) is not bool:
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _sympl_integer(name, value):
    """Require an exact integer count, rejecting bools and float-like objects."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, np.integer)
    ):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    return int(value)


def _sympl_float(
    name, value, *, positive=False, nonnegative=False, nonzero=False
):
    """Require a finite real scalar, raising TypeError on wrong scalar types."""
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


def _sympl_tmax_array(tmax, nparticles):
    """Validate scalar or 1D non-negative ``tmax`` before float64 coercion."""
    if isinstance(tmax, (bool, np.bool_)):
        raise TypeError(
            f"tmax must be a real numeric scalar, got {type(tmax).__name__}"
        )
    if isinstance(tmax, (int, float, np.integer, np.floating)):
        tmax_scalar = _sympl_float("tmax", tmax, nonnegative=True)
        return np.full(nparticles, tmax_scalar, dtype=np.float64)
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
        tmax_arr = np.ascontiguousarray(tmax, dtype=np.float64)
        if nparticles > 0 and (
            not np.all(np.isfinite(tmax_arr)) or np.any(tmax_arr < 0.0)
        ):
            raise ValueError("tmax must contain finite non-negative values")
        return tmax_arr
    if isinstance(tmax, (list, tuple)):
        if len(tmax) != nparticles:
            raise ValueError(
                f"tmax must be a scalar or have shape ({nparticles},), "
                f"got ({len(tmax)},)"
            )
        return np.ascontiguousarray(
            [_sympl_float("tmax entries", v, nonnegative=True) for v in tmax],
            dtype=np.float64,
        )
    raise TypeError(
        f"tmax must be a real numeric scalar or 1D array, got {type(tmax).__name__}"
    )


def _sympl_crossing_values(name, values):
    """Validate one crossing-coordinate vector before any CUDA call."""
    if values is None:
        return []
    try:
        values = list(values)
    except TypeError as exc:
        raise ValueError(f"{name} must be a sequence of finite numbers") from exc
    return [_sympl_float(f"{name} entries", value) for value in values]


def trace_particles_boozer_symplectic_gpu(
    field,
    stz_inits,
    parallel_speeds,
    tmax=1e-4,
    mass=ALPHA_PARTICLE_MASS,
    charge=ALPHA_PARTICLE_CHARGE,
    Ekin=FUSION_ALPHA_PARTICLE_ENERGY,
    dt=1e-7,
    roottol=1e-15,
    dt_save=1e-6,
    forget_exact_path=True,
    predictor_step=True,
    mus=None,
    phases=(),
    n_zetas=(),
    m_thetas=(),
    omegas=(),
    vpars=(),
    max_hits=0,
    s_min=0.0,
    s_max=1.0,
    phases_stop=False,
    vpars_stop=False,
    vram_budget_bytes=None,
    return_status=False,
    stop_on_max_hits=True,
):
    r"""
    Trace particles with the FP64 GPU symplectic solver in Boozer coordinates.

    This is the GPU counterpart of :func:`trace_particles_boozer` with
    ``ODE_solver="symplectic"``. The kernel integrates canonical
    ``(s, theta, zeta, p_zeta)`` directly with implicit symplectic Euler and
    returns ``(t, s, theta, zeta, v_par)`` rows matching the CPU layout.

    Notes:
        Dense trajectories and crossing times use exact ``C^1`` cubic Hermite
        interpolation on each symplectic step ``[tau_n, tau_{n+1}]``. This
        intentionally differs from the pre-existing CPU ``sympl_dense_vector``
        implementation in ``symplectic.cpp``, which associates the completed
        step state with the start of the interval and extrapolates an
        approximate endpoint. On tabulated equilibria, ``psip(s)`` and
        ``iota(s)`` (as well as ``|B|`` and its derivatives) come from separate
        cubic splines matching CPU ``SymplField``, introducing an ``O(h^3)``
        discrete spline-consistency floor that vanishes as the table is refined.
        Phase-crossing index guards cap ``|k| < 4.5e15`` so ``k`` remains exact
        in float64; note that float64 phase-timing resolution already degrades
        above ``|p| ~ 1e15`` rad (``ulp(p) >= 0.125`` rad, reaching ``4.0`` rad
        near ``|k| = 4.5e15``), and any sub-ULP period collapse stops the
        particle with ``stop_status == -3``.

    Args:
        field: A :class:`~firm3d.catapult.field.CatapultBoozerField` in double
            precision. Perturbed and Cartesian fields are refused.
        stz_inits: ``(nparticles, 3)`` initial ``(s, theta, zeta)``.
        parallel_speeds: ``(nparticles,)`` initial parallel velocities.
        tmax: Scalar or per-particle ``(nparticles,)`` maximum time.
        mass, charge, Ekin: Particle parameters, with ``Ekin`` setting the
            speed scale shared by the batch.
        dt: Symplectic step size in seconds.
        roottol: Newton residual tolerance for the implicit step.
        dt_save: Dense-output interval when ``forget_exact_path`` is False.
        forget_exact_path: If True, return only the initial and final states.
        predictor_step: Use the previous derivative as the next step guess.
        mus: Optional per-particle ``mu/mass = vperp^2 / (2 |B|)``. Boolean
            arrays are rejected with ``ValueError``. Finite values below zero
            are the sentinel that asks the kernel to derive ``mu`` from
            ``Ekin`` and the parallel speed.
        phases, n_zetas, m_thetas, omegas, vpars: Optional crossing planes.
        max_hits: Maximum phase/parallel-velocity crossings per particle.
            For non-empty batches, values whose per-particle buffer (alone or
            combined with dense trajectory storage) exceeds total GPU VRAM
            raise ``ValueError``.
        s_min, s_max: Radial stopping bounds.
        phases_stop, vpars_stop: Stop on a phase or parallel-speed crossing.
        vram_budget_bytes: Approximate trajectory-buffer budget per launch.
            Particles are batched to stay below it; CUDA out-of-memory errors
            halve the batch. Dense trajectories whose sample buffer overflows
            are retried with four times the samples.
        return_status: Also return the kernel's per-particle ``stop_status``
            (``0`` reached ``tmax``, ``-1`` hit ``s_max``, ``-2`` hit
            ``s_min``, ``1`` stopped on a crossing, ``-3`` Newton convergence
            failure, non-finite state/step, or phase-index overflow/collapse).
        stop_on_max_hits: If True, stop integrating a particle once it records
            ``max_hits`` crossings (matching Poincaré return maps). If False,
            overflowing particles re-trace from ``t = 0`` with a 4x larger hit
            buffer up to ``INT32_MAX`` so non-stopping crossing logs are never
            truncated; pass an adequate initial ``max_hits`` when many
            non-stopping crossings are expected.

    Returns:
        ``(res_tys, res_hits)`` when ``return_status`` is False, matching
        :func:`trace_particles_boozer` with symplectic stepping. With
        ``forget_exact_path=True`` every ``res_tys[i]`` has shape ``(2, 5)``.
        With ``forget_exact_path=False`` it holds the dense trajectory through
        ``traj_counts[i]``. Each ``res_hits[i]`` has shape
        ``(hit_counts[i], 6)`` with rows ``[t, index, s, theta, zeta, vpar]``,
        where the kernel reports ``-1`` for the ``s_max`` wall and ``-2`` for
        the ``s_min`` wall. If ``return_status`` is True, the third item is the
        ``(nparticles,)`` int32 status array.

    Raises:
        ValueError: If the field is not in double precision, or an argument is
            outside its valid domain, including on an empty batch.
        TypeError: If the field is the wrong kind or a scalar has the wrong
            type.
        RuntimeWarning: Emitted when any particle reports ``stop_status == -3``
            because the Newton solve failed, the state or step became
            non-finite, or phase-crossing indexing overflowed or collapsed
            below float64 resolution.
    """
    if not isinstance(field, CatapultBoozerField):
        raise TypeError(
            "field must be a CatapultBoozerField, got "
            f"{type(field).__name__}; symplectic GPU tracing does not accept "
            "perturbed or Cartesian fields"
        )
    if field.dtype != np.float64:
        raise ValueError("GPU symplectic tracing requires precision='double'.")
    if field.vacuum and getattr(field, "field_type", "vac") != "vac":
        raise ValueError(
            "GPU symplectic tracing on a non-vacuum equilibrium requires a "
            "12-column non-vacuum CatapultBoozerField (omit mode='gc_vac')."
        )

    stz = np.ascontiguousarray(stz_inits, dtype=np.float64)
    if stz.ndim != 2 or stz.shape[1] != 3:
        raise ValueError(
            f"stz_inits must have shape (nparticles, 3), got {stz.shape}"
        )
    if stz.size > 0 and not np.all(np.isfinite(stz)):
        raise ValueError("stz_inits contains NaN or infinite values")
    nparticles = int(stz.shape[0])

    vpar = np.ascontiguousarray(parallel_speeds, dtype=np.float64)
    if vpar.shape != (nparticles,):
        raise ValueError(
            f"parallel_speeds must have shape ({nparticles},), got {vpar.shape}"
        )
    if vpar.size > 0 and not np.all(np.isfinite(vpar)):
        raise ValueError("parallel_speeds contains NaN or infinite values")

    mass = _sympl_float("mass", mass, positive=True)
    Ekin = _sympl_float("Ekin", Ekin, positive=True)
    charge = _sympl_float("charge", charge, nonzero=True)
    dt = _sympl_float("dt", dt, positive=True)
    roottol = _sympl_float("roottol", roottol, positive=True)
    dt_save = _sympl_float("dt_save", dt_save, positive=True)
    predictor_step = _sympl_bool("predictor_step", predictor_step)
    forget_exact_path = _sympl_bool("forget_exact_path", forget_exact_path)
    phases_stop = _sympl_bool("phases_stop", phases_stop)
    vpars_stop = _sympl_bool("vpars_stop", vpars_stop)
    return_status = _sympl_bool("return_status", return_status)
    stop_on_max_hits = _sympl_bool("stop_on_max_hits", stop_on_max_hits)
    max_hits = _sympl_integer("max_hits", max_hits)
    max_hits_cap = _INT32_MAX
    if not 0 <= max_hits <= max_hits_cap:
        raise ValueError(
            f"max_hits must be in [0, {max_hits_cap}], got {max_hits}"
        )
    s_min = _sympl_float("s_min", s_min)
    s_max = _sympl_float("s_max", s_max)
    if not (0.0 <= s_min < s_max <= 1.0):
        raise ValueError(
            f"s_min and s_max must satisfy 0 <= s_min < s_max <= 1, got "
            f"{s_min!r} and {s_max!r}"
        )

    vtotal = float(np.sqrt(2.0 * Ekin / mass))
    if not np.isfinite(vtotal) or vtotal <= 0.0:
        raise ValueError("Ekin and mass must give a finite positive vtotal")
    _validate_parallel_speeds(vpar, vtotal)

    tmax_arr = _sympl_tmax_array(tmax, nparticles)

    validated_mus = _validate_mus_array(
        mus, nparticles, np.float64, required=False, allow_negative=True
    )
    mu_in = (
        np.full(nparticles, -1.0, dtype=np.float64)
        if validated_mus is None
        else validated_mus
    )

    phases = _sympl_crossing_values("phases", phases)
    n_zetas = _sympl_crossing_values("n_zetas", n_zetas)
    m_thetas = _sympl_crossing_values("m_thetas", m_thetas)
    omegas = _sympl_crossing_values("omegas", omegas)
    vpars = _sympl_crossing_values("vpars", vpars)
    if not (
        len(phases) == len(n_zetas) == len(m_thetas) == len(omegas)
    ):
        raise ValueError(
            "phases, n_zetas, m_thetas and omegas must have matching lengths"
        )
    if len(phases) + len(vpars) > _INT32_MAX:
        raise ValueError("too many phase or vpar planes")
    if vpars_stop and not vpars:
        raise ValueError("No vpars provided for the vpar stopping criterion")

    psi0 = _sympl_float("psi0", field.psi0, nonzero=True)
    flux_charge = psi0 * charge
    if flux_charge == 0.0 or not np.isfinite(1.0 / flux_charge):
        raise ValueError(
            "psi0 and charge must be non-zero with a finite reciprocal product"
        )

    raw_srange = np.asarray(field.srange, dtype=np.float64)
    if raw_srange.shape != (3,):
        raise ValueError(
            f"field.srange must have shape (3,), got {raw_srange.shape}"
        )
    if not np.all(np.isfinite(raw_srange)):
        raise ValueError("field.srange must contain finite values")
    if not raw_srange[1] > raw_srange[0]:
        raise ValueError("field.srange must end after it starts")
    npoints = float(raw_srange[2])
    if (
        not (npoints >= 4.0)
        or np.floor(npoints) != npoints
        or npoints > 1e9
        or (int(npoints) - 1) % 3 != 0
    ):
        raise ValueError(
            "field.srange must hold 3*n + 1 points with n >= 1, "
            f"got {npoints!r}"
        )
    n_x1 = (int(npoints) - 1) // 3

    psip_cells = np.ascontiguousarray(field.psip_cells(), dtype=np.float64)
    if psip_cells.ndim != 2 or psip_cells.shape != (n_x1, 4):
        raise ValueError(
            f"field.psip_cells() must have shape ({n_x1}, 4), got "
            f"{psip_cells.shape}"
        )
    if not np.all(np.isfinite(psip_cells)):
        raise ValueError("field.psip_cells() contains NaN or infinite values")

    if nparticles == 0:
        if vram_budget_bytes is not None:
            _resolve_wba_vram_budget(vram_budget_bytes)
        if return_status:
            return [], [], np.empty(0, dtype=np.int32)
        return [], []

    if forget_exact_path:
        initial_save_pts = 0
        full_save_pts = 0
        raw_exact = 0
    else:
        max_t = float(np.max(tmax_arr))
        max_save_pts_cap = _INT32_MAX // 5
        save_ratio = max_t / dt_save
        if not np.isfinite(save_ratio):
            raw_exact = None
            initial_save_pts = min(65536, max_save_pts_cap)
        else:
            raw_exact = int(np.ceil(save_ratio)) + 2
            initial_save_pts = min(max(1, raw_exact), 65536, max_save_pts_cap)
        full_save_pts = max_save_pts_cap

    budget = _resolve_wba_vram_budget(vram_budget_bytes)
    total_vram = 0
    if (max_hits > 0 or initial_save_pts > 0) and hasattr(
        firm3dpp, "cuda_mem_get_info"
    ):
        try:
            _, total_vram = firm3dpp.cuda_mem_get_info()
            mark_cuda_initialized()
        except RuntimeError:
            total_vram = 0
        total_vram = int(total_vram)

    def _check_per_particle_vram(save_pts, hit_cap):
        if total_vram <= 0:
            return
        hits_bytes = hit_cap * 6 * 8
        save_bytes = save_pts * 5 * 8
        if hits_bytes > total_vram:
            raise ValueError(
                f"max_hits={hit_cap} requires "
                f"{hits_bytes / (1024 ** 3):.2f} GiB per particle, "
                f"exceeding total GPU VRAM "
                f"({total_vram / (1024 ** 3):.2f} GiB)"
            )
        if hits_bytes + save_bytes > total_vram:
            raise ValueError(
                f"max_hits={hit_cap} and max_save_pts={save_pts} combined "
                f"require {(hits_bytes + save_bytes) / (1024 ** 3):.2f} GiB "
                f"per particle, exceeding total GPU VRAM "
                f"({total_vram / (1024 ** 3):.2f} GiB)"
            )

    _check_per_particle_vram(initial_save_pts, max_hits)
    per_particle_fixed = 5 * 8 + 5 * 4 + 64
    full_hits_cap = max_hits_cap

    def _trace(indices, save_pts, hit_cap):
        indices = np.asarray(indices, dtype=np.int64)
        count = int(indices.size)
        stz_batch = np.ascontiguousarray(stz[indices], dtype=np.float64)
        vpar_batch = np.ascontiguousarray(vpar[indices], dtype=np.float64)
        tmax_batch = np.ascontiguousarray(tmax_arr[indices], dtype=np.float64)
        mu_batch = np.ascontiguousarray(mu_in[indices], dtype=np.float64)
        trace = firm3dpp.boozer_sympl_gpu_tracing_with_table
        mark_cuda_initialized()
        with field.device_table() as table:
            out = trace(
                table,
                field.srange,
                field.trange,
                field.zrange,
                psip_cells,
                stz_batch,
                mass,
                charge,
                vtotal,
                vpar_batch,
                tmax_batch,
                dt,
                roottol,
                dt_save,
                mu_batch,
                psi0,
                count,
                phases,
                n_zetas,
                m_thetas,
                omegas,
                vpars,
                int(hit_cap),
                s_min,
                s_max,
                phases_stop,
                vpars_stop,
                bool(field.vacuum),
                forget_exact_path,
                predictor_step,
                int(save_pts),
                stop_on_max_hits,
            )
        return (
            np.asarray(out[0], dtype=np.float64),
            np.asarray(out[1], dtype=np.float64),
            np.asarray(out[2], dtype=np.int32),
            np.asarray(out[3], dtype=np.float64),
            np.asarray(out[4], dtype=np.int32),
            np.asarray(out[5], dtype=np.int32),
            np.asarray(out[6], dtype=np.int32),
            np.asarray(out[7], dtype=np.int32),
        )

    completed = [None] * nparticles
    remaining = np.arange(nparticles, dtype=np.int64)
    current_save_pts = initial_save_pts
    current_hit_cap = max_hits
    while remaining.size > 0:
        _check_per_particle_vram(current_save_pts, current_hit_cap)
        bytes_per_particle = max(
            current_save_pts * 5 * 8
            + current_hit_cap * 6 * 8
            + per_particle_fixed,
            1,
        )
        batch_size = max(1, budget // bytes_per_particle)
        retry = []
        need_more_saves = False
        need_more_hits = False
        start = 0
        while start < remaining.size:
            chunk = remaining[start : start + batch_size]
            try:
                out = _trace(chunk, current_save_pts, current_hit_cap)
            except RuntimeError as exc:
                if chunk.size > 1 and "out of memory" in str(exc).lower():
                    batch_size = max(1, chunk.size // 2)
                    continue
                raise
            save_ov = out[6]
            hit_ov = out[7]
            for local, index in enumerate(chunk):
                index = int(index)
                ov_save = (not forget_exact_path) and (int(save_ov[local]) != 0)
                ov_hit = (not stop_on_max_hits) and (int(hit_ov[local]) != 0)
                if ov_save or ov_hit:
                    if ov_save and current_save_pts >= full_save_pts:
                        nominal = (
                            "overflowing float64"
                            if raw_exact is None
                            else str(raw_exact)
                        )
                        raise ValueError(
                            "symplectic trajectory sample count overflowed "
                            f"the 32-bit max_save_pts limit "
                            f"({_INT32_MAX // 5}) (nominal samples: "
                            f"{nominal}); increase dt_save or reduce tmax"
                        )
                    if ov_hit and current_hit_cap >= full_hits_cap:
                        raise ValueError(
                            "symplectic crossing hit count overflowed the "
                            f"32-bit max_hits limit ({full_hits_cap}); "
                            "reduce tmax or the number of crossing planes"
                        )
                    need_more_saves = need_more_saves or ov_save
                    need_more_hits = need_more_hits or ov_hit
                    retry.append(index)
                else:
                    # Copy only the live prefix per particle so finished batch
                    # buffers are freed instead of accumulating peak host RAM.
                    tc = int(out[2][local])
                    hc = int(out[4][local])
                    completed[index] = (
                        np.array(out[0][local], dtype=np.float64, copy=True),
                        (
                            None
                            if forget_exact_path
                            else np.array(
                                out[1][local, :tc], dtype=np.float64, copy=True
                            )
                        ),
                        np.array(
                            out[3][local, :hc], dtype=np.float64, copy=True
                        ),
                        int(out[5][local]),
                    )
            start += chunk.size
        if not retry:
            break
        if need_more_saves:
            current_save_pts = min(
                full_save_pts,
                max(current_save_pts * 4, current_save_pts + 1),
            )
        if need_more_hits:
            current_hit_cap = min(
                full_hits_cap,
                max(current_hit_cap * 4, current_hit_cap + 1, 64),
            )
        remaining = np.asarray(retry, dtype=np.int64)

    stop_status = np.asarray(
        [entry[3] for entry in completed], dtype=np.int32
    )

    if np.any(stop_status == -3):
        warn(
            "GPU symplectic tracing stopped "
            f"{int(np.count_nonzero(stop_status == -3))} particle(s) because "
            "the Newton solver did not converge, the state/step became "
            "non-finite, or phase-crossing indexing overflowed or collapsed "
            "(stop_status == -3).",
            RuntimeWarning,
            stacklevel=2,
        )

    res_tys = []
    res_hits = []
    for i in range(nparticles):
        ep, tr, ht, _ = completed[i]
        res_hits.append(ht)
        if forget_exact_path:
            vpar0 = float(np.clip(vpar[i], -vtotal, vtotal))
            first = np.array(
                [[0.0, stz[i, 0], stz[i, 1], stz[i, 2], vpar0]],
                dtype=np.float64,
            )
            res_tys.append(np.vstack((first, ep)))
        else:
            res_tys.append(tr)

    if return_status:
        return res_tys, res_hits, stop_status
    return res_tys, res_hits


def _wba_raw_exact_max_samples(tmax_arr, dt_save):
    """Exact nominal sample count, before any bounded-buffer padding."""
    if tmax_arr.size == 0:
        return 1
    max_t = float(np.max(tmax_arr))
    return int(np.ceil(max_t / float(dt_save))) + 1


def _wba_full_max_samples(tmax_arr, dt_save):
    raw_exact = _wba_raw_exact_max_samples(tmax_arr, dt_save)
    if raw_exact > _INT32_MAX:
        return _INT32_MAX
    return min(raw_exact + 3, _INT32_MAX)


def _wba_initial_max_samples(tmax_arr, dt_save, max_hits, eval_mode, override):
    raw_exact = _wba_raw_exact_max_samples(tmax_arr, dt_save)
    full = _wba_full_max_samples(tmax_arr, dt_save)
    if override is not None:
        initial = int(override)
    elif eval_mode == 1:
        # Start from a compact per-crossing guess (~64 samples per crossing,
        # floor 1024) so large Poincare batches saturate GPU SMs in one wave;
        # any slow orbits automatically retry at 4x up to ``full``.
        initial = min(full, max(1024, max(1, int(max_hits)) * 64))
    else:
        # Always start bounded, even when the nominal horizon exceeds INT_MAX:
        # early stopping (crossings, vpar, or the s=1 radial wall) usually ends
        # the orbit long before the nominal sample count, and an actual
        # overflow retries up to ``full`` before raising.
        initial = min(full, 65536)
    return max(1, initial), max(full, max(1, initial)), raw_exact


def _wba_empty(nparticles, max_hits, n_evals):
    return (
        np.empty((nparticles, 7), dtype=np.float64),
        np.empty((nparticles, max_hits, 7), dtype=np.float64),
        np.zeros(nparticles, dtype=np.int32),
        np.zeros(nparticles, dtype=np.int32),
        np.zeros(nparticles, dtype=np.int32),
        np.empty((nparticles, n_evals), dtype=np.float64),
        np.empty((nparticles, n_evals), dtype=np.float64),
        np.empty((nparticles, n_evals), dtype=np.float64),
        np.empty((nparticles, n_evals), dtype=np.float64),
        np.empty((nparticles, 12), dtype=np.float64),
    )


def _wba_run_batches(
    execute,
    nparticles,
    max_hits,
    n_evals,
    *,
    tmax_arr,
    dt_save,
    eval_mode,
    record_energy,
    max_samples,
    vram_budget_bytes,
):
    """
    Run ``execute(indices, max_samples)`` in VRAM-sized batches.

    Particles whose sample buffer overflowed are retried on their own with
    four times the samples, up to the full trajectory length, so a fast
    Poincare orbit does not force every particle in the batch to allocate the
    worst-case buffer.
    """
    if nparticles == 0:
        return _wba_empty(0, max_hits, n_evals)
    initial, full, raw_exact = _wba_initial_max_samples(
        tmax_arr, dt_save, max_hits, eval_mode, max_samples
    )
    budget = _resolve_wba_vram_budget(vram_budget_bytes)
    per_particle = [None] * nparticles
    remaining = np.arange(nparticles, dtype=np.int64)
    current = initial
    # Account for hits_d (7*8B) + hit_sample_counts_d (4B), the four DA eval
    # device buffers (4*8B per eval), and per-particle endpoints/summary (~256B).
    fixed_bytes = int(max_hits) * (7 * 8 + 4) + int(n_evals) * 32 + 256
    while remaining.size > 0:
        bytes_per_particle = max(
            current * (16 if record_energy else 8) + fixed_bytes, 1
        )
        batch_size = max(1, budget // bytes_per_particle)
        retry = []
        start = 0
        while start < remaining.size:
            chunk = remaining[start : start + batch_size]
            try:
                out = execute(chunk, current)
            except RuntimeError as exc:
                if chunk.size > 1 and "out of memory" in str(exc).lower():
                    batch_size = max(1, chunk.size // 2)
                    continue
                raise
            overflow = out[4]
            for local, index in enumerate(chunk):
                index = int(index)
                if overflow[local]:
                    if current < full:
                        retry.append(index)
                    elif full >= _INT32_MAX:
                        raise ValueError(
                            "WBA sample count overflowed 32-bit int max_samples "
                            f"limit ({_INT32_MAX}) after {raw_exact} nominal "
                            "samples; increase dt_save or reduce tmax."
                        )
                    else:
                        per_particle[index] = tuple(array[local] for array in out)
                else:
                    per_particle[index] = tuple(array[local] for array in out)
            start += chunk.size
        if not retry:
            break
        next_max = min(full, max(current * 4, current + 1))
        if next_max == current:
            break
        current = next_max
        remaining = np.asarray(retry, dtype=np.int64)

    def _stack(position):
        return np.stack([per_particle[i][position] for i in range(nparticles)])

    return (
        _stack(0).astype(np.float64, copy=False),
        _stack(1).astype(np.float64, copy=False),
        _stack(2).astype(np.int32, copy=False),
        _stack(3).astype(np.int32, copy=False),
        _stack(4).astype(np.int32, copy=False),
        _stack(5).astype(np.float64, copy=False),
        _stack(6).astype(np.float64, copy=False),
        _stack(7).astype(np.float64, copy=False),
        _stack(8).astype(np.float64, copy=False),
        _stack(9).astype(np.float64, copy=False),
    )


def _trace_wba_boozer_impl(
    cfield,
    stz_inits,
    parallel_speeds,
    mus,
    *,
    perturbed,
    tmax,
    dt_save,
    helicity_M,
    helicity_N,
    helicity_Mp,
    helicity_Np,
    eval_mode,
    eval_indices,
    hits_per_map,
    seg_tmax,
    record_energy,
    mass,
    charge,
    Ekin,
    tol,
    phases,
    n_zetas,
    m_thetas,
    omegas,
    vpars,
    max_hits,
    s_min,
    s_max,
    phases_stop,
    vpars_stop,
    vram_budget_bytes,
    max_samples,
):
    if cfield.dtype != np.float64:
        raise NotImplementedError(
            "GPU WBA chaos detection requires double precision "
            "(precision='double')."
        )
    options = _wba_common_options(
        eval_mode=eval_mode,
        eval_indices=eval_indices,
        hits_per_map=hits_per_map,
        seg_tmax=seg_tmax,
        max_hits=max_hits,
        phases=phases,
        n_zetas=n_zetas,
        m_thetas=m_thetas,
        omegas=omegas,
        vpars=vpars,
        s_min=s_min,
        s_max=s_max,
        phases_stop=phases_stop,
        vpars_stop=vpars_stop,
        record_energy=record_energy,
        max_samples=max_samples,
        dt_save=dt_save,
    )
    mass = _wba_finite_float("mass", mass)
    charge = _wba_finite_float("charge", charge)
    tol = _wba_finite_float("tol", tol)
    psi0 = _wba_finite_float("psi0", cfield.psi0)
    flux_charge = psi0 * charge
    if flux_charge == 0.0 or not np.isfinite(1.0 / flux_charge):
        raise ValueError(
            "psi0 and charge must be non-zero with a finite reciprocal product"
        )
    stz_shape = np.shape(stz_inits)
    if len(stz_shape) == 2 and stz_shape[0] > _INT32_MAX // 8:
        raise ValueError("nparticles exceeds 32-bit kernel indexing")
    stz, vpar, tmax_arr, nparticles, max_hits = _check_poincare_inputs(
        stz_inits, parallel_speeds, tmax, mass, charge, tol, options["max_hits"]
    )
    hM, hN, hMp, hNp = _wba_helicities(
        helicity_M, helicity_N, helicity_Mp, helicity_Np
    )
    if vram_budget_bytes is not None:
        _resolve_wba_vram_budget(vram_budget_bytes)
    n_evals = len(options["eval_indices"])

    validated_mus = _validate_mus_array(
        mus, nparticles, np.float64, required=perturbed
    )
    mus_arr = (
        np.full(nparticles, -1.0, dtype=np.float64)
        if validated_mus is None
        else validated_mus
    )

    if not perturbed or Ekin is not None:
        Ekin = _wba_finite_float("Ekin", Ekin)
        _check_finite_scalar("Ekin", Ekin)
        vtotal = _vtotal(Ekin, mass)
        _check_finite_scalar("vtotal", vtotal)
        if not perturbed and np.any(mus_arr < 0):
            _validate_parallel_speeds(vpar, vtotal)
    elif nparticles == 0:
        vtotal = 1.0
    else:
        active = tmax_arr > 0.0
        if not np.any(active):
            vtotal = 1.0
        else:
            with field_eval_lock(cfield.B0):
                cfield.B0.set_points(stz)
                B0 = np.abs(
                    np.asarray(cfield.B0.modB(), dtype=np.float64).reshape(-1)
                )
            v0 = np.sqrt(vpar**2 + 2.0 * mus_arr * B0)
            positive = np.flatnonzero(active & np.isfinite(v0) & (v0 > 0.0))
            if len(positive) == 0:
                raise ValueError(
                    "could not derive a positive speed from the active particles' "
                    "vpar, mu and |B|; pass Ekin"
                )
            vtotal = float(v0[int(positive[0])])

    if nparticles == 0:
        return _wba_empty(0, max_hits, n_evals)

    psip_cells = cfield.psip_cells()
    I_cells = None if (perturbed or hN == 0) else cfield.I_cells()

    def _execute(indices, batch_max_samples):
        count = len(indices)
        stz_batch = _to_pseudo_cartesian(stz[indices], np.float64)
        vpar_batch = np.ascontiguousarray(vpar[indices], dtype=np.float64)
        tmax_batch = np.ascontiguousarray(tmax_arr[indices], dtype=np.float64)
        mu_batch = np.ascontiguousarray(mus_arr[indices], dtype=np.float64)
        dt_batch = np.full(count, -1.0, dtype=np.float64)
        common = [
            cfield.srange,
            cfield.trange,
            cfield.zrange,
            psip_cells,
        ]
        if perturbed:
            common.extend(
                [
                    cfield.saw_omegas,
                    cfield.saw_srange,
                    cfield.saw_m,
                    cfield.saw_n,
                    cfield.saw_phihats,
                    cfield.saw_nharmonics,
                ]
            )
        else:
            common.append(I_cells)
        common.extend(
            [
                stz_batch,
                mass,
                charge,
                vtotal,
                vpar_batch,
                tmax_batch,
                tol,
                dt_batch,
                mu_batch,
                psi0,
                count,
                options["phases"],
                options["n_zetas"],
                options["m_thetas"],
                options["omegas"],
                options["vpars"],
                options["max_hits"],
                options["s_min"],
                options["s_max"],
                options["phases_stop"],
                options["vpars_stop"],
            ]
        )
        if not perturbed:
            common.append(cfield.vacuum)
        common.extend(
            [
                options["dt_save"],
                int(batch_max_samples),
                hM,
                hN,
                hMp,
                hNp,
                options["eval_mode"],
                options["eval_indices"],
                options["hits_per_map"],
                options["seg_tmax"],
                options["record_energy"],
            ]
        )
        if perturbed:
            common.append(cfield.saw_phases)
        mark_cuda_initialized()
        with cfield._launch_quad_pts() as quad_pts:
            is_table = isinstance(quad_pts, firm3dpp.DeviceInterpolantTable)
            if perturbed:
                if cfield.vacuum:
                    trace = (
                        firm3dpp.boozer_saw_wba_gpu_tracing_with_table
                        if is_table
                        else firm3dpp.boozer_saw_wba_gpu_tracing
                    )
                else:
                    trace = (
                        firm3dpp.boozer_saw_nok_wba_gpu_tracing_with_table
                        if is_table
                        else firm3dpp.boozer_saw_nok_wba_gpu_tracing
                    )
            else:
                trace = (
                    firm3dpp.boozer_wba_gpu_tracing_with_table
                    if is_table
                    else firm3dpp.boozer_wba_gpu_tracing
                )
            return trace(quad_pts, *common)

    return _wba_run_batches(
        _execute,
        nparticles,
        options["max_hits"],
        n_evals,
        tmax_arr=tmax_arr,
        dt_save=options["dt_save"],
        eval_mode=options["eval_mode"],
        record_energy=options["record_energy"],
        max_samples=options["max_samples"],
        vram_budget_bytes=vram_budget_bytes,
    )


def trace_wba_boozer_gpu(
    field,
    stz_inits,
    parallel_speeds,
    *,
    tmax,
    dt_save,
    helicity_M,
    helicity_N,
    helicity_Mp=None,
    helicity_Np=None,
    eval_mode=0,
    eval_indices=(),
    hits_per_map=1,
    seg_tmax=None,
    record_energy=False,
    mass=ALPHA_PARTICLE_MASS,
    charge=ALPHA_PARTICLE_CHARGE,
    Ekin=FUSION_ALPHA_PARTICLE_ENERGY,
    mus=None,
    tol=1e-8,
    phases=(),
    n_zetas=(),
    m_thetas=(),
    omegas=(),
    vpars=(),
    max_hits=0,
    s_min=0.0,
    s_max=1.0,
    phases_stop=False,
    vpars_stop=False,
    vram_budget_bytes=None,
    max_samples=None,
):
    r"""
    Trace an equilibrium field on the GPU and return WBA chaos diagnostics.

    This is the batched WBA entry point behind
    :class:`~firm3d.trajectory_helpers.poincare.PassingPoincare` and
    :class:`~firm3d.trajectory_helpers.phase_space.MapEquilibrium`. It records
    Poincare crossings, samples the trajectory on the uniform ``k * dt_save``
    grid, and evaluates the Weighted Birkhoff Average at ``eval_indices``.

    Args:
        field: A :class:`~firm3d.catapult.field.CatapultBoozerField` in double
            precision.
        stz_inits: ``(nparticles, 3)`` initial ``(s, theta, zeta)``.
        parallel_speeds: ``(nparticles,)`` initial parallel velocities.
        tmax: Maximum integration time, scalar or per particle.
        dt_save: Trajectory sampling interval.
        helicity_M, helicity_N: Field-strength helicity ``(M, N)``. Each
            helicity entry is an exact integer of magnitude at most ``2**53``.
        helicity_Mp, helicity_Np: Mapping-coordinate helicity ``(M', N')``;
            defaults follow ``compute_peta``.
        eval_mode: ``0`` for sample-index evaluations, ``1`` for Poincare
            hit-step evaluations.
        eval_indices: Sample indices (mode 0, ``-1`` for the final sample) or
            zero-based map steps (mode 1).
        hits_per_map: Positive crossing count in either mode. A return map
            typically uses ``1`` for passing and ``2`` for trapped particles.
        seg_tmax: Segment horizon, positive in mode 1 and nonnegative in mode 0.
        record_energy: Also evaluate the energy at each WBA point.
        mass, charge, Ekin: Particle parameters; ``Ekin`` sets the speed scale.
        mus: Optional per-particle ``mu/mass = vperp^2 / (2 |B|)``. Boolean
            arrays or sequences containing bools are rejected with
            ``ValueError``. If omitted, the kernel derives it from ``Ekin``
            and the parallel speed.
        tol: Adaptive-solver tolerance.
        phases, n_zetas, m_thetas, omegas, vpars: Crossing-plane definition.
        max_hits: Maximum crossings recorded per particle; ``0`` disables hits.
        s_min, s_max: Radial stopping bounds for the Poincare plane.
        phases_stop, vpars_stop: Whether a phase/parallel-speed crossing stops
            the particle.
        vram_budget_bytes: Approximate per-launch sample-buffer budget. The
            launch is split into batches to stay below it, and overflowed
            particles are retried with a larger buffer.
        max_samples: Optional initial sample-buffer override, mainly for tests.

    Returns:
        The ten WBA arrays ``endpoints, hits, hit_counts, sample_counts,
        sample_overflow, da_values, da_times, eval_petas, eval_energies,
        summary``. ``endpoints`` has shape ``(nparticles, 7)`` in native
        pseudo-Cartesian coordinates ``(t, x1, x2, zeta, vpar, dt, mu)`` where
        ``s = hypot(x1, x2)`` and ``theta = atan2(x2, x1)`` (unlike
        :func:`trace_poincare_boozer_gpu`, which converts endpoints to Boozer
        ``(t, s, theta, zeta, ...)``).

    Note:
        MPI callers that invoke this function directly with potentially empty
        per-rank shards over a lazy MPI :class:`InterpolatedBoozerField` must
        warm ``field.psip_cells()`` (and ``field.I_cells()`` when ``vacuum``
        mode omits ``I`` on a non-vacuum field) collectively before sharding.
    """
    if not isinstance(field, CatapultBoozerField):
        raise TypeError(
            f"field must be a CatapultBoozerField, got {type(field).__name__}"
        )
    return _trace_wba_boozer_impl(
        field,
        stz_inits,
        parallel_speeds,
        mus,
        perturbed=False,
        tmax=tmax,
        dt_save=dt_save,
        helicity_M=helicity_M,
        helicity_N=helicity_N,
        helicity_Mp=helicity_Mp,
        helicity_Np=helicity_Np,
        eval_mode=eval_mode,
        eval_indices=eval_indices,
        hits_per_map=hits_per_map,
        seg_tmax=seg_tmax,
        record_energy=record_energy,
        mass=mass,
        charge=charge,
        Ekin=Ekin,
        tol=tol,
        phases=phases,
        n_zetas=n_zetas,
        m_thetas=m_thetas,
        omegas=omegas,
        vpars=vpars,
        max_hits=max_hits,
        s_min=s_min,
        s_max=s_max,
        phases_stop=phases_stop,
        vpars_stop=vpars_stop,
        vram_budget_bytes=vram_budget_bytes,
        max_samples=max_samples,
    )


def trace_wba_boozer_perturbed_gpu(
    perturbed_field,
    stz_inits,
    parallel_speeds,
    mus,
    *,
    tmax,
    dt_save,
    helicity_M,
    helicity_N,
    helicity_Mp=None,
    helicity_Np=None,
    eval_mode=0,
    eval_indices=(),
    hits_per_map=1,
    seg_tmax=None,
    record_energy=False,
    mass=ALPHA_PARTICLE_MASS,
    charge=ALPHA_PARTICLE_CHARGE,
    Ekin=None,
    tol=1e-8,
    phases=(),
    n_zetas=(),
    m_thetas=(),
    omegas=(),
    vpars=(),
    max_hits=0,
    s_min=0.0,
    s_max=1.0,
    phases_stop=False,
    vpars_stop=False,
    vram_budget_bytes=None,
    max_samples=None,
):
    r"""
    Trace a shear Alfven wave field on the GPU and return WBA diagnostics.

    The arguments and return value follow :func:`trace_wba_boozer_gpu`
    (including pseudo-Cartesian ``endpoints`` layout, bool-``mus`` rejection,
    and collective pre-warm of ``perturbed_field.psip_cells()`` before sharded
    MPI calls with empty ranks), with ``mu`` given per particle because the
    waves do work on the particles and ``Ekin`` optional (when omitted, the
    speed scale comes from the first active particle).
    """
    if not isinstance(perturbed_field, CatapultPerturbedBoozerField):
        raise TypeError(
            "perturbed_field must be a CatapultPerturbedBoozerField, got "
            f"{type(perturbed_field).__name__}"
        )
    return _trace_wba_boozer_impl(
        perturbed_field,
        stz_inits,
        parallel_speeds,
        mus,
        perturbed=True,
        tmax=tmax,
        dt_save=dt_save,
        helicity_M=helicity_M,
        helicity_N=helicity_N,
        helicity_Mp=helicity_Mp,
        helicity_Np=helicity_Np,
        eval_mode=eval_mode,
        eval_indices=eval_indices,
        hits_per_map=hits_per_map,
        seg_tmax=seg_tmax,
        record_energy=record_energy,
        mass=mass,
        charge=charge,
        Ekin=Ekin,
        tol=tol,
        phases=phases,
        n_zetas=n_zetas,
        m_thetas=m_thetas,
        omegas=omegas,
        vpars=vpars,
        max_hits=max_hits,
        s_min=s_min,
        s_max=s_max,
        phases_stop=phases_stop,
        vpars_stop=vpars_stop,
        vram_budget_bytes=vram_budget_bytes,
        max_samples=max_samples,
    )


def trace_poincare_boozer_gpu(
    field,
    stz_inits,
    parallel_speeds,
    *,
    tmax=1e-2,
    mass=ALPHA_PARTICLE_MASS,
    charge=ALPHA_PARTICLE_CHARGE,
    Ekin=FUSION_ALPHA_PARTICLE_ENERGY,
    mus=None,
    tol=1e-9,
    phases=(),
    n_zetas=(),
    m_thetas=(),
    omegas=(),
    vpars=(),
    max_hits=500,
    s_min=0.0,
    s_max=1.0,
    phases_stop=False,
    vpars_stop=False,
    backgrounds=None,
    rng_seed=0,
):
    """
    Record Poincare crossings in an equilibrium field in one batched launch.

    Returns (endpoints, hits, hit_counts): endpoints has seven Boozer columns
    [t, s, theta, zeta, v_par, dt, mu] (eight with collisions, appending v)
    matching trace_particles_boozer_gpu (theta is wrapped to [-pi, pi] and
    zeta is wrapped after any accepted step, while zero-duration particles
    retain their input zeta); hits is (nparticles, max_hits, 7) with rows
    [t_hit, hit_idx, s, theta, zeta, v_par, mu] holding continuous unwrapped
    theta and zeta; hit_counts holds the number of rows written per particle.
    An empty batch is passed through so the crossing configuration is still
    validated. Optional ``mus`` rejects boolean arrays and sequences containing
    bools with ``ValueError``.
    """
    if not isinstance(field, CatapultBoozerField):
        raise TypeError(
            f"field must be a CatapultBoozerField, got {type(field).__name__}"
        )
    if field.dtype != np.float64:
        raise ValueError(
            "Poincare tracing runs in double precision; build the field with "
            "precision='double'"
        )
    stz, vpar, tmax_arr, nparticles, max_hits = _check_poincare_inputs(
        stz_inits, parallel_speeds, tmax, mass, charge, tol, max_hits
    )
    _check_finite_scalar("Ekin", Ekin)
    vtotal = _vtotal(Ekin, mass)
    if mus is not None and backgrounds is not None:
        raise NotImplementedError(
            "Explicit per-particle mus is not supported with collisional "
            "Poincare tracing."
        )
    validated_mus = _validate_mus_array(
        mus, nparticles, np.float64, required=False
    )
    mu_in = (
        _per_particle(None, nparticles, np.float64, -1.0)
        if validated_mus is None
        else validated_mus
    )
    if nparticles > 0 and validated_mus is None:
        _validate_parallel_speeds(vpar, vtotal)
    cpp_backgrounds = (
        None
        if backgrounds is None
        else _prepare_backgrounds(backgrounds, mass, charge, None)
    )
    return _launch_poincare(
        field,
        _to_pseudo_cartesian(stz, np.float64),
        vpar,
        tmax_arr,
        mass,
        charge,
        vtotal,
        tol,
        phases,
        n_zetas,
        m_thetas,
        omegas,
        vpars,
        max_hits,
        s_min,
        s_max,
        phases_stop,
        vpars_stop,
        mu_in,
        cpp_backgrounds,
        rng_seed,
    )


def trace_poincare_boozer_perturbed_gpu(
    perturbed_field,
    stz_inits,
    parallel_speeds,
    mus,
    *,
    tmax=1e-2,
    mass=ALPHA_PARTICLE_MASS,
    charge=ALPHA_PARTICLE_CHARGE,
    Ekin=None,
    tol=1e-9,
    phases=(),
    n_zetas=(),
    m_thetas=(),
    omegas=(),
    vpars=(),
    max_hits=500,
    s_min=0.0,
    s_max=1.0,
    phases_stop=False,
    vpars_stop=False,
    backgrounds=None,
    rng_seed=0,
):
    """
    Record Poincare crossings in a shear Alfven wave field in one batched call.

    The arguments and return value follow trace_poincare_boozer_gpu, with mu
    given per particle because the wave does work on the particles. Ekin only
    sets the speed scale for the adaptive step; when None it is derived from
    the first active particle with a positive birth speed, as in
    trace_particles_boozer_perturbed_with_collisions_gpu.
    """
    if not isinstance(perturbed_field, CatapultPerturbedBoozerField):
        raise TypeError(
            "perturbed_field must be a CatapultPerturbedBoozerField, got "
            f"{type(perturbed_field).__name__}"
        )
    if perturbed_field.dtype != np.float64:
        raise ValueError(
            "Poincare tracing runs in double precision; build the field with "
            "precision='double'"
        )
    stz, vpar, tmax_arr, nparticles, max_hits = _check_poincare_inputs(
        stz_inits, parallel_speeds, tmax, mass, charge, tol, max_hits
    )
    mus_arr = np.ascontiguousarray(mus, dtype=np.float64)
    if mus_arr.shape != (nparticles,):
        raise ValueError(f"mus must have shape ({nparticles},), got {mus_arr.shape}")
    if nparticles > 0 and (
        not np.all(np.isfinite(mus_arr)) or np.any(mus_arr < 0.0)
    ):
        raise ValueError("mus must contain finite non-negative values")
    if Ekin is not None:
        _check_finite_scalar("Ekin", Ekin)
        vtotal = _vtotal(Ekin, mass)
    elif nparticles == 0:
        vtotal = 1.0
    else:
        active = tmax_arr > 0.0
        if not np.any(active):
            vtotal = 1.0
        else:
            with field_eval_lock(perturbed_field.B0):
                perturbed_field.B0.set_points(stz)
                B0 = np.abs(
                    np.asarray(perturbed_field.B0.modB(), dtype=np.float64).reshape(-1)
                )
            v0 = np.sqrt(vpar**2 + 2.0 * mus_arr * B0)
            positive = np.flatnonzero(active & np.isfinite(v0) & (v0 > 0.0))
            if len(positive) == 0:
                raise ValueError(
                    "could not derive a positive speed from the active particles' "
                    "vpar, mu and |B|; pass Ekin"
                )
            vtotal = float(v0[int(positive[0])])
    cpp_backgrounds = (
        None
        if backgrounds is None
        else _prepare_backgrounds(backgrounds, mass, charge, None)
    )
    return _launch_poincare(
        perturbed_field,
        _to_pseudo_cartesian(stz, np.float64),
        vpar,
        tmax_arr,
        mass,
        charge,
        vtotal,
        tol,
        phases,
        n_zetas,
        m_thetas,
        omegas,
        vpars,
        max_hits,
        s_min,
        s_max,
        phases_stop,
        vpars_stop,
        mus_arr,
        cpp_backgrounds,
        rng_seed,
    )


def _launch_boozer_collision(
    cfield,
    x_inits,
    parallel_speeds,
    tmax,
    dt,
    mass,
    charge,
    vtotal,
    tol,
    backgrounds,
    rng_seed,
):
    """
    One collisional CATAPULT launch in a CatapultBoozerField, from
    pseudo-Cartesian initial conditions x_inits of shape (nparticles, 3).

    Unlike _launch_boozer this takes no mu: collisions change the magnetic
    moment, so a run cannot be continued from one and the kernel always
    derives the initial mu from vtotal and the parallel speed. Returns the
    (nparticles, 8) array (t, x1, x2, zeta, vpar, dt, mu, v) in float64.
    """
    x_inits = np.ascontiguousarray(x_inits, dtype=np.float64)
    if x_inits.ndim != 2 or x_inits.shape[1] != 3:
        raise ValueError(
            f"initial positions must have shape (nparticles, 3), got {x_inits.shape}"
        )
    if not np.all(np.isfinite(x_inits)):
        raise ValueError("initial positions contain NaN or infinite values")
    _check_finite_scalar("vtotal", vtotal)
    nparticles = x_inits.shape[0]
    parallel_speeds = np.ascontiguousarray(parallel_speeds, dtype=np.float64)
    tmax = np.ascontiguousarray(tmax, dtype=np.float64)
    dt = np.ascontiguousarray(dt, dtype=np.float64)
    _check_per_particle(nparticles, parallel_speeds=parallel_speeds, tmax=tmax, dt=dt)
    _validate_parallel_speeds(parallel_speeds, vtotal)
    mark_cuda_initialized()
    with cfield._launch_quad_pts() as quad_pts:
        out = firm3dpp.boozer_collision_gpu_tracing(
            quad_pts=quad_pts,
            srange=cfield.srange,
            trange=cfield.trange,
            zrange=cfield.zrange,
            stz_init=x_inits,
            m=mass,
            q=charge,
            vtotal=vtotal,
            vtang=parallel_speeds,
            tmax=tmax,
            tol=tol,
            dt_in=dt,
            psi0=cfield.psi0,
            nparticles=nparticles,
            backgrounds=backgrounds,
            vacuum=cfield.vacuum,
            rng_seed=int(rng_seed),
        )
        return np.asarray(out, dtype=np.float64).reshape(nparticles, 8)


def _launch_boozer_saw_collision(
    cfield, x_inits, parallel_speeds, mus, tmax, dt, mass, charge, vtotal, tol,
    backgrounds, rng_seed,
):
    """
    One collisional CATAPULT launch in a CatapultPerturbedBoozerField. The
    wave makes mu an input; initial positions are (s, theta, zeta).
    """
    if cfield.dtype != np.float64:
        raise ValueError(
            "collisional tracing runs in double precision; build the field "
            "with precision='double'"
        )
    x_inits = _to_pseudo_cartesian(x_inits, np.float64)
    if x_inits.ndim != 2 or x_inits.shape[1] != 3:
        raise ValueError(
            f"initial positions must have shape (nparticles, 3), got {x_inits.shape}"
        )
    if not np.all(np.isfinite(x_inits)):
        raise ValueError("initial positions contain NaN or infinite values")
    _check_finite_scalar("vtotal", vtotal)
    _check_finite_scalar("tol", tol)
    nparticles = x_inits.shape[0]
    parallel_speeds = np.ascontiguousarray(parallel_speeds, dtype=np.float64)
    mus = np.ascontiguousarray(mus, dtype=np.float64)
    tmax = np.ascontiguousarray(tmax, dtype=np.float64)
    dt = np.ascontiguousarray(dt, dtype=np.float64)
    _check_per_particle(
        nparticles,
        parallel_speeds=parallel_speeds,
        mus=mus,
        tmax=tmax,
        dt=dt,
    )
    if np.any(mus < 0):
        raise ValueError("mus must contain non-negative values")
    if np.any(tmax < 0):
        raise ValueError("tmax must be non-negative")
    mark_cuda_initialized()
    trace = (
        firm3dpp.boozer_saw_collision_gpu_tracing
        if cfield.vacuum
        else firm3dpp.boozer_saw_nok_collision_gpu_tracing
    )
    with cfield._launch_quad_pts() as quad_pts:
        out = trace(
            quad_pts=quad_pts, srange=cfield.srange, trange=cfield.trange,
            zrange=cfield.zrange, saw_omega=cfield.saw_omegas,
            saw_phases=cfield.saw_phases,
            saw_srange=cfield.saw_srange, saw_m=cfield.saw_m, saw_n=cfield.saw_n,
            saw_phihats=cfield.saw_phihats,
            saw_nharmonics=cfield.saw_nharmonics, stz_init=x_inits,
            m=mass, q=charge, vtotal=vtotal, vtang=parallel_speeds,
            tmax=tmax, tol=tol, dt_in=dt, mu_in=mus, psi0=cfield.psi0,
            nparticles=nparticles, backgrounds=backgrounds,
            rng_seed=int(rng_seed),
        )
        return np.asarray(out, dtype=np.float64).reshape(nparticles, 8)


def _launch_cartesian_collision(
    cfield,
    xyz_inits,
    parallel_speeds,
    tmax,
    dt,
    mass,
    charge,
    vtotal,
    tol,
    backgrounds,
    rng_seed,
):
    """
    One collisional CATAPULT launch in a CatapultCartesianField. Returns the
    (nparticles, 8) array (t, x, y, z, vpar, dt, mu, v) in float64.
    """
    xyz_inits = np.ascontiguousarray(xyz_inits, dtype=np.float64)
    if xyz_inits.ndim != 2 or xyz_inits.shape[1] != 3:
        raise ValueError(
            f"initial positions must have shape (nparticles, 3), got {xyz_inits.shape}"
        )
    if not np.all(np.isfinite(xyz_inits)):
        raise ValueError("initial positions contain NaN or infinite values")
    _check_finite_scalar("vtotal", vtotal)
    nparticles = xyz_inits.shape[0]
    parallel_speeds = np.ascontiguousarray(parallel_speeds, dtype=np.float64)
    tmax = np.ascontiguousarray(tmax, dtype=np.float64)
    dt = np.ascontiguousarray(dt, dtype=np.float64)
    _check_per_particle(nparticles, parallel_speeds=parallel_speeds, tmax=tmax, dt=dt)
    _validate_parallel_speeds(parallel_speeds, vtotal)
    mark_cuda_initialized()
    with cfield._launch_quad_pts() as quad_pts:
        out = firm3dpp.cartesian_collision_gpu_tracing(
            quad_pts=quad_pts,
            rrange=cfield.rrange,
            phirange=cfield.phirange,
            zrange=cfield.zrange,
            xyz_init=xyz_inits,
            m=mass,
            q=charge,
            vtotal=vtotal,
            vtang=parallel_speeds,
            tmax=tmax,
            tol=tol,
            dt_in=dt,
            nparticles=nparticles,
            backgrounds=backgrounds,
            rng_seed=int(rng_seed),
        )
        return np.asarray(out, dtype=np.float64).reshape(nparticles, 8)


def trace_particles_boozer_with_collisions_gpu(
    field,
    stz_inits,
    parallel_speeds,
    backgrounds,
    tmax=1e-4,
    mass=ALPHA_PARTICLE_MASS,
    charge=ALPHA_PARTICLE_CHARGE,
    Ekin=FUSION_ALPHA_PARTICLE_ENERGY,
    tol=1e-9,
    dt=None,
    rng_seed=0,
):
    r"""
    Trace particles in Boozer coordinates on the GPU, including Monte Carlo
    Coulomb collisions.

    The collision operator is the one
    :func:`~firm3d.field.collisions.trace_particles_boozer_with_collisions`
    uses. It is applied as a kick after each accepted orbit step, sub-cycled
    when the collision rates are fast relative to that step.

    The output has seven columns: ``[t, s, theta, zeta, v_par, v, dt]``.
    Collisions change the total speed ``v``, so it is reported: it carries
    the kinetic energy :math:`E = \tfrac{1}{2} m v^2`, and with :math:`|B|`
    at the returned position it gives back
    :math:`\mu = (v^2 - v_\parallel^2)/(2|B|)`. The first six columns match
    the CPU entry point, which appends ``v`` for the same reason; the final
    step size ``dt`` sits in the last column.

    Differences from the CPU entry point:

    * ``Ekin`` sets the initial speed of every particle, not merely a
      normalization: ``mu`` is derived from it as
      ``(vtotal**2 - v_par**2) / (2 |B|)``. Passing ``|v_par| > vtotal``
      would therefore give a negative ``mu``, so it is rejected.
    * only the final state is returned, not the trajectory, so unlike
      :func:`trace_particles_boozer_gpu` there is no ``forget_exact_path``
      option and no ``(res_tys, res_hits)`` form;
    * stopping criteria are not available.

    Results are not comparable element-by-element with the CPU tracer even at
    a fixed seed: the two draw from different generators (Philox against
    mt19937_64) and take different step sequences, so agreement is
    statistical.

    Args:
        field: A :class:`~firm3d.catapult.field.CatapultBoozerField` built in
            double precision.
        stz_inits: ``(nparticles, 3)`` array of initial ``(s, theta, zeta)``.
        parallel_speeds: ``(nparticles,)`` array of initial ``v_par`` in m/s.
        backgrounds: A :class:`~firm3d.field.collisions.ThermalBackground` or
            a list of them; coefficients are summed over species.
        tmax: Integration time in seconds, either a scalar applied to every
            particle or a per-particle array of shape ``(nparticles,)``.
        mass: EP mass in kg.
        charge: EP charge in C.
        Ekin: Kinetic energy in Joule, one value for all particles.
        tol: Tolerance for the adaptive step control.
        dt: Initial step size; ``None`` lets the tracer choose.
        rng_seed: Base seed. Each particle uses a Philox stream keyed on its
            global index, so results do not depend on the block layout.

    Returns:
        ``(nparticles, 7)`` array of final states,
        ``[t, s, theta, zeta, v_par, v, dt]``.

    Raises:
        ValueError: If ``field`` is not in double precision; if
            ``backgrounds`` is empty or holds more than
            ``firm3dpp.COLL_MAX_SPECIES`` species; if ``parallel_speeds``
            does not match ``stz_inits`` in length or exceeds ``vtotal`` in
            magnitude; or if the profiles give an unphysical Coulomb
            logarithm.
    """
    if not isinstance(field, CatapultBoozerField):
        raise TypeError(
            f"field must be a CatapultBoozerField, got {type(field).__name__}"
        )
    if field.dtype != np.float64:
        raise ValueError(
            "collisional tracing runs in double precision; build the field "
            "with precision='double'"
        )
    nparticles = stz_inits.shape[0]
    vtotal = _vtotal(Ekin, mass)
    cpp_backgrounds = _prepare_backgrounds(
        backgrounds, mass, charge, "trace_particles_boozer_gpu"
    )
    out = _launch_boozer_collision(
        field,
        _to_pseudo_cartesian(stz_inits, np.float64),
        parallel_speeds,
        _per_particle(tmax, nparticles, np.float64, None),
        _per_particle(dt, nparticles, np.float64, -1.0),
        mass,
        charge,
        vtotal,
        tol,
        cpp_backgrounds,
        rng_seed,
    )
    return _collision_columns(_to_boozer(out))


def trace_particles_boozer_perturbed_with_collisions_gpu(
    perturbed_field,
    stz_inits,
    parallel_speeds,
    mus,
    backgrounds,
    tmax=1e-4,
    mass=ALPHA_PARTICLE_MASS,
    charge=ALPHA_PARTICLE_CHARGE,
    Ekin=None,
    tol=1e-9,
    dt=None,
    rng_seed=0,
):
    """
    GPU perturbed tracing with Coulomb collisions; returns the CPU layout
    (res_tys, res_hits), with (2, 6) trajectories and (1, 7) hits.
    """
    if not isinstance(perturbed_field, CatapultPerturbedBoozerField):
        raise TypeError(
            "perturbed_field must be a CatapultPerturbedBoozerField, got "
            f"{type(perturbed_field).__name__}"
        )
    if perturbed_field.dtype != np.float64:
        raise ValueError(
            "collisional tracing runs in double precision; build the field "
            "with precision='double'"
        )
    nparticles = stz_inits.shape[0]
    if nparticles == 0:
        return [], []
    stz = np.ascontiguousarray(stz_inits, dtype=np.float64)
    if stz.ndim != 2 or stz.shape[1] != 3:
        raise ValueError(
            f"initial positions must have shape (nparticles, 3), got {stz.shape}"
        )
    if not np.all(np.isfinite(stz)):
        raise ValueError("initial positions contain NaN or infinite values")
    vpar = np.ascontiguousarray(parallel_speeds, dtype=np.float64)
    mus_arr = np.ascontiguousarray(mus, dtype=np.float64)
    tmax_arr = _per_particle(tmax, nparticles, np.float64, None)
    dt_arr = _per_particle(dt, nparticles, np.float64, -1.0)
    _check_per_particle(
        nparticles,
        parallel_speeds=vpar,
        mus=mus_arr,
        tmax=tmax_arr,
        dt=dt_arr,
    )
    if np.any(mus_arr < 0):
        raise ValueError("mus must contain non-negative values")
    if np.any(tmax_arr < 0):
        raise ValueError("tmax must be non-negative")
    _check_finite_scalar("tol", tol)

    cpp_backgrounds = _prepare_backgrounds(
        backgrounds, mass, charge, "trace_particles_boozer_perturbed_gpu"
    )
    # the initial speed of each particle sets the first trajectory row
    with field_eval_lock(perturbed_field.B0):
        perturbed_field.B0.set_points(stz)
        B0 = np.asarray(perturbed_field.B0.modB(), dtype=np.float64).reshape(-1)
    v0 = np.sqrt(vpar**2 + 2.0 * mus_arr * np.abs(B0))
    active = tmax_arr > 0.0
    if not np.any(active):
        tys = [
            np.array([[0.0, *stz[j], vpar[j], v0[j]]] * 2, dtype=np.float64)
            for j in range(nparticles)
        ]
        hits = [np.asarray([]) for _ in range(nparticles)]
        return tys, hits

    if Ekin is None:
        # Normalize by the first active particle with positive birth speed so
        # a zero-duration stationary particle does not block active ones.
        pos_active = np.flatnonzero(active & np.isfinite(v0) & (v0 > 0.0))
        if len(pos_active) == 0:
            raise ValueError(
                "could not derive a positive speed from active particles' "
                "vpar, mu and |B|; pass Ekin"
            )
        vtotal = float(v0[int(pos_active[0])])
    else:
        vtotal = _vtotal(Ekin, mass)

    if np.all(active):
        final = _launch_boozer_saw_collision(
            perturbed_field,
            stz,
            vpar,
            mus_arr,
            tmax_arr,
            dt_arr,
            mass,
            charge,
            vtotal,
            tol,
            cpp_backgrounds,
            rng_seed,
        )
        return _perturbed_collision_format(stz, vpar, v0, final, tmax_arr)

    tys = [None] * nparticles
    hits = [np.asarray([]) for _ in range(nparticles)]
    act_final = _launch_boozer_saw_collision(
        perturbed_field,
        stz[active],
        vpar[active],
        mus_arr[active],
        tmax_arr[active],
        dt_arr[active],
        mass,
        charge,
        vtotal,
        tol,
        cpp_backgrounds,
        rng_seed,
    )
    act_tys, act_hits = _perturbed_collision_format(
        stz[active], vpar[active], v0[active], act_final, tmax_arr[active]
    )
    for idx, ty, hit in zip(np.flatnonzero(active), act_tys, act_hits):
        tys[int(idx)] = ty
        hits[int(idx)] = hit
    for j in np.flatnonzero(~active):
        j = int(j)
        tys[j] = np.array([[0.0, *stz[j], vpar[j], v0[j]]] * 2, dtype=np.float64)
    return tys, hits


def trace_particles_cartesian_with_collisions_gpu(
    field,
    xyz_inits,
    parallel_speeds,
    backgrounds,
    tmax=1e-4,
    mass=ALPHA_PARTICLE_MASS,
    charge=ALPHA_PARTICLE_CHARGE,
    Ekin=FUSION_ALPHA_PARTICLE_ENERGY,
    tol=1e-9,
    dt=None,
    rng_seed=0,
):
    """
    Trace particles in Cartesian coordinates on the GPU, including Monte
    Carlo Coulomb collisions.

    The collision operator matches
    :func:`trace_particles_boozer_with_collisions_gpu`. The thermal profiles
    remain functions of the flux label ``s``; since the Cartesian state does
    not carry ``s``, the field must be built with a ``flux_label``, which is
    tabulated alongside the magnetic field and evaluated at the particle
    position after each accepted orbit step.

    The output has seven columns: ``[t, x, y, z, v_par, v, dt]``; see
    :func:`trace_particles_boozer_with_collisions_gpu` for why the total
    speed ``v`` is reported and for the other differences from CPU tracing.

    Args:
        field: A :class:`~firm3d.catapult.field.CatapultCartesianField` built
            in double precision with a ``flux_label``.
        xyz_inits: ``(nparticles, 3)`` array of initial ``(x, y, z)``.
        parallel_speeds: ``(nparticles,)`` array of initial ``v_par`` in m/s.
        backgrounds: A :class:`~firm3d.field.collisions.ThermalBackground` or
            a list of them; coefficients are summed over species.
        tmax: Integration time in seconds, either a scalar applied to every
            particle or a per-particle array of shape ``(nparticles,)``.
        mass: EP mass in kg.
        charge: EP charge in C.
        Ekin: Kinetic energy in Joule, one value for all particles.
        tol: Tolerance for the adaptive step control.
        dt: Initial step size; ``None`` lets the tracer choose.
        rng_seed: Base seed. Each particle uses a Philox stream keyed on its
            global index, so results do not depend on the block layout.

    Returns:
        ``(nparticles, 7)`` array of final states,
        ``[t, x, y, z, v_par, v, dt]``.

    Raises:
        ValueError: If the field carries no flux label or is not in double
            precision; if ``backgrounds`` is empty or holds more than
            ``firm3dpp.COLL_MAX_SPECIES`` species; if ``parallel_speeds``
            does not match ``xyz_inits`` in length or exceeds ``vtotal`` in
            magnitude; or if the profiles give an unphysical Coulomb
            logarithm.
    """
    if not isinstance(field, CatapultCartesianField):
        raise TypeError(
            f"field must be a CatapultCartesianField, got {type(field).__name__}"
        )
    if not getattr(field, "has_flux_label", False):
        raise ValueError(
            "the collisional kernel reads the flux label as an interpolant "
            "column, so the field must be built with a flux_label; use "
            "trace_particles_cartesian_gpu for a collisionless trace"
        )
    if field.dtype != np.float64:
        raise ValueError(
            "collisional tracing runs in double precision; build the field "
            "with precision='double'"
        )
    nparticles = xyz_inits.shape[0]
    vtotal = _vtotal(Ekin, mass)
    cpp_backgrounds = _prepare_backgrounds(
        backgrounds, mass, charge, "trace_particles_cartesian_gpu"
    )
    out = _launch_cartesian_collision(
        field,
        xyz_inits,
        parallel_speeds,
        _per_particle(tmax, nparticles, np.float64, None),
        _per_particle(dt, nparticles, np.float64, -1.0),
        mass,
        charge,
        vtotal,
        tol,
        cpp_backgrounds,
        rng_seed,
    )
    return _collision_columns(out)
