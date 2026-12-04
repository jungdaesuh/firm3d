"""GPU FP64 symplectic tracing: physics, parity, batching and validation.

The symplectic GPU solver integrates the same canonical Boozer equations as
``symplectic.cpp`` directly in ``(s, theta, zeta, p_zeta)`` and uses a true
C1 cubic Hermite dense output.  These tests exercise the public Python entry
points and both native bindings (per-call upload and cached device table).
They never run on a CPU-only build: ``HAS_CUDA`` is deliberately the same
capability gate as the rest of the GPU suite, so a CUDA build that forgets to
register the symplectic bindings fails rather than silently skipping.
"""

import functools
import math
import os
import threading
import time
import unittest
import warnings
from decimal import Decimal
from fractions import Fraction
from unittest import mock

import numpy as np

import firm3d
import firm3dpp
from firm3d.catapult import tracing as catapult_tracing
from firm3d.catapult.field import CatapultBoozerField, CatapultPerturbedBoozerField
from firm3d.catapult.utils import field_eval_lock
from firm3d.field import boozermagneticfield as bmf
from firm3d.field import tracing as field_tracing
from firm3d.field.collisions import (
    ThermalBackground,
    trace_particles_boozer_with_collisions,
)
from firm3d.field.tracing import (
    IterationStoppingCriterion,
    MaxToroidalFluxStoppingCriterion,
    MinToroidalFluxStoppingCriterion,
    _allgather_array_chunked,
    _mpi_gpu_dispatch_symplectic,
    _warm_symplectic_psip_cells,
    trace_particles_boozer,
    trace_particles_boozer_perturbed,
)
from firm3d.trajectory_helpers import poincare as poincare_helpers
from firm3d.trajectory_helpers.poincare import (
    PassingPoincare,
    PassingPerturbedPoincare,
    TrappedPoincare,
    _gather_gpu_poincare_results,
)
from firm3d.util import constants as const

try:
    from hypothesis import given, settings, strategies as st

    HAS_HYPOTHESIS = True
except ImportError:  # pragma: no cover - minimal CI images
    given = settings = None
    st = None
    HAS_HYPOTHESIS = False

HAS_CUDA = hasattr(firm3dpp, "boozer_gpu_tracing")
SYMPL_BINDINGS = ("boozer_sympl_gpu_tracing", "boozer_sympl_gpu_tracing_with_table")
HAS_SYMPL_BINDINGS = all(hasattr(firm3dpp, name) for name in SYMPL_BINDINGS)
TRACE_SYMPL_GPU = getattr(
    catapult_tracing, "trace_particles_boozer_symplectic_gpu", None
)
FILE = "examples/inputs/boozmn_aten_rescaled_low_res.nc"
QA_FILE = "examples/inputs/boozmn_beta2.5_QA.nc"
RES = 12
MASS = const.ALPHA_PARTICLE_MASS
CHARGE = const.ALPHA_PARTICLE_CHARGE
EKIN = const.FUSION_ALPHA_PARTICLE_ENERGY
V0 = float(np.sqrt(2.0 * EKIN / MASS))
INT32_MAX = 2**31 - 1
ZERO = ThermalBackground(
    lambda s: 0.0, lambda s: 1e3, 2 * const.PROTON_MASS, const.ELEMENTARY_CHARGE
)

class _FloatLike:
    def __init__(self, value):
        self._value = value

    def __float__(self):
        return float(self._value)


# Values used by the Hypothesis contract test.  The tuple is (parameter,
# value, whether the common valid-input domain accepts it).
_HYPOTHESIS_CASES = (
    ("dt", 0.0, False),
    ("dt", -1.0, False),
    ("dt", float("nan"), False),
    ("dt", float("inf"), False),
    ("dt", float(2**31), True),
    ("dt", True, False),
    ("dt", np.bool_(True), False),
    ("dt", Fraction(1, 10), False),
    ("dt", Decimal("1e-7"), False),
    ("dt", "1e-7", False),
    ("dt", np.array(1e-7), False),
    ("dt", _FloatLike(1e-7), False),
    ("roottol", 0.0, False),
    ("roottol", -1.0, False),
    ("roottol", float("nan"), False),
    ("roottol", Fraction(1, 1000), False),
    ("dt_save", 0.0, False),
    ("dt_save", -1.0, False),
    ("dt_save", float("nan"), False),
    ("dt_save", float("inf"), False),
    ("dt_save", Decimal("1e-6"), False),
    ("tmax", -1.0, False),
    ("tmax", float("nan"), False),
    ("tmax", float("inf"), False),
    ("tmax", True, False),
    ("tmax", np.bool_(True), False),
    ("tmax", Fraction(1, 1000), False),
    ("tmax", Decimal("1e-6"), False),
    ("tmax", np.array(1e-6), False),
    ("tmax", _FloatLike(1e-6), False),
    ("s_min", -1.0, False),
    ("s_min", 0.0, True),
    ("s_max", 1.5, False),
    ("s_max", 1.0, True),
    ("max_hits", 0, True),
    ("max_hits", -1, False),
    ("max_hits", INT32_MAX // 6 + 1, True),
    ("max_hits", INT32_MAX + 1, False),
    ("max_save_pts", 0, True),
    ("max_save_pts", -1, False),
    ("max_save_pts", INT32_MAX // 5 + 1, False),
    ("predictor_step", True, True),
    ("predictor_step", 1, False),
    ("predictor_step", None, False),
    ("predictor_step", np.bool_(True), False),
    ("forget_exact_path", False, True),
    ("forget_exact_path", 0, False),
    ("forget_exact_path", np.bool_(True), False),
    ("phases_stop", False, True),
    ("phases_stop", 1, False),
    ("phases_stop", np.bool_(True), False),
    ("vpars_stop", False, True),
    ("vpars_stop", 1, False),
    ("stop_on_max_hits", False, True),
    ("stop_on_max_hits", 1, False),
    ("vtang", 2.0 * V0, False),
    ("vtang", -2.0 * V0, False),
    ("vtang", float("nan"), False),
    ("vtang", V0, True),
    ("vtang", V0 * (1.0 + 2.0 * np.finfo(np.float64).eps), True),
)


def _wrap_angle(value):
    return (np.asarray(value, dtype=np.float64) + np.pi) % (2 * np.pi) - np.pi


def _angular_error(got, expected):
    """Signed shortest angle difference, excluding full turns."""
    return _wrap_angle(np.asarray(got, dtype=np.float64) - expected)


def _state_errors(got, expected):
    """Per-column relative errors with angle columns scaled to O(1)."""
    got = np.asarray(got, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    diff = got - expected
    diff[..., 1:3] = _angular_error(got[..., 1:3], expected[..., 1:3])
    scale = np.maximum(np.abs(expected), 1e-12)
    scale[..., 1:3] = np.maximum(np.abs(expected[..., 1:3]), 1.0)
    return np.abs(diff) / scale


def _assert_list_allclose(test, got, expected, *, rtol, atol):
    test.assertEqual(len(got), len(expected))
    for index, (actual, reference) in enumerate(zip(got, expected)):
        np.testing.assert_allclose(
            np.asarray(actual, dtype=np.float64),
            np.asarray(reference, dtype=np.float64),
            rtol=rtol,
            atol=atol,
            err_msg=f"trajectory {index}",
        )


@functools.cache
def _equilibrium(path, kind):
    if kind == "vac":
        bri = bmf.BoozerRadialInterpolant(path, 3, enforce_vacuum=True)
    elif kind == "nok":
        bri = bmf.BoozerRadialInterpolant(path, 3, no_K=True)
    else:
        bri = bmf.BoozerRadialInterpolant(
            path, 3, enforce_vacuum=False, no_K=False
        )
    eq = bmf.InterpolatedBoozerField(
        bri, 3, ns_interp=RES, ntheta_interp=RES, nzeta_interp=RES
    )
    # Keep the radial interpolant alive: InterpolatedBoozerField does not own it.
    return bri, eq


@functools.cache
def _field_pair(path, kind, precision="double"):
    bri, eq = _equilibrium(path, kind)
    cfield = CatapultBoozerField(
        eq, RES, RES, RES, precision=precision
    )
    return bri, eq, cfield


def _analytic_equilibrium(*, iota0=0.4, iota1=0.05, b0z=0.2):
    return bmf.BoozerAnalytic(
        etabar=0.0,
        B0=5.0,
        N=0,
        G0=1.0,
        psi0=0.5,
        iota0=iota0,
        iota1=iota1,
        K1=0.0,
        B0z=np.array([b0z]),
        m=np.array([1]),
        n=np.array([0]),
    )


def _field_values(eq, stz):
    """Evaluate |B|, G and psi_p on Boozer points using the CPU interpolant."""
    with field_eval_lock(eq):
        eq.set_points(np.asarray(stz, dtype=np.float64))
        mod_b = np.asarray(eq.modB(), dtype=np.float64).reshape(-1)
        g = np.asarray(eq.G(), dtype=np.float64).reshape(-1)
        psip = np.asarray(eq.psip(), dtype=np.float64).reshape(-1)
    return mod_b, g, psip


def _moments(eq, stz, vpar, *, vtotal=V0):
    mod_b, _, _ = _field_values(eq, stz)
    mu = (vtotal**2 - np.asarray(vpar, dtype=np.float64) ** 2) / (2.0 * mod_b)
    return np.maximum(mu, 0.0)


def _trapped_seed(eq, s=0.5):
    """A rest seed at the minimum of |B| on the s surface is a banana orbit."""
    theta = np.linspace(0.0, 2.0 * np.pi, 128, endpoint=False)
    points = np.column_stack(
        (np.full(theta.size, s), theta, np.zeros(theta.size))
    )
    mod_b, _, _ = _field_values(eq, points)
    index = int(np.argmin(mod_b))
    return np.array([[s, theta[index], 0.0]]), float(mod_b[index])


def _call_direct(field, stz, vpar, **overrides):
    if TRACE_SYMPL_GPU is None:  # pragma: no cover - CUDA build without P6
        raise AssertionError(
            "firm3d.catapult.tracing.trace_particles_boozer_symplectic_gpu "
            "is not exported"
        )
    kwargs = {
        "tmax": 1e-6,
        "dt": 1e-7,
        "roottol": 1e-13,
        "dt_save": 1e-6,
        "forget_exact_path": True,
        "Ekin": EKIN,
    }
    kwargs.update(overrides)
    return TRACE_SYMPL_GPU(
        field,
        np.asarray(stz, dtype=np.float64),
        np.asarray(vpar, dtype=np.float64),
        **kwargs,
    )


_UNSET = object()


def _call_native(
    cfield,
    stz,
    vpar,
    *,
    table=False,
    nparticles=None,
    tmax=None,
    dt=1e-7,
    roottol=1e-13,
    dt_save=1e-6,
    mu=None,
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
    forget_exact_path=True,
    predictor_step=True,
    max_save_pts=None,
    stop_on_max_hits=True,
    psip_cells=None,
    vacuum=_UNSET,
    **overrides,
):
    """Call the raw (host table) or cached-table native symplectic binding."""
    stz = np.asarray(stz, dtype=np.float64)
    vpar = np.asarray(vpar, dtype=np.float64)
    n = int(stz.shape[0]) if nparticles is None else int(nparticles)
    if tmax is None:
        tmax_arr = np.zeros(n, dtype=np.float64)
    elif isinstance(
        tmax, (int, float, np.integer, np.floating)
    ) and not isinstance(tmax, (bool, np.bool_)):
        tmax_arr = np.full(n, float(tmax), dtype=np.float64)
    else:
        tmax_arr = tmax
    if max_save_pts is None:
        if forget_exact_path or not isinstance(tmax_arr, np.ndarray):
            max_save_pts = 0
        else:
            horizon = float(np.max(tmax_arr)) if tmax_arr.size else 0.0
            max_save_pts = int(math.ceil(horizon / float(dt_save))) + 2
    kwargs = {
        "srange": cfield.srange,
        "trange": cfield.trange,
        "zrange": cfield.zrange,
        "psip_cells": (
            cfield.psip_cells() if psip_cells is None else psip_cells
        ),
        "stz_init": stz,
        "m": MASS,
        "q": CHARGE,
        "vtotal": V0,
        "vtang": vpar,
        "tmax": tmax_arr,
        "dt": dt,
        "roottol": roottol,
        "dt_save": dt_save,
        "mu_in": (
            np.full(n, -1.0, dtype=np.float64)
            if mu is None
            else np.asarray(mu, dtype=np.float64)
        ),
        "psi0": cfield.psi0,
        "nparticles": n,
        "phases": list(phases),
        "n_zetas": list(n_zetas),
        "m_thetas": list(m_thetas),
        "omegas": list(omegas),
        "vpars": list(vpars),
        "max_hits": max_hits,
        "s_min": s_min,
        "s_max": s_max,
        "phases_stop": phases_stop,
        "vpars_stop": vpars_stop,
        "vacuum": cfield.vacuum if vacuum is _UNSET else vacuum,
        "forget_exact_path": forget_exact_path,
        "predictor_step": predictor_step,
        "max_save_pts": max_save_pts,
        "stop_on_max_hits": stop_on_max_hits,
    }
    kwargs.update(overrides)
    if table:
        entry = firm3dpp.boozer_sympl_gpu_tracing_with_table
        source = cfield.gpu_table()
    else:
        entry = firm3dpp.boozer_sympl_gpu_tracing
        source = cfield.quad_info
    return entry(source, **kwargs)


def _native_parts(result):
    (
        endpoints,
        traj,
        traj_counts,
        hits,
        hit_counts,
        status,
        save_overflow,
        hit_overflow,
    ) = result
    return (
        np.asarray(endpoints),
        np.asarray(traj),
        np.asarray(traj_counts),
        np.asarray(hits),
        np.asarray(hit_counts),
        np.asarray(status),
        np.asarray(save_overflow),
        np.asarray(hit_overflow),
    )


class _TwoThreadBarrier:
    """Reusable sense-reversing barrier with a hard timeout for peer failures.

    A thread that never arrives cannot leave its peer blocked forever: the
    waiting thread raises after ``timeout`` seconds and marks the barrier
    broken, so a stranded collective fails the test instead of hanging it.
    """

    def __init__(self, parties, timeout):
        if parties < 1:
            raise ValueError("parties must be positive")
        self._parties = int(parties)
        self._timeout = float(timeout)
        self._cond = threading.Condition()
        self._arrived = 0
        self._generation = 0
        self._broken = False

    def wait(self):
        with self._cond:
            if self._broken:
                raise RuntimeError("two-thread barrier is broken")
            generation = self._generation
            self._arrived += 1
            if self._arrived == self._parties:
                self._arrived = 0
                self._generation += 1
                self._cond.notify_all()
                return
            deadline = time.monotonic() + self._timeout
            while generation == self._generation:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    self._broken = True
                    self._cond.notify_all()
                    raise RuntimeError(
                        "two-thread barrier timed out after "
                        f"{self._timeout:.1f}s: a peer never arrived"
                    )
                self._cond.wait(remaining)
            if self._broken:
                raise RuntimeError("two-thread barrier is broken")


class _TwoThreadComm:
    """Minimal in-process mpi4py-compatible communicator for two threads.

    Implements only the collectives the symplectic validation, chunked gather,
    and Poincare packing paths use: ``allgather``, ``Allgatherv``, ``bcast``
    and ``Barrier``. Buffer copies keep each collective's payload independent
    of later writes, and a barrier on both sides of every exchange prevents a
    fast rank from overwriting data a peer is still reading.
    """

    def __init__(self, rank, size, barrier, shared):
        self.rank = int(rank)
        self.size = int(size)
        self._barrier = barrier
        self._shared = shared

    def _exchange(self, value):
        self._shared["slots"][self.rank] = value
        self._barrier.wait()
        values = list(self._shared["slots"])
        self._barrier.wait()
        return values

    def allgather(self, value):
        return self._exchange(value)

    def bcast(self, value, root=0):
        if self.rank == root:
            self._shared["root"] = value
        self._barrier.wait()
        out = self._shared["root"]
        self._barrier.wait()
        return out

    def Barrier(self):
        self._barrier.wait()

    def Allgatherv(self, sendbuf, recvbuf):
        recv_array, counts, displs, _mpi_dtype = recvbuf
        self._shared["slots"][self.rank] = np.array(
            np.asarray(sendbuf).reshape(-1), copy=True
        )
        self._barrier.wait()
        payloads = list(self._shared["slots"])
        self._barrier.wait()
        for rank in range(self.size):
            count = int(counts[rank])
            start = int(displs[rank])
            recv_array[start : start + count] = payloads[rank][:count]


_THREAD_RANK = threading.local()


def _current_thread_rank():
    return getattr(_THREAD_RANK, "rank", None)


def _two_thread_comm(timeout=5.0):
    """A fresh two-rank communicator shared by the calling test's threads."""
    barrier = _TwoThreadBarrier(2, timeout)
    shared = {"slots": [None, None], "root": None}
    return (
        _TwoThreadComm(0, 2, barrier, shared),
        _TwoThreadComm(1, 2, barrier, shared),
    )


def _run_two_threads(test, worker, timeout=30.0):
    """Run ``worker(rank)`` on two threads and collect results/exceptions.

    Any thread still alive after ``timeout`` fails the test loudly. Threads
    are daemons so a genuinely stranded peer cannot keep the test process
    alive after the assertion fires.
    """
    results = [None, None]
    errors = [None, None]

    def run(rank):
        _THREAD_RANK.rank = rank
        try:
            results[rank] = worker(rank)
        except BaseException as exc:  # noqa: BLE001 - reported to the test
            errors[rank] = exc

    threads = [
        threading.Thread(
            target=run,
            args=(rank,),
            name=f"p6-two-thread-rank-{rank}",
            daemon=True,
        )
        for rank in (0, 1)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout)
    test.assertFalse(
        any(thread.is_alive() for thread in threads),
        "two-thread worker did not finish; a collective was stranded",
    )
    return results, errors


def _bare_passing_poincare(field):
    """Minimal PassingPoincare state for the GPU packing-path test."""
    instance = object.__new__(PassingPoincare)
    instance.comm = None
    instance.field = field
    instance.solver_options = {}
    instance.DA_poinc = False
    instance.peta_profile = False
    instance.helicity_M = None
    instance.helicity_N = None
    instance.helicity_Mp = None
    instance.helicity_Np = None
    instance.Nmaps = 1
    instance.tmax = 1e-6
    instance.s_init = np.array([0.5, 0.5], dtype=np.float64)
    instance.thetas_init = np.array([0.2, 0.2], dtype=np.float64)
    instance.vpars_init = np.array([0.1 * V0, 0.1 * V0], dtype=np.float64)
    instance.mass = MASS
    instance.charge = CHARGE
    instance.Ekin = EKIN
    instance.backgrounds = None
    instance.rng_seed = 0
    return instance


def _bare_trapped_poincare(field):
    """Minimal TrappedPoincare state for the GPU packing-path test."""
    instance = object.__new__(TrappedPoincare)
    instance.comm = None
    instance.field = field
    instance.solver_options = {}
    instance.DA_poinc = False
    instance.helicity_M = 0.0
    instance.helicity_N = 1.0
    instance.helicity_Mp = 1.0
    instance.helicity_Np = 0.0
    instance.Nmaps = 1
    instance.tmax = 1e-6
    instance.s_init = np.array([0.5, 0.5], dtype=np.float64)
    instance.chis_init = np.array([0.3, 0.4], dtype=np.float64)
    instance.etas_init = np.array([0.1, 0.2], dtype=np.float64)
    instance.mass = MASS
    instance.charge = CHARGE
    instance.Ekin = EKIN
    instance.rng_seed = 0
    return instance


def _bare_passing_perturbed_poincare():
    """Minimal PassingPerturbedPoincare state for the GPU packing-path test."""
    instance = object.__new__(PassingPerturbedPoincare)
    instance.comm = None
    instance.saw = mock.MagicMock()
    instance.B0 = mock.MagicMock(field_type="vac")
    instance.solver_options = {}
    instance.chaos_detection = False
    instance.backgrounds = None
    instance.mass = MASS
    instance.charge = CHARGE
    instance.Ekin = EKIN
    instance._ekin_provided = False
    instance.helicity_M = 0.0
    instance.helicity_N = 1.0
    instance.helicity_Mp = 1.0
    instance.helicity_Np = 0.0
    instance.nprime = 1.0
    instance.omega = 0.0
    instance.mu = 0.5 * EKIN
    instance.s_init = np.array([0.5, 0.5], dtype=np.float64)
    instance.chis_init = np.array([0.4, 0.4], dtype=np.float64)
    instance.vpars_init = np.array([0.1 * V0, 0.1 * V0], dtype=np.float64)
    instance.Nmaps = 1
    instance.tmax = 1e-6
    instance.dt_save = 1e-6
    instance.rng_seed = 0
    return instance


class _GpuSymplecticTestCase(unittest.TestCase):
    def setUp(self):
        rng_state = np.random.get_state()
        self.addCleanup(np.random.set_state, rng_state)
        firm3d.set_device("cpu")
        firm3d.clear_gpu_field_cache()
        self.addCleanup(firm3d.set_device, "cpu")
        self.addCleanup(firm3d.clear_gpu_field_cache)

    @classmethod
    def tearDownClass(cls):
        super().tearDownClass()
        _field_pair.cache_clear()
        _equilibrium.cache_clear()
        firm3d.clear_gpu_field_cache()

    def set_gpu(self, precision="double"):
        firm3d.set_device("gpu", precision=precision, resolution=RES)

    def require_python_entry_point(self):
        if TRACE_SYMPL_GPU is None:
            self.fail(
                "CUDA build does not export "
                "trace_particles_boozer_symplectic_gpu"
            )


@unittest.skipUnless(HAS_CUDA, "CUDA tracing support is not available")
class TestGpuSymplecticCapability(_GpuSymplecticTestCase):
    def test_symplectic_bindings_registered_on_cuda_build(self):
        missing = [name for name in SYMPL_BINDINGS if not hasattr(firm3dpp, name)]
        self.assertEqual(
            missing,
            [],
            "CUDA build is missing symplectic bindings: " + ", ".join(missing),
        )
        self.assertIsNotNone(
            TRACE_SYMPL_GPU,
            "CUDA build does not export "
            "trace_particles_boozer_symplectic_gpu",
        )


@unittest.skipUnless(HAS_CUDA, "CUDA tracing support is not available")
class TestGpuSymplecticFastPath(_GpuSymplecticTestCase):
    def test_trace_particles_boozer_uses_cached_symplectic_table(self):
        self.require_python_entry_point()
        _, eq, _ = _field_pair(FILE, "vac")
        stz = np.array([[0.4, 0.2, 0.0], [0.55, 2.4, 0.3]])
        vpar = np.array([0.6 * V0, -0.55 * V0])
        self.set_gpu()
        with mock.patch.object(
            firm3dpp,
            "boozer_sympl_gpu_tracing_with_table",
            wraps=firm3dpp.boozer_sympl_gpu_tracing_with_table,
        ) as spy:
            res_tys, _ = trace_particles_boozer(
                eq,
                stz,
                vpar,
                tmax=2e-6,
                mass=MASS,
                charge=CHARGE,
                Ekin=EKIN,
                ODE_solver="symplectic",
                dt=1e-7,
                roottol=1e-12,
                dt_save=1e-7,
                forget_exact_path=True,
                mode="gc_vac",
            )
        self.assertGreaterEqual(spy.call_count, 1)
        for initial, trajectory in zip(stz, res_tys):
            final = np.asarray(trajectory)[-1]
            self.assertGreater(float(final[0]), 0.0)
            movement = np.max(np.abs(final[1:4] - initial))
            self.assertGreater(movement, 1e-4)
            self.assertNotEqual(float(final[4]), 0.0)

    def test_direct_symplectic_entry_point_uses_cached_table(self):
        self.require_python_entry_point()
        _, eq, cfield = _field_pair(FILE, "vac")
        stz = np.array([[0.4, 0.2, 0.0], [0.55, 2.4, 0.3]])
        vpar = np.array([0.6 * V0, -0.55 * V0])
        mus = _moments(eq, stz, vpar)
        self.set_gpu()
        with mock.patch.object(
            firm3dpp,
            "boozer_sympl_gpu_tracing_with_table",
            wraps=firm3dpp.boozer_sympl_gpu_tracing_with_table,
        ) as spy:
            res_tys, res_hits = _call_direct(
                cfield,
                stz,
                vpar,
                mus=mus,
                tmax=2e-6,
                dt_save=1e-7,
            )
        self.assertGreaterEqual(spy.call_count, 1)
        self.assertEqual(len(res_tys), len(stz))
        self.assertEqual(len(res_hits), len(stz))
        for initial, trajectory in zip(stz, res_tys):
            trajectory = np.asarray(trajectory)
            self.assertEqual(trajectory.shape[1], 5)
            self.assertGreater(float(trajectory[-1, 0]), 0.0)
            self.assertGreater(
                np.max(np.abs(trajectory[-1, 1:4] - initial)), 1e-4
            )


@unittest.skipUnless(HAS_CUDA, "CUDA tracing support is not available")
class TestGpuSymplecticParity(_GpuSymplecticTestCase):
    def test_long_orbit_energy_conservation_and_qa_pzeta(self):
        self.require_python_entry_point()
        long_ekin = EKIN
        vtotal = float(np.sqrt(2.0 * long_ekin / MASS))
        if vtotal != V0:
            raise AssertionError("unexpected alpha speed")
        for path in (FILE, QA_FILE):
            with self.subTest(equilibrium=path):
                bri, eq, cfield = _field_pair(path, "full")
                trapped_stz, mod_b_min = _trapped_seed(eq)
                passing_stz = np.array([[0.35, 0.25, 0.1]])
                stz = np.vstack((passing_stz, trapped_stz))
                vpar = np.array([0.9 * vtotal, 0.0])
                mus = np.array(
                    [
                        _moments(eq, passing_stz, vpar[:1], vtotal=vtotal)[0],
                        long_ekin / (MASS * mod_b_min),
                    ]
                )
                self.set_gpu()
                # Symplectic Euler has O(dt) shadow-Hamiltonian energy
                # oscillations with zero secular drift; check both long-orbit
                # boundedness at dt=1e-7 and linear shrinkage at dt=1e-8.
                res_coarse, _, status_coarse = _call_direct(
                    cfield,
                    stz,
                    vpar,
                    mus=mus,
                    tmax=1e-3,
                    dt=1e-7,
                    roottol=1e-13,
                    dt_save=2e-5,
                    forget_exact_path=False,
                    return_status=True,
                )
                res_fine, _, status_fine = _call_direct(
                    cfield,
                    stz,
                    vpar,
                    mus=mus,
                    tmax=2e-4,
                    dt=1e-8,
                    roottol=1e-13,
                    dt_save=2e-5,
                    forget_exact_path=False,
                    return_status=True,
                )
                np.testing.assert_array_equal(status_coarse, [0, 0])
                np.testing.assert_array_equal(status_fine, [0, 0])
                classes = set()
                for index, (trajectory, fine_traj) in enumerate(
                    zip(res_coarse, res_fine)
                ):
                    trajectory = np.asarray(trajectory)
                    fine_traj = np.asarray(fine_traj)
                    self.assertGreater(trajectory.shape[0], 8)
                    self.assertEqual(trajectory[0, 0], 0.0)
                    self.assertAlmostEqual(
                        float(trajectory[-1, 0]), 1e-3, places=12
                    )
                    self.assertAlmostEqual(
                        float(fine_traj[-1, 0]), 2e-4, places=12
                    )
                    self.assertTrue(np.all(np.diff(trajectory[:, 0]) > 0.0))
                    mod_b, _, _ = _field_values(eq, trajectory[:, 1:4])
                    energy = MASS * (
                        0.5 * trajectory[:, 4] ** 2 + mus[index] * mod_b
                    )
                    rel_series = np.abs(energy - energy[0]) / abs(energy[0])
                    half = rel_series.size // 2
                    first_half = float(np.max(rel_series[:half]))
                    second_half = float(np.max(rel_series[half:]))
                    self.assertLess(
                        second_half,
                        max(2.5 * first_half, 1e-4),
                        f"particle {index} on {path} showed secular drift: "
                        f"{first_half} -> {second_half}",
                    )
                    mod_b_f, _, _ = _field_values(eq, fine_traj[:, 1:4])
                    energy_f = MASS * (
                        0.5 * fine_traj[:, 4] ** 2 + mus[index] * mod_b_f
                    )
                    fine_rel = float(
                        np.max(np.abs(energy_f - energy_f[0]))
                        / abs(energy_f[0])
                    )
                    self.assertLess(
                        fine_rel,
                        max(first_half / 4.0, 2e-5),
                        f"particle {index} on {path} did not scale O(dt): "
                        f"coarse={first_half}, fine={fine_rel}",
                    )
                    crosses = np.any(
                        np.signbit(trajectory[:, 4])
                        != np.signbit(trajectory[0, 4])
                    )
                    classes.add("trapped" if crosses else "passing")
                self.assertEqual(classes, {"passing", "trapped"})

                # Both passing and trapped long orbits on a fine 24^3 table
                # directly from the radial interpolant avoid the RES=12
                # modB/modB_derivs and psip/iota spline floor and verify
                # tight <1e-5 relative energy conservation with status==0.
                tight_ekin = 1e3 * const.ONE_EV
                v_tight = float(np.sqrt(2.0 * tight_ekin / MASS))
                trapped_bri, _ = _trapped_seed(bri)
                # Place the trapped seed slightly uphill from the |B| minimum
                # and launch uphill along the field line so the mirror force
                # reverses v_par through 0 cleanly within 150,000 steps.
                trapped_tight = trapped_bri.copy()
                trapped_tight[0, 1] += 0.25
                with field_eval_lock(bri):
                    bri.set_points(trapped_tight)
                    iota_t = float(np.asarray(bri.iota()).reshape(-1)[0])
                    g_t = float(np.asarray(bri.G()).reshape(-1)[0])
                dz = 1e-3
                b_pm, _, _ = _field_values(
                    bri,
                    np.array(
                        [
                            [
                                trapped_tight[0, 0],
                                trapped_tight[0, 1] + iota_t * dz,
                                dz,
                            ],
                            [
                                trapped_tight[0, 0],
                                trapped_tight[0, 1] - iota_t * dz,
                                -dz,
                            ],
                        ]
                    ),
                )
                uphill_sign = (
                    1.0 if g_t * (b_pm[0] - b_pm[1]) >= 0.0 else -1.0
                )
                stz_tight = np.vstack((passing_stz, trapped_tight))
                vpar_tight = np.array(
                    [0.8 * v_tight, uphill_sign * 0.01 * v_tight]
                )
                cfield_fine = CatapultBoozerField(
                    bri, 24, 24, 24, precision="double"
                )
                mus_tight = _moments(bri, stz_tight, vpar_tight, vtotal=v_tight)
                tight_tmax = 1.5e-4
                tight_tys, _, tight_status = _call_direct(
                    cfield_fine,
                    stz_tight,
                    vpar_tight,
                    mus=mus_tight,
                    Ekin=tight_ekin,
                    tmax=tight_tmax,
                    dt=1e-9,
                    roottol=1e-13,
                    dt_save=3e-6,
                    forget_exact_path=False,
                    return_status=True,
                )
                np.testing.assert_array_equal(tight_status, [0, 0])
                tight_classes = set()
                for idx, t_traj in enumerate(tight_tys):
                    t_traj = np.asarray(t_traj)
                    self.assertAlmostEqual(
                        float(t_traj[-1, 0]), tight_tmax, places=12
                    )
                    mod_b_t, _, _ = _field_values(bri, t_traj[:, 1:4])
                    energy_t = MASS * (
                        0.5 * t_traj[:, 4] ** 2 + mus_tight[idx] * mod_b_t
                    )
                    tight_rel = float(
                        np.max(np.abs(energy_t - energy_t[0])) / abs(energy_t[0])
                    )
                    self.assertLess(
                        tight_rel,
                        1e-5,
                        f"1 keV particle {idx} on {path} drifted by {tight_rel}",
                    )
                    crosses_t = bool(
                        np.any(t_traj[:, 4] > 0.0) and np.any(t_traj[:, 4] < 0.0)
                    )
                    tight_classes.add("trapped" if crosses_t else "passing")
                self.assertEqual(tight_classes, {"passing", "trapped"})

        ba = _analytic_equilibrium(b0z=0.2)
        eq_ba = bmf.InterpolatedBoozerField(
            ba, 3, ns_interp=RES, ntheta_interp=RES, nzeta_interp=RES
        )
        cfield = CatapultBoozerField(eq_ba, RES, RES, RES, precision="double")
        stz = np.array([[0.5, 0.3, 0.1]])
        vpar = np.array([0.6 * V0])
        mus = _moments(eq_ba, stz, vpar)
        self.set_gpu()
        res_tys, _, qa_status = _call_direct(
            cfield,
            stz,
            vpar,
            mus=mus,
            tmax=1e-3,
            dt=1e-7,
            roottol=1e-13,
            # Save on step boundaries so p_zeta is not polluted by a coarse
            # dense-output interpolation between symplectic steps.
            dt_save=1e-7,
            forget_exact_path=False,
            return_status=True,
        )
        np.testing.assert_array_equal(qa_status, [0])
        trajectory = np.asarray(res_tys[0])
        self.assertAlmostEqual(float(trajectory[-1, 0]), 1e-3, places=12)
        mod_b, g, psip = _field_values(eq_ba, trajectory[:, 1:4])
        p_zeta = trajectory[:, 4] * g / mod_b - CHARGE * psip / MASS
        relative = np.max(np.abs(p_zeta - p_zeta[0])) / abs(p_zeta[0])
        self.assertLess(relative, 1e-11, f"p_zeta drifted by {relative}")

    def test_cpu_gpu_endpoint_parity_vac_nok_full_and_predictor(self):
        self.require_python_entry_point()
        stz = np.array([[0.3, 0.2, 0.0], [0.55, 2.5, 0.4]])
        vpar = np.array([0.6 * V0, -0.5 * V0])
        for kind in ("vac", "nok", "full"):
            _, eq, cfield = _field_pair(FILE, kind)
            gpu_by_pred = {}
            for predictor_step in (True, False):
                with self.subTest(kind=kind, predictor_step=predictor_step):
                    # Use dt=1e-9 so CPU symplectic.cpp's pre-existing up-to-1*dt
                    # endpoint shift in sympl_dense_vector stays below 2e-4.
                    common = {
                        "tmax": 5e-6,
                        "mass": MASS,
                        "charge": CHARGE,
                        "Ekin": EKIN,
                        "ODE_solver": "symplectic",
                        "dt": 1e-9,
                        "roottol": 1e-13,
                        "predictor_step": predictor_step,
                        "forget_exact_path": True,
                    }
                    firm3d.set_device("cpu")
                    cpu_tys, _ = trace_particles_boozer(eq, stz, vpar, **common)
                    self.set_gpu()
                    gpu_tys, _ = trace_particles_boozer(eq, stz, vpar, **common)
                    direct_tys, _ = _call_direct(
                        cfield,
                        stz,
                        vpar,
                        predictor_step=predictor_step,
                        tmax=common["tmax"],
                        dt=common["dt"],
                        roottol=common["roottol"],
                    )
                    gpu_by_pred[predictor_step] = gpu_tys
                    for c, g, d in zip(cpu_tys, gpu_tys, direct_tys):
                        c_final = np.asarray(c)[-1]
                        g_final = np.asarray(g)[-1]
                        d_final = np.asarray(d)[-1]
                        np.testing.assert_array_equal(g_final, d_final)
                        np.testing.assert_allclose(
                            g_final[[0, 1, 4]],
                            c_final[[0, 1, 4]],
                            rtol=5e-4,
                            atol=5e-6,
                            err_msg=f"{kind}/{predictor_step}",
                        )
                        np.testing.assert_allclose(
                            g_final[[2, 3]],
                            c_final[[2, 3]],
                            rtol=5e-4,
                            atol=1e-3,
                            err_msg=f"{kind}/{predictor_step}/angles",
                        )
            for g_true, g_false in zip(gpu_by_pred[True], gpu_by_pred[False]):
                np.testing.assert_allclose(
                    np.asarray(g_true)[-1],
                    np.asarray(g_false)[-1],
                    rtol=1e-9,
                    atol=1e-10,
                    err_msg=f"{kind}/predictor_step_invariance",
                )

    def test_dense_output_matches_independent_cpu_and_analytic_reference(self):
        self.require_python_entry_point()
        # Analytic constant-field test: constant |B|=1, G=1, I=0, iota=0.5 gives
        # exact d(zeta)/dt = vpar * |B| / G = 1 rad/s when vpar = 1 m/s.
        # CPU symplectic.cpp's pre-existing sympl_dense_vector bug returns
        # 0.001109375 rad at t=0.00025 s; GPU Hermite dense output matches the
        # analytic 0.00025 rad to machine precision.
        ba_const = bmf.BoozerAnalytic(
            etabar=0.0, B0=1.0, N=0, G0=1.0, I0=0.0, iota0=0.5, psi0=1.0
        )
        eq_const = bmf.InterpolatedBoozerField(
            ba_const, 3, ns_interp=8, ntheta_interp=8, nzeta_interp=8
        )
        cfield_const = CatapultBoozerField(
            eq_const, 8, 8, 8, precision="double", mode="gc_vac"
        )
        v_const = 1.0
        ekin_const = 0.5 * MASS * v_const * v_const
        self.set_gpu()
        const_tys, _, const_status = _call_direct(
            cfield_const,
            np.array([[0.5, 0.0, 0.0]]),
            np.array([v_const]),
            Ekin=ekin_const,
            tmax=1e-3,
            dt=1e-3,
            roottol=1e-14,
            dt_save=2.5e-4,
            forget_exact_path=False,
            return_status=True,
        )
        np.testing.assert_array_equal(const_status, [0])
        ctraj = np.asarray(const_tys[0])
        np.testing.assert_allclose(
            ctraj[:, 0], [0.0, 2.5e-4, 5.0e-4, 7.5e-4, 1.0e-3], rtol=0, atol=1e-15
        )
        np.testing.assert_allclose(
            ctraj[:, 3], [0.0, 2.5e-4, 5.0e-4, 7.5e-4, 1.0e-3], rtol=0, atol=1e-12
        )

        # Independent CPU Dormand-Prince (tol=1e-12, axis=0) dense-output parity
        # across all three modes (vac, nok, full) and both predictor settings.
        dense_ekin = 1e4 * const.ONE_EV
        v_dense = float(np.sqrt(2.0 * dense_ekin / MASS))
        stz = np.array([[0.4, 0.7, 0.5]])
        vpar = np.array([0.6 * v_dense])
        dt = 2e-9
        dt_save = 2.5e-8
        tmax = 2e-7
        for kind in ("vac", "nok", "full"):
            _, eq, cfield = _field_pair(FILE, kind)
            mus = _moments(eq, stz, vpar, vtotal=v_dense)
            firm3d.set_device("cpu")
            ref_tys, _ = trace_particles_boozer(
                eq,
                stz,
                vpar,
                tmax=tmax,
                mass=MASS,
                charge=CHARGE,
                Ekin=dense_ekin,
                ODE_solver="dormand_prince",
                tol=1e-12,
                axis=0,
                dt_save=dt_save,
                forget_exact_path=False,
            )
            ref = np.asarray(ref_tys[0])
            self.set_gpu()
            for predictor_step in (True, False):
                with self.subTest(kind=kind, predictor_step=predictor_step):
                    gpu_tys, _, status = _call_direct(
                        cfield,
                        stz,
                        vpar,
                        mus=mus,
                        Ekin=dense_ekin,
                        tmax=tmax,
                        dt=dt,
                        roottol=1e-13,
                        dt_save=dt_save,
                        forget_exact_path=False,
                        predictor_step=predictor_step,
                        return_status=True,
                    )
                    np.testing.assert_array_equal(status, [0])
                    got = np.asarray(gpu_tys[0])
                    self.assertEqual(got[0, 0], 0.0)
                    self.assertAlmostEqual(float(got[-1, 0]), tmax, places=12)
                    self.assertTrue(np.all(np.diff(got[:, 0]) > 0.0))
                    # Interpolate CPU Dormand-Prince reference at GPU dense times.
                    for col in range(1, 5):
                        ref_interp = np.interp(got[:, 0], ref[:, 0], ref[:, col])
                        scale = max(float(np.max(np.abs(ref_interp))), 1.0)
                        max_err = float(np.max(np.abs(got[:, col] - ref_interp)))
                        self.assertLess(
                            max_err / scale,
                            2e-4,
                            f"{kind}/pred={predictor_step}/col={col}: "
                            f"max_rel={max_err / scale}",
                        )

    def test_radial_wall_stopping_and_hit_indices(self):
        self.require_python_entry_point()
        _, eq, cfield = _field_pair(FILE, "vac")
        wall_ekin = 1e6 * const.ONE_EV
        vtotal = float(np.sqrt(2.0 * wall_ekin / MASS))
        stz = np.array(
            [
                [0.35, 0.0, 0.0],
                [0.65, np.pi, 0.0],
                [0.5, 0.0, 0.0],
                [0.5, np.pi, 0.0],
                [0.45, 0.5 * np.pi, 0.0],
                [0.55, -0.5 * np.pi, 0.0],
            ]
        )
        vpar = np.array(
            [
                0.8 * vtotal,
                -0.8 * vtotal,
                0.4 * vtotal,
                -0.4 * vtotal,
                0.2 * vtotal,
                -0.2 * vtotal,
            ]
        )
        mus = _moments(eq, stz, vpar, vtotal=vtotal)
        self.set_gpu()
        probe, _ = _call_direct(
            cfield,
            stz,
            vpar,
            mus=mus,
            tmax=2e-4,
            dt=2e-7,
            roottol=1e-12,
            dt_save=2e-7,
            forget_exact_path=False,
            Ekin=wall_ekin,
        )
        ranges = []
        for trajectory in probe:
            trajectory = np.asarray(trajectory)
            ranges.append(
                (
                    float(np.min(trajectory[:, 1])),
                    float(np.max(trajectory[:, 1])),
                )
            )
        outward = [
            i
            for i, (_, high) in enumerate(ranges)
            if high > stz[i, 0] + 5e-4
        ]
        inward = [
            i
            for i, (low, _) in enumerate(ranges)
            if low < stz[i, 0] - 5e-4
        ]
        self.assertTrue(outward, "probe found no outward-drifting orbit")
        self.assertTrue(inward, "probe found no inward-drifting orbit")

        def wall_run(index, direction):
            s0 = float(stz[index, 0])
            if direction == "outward":
                smax = 0.5 * (s0 + ranges[index][1])
                smin = 0.01
                criteria = [
                    MinToroidalFluxStoppingCriterion(smin),
                    MaxToroidalFluxStoppingCriterion(smax),
                ]
                expected_index = -2
                wall = smax
            else:
                smin = 0.5 * (s0 + ranges[index][0])
                smax = 0.99
                criteria = [
                    MaxToroidalFluxStoppingCriterion(smax),
                    MinToroidalFluxStoppingCriterion(smin),
                ]
                expected_index = -2
                wall = smin
            res_tys, res_hits = trace_particles_boozer(
                eq,
                stz[index : index + 1],
                vpar[index : index + 1],
                tmax=2e-4,
                mass=MASS,
                charge=CHARGE,
                Ekin=wall_ekin,
                ODE_solver="symplectic",
                dt=2e-7,
                roottol=1e-12,
                dt_save=2e-8,
                stopping_criteria=criteria,
                forget_exact_path=False,
                mode="gc_vac",
            )
            hits = np.asarray(res_hits[0], dtype=np.float64)
            self.assertGreater(hits.shape[0], 0)
            hit = hits[-1]
            self.assertEqual(int(hit[1]), expected_index)
            trajectory = np.asarray(res_tys[0])
            t_wall = float(hit[0])
            self.assertLessEqual(
                float(np.max(trajectory[:, 0])),
                t_wall + 1e-12 * max(1.0, t_wall),
            )
            self.assertLessEqual(
                abs(float(trajectory[-1, 1]) - wall),
                1e-8,
                f"final state is not on the {direction} wall",
            )
            self.assertTrue(
                np.all(trajectory[:-1, 1] >= smin - 1e-10)
                and np.all(trajectory[:-1, 1] <= smax + 1e-10)
            )

        wall_run(outward[0], "outward")
        wall_run(inward[0], "inward")

    def test_poincare_phase_crossings_and_passing_map_parity(self):
        self.require_python_entry_point()
        _, eq, cfield = _field_pair(FILE, "vac")
        stz = np.array([[0.35, 0.2, 0.0], [0.55, -1.2, 0.4]])
        vpar = np.array([0.65 * V0, -0.6 * V0])
        mus = _moments(eq, stz, vpar)
        planes = {
            "phases": [0.0],
            "n_zetas": [1.0],
            "m_thetas": [0.0],
            "omegas": [0.0],
            "max_hits": 64,
        }
        self.set_gpu()
        res_tys, res_hits = _call_direct(
            cfield,
            stz,
            vpar,
            mus=mus,
            tmax=2e-4,
            dt=1e-7,
            roottol=1e-12,
            max_hits=64,
            phases=[0.0],
            n_zetas=[1.0],
            m_thetas=[0.0],
            omegas=[0.0],
        )
        self.assertTrue(any(len(h) > 0 for h in res_hits))
        for trajectory, hits in zip(res_tys, res_hits):
            hits = np.asarray(hits, dtype=np.float64)
            self.assertGreater(hits.shape[0], 0)
            phase_hits = hits[hits[:, 1] == 0.0]
            self.assertGreater(phase_hits.shape[0], 0)
            phase_error = _wrap_angle(
                phase_hits[:, 4] - planes["omegas"][0] * phase_hits[:, 0]
            )
            np.testing.assert_allclose(phase_error, 0.0, atol=1e-7)
            self.assertTrue(np.all(np.diff(hits[:, 0]) > 0.0))
            self.assertLessEqual(
                float(hits[-1, 0]), float(np.asarray(trajectory)[-1, 0]) + 1e-12
            )

        # Compare against CPU dormand_prince (axis=0) because CPU symplectic.cpp
        # uses an approximate 0.1*dtau dense interpolant that drops most crossings.
        firm3d.set_device("cpu")
        _, cpu_hits = trace_particles_boozer(
            eq,
            stz,
            vpar,
            tmax=2e-4,
            mass=MASS,
            charge=CHARGE,
            Ekin=EKIN,
            ODE_solver="dormand_prince",
            tol=1e-10,
            axis=0,
            forget_exact_path=True,
            phases=[0.0],
            n_zetas=[1.0],
            m_thetas=[0.0],
            omegas=[0.0],
            mode="gc_vac",
        )
        self.set_gpu()
        fine_tys, fine_hits = _call_direct(
            cfield,
            stz,
            vpar,
            mus=mus,
            tmax=2e-4,
            dt=1e-8,
            roottol=1e-12,
            max_hits=64,
            phases=[0.0],
            n_zetas=[1.0],
            m_thetas=[0.0],
            omegas=[0.0],
        )
        for gpu_hits, reference_hits in zip(fine_hits, cpu_hits):
            gpu_hits = np.asarray(gpu_hits, dtype=np.float64)
            reference_hits = np.asarray(reference_hits, dtype=np.float64)
            gpu_hits = gpu_hits[gpu_hits[:, 1] == 0.0]
            reference_hits = reference_hits[reference_hits[:, 1] == 0.0]
            self.assertEqual(gpu_hits.shape[0], reference_hits.shape[0])
            np.testing.assert_allclose(
                gpu_hits[:, 0],
                reference_hits[:, 0],
                rtol=2e-3,
                atol=2e-7,
            )

        base_gpu = {
            "lam": 0.05,
            "sign_vpar": 1,
            "mass": MASS,
            "charge": CHARGE,
            "Ekin": EKIN,
            "s_init": [0.3, 0.5],
            "thetas_init": [0.2, 2.4],
            "Nmaps": 3,
            "tmax": 1e-4,
            "solver_options": {
                "ODE_solver": "symplectic",
                "dt": 1e-8,
                "roottol": 1e-12,
                "predictor_step": True,
            },
        }
        base_cpu = {
            **base_gpu,
            "solver_options": {
                "ODE_solver": "dormand_prince",
                "tol": 1e-10,
                "axis": 0,
            },
        }
        firm3d.set_device("cpu")
        cpu = PassingPoincare(eq, **base_cpu)
        self.set_gpu()
        gpu = PassingPoincare(eq, **base_gpu)
        _assert_list_allclose(self, gpu.s_all, cpu.s_all, rtol=5e-3, atol=2e-4)
        _assert_list_allclose(
            self, gpu.thetas_all, cpu.thetas_all, rtol=5e-3, atol=5e-4
        )
        _assert_list_allclose(
            self, gpu.vpars_all, cpu.vpars_all, rtol=5e-3, atol=1e-2
        )
        _assert_list_allclose(self, gpu.t_all, cpu.t_all, rtol=2e-3, atol=2e-7)

    def test_vram_batching_is_bit_identical(self):
        self.require_python_entry_point()
        _, eq, cfield = _field_pair(FILE, "vac")
        stz = np.array(
            [
                [0.3, 0.2, 0.0],
                [0.4, 1.4, 0.3],
                [0.55, 2.5, 0.8],
                [0.65, -0.9, 1.3],
            ]
        )
        vpar = np.array([0.7 * V0, -0.6 * V0, 0.4 * V0, -0.3 * V0])
        mus = _moments(eq, stz, vpar)
        kwargs = {
            "mus": mus,
            "tmax": 5e-7,
            "dt": 1e-7,
            "roottol": 1e-12,
            "dt_save": 2e-8,
            "forget_exact_path": False,
            "phases": [0.0],
            "n_zetas": [1.0],
            "m_thetas": [0.0],
            "omegas": [0.0],
            "max_hits": 16,
        }
        self.set_gpu()
        with mock.patch.object(
            firm3dpp,
            "boozer_sympl_gpu_tracing_with_table",
            wraps=firm3dpp.boozer_sympl_gpu_tracing_with_table,
        ) as baseline_spy:
            baseline = _call_direct(cfield, stz, vpar, **kwargs)
        self.assertEqual(baseline_spy.call_count, 1)
        with mock.patch.object(
            firm3dpp,
            "boozer_sympl_gpu_tracing_with_table",
            wraps=firm3dpp.boozer_sympl_gpu_tracing_with_table,
        ) as batched_spy:
            batched = _call_direct(
                cfield, stz, vpar, vram_budget_bytes=1, **kwargs
            )
        self.assertGreaterEqual(batched_spy.call_count, stz.shape[0])
        self.assertEqual(len(baseline[0]), len(batched[0]))
        for got, expected in zip(batched[0], baseline[0]):
            np.testing.assert_array_equal(
                np.asarray(got, dtype=np.float64),
                np.asarray(expected, dtype=np.float64),
            )
        for got, expected in zip(batched[1], baseline[1]):
            np.testing.assert_array_equal(
                np.asarray(got, dtype=np.float64),
                np.asarray(expected, dtype=np.float64),
            )

        # A deliberately undersized raw save buffer must flag overflow rather
        # than writing past the end of the per-particle trajectory slice.
        overflow_result = _native_parts(
            _call_native(
                cfield,
                stz[:1],
                vpar[:1],
                forget_exact_path=False,
                max_save_pts=1,
                tmax=np.array([1e-6]),
                dt_save=1e-8,
            )
        )
        self.assertNotEqual(int(overflow_result[6][0]), 0)
        self.assertLessEqual(int(overflow_result[2][0]), 1)

    def test_duplicate_planes_and_constant_vpar_event_cursor(self):
        """Duplicate planes pair exactly; constant v_par never invents a hit."""
        self.require_python_entry_point()
        _, eq, cfield = _field_pair(FILE, "vac")
        self.set_gpu()

        # Two identical phase planes must report the SAME crossing twice, in
        # index order, at bit-identical timestamps (not merely two nearby
        # roots found by separate step-local cursors).
        stz = np.array([[0.35, 0.2, 0.0]])
        vpar = np.array([0.65 * V0])
        _, phase_hits, phase_status = _call_direct(
            cfield,
            stz,
            vpar,
            tmax=4e-4,
            dt=1e-7,
            roottol=1e-12,
            phases=[0.0, 0.0],
            n_zetas=[1.0, 1.0],
            m_thetas=[0.0, 0.0],
            omegas=[0.0, 0.0],
            max_hits=16,
            phases_stop=False,
            stop_on_max_hits=True,
            return_status=True,
        )
        phase_hits = np.asarray(phase_hits[0], dtype=np.float64)
        self.assertEqual(phase_hits.shape, (16, 6))
        np.testing.assert_array_equal(phase_status, [1])
        np.testing.assert_array_equal(phase_hits[0::2, 1], 0.0)
        np.testing.assert_array_equal(phase_hits[1::2, 1], 1.0)
        np.testing.assert_array_equal(phase_hits[0::2, 0], phase_hits[1::2, 0])
        self.assertTrue(np.all(np.diff(phase_hits[0::2, 0]) > 0.0))

        # Two identical v_par planes on a trapped orbit that repeatedly crosses
        # v_par = 0 must likewise pair exactly, including at turning points.
        trapped_stz, _ = _trapped_seed(eq)
        _, vpar_hits, vpar_status = _call_direct(
            cfield,
            trapped_stz,
            np.array([0.05 * V0]),
            tmax=2e-4,
            dt=1e-7,
            roottol=1e-12,
            vpars=[0.0, 0.0],
            vpars_stop=False,
            max_hits=16,
            stop_on_max_hits=True,
            return_status=True,
        )
        vpar_hits = np.asarray(vpar_hits[0], dtype=np.float64)
        self.assertEqual(vpar_hits.shape, (16, 6))
        np.testing.assert_array_equal(vpar_status, [1])
        np.testing.assert_array_equal(vpar_hits[0::2, 1], 0.0)
        np.testing.assert_array_equal(vpar_hits[1::2, 1], 1.0)
        np.testing.assert_array_equal(vpar_hits[0::2, 0], vpar_hits[1::2, 0])
        self.assertTrue(np.all(np.diff(vpar_hits[0::2, 0]) > 0.0))

        # A constant-|B| equilibrium has dv_par/dt == 0 identically, so a
        # v_par plane that starts on its target must never invent a crossing
        # when an unrelated phase plane is hit inside the same step.
        constant_b = bmf.BoozerAnalytic(
            etabar=0.0, B0=1.0, N=0, G0=1.0, psi0=1.0, iota0=0.4, I0=0.0
        )
        constant_field = CatapultBoozerField(
            constant_b, 6, 6, 6, precision="double"
        )
        vpar0 = 0.5 * V0
        tys_flat, flat_hits, flat_status = _call_direct(
            constant_field,
            np.array([[0.5, 0.0, 0.0]]),
            np.array([vpar0]),
            tmax=2e-7,
            dt=1e-7,
            dt_save=1e-7,
            forget_exact_path=False,
            roottol=1e-13,
            phases=[0.1],
            n_zetas=[1.0],
            m_thetas=[0.0],
            omegas=[0.0],
            vpars=[vpar0],
            vpars_stop=True,
            phases_stop=False,
            max_hits=16,
            return_status=True,
        )
        np.testing.assert_array_equal(flat_status, [0])
        tys_flat_arr = np.asarray(tys_flat[0], dtype=np.float64)
        self.assertEqual(float(tys_flat_arr[-1, 0]), 2e-7)
        np.testing.assert_array_equal(tys_flat_arr[:, 4], vpar0)
        flat_hits = np.asarray(flat_hits[0], dtype=np.float64)
        self.assertGreater(flat_hits.shape[0], 0)
        np.testing.assert_array_equal(flat_hits[:, 1], 0.0)
        self.assertEqual(flat_hits[flat_hits[:, 1] == 1.0].shape[0], 0)

        # Clipped constant-field steps (u_end < 1) must likewise avoid
        # FMA-induced endpoint roundoff inventing a v_par crossing on target.
        for frac in (0.17, 0.37, 0.73, 0.91):
            with self.subTest(clipped_frac=frac):
                _, clip_hits, clip_status = _call_direct(
                    constant_field,
                    np.array([[0.5, 0.0, 0.0]]),
                    np.array([vpar0]),
                    tmax=frac * 1e-7,
                    dt=1e-7,
                    roottol=1e-13,
                    vpars=[vpar0],
                    vpars_stop=True,
                    max_hits=4,
                    return_status=True,
                )
                np.testing.assert_array_equal(clip_status, [0])
                self.assertEqual(np.asarray(clip_hits[0]).shape, (0, 6))


@unittest.skipUnless(HAS_CUDA, "CUDA tracing support is not available")
class TestGpuSymplecticFailClosed(_GpuSymplecticTestCase):
    def test_single_precision_fails_closed(self):
        self.require_python_entry_point()
        _, eq, single = _field_pair(FILE, "vac", "single")
        stz = np.array([[0.4, 0.2, 0.0]])
        vpar = np.array([0.6 * V0])
        self.set_gpu("single")
        with self.assertRaisesRegex(ValueError, "double"):
            trace_particles_boozer(
                eq,
                stz,
                vpar,
                tmax=1e-6,
                ODE_solver="symplectic",
                dt=1e-7,
                roottol=1e-12,
                mode="gc_vac",
            )
        with self.assertRaisesRegex(ValueError, "double"):
            _call_direct(single, stz, vpar)

    def test_collisions_saw_wba_and_unsupported_criteria_fail_closed(self):
        self.require_python_entry_point()
        _, eq, _ = _field_pair(FILE, "vac")
        stz = np.array([[0.4, 0.2, 0.0]])
        vpar = np.array([0.6 * V0])
        mus = _moments(eq, stz, vpar)
        self.set_gpu()
        with self.assertRaises((ValueError, NotImplementedError, TypeError)):
            trace_particles_boozer_with_collisions(
                eq,
                stz,
                vpar,
                ZERO,
                tmax=1e-6,
                ode_solver="symplectic",
                mode="gc_vac",
            )
        saw = bmf.ShearAlfvenHarmonic(5e2, 1, 1, 1.36e5, 0.0, eq)
        with self.assertRaises((ValueError, NotImplementedError, TypeError)):
            trace_particles_boozer_perturbed(
                saw,
                stz,
                vpar,
                mus,
                tmax=1e-6,
                ODE_solver="symplectic",
                forget_exact_path=True,
                mode="gc_vac",
            )
        with self.assertRaises((ValueError, NotImplementedError)):
            PassingPoincare(
                eq,
                lam=0.05,
                sign_vpar=1,
                mass=MASS,
                charge=CHARGE,
                Ekin=EKIN,
                s_init=[0.4],
                thetas_init=[0.2],
                Nmaps=1,
                tmax=1e-5,
                helicity_M=1,
                helicity_N=0,
                chaos_detection=True,
                solver_options={
                    "ODE_solver": "symplectic",
                    "dt": 1e-7,
                    "roottol": 1e-10,
                },
            )
        with self.assertRaises((ValueError, NotImplementedError)):
            trace_particles_boozer(
                eq,
                stz,
                vpar,
                tmax=1e-6,
                ODE_solver="symplectic",
                dt=1e-7,
                roottol=1e-12,
                stopping_criteria=[IterationStoppingCriterion(10)],
                mode="gc_vac",
            )

    def test_symplectic_warnings_match_cpu(self):
        self.require_python_entry_point()
        _, eq, _ = _field_pair(FILE, "vac")
        stz = np.array([[0.4, 0.2, 0.0]])
        vpar = np.array([0.6 * V0])
        common = {
            "tmax": 1e-6,
            "mass": MASS,
            "charge": CHARGE,
            "Ekin": EKIN,
            "ODE_solver": "symplectic",
            "dt": 1e-7,
            "roottol": 1e-12,
            "mode": "gc_vac",
        }
        self.set_gpu()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            trace_particles_boozer(
                eq, stz, vpar, abstol=1e-8, reltol=1e-8, **common
            )
        self.assertTrue(
            any(
                issubclass(item.category, RuntimeWarning)
                and "Symplectic solver does not use" in str(item.message)
                for item in caught
            ),
            [str(item.message) for item in caught],
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            axis_two, _ = trace_particles_boozer(eq, stz, vpar, axis=2, **common)
        self.assertTrue(
            any(
                issubclass(item.category, RuntimeWarning)
                and "axis = 0" in str(item.message)
                for item in caught
            ),
            [str(item.message) for item in caught],
        )
        axis_zero, _ = trace_particles_boozer(eq, stz, vpar, axis=0, **common)
        np.testing.assert_array_equal(
            np.asarray(axis_two[0]), np.asarray(axis_zero[0])
        )

    def test_empty_batches_do_not_launch(self):
        self.require_python_entry_point()
        _, eq, cfield = _field_pair(FILE, "vac")
        stz = np.empty((0, 3), dtype=np.float64)
        vpar = np.empty(0, dtype=np.float64)
        self.set_gpu()
        # A fresh field has no cached device table: an empty batch must return
        # before uploading one or entering either native binding.
        fresh = CatapultBoozerField(eq, RES, RES, RES, precision="double")
        with (
            mock.patch.object(
                firm3dpp,
                "boozer_sympl_gpu_tracing",
                side_effect=AssertionError("raw symplectic kernel launched"),
            ) as raw_spy,
            mock.patch.object(
                firm3dpp,
                "boozer_sympl_gpu_tracing_with_table",
                side_effect=AssertionError("cached symplectic kernel launched"),
            ) as cached_spy,
        ):
            python_tys, python_hits = _call_direct(
                fresh,
                stz,
                vpar,
                tmax=0.0,
                vram_budget_bytes=1,
            )
        self.assertEqual(len(python_tys), 0)
        self.assertEqual(len(python_hits), 0)
        raw_spy.assert_not_called()
        cached_spy.assert_not_called()

        boozer_tys, boozer_hits = trace_particles_boozer(
            eq,
            stz,
            vpar,
            tmax=0.0,
            ODE_solver="symplectic",
            dt=1e-7,
            roottol=1e-12,
            mode="gc_vac",
        )
        self.assertEqual(len(boozer_tys), 0)
        self.assertEqual(len(boozer_hits), 0)

        for table in (False, True):
            with self.subTest(table=table):
                result = _call_native(
                    cfield,
                    stz,
                    vpar,
                    table=table,
                    nparticles=0,
                    tmax=np.empty(0),
                    max_hits=3,
                    max_save_pts=0,
                )
                (
                    endpoints,
                    traj,
                    traj_counts,
                    hits,
                    hit_counts,
                    status,
                    save_overflow,
                    hit_overflow,
                ) = _native_parts(result)
                self.assertEqual(endpoints.shape, (0, 5))
                self.assertEqual(traj.shape[0], 0)
                self.assertEqual(traj.shape[2], 5)
                self.assertEqual(hits.shape[0], 0)
                self.assertEqual(hits.shape[2], 6)
                self.assertEqual(traj_counts.shape, (0,))
                self.assertEqual(hit_counts.shape, (0,))
                self.assertEqual(status.shape, (0,))
                self.assertEqual(save_overflow.shape, (0,))
                self.assertEqual(hit_overflow.shape, (0,))

    def test_native_validation_precedes_cuda(self):
        _, _, cfield = _field_pair(FILE, "vac")
        self.set_gpu()
        stz = np.array([[0.4, 0.2, 0.0]])
        vpar = np.array([0.6 * V0])
        tmax = np.array([1e-6])
        good_psip = cfield.psip_cells()
        cases = (
            ("dt", 0.0),
            ("dt", -1.0),
            ("dt", float("nan")),
            ("roottol", 0.0),
            ("roottol", -1.0),
            ("roottol", float("nan")),
            ("dt_save", 0.0),
            ("dt_save", -1.0),
            ("dt_save", float("nan")),
            ("s_min", 0.5),
            ("max_hits", -1),
            ("max_hits", 2**31),
            ("max_save_pts", -1),
            ("max_save_pts", INT32_MAX),
            ("psip_cells", np.empty((0, 4))),
        )
        for table in (False, True):
            for name, value in cases:
                overrides = {name: value}
                if name == "s_min":
                    overrides["s_max"] = 0.4
                if name == "max_save_pts":
                    overrides["forget_exact_path"] = False
                psip = overrides.pop("psip_cells", good_psip)
                with (
                    self.subTest(table=table, name=name, value=value),
                    self.assertRaises(ValueError),
                ):
                    _call_native(
                        cfield,
                        stz,
                        vpar,
                        table=table,
                        tmax=tmax,
                        psip_cells=psip,
                        **overrides,
                    )
            for bad_tmax in (-1.0, float("nan"), float("inf")):
                with (
                    self.subTest(table=table, tmax=bad_tmax),
                    self.assertRaises(ValueError),
                ):
                    _call_native(
                        cfield,
                        stz,
                        vpar,
                        table=table,
                        tmax=np.array([bad_tmax]),
                        psip_cells=good_psip,
                    )

    def test_native_rejects_bool_and_exotic_scalars(self):
        _, eq, cfield = _field_pair(FILE, "vac")
        self.set_gpu()
        stz = np.array([[0.4, 0.2, 0.0]])
        vpar = np.array([0.6 * V0])

        class CustomIndex:
            def __index__(self):
                return 1

        class CustomFloat:
            def __float__(self):
                return 1e-7

        bad_values = (
            ("dt", True),
            ("roottol", np.bool_(True)),
            ("dt_save", np.array(1e-6)),
            ("dt", Decimal("1e-7")),
            ("max_hits", np.bool_(False)),
            ("max_hits", CustomIndex()),
            ("max_save_pts", CustomIndex()),
            ("dt", CustomFloat()),
        )
        for table in (False, True):
            for name, value in bad_values:
                with (
                    self.subTest(table=table, name=name, value=value),
                    self.assertRaises((TypeError, ValueError)),
                ):
                    _call_native(
                        cfield,
                        stz,
                        vpar,
                        table=table,
                        tmax=np.array([1e-6]),
                        **{name: value},
                    )

    def test_mixed_stop_flags_do_not_truncate_on_non_stopping_crossings(self):
        """F1: mixed phases_stop / vpars_stop only stop on the enabled family."""
        self.require_python_entry_point()
        _, eq, _ = _field_pair(FILE, "vac")
        stz = np.array([[0.35, 0.2, 0.0]])
        vpar = np.array([0.85 * V0])
        self.set_gpu()
        # Passing particle never crosses vpar=0, so phases_stop=False +
        # vpars_stop=True must record ALL zeta=0 crossings through tmax.
        tys, hits = trace_particles_boozer(
            eq,
            stz,
            vpar,
            tmax=1e-4,
            mass=MASS,
            charge=CHARGE,
            Ekin=EKIN,
            ODE_solver="symplectic",
            dt=1e-7,
            roottol=1e-12,
            phases=[0.0],
            n_zetas=[1.0],
            m_thetas=[0.0],
            omegas=[0.0],
            vpars=[0.0],
            phases_stop=False,
            vpars_stop=True,
            forget_exact_path=True,
            mode="gc_vac",
        )
        arr_hits = np.asarray(hits[0], dtype=np.float64)
        self.assertGreater(arr_hits.shape[0], 5)
        self.assertTrue(np.all(arr_hits[:, 1] == 0.0))
        self.assertAlmostEqual(float(np.asarray(tys[0])[-1, 0]), 1e-4, places=12)

        # Trapped particle with phases_stop=True, phases=[], vpars=[0.0],
        # vpars_stop=False must record multiple bounces without stopping early.
        trapped_stz, mod_b_min = _trapped_seed(eq)
        tys_t, hits_t = trace_particles_boozer(
            eq,
            trapped_stz,
            np.array([0.05 * V0]),
            tmax=1e-4,
            mass=MASS,
            charge=CHARGE,
            Ekin=EKIN,
            ODE_solver="symplectic",
            dt=1e-7,
            roottol=1e-12,
            phases=[],
            n_zetas=[],
            m_thetas=[],
            omegas=[],
            vpars=[0.0],
            phases_stop=True,
            vpars_stop=False,
            forget_exact_path=True,
            mode="gc_vac",
        )
        arr_hits_t = np.asarray(hits_t[0], dtype=np.float64)
        self.assertGreater(arr_hits_t.shape[0], 1)
        self.assertAlmostEqual(
            float(np.asarray(tys_t[0])[-1, 0]), 1e-4, places=12
        )

    def test_crossing_heavy_run_retries_hit_buffer_without_truncation(self):
        """F2: hit_overflow triggers 4x retry when stop_on_max_hits=False."""
        self.require_python_entry_point()
        _, eq, cfield = _field_pair(FILE, "vac")
        stz = np.array([[0.35, 0.2, 0.0]])
        vpar = np.array([0.7 * V0])
        n_planes = 24
        phases = np.linspace(0.0, 2.0 * np.pi, n_planes, endpoint=False).tolist()
        n_zetas = [1.0] * n_planes
        m_thetas = [0.0] * n_planes
        omegas = [0.0] * n_planes

        # Native check: tiny max_hits=4 with stop_on_max_hits=False flags hit_overflow.
        raw = _call_native(
            cfield,
            stz,
            vpar,
            table=True,
            tmax=np.array([5e-5]),
            dt=1e-7,
            roottol=1e-12,
            phases=phases,
            n_zetas=n_zetas,
            m_thetas=m_thetas,
            omegas=omegas,
            max_hits=4,
            stop_on_max_hits=False,
        )
        self.assertEqual(int(raw[7][0]), 1)
        self.assertAlmostEqual(float(raw[0][0, 0]), 5e-5, places=12)

        # Python wrapper with tiny initial max_hits=4 and stop_on_max_hits=False
        # retries automatically and matches a generous max_hits=512 reference.
        self.set_gpu()
        _, hits_retry = _call_direct(
            cfield,
            stz,
            vpar,
            tmax=5e-5,
            dt=1e-7,
            roottol=1e-12,
            phases=phases,
            n_zetas=n_zetas,
            m_thetas=m_thetas,
            omegas=omegas,
            max_hits=4,
            stop_on_max_hits=False,
        )
        _, hits_ref = _call_direct(
            cfield,
            stz,
            vpar,
            tmax=5e-5,
            dt=1e-7,
            roottol=1e-12,
            phases=phases,
            n_zetas=n_zetas,
            m_thetas=m_thetas,
            omegas=omegas,
            max_hits=512,
            stop_on_max_hits=False,
        )
        self.assertGreater(hits_ref[0].shape[0], 64)
        np.testing.assert_array_equal(hits_retry[0], hits_ref[0])

    def test_raw_binding_rejects_non_contiguous_quad_pts_before_scan(self):
        """F3: reversed/strided quad_pts is rejected before finite scanning."""
        _, _, cfield = _field_pair(FILE, "vac")
        reversed_quad = cfield.quad_info[::-1]
        self.assertFalse(reversed_quad.flags.c_contiguous)
        for n in (0, 1):
            stz = np.empty((0, 3)) if n == 0 else np.array([[0.4, 0.2, 0.0]])
            vpar = np.empty(0) if n == 0 else np.array([0.5 * V0])
            tmax = np.empty(0) if n == 0 else np.array([1e-6])
            with self.assertRaisesRegex(ValueError, "C-contiguous"):
                firm3dpp.boozer_sympl_gpu_tracing(
                    reversed_quad,
                    cfield.srange,
                    cfield.trange,
                    cfield.zrange,
                    cfield.psip_cells(),
                    stz,
                    MASS,
                    CHARGE,
                    V0,
                    vpar,
                    tmax,
                    1e-7,
                    1e-12,
                    1e-6,
                    np.full(n, -1.0),
                    cfield.psi0,
                    n,
                    [],
                    [],
                    [],
                    [],
                    [],
                    0,
                    0.0,
                    1.0,
                    False,
                    False,
                    True,
                    True,
                    True,
                    0,
                    True,
                )

    def test_native_rejects_non_bool_for_boolean_flags(self):
        """F4: native bindings reject None/int/float/np.bool_ for bool flags."""
        _, _, cfield = _field_pair(FILE, "vac")
        stz = np.empty((0, 3), dtype=np.float64)
        vpar = np.empty(0, dtype=np.float64)
        for flag in (
            "phases_stop",
            "vpars_stop",
            "vacuum",
            "forget_exact_path",
            "predictor_step",
            "stop_on_max_hits",
        ):
            for bad in (None, 0, 1, 2.5, np.bool_(True)):
                for table in (False, True):
                    with (
                        self.subTest(flag=flag, bad=repr(bad), table=table),
                        self.assertRaises(TypeError),
                    ):
                        _call_native(
                            cfield,
                            stz,
                            vpar,
                            table=table,
                            nparticles=0,
                            tmax=np.empty(0),
                            **{flag: bad},
                        )

    def test_trace_particles_boozer_and_poincare_reject_exotic_scalars(self):
        """F5: dispatchers reject Decimal, strings, and 0-d arrays identically."""
        self.require_python_entry_point()
        _, eq, cfield = _field_pair(FILE, "vac")
        stz = np.array([[0.4, 0.2, 0.0]])
        vpar = np.array([0.6 * V0])
        self.set_gpu()
        for bad in (Decimal("1e-7"), "1e-7", np.array(1e-7)):
            with self.subTest(bad=repr(bad)):
                with self.assertRaises((ValueError, TypeError)):
                    trace_particles_boozer(
                        eq,
                        stz,
                        vpar,
                        tmax=1e-6,
                        ODE_solver="symplectic",
                        dt=bad,
                        mode="gc_vac",
                    )
                with self.assertRaises((ValueError, TypeError)):
                    PassingPoincare(
                        eq,
                        lam=0.05,
                        sign_vpar=1,
                        mass=MASS,
                        charge=CHARGE,
                        Ekin=EKIN,
                        s_init=[0.4],
                        thetas_init=[0.2],
                        Nmaps=1,
                        tmax=1e-5,
                        solver_options={"ODE_solver": "symplectic", "dt": bad},
                    )
        # M4: direct API rejects vpars_stop=True with empty vpars.
        with self.assertRaises(ValueError):
            _call_direct(cfield, stz, vpar, vpars_stop=True, vpars=())
        # M1: direct API rejects a 6-column gc_vac table built on a non-vac field.
        _, eq_full, _ = _field_pair(FILE, "full")
        cfield_mismatch = CatapultBoozerField(
            eq_full, RES, RES, RES, precision="double", mode="gc_vac"
        )
        with self.assertRaisesRegex(ValueError, "12-column"):
            _call_direct(cfield_mismatch, stz, vpar)

    def test_invalid_initial_field_preserves_initial_row_when_saving_path(self):
        """M8: invalid initial modB<=0 still writes the initial row when saving."""
        self.require_python_entry_point()
        _, _, cfield = _field_pair(FILE, "vac")
        bad_quad = np.array(cfield.quad_info, copy=True)
        bad_quad[:, 0, :] = -1.0  # negative modB
        stz = np.array([[0.4, 0.2, 0.0]])
        vpar = np.array([0.6 * V0])
        res = firm3dpp.boozer_sympl_gpu_tracing(
            bad_quad,
            cfield.srange,
            cfield.trange,
            cfield.zrange,
            cfield.psip_cells(),
            stz,
            MASS,
            CHARGE,
            V0,
            vpar,
            np.array([1e-6]),
            1e-7,
            1e-12,
            1e-6,
            np.array([-1.0]),
            cfield.psi0,
            1,
            [],
            [],
            [],
            [],
            [],
            0,
            0.0,
            1.0,
            False,
            False,
            True,
            False,
            True,
            8,
            True,
        )
        self.assertEqual(int(res[5][0]), -3)
        self.assertEqual(int(res[2][0]), 1)
        np.testing.assert_allclose(res[1][0, 0], [0.0, 0.4, 0.2, 0.0, 0.6 * V0])

    def test_million_period_phase_crossing_and_overflow_status(self):
        """O(1) earliest crossing over 1M periods; index >=4.5e15 -> status -3."""
        self.require_python_entry_point()
        _, _, cfield = _field_pair(FILE, "vac")
        self.set_gpu()
        stz = np.array([[0.4, 0.2, 0.0]])
        vpar = np.array([0.6 * V0])
        dt = 1e-7
        omega_1m = 1_000_000.0 * 2.0 * np.pi / dt
        _, hits_stop, status_stop = _call_direct(
            cfield,
            stz,
            vpar,
            tmax=dt,
            dt=dt,
            roottol=1e-13,
            phases=[0.0],
            n_zetas=[0.0],
            m_thetas=[0.0],
            omegas=[omega_1m],
            max_hits=1,
            phases_stop=True,
            stop_on_max_hits=True,
            return_status=True,
        )
        np.testing.assert_array_equal(status_stop, [1])
        self.assertEqual(hits_stop[0].shape, (1, 6))
        np.testing.assert_allclose(
            hits_stop[0][0, 0], dt / 1_000_000.0, rtol=1e-6, atol=1e-18
        )

        # First 5 consecutive periods without duplicates or skipping.
        _, hits_5, status_5 = _call_direct(
            cfield,
            stz,
            vpar,
            tmax=dt,
            dt=dt,
            roottol=1e-13,
            phases=[0.0],
            n_zetas=[0.0],
            m_thetas=[0.0],
            omegas=[omega_1m],
            max_hits=5,
            phases_stop=False,
            stop_on_max_hits=True,
            return_status=True,
        )
        np.testing.assert_array_equal(status_5, [1])
        self.assertEqual(hits_5[0].shape, (5, 6))
        expected_times = np.arange(1, 6, dtype=np.float64) * (dt / 1_000_000.0)
        np.testing.assert_allclose(
            hits_5[0][:, 0], expected_times, rtol=1e-6, atol=1e-18
        )

        # A 5e15-period linear plane still resolves its first safe crossing
        # k = -1 at u = 2e-16 instead of falsely failing at the segment start.
        omega_5q = 5e15 * 2.0 * np.pi / dt
        _, hits_5q, status_5q = _call_direct(
            cfield,
            stz,
            vpar,
            tmax=dt,
            dt=dt,
            roottol=1e-13,
            phases=[0.0],
            n_zetas=[0.0],
            m_thetas=[0.0],
            omegas=[omega_5q],
            max_hits=1,
            phases_stop=True,
            return_status=True,
        )
        np.testing.assert_array_equal(status_5q, [1])
        self.assertEqual(hits_5q[0].shape, (1, 6))
        np.testing.assert_allclose(
            hits_5q[0][0, 0], dt / 5e15, rtol=1e-6, atol=1e-28
        )

        # Genuine index >= 4.5e15 crossing AND sub-ULP crossing collapse both
        # surface stop_status == -3 with a RuntimeWarning instead of dropping.
        for label, stz_ov, nz_ov, om_ov in (
            (
                "index_limit",
                np.array([[0.4, 0.2, 2.0 * np.pi * (4.5e15 - 0.5)]]),
                [1.0],
                [-2.0 * np.pi / dt],
            ),
            (
                "sub_ulp_collapse",
                stz,
                [0.0],
                [1e37 * 2.0 * np.pi / dt],
            ),
        ):
            with self.subTest(overflow_case=label):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    _, hits_ov, status_ov = _call_direct(
                        cfield,
                        stz_ov,
                        vpar,
                        tmax=dt,
                        dt=dt,
                        roottol=1e-13,
                        phases=[0.0],
                        n_zetas=nz_ov,
                        m_thetas=[0.0],
                        omegas=om_ov,
                        max_hits=1,
                        phases_stop=True,
                        return_status=True,
                    )
                np.testing.assert_array_equal(status_ov, [-3])
                self.assertEqual(hits_ov[0].shape, (0, 6))
                self.assertTrue(
                    any(issubclass(w.category, RuntimeWarning) for w in caught)
                )

    def test_interior_cubic_double_crossing_vpar_and_phase(self):
        """Cubic interior extrema double-crossings are caught for v_par and phase."""
        self.require_python_entry_point()
        ba = _analytic_equilibrium(b0z=0.2)
        eq_ba = bmf.InterpolatedBoozerField(
            ba, 3, ns_interp=RES, ntheta_interp=RES, nzeta_interp=RES
        )
        cfield = CatapultBoozerField(
            eq_ba, RES, RES, RES, precision="double", mode="gc_vac"
        )
        self.set_gpu()
        # Trapped orbit near a turning point where v_par peaks in the interior
        # of a single coarse step so both endpoints sit below the target while
        # the midpoint exceeds it.
        ekin_t = 1e4 * const.ONE_EV
        v_t = float(np.sqrt(2.0 * ekin_t / MASS))
        stz = np.array([[0.5, 0.5 * np.pi, 0.0]])
        vpar0 = np.array([0.08 * v_t])
        dt_coarse = 6e-6
        probe_tys, _, probe_st = _call_direct(
            cfield,
            stz,
            vpar0,
            Ekin=ekin_t,
            tmax=dt_coarse,
            dt=dt_coarse,
            roottol=1e-13,
            dt_save=dt_coarse / 40.0,
            forget_exact_path=False,
            return_status=True,
        )
        np.testing.assert_array_equal(probe_st, [0])
        traj = np.asarray(probe_tys[0])
        v0, v1 = float(traj[0, 4]), float(traj[-1, 4])
        vmin, vmax = float(np.min(traj[:, 4])), float(np.max(traj[:, 4]))
        if vmax > max(v0, v1) + 1e-6 * v_t:
            v_target = 0.5 * (max(v0, v1) + vmax)
        else:
            self.assertLess(vmin, min(v0, v1) - 1e-6 * v_t)
            v_target = 0.5 * (min(v0, v1) + vmin)
        _, v_hits, v_status = _call_direct(
            cfield,
            stz,
            vpar0,
            Ekin=ekin_t,
            tmax=dt_coarse,
            dt=dt_coarse,
            roottol=1e-13,
            vpars=[v_target],
            max_hits=8,
            stop_on_max_hits=False,
            return_status=True,
        )
        np.testing.assert_array_equal(v_status, [0])
        self.assertEqual(
            v_hits[0].shape[0],
            2,
            f"expected 2 interior vpar crossings, got {v_hits[0]}",
        )
        self.assertGreater(v_hits[0][1, 0], v_hits[0][0, 0])
        np.testing.assert_allclose(v_hits[0][:, 5], v_target, rtol=1e-6, atol=1e-3)

        # Phase plane with omega = (zeta(dt) - zeta(0)) / dt so P(0) == P(dt)
        # while the cubic interior deviates, forcing 2 crossings of the shifted
        # phase level inside one single step.
        z0, z1 = float(traj[0, 3]), float(traj[-1, 3])
        omega_match = (z1 - z0) / dt_coarse
        p_vals = traj[:, 3] - omega_match * traj[:, 0]
        p_end = float(p_vals[0])
        p_hi, p_lo = float(np.max(p_vals)), float(np.min(p_vals))
        if abs(p_hi - p_end) >= abs(p_lo - p_end):
            target_phase = 0.5 * (p_end + p_hi)
        else:
            target_phase = 0.5 * (p_end + p_lo)
        self.assertGreater(abs(target_phase - p_end), 1e-12)
        _, p_hits, p_status = _call_direct(
            cfield,
            stz,
            vpar0,
            Ekin=ekin_t,
            tmax=dt_coarse,
            dt=dt_coarse,
            roottol=1e-13,
            phases=[target_phase],
            n_zetas=[1.0],
            m_thetas=[0.0],
            omegas=[omega_match],
            max_hits=8,
            stop_on_max_hits=False,
            return_status=True,
        )
        np.testing.assert_array_equal(p_status, [0])
        self.assertEqual(
            p_hits[0].shape[0],
            2,
            f"expected 2 interior phase crossings, got {p_hits[0]}",
        )
        self.assertGreater(p_hits[0][1, 0], p_hits[0][0, 0])

    def test_exact_endpoint_wall_and_initial_wall_precedes_newton(self):
        """Exact s1==s_max wall hit and pre-Newton initial wall precedence."""
        self.require_python_entry_point()
        _, _, cfield = _field_pair(FILE, "vac")
        self.set_gpu()
        stz = np.array([[0.4, 0.2, 0.0]])
        vpar = np.array([0.6 * V0])
        dt = 1e-7
        tys1, _, st1 = _call_direct(
            cfield, stz, vpar, tmax=dt, dt=dt, roottol=1e-13, return_status=True
        )
        np.testing.assert_array_equal(st1, [0])
        s1 = float(np.asarray(tys1[0])[-1, 1])
        self.assertNotEqual(s1, 0.4)
        if s1 > 0.4:
            kw = {"s_min": 0.0, "s_max": s1}
            exp_status = -1
        else:
            kw = {"s_min": s1, "s_max": 1.0}
            exp_status = -2
        _, hits_ep, st_ep = _call_direct(
            cfield,
            stz,
            vpar,
            tmax=dt,
            dt=dt,
            roottol=1e-13,
            max_hits=1,
            return_status=True,
            **kw,
        )
        np.testing.assert_array_equal(st_ep, [exp_status])
        self.assertEqual(hits_ep[0].shape, (1, 6))
        self.assertAlmostEqual(float(hits_ep[0][0, 2]), s1, places=14)

        # Initial wall already met at t=0 must report wall status (-1), NOT -3
        # even when roottol is impossibly tiny so Newton cannot converge.
        _, hits_init, st_init = _call_direct(
            cfield,
            np.array([[0.95, 0.2, 0.0]]),
            vpar,
            tmax=1e-6,
            dt=1e-7,
            roottol=1e-300,
            s_min=0.0,
            s_max=0.9,
            max_hits=1,
            return_status=True,
        )
        np.testing.assert_array_equal(st_init, [-1])
        self.assertEqual(hits_init[0].shape, (1, 6))
        self.assertEqual(float(hits_init[0][0, 0]), 0.0)
        self.assertEqual(float(hits_init[0][0, 2]), 0.95)

    def test_native_unused_traj_slots_are_zeroed_and_sub_fs_endpoint(self):
        """Unused trajectory slots are zeroed and sub-femtosecond endpoints hold."""
        self.require_python_entry_point()
        _, _, cfield = _field_pair(FILE, "vac")
        self.set_gpu()
        stz = np.array([[0.4, 0.2, 0.0]])
        vpar = np.array([0.6 * V0])
        for table in (False, True):
            with self.subTest(table=table):
                res = _call_native(
                    cfield,
                    stz,
                    vpar,
                    table=table,
                    tmax=np.array([1e-7]),
                    dt=1e-7,
                    dt_save=1e-7,
                    forget_exact_path=False,
                    max_save_pts=16,
                )
                traj = np.asarray(res[1])
                count = int(res[2][0])
                self.assertEqual(count, 2)
                np.testing.assert_array_equal(traj[0, count:, :], 0.0)

        # Sub-femtosecond positive tmax appends distinct endpoint row.
        tys_sf, _, st_sf = _call_direct(
            cfield,
            stz,
            vpar,
            tmax=5e-16,
            dt=1e-7,
            dt_save=1e-6,
            forget_exact_path=False,
            return_status=True,
        )
        np.testing.assert_array_equal(st_sf, [0])
        self.assertEqual(tys_sf[0].shape, (2, 5))
        self.assertEqual(float(tys_sf[0][0, 0]), 0.0)
        self.assertEqual(float(tys_sf[0][1, 0]), 5e-16)

    def test_cross_entrypoint_validation_and_wba_max_hits_contract(self):
        """Native defaults, shapes, zero psi0, and negative mus parity checks."""
        self.require_python_entry_point()
        _, eq, cfield = _field_pair(FILE, "vac")
        self.set_gpu()
        empty_stz = np.empty((0, 3), dtype=np.float64)
        empty_vpar = np.empty(0, dtype=np.float64)
        empty_tmax = np.empty(0, dtype=np.float64)
        empty_mu = np.empty(0, dtype=np.float64)

        # #6: max_hits = INT32_MAX // 6 + 1 succeeds on empty batch for both
        # symplectic and WBA native bindings (no P5 regression).
        cap_plus = INT32_MAX // 6 + 1
        for table in (False, True):
            out = _call_native(
                cfield,
                empty_stz,
                empty_vpar,
                table=table,
                nparticles=0,
                tmax=empty_tmax,
                max_hits=cap_plus,
            )
            self.assertEqual(np.asarray(out[3]).shape, (0, cap_plus, 6))
        if hasattr(firm3dpp, "boozer_wba_gpu_tracing"):
            wba_out = firm3dpp.boozer_wba_gpu_tracing(
                cfield.quad_info,
                cfield.srange,
                cfield.trange,
                cfield.zrange,
                cfield.psip_cells(),
                None,
                empty_stz,
                MASS,
                CHARGE,
                V0,
                empty_vpar,
                empty_tmax,
                1e-9,
                np.empty(0, dtype=np.float64),
                empty_mu,
                cfield.psi0,
                0,
                [],
                [],
                [],
                [],
                [],
                cap_plus,
                0.0,
                1.0,
                False,
                False,
                True,
                1e-6,
                16,
                1,
                0,
                0,
                -1,
                0,
                [-1],
                1,
                1e-5,
                False,
            )
            self.assertEqual(np.asarray(wba_out[1]).shape, (0, cap_plus, 7))

        # #5: raw and cached bindings reject scalar tmax=True, flat psip_cells,
        # and vpars_stop=True with empty vpars on empty batch.
        for table in (False, True):
            with self.assertRaises((TypeError, ValueError)):
                _call_native(
                    cfield,
                    empty_stz,
                    empty_vpar,
                    table=table,
                    nparticles=0,
                    tmax=True,
                )
            with self.assertRaises((TypeError, ValueError)):
                _call_native(
                    cfield,
                    empty_stz,
                    empty_vpar,
                    table=table,
                    nparticles=0,
                    tmax=empty_tmax,
                    psip_cells=cfield.psip_cells().reshape(-1),
                )
            with self.assertRaises((TypeError, ValueError)):
                _call_native(
                    cfield,
                    empty_stz,
                    empty_vpar,
                    table=table,
                    nparticles=0,
                    tmax=empty_tmax,
                    vpars_stop=True,
                    vpars=[],
                )

        # Minor #1: native bindings default predictor_step=True, max_save_pts=0.
        stz1 = np.array([[0.4, 0.2, 0.0]])
        vpar1 = np.array([0.6 * V0])
        res_default = firm3dpp.boozer_sympl_gpu_tracing(
            cfield.quad_info,
            cfield.srange,
            cfield.trange,
            cfield.zrange,
            cfield.psip_cells(),
            stz1,
            MASS,
            CHARGE,
            V0,
            vpar1,
            np.array([1e-6]),
            1e-7,
            1e-13,
            1e-6,
            np.array([-1.0]),
            cfield.psi0,
            1,
            [],
            [],
            [],
            [],
            [],
            0,
            0.0,
            1.0,
            False,
            False,
            True,
            True,
        )
        res_explicit = _call_native(
            cfield, stz1, vpar1, table=False, tmax=np.array([1e-6]), dt=1e-7
        )
        np.testing.assert_array_equal(res_default[0], res_explicit[0])

        # #5: zero-flux field raises ValueError on empty batch in BOTH APIs.
        cfield_zero = mock.MagicMock(spec=CatapultBoozerField)
        cfield_zero.dtype = np.float64
        cfield_zero.vacuum = True
        cfield_zero.field_type = "vac"
        cfield_zero.mode = "gc_vac"
        cfield_zero.psi0 = 0.0
        with self.assertRaises(ValueError):
            _call_direct(cfield_zero, empty_stz, empty_vpar)
        with self.assertRaises(ValueError):
            trace_particles_boozer(
                cfield_zero,
                empty_stz,
                empty_vpar,
                tmax=0.0,
                ODE_solver="symplectic",
            )

        # Minor #1: finite negative mus sentinel accepted and matches mus=None.
        tys_none, _ = _call_direct(cfield, stz1, vpar1, mus=None, tmax=2e-6)
        tys_neg, _ = _call_direct(
            cfield, stz1, vpar1, mus=np.array([-1.0]), tmax=2e-6
        )
        np.testing.assert_array_equal(tys_none[0], tys_neg[0])

        # Minor #2: unclamped initial vpar within tolerance window matches
        # between forget_exact_path=True and forget_exact_path=False.
        vpar_edge = np.array([V0 * (1.0 + 2.0 * np.finfo(np.float64).eps)])
        tys_ep, _ = _call_direct(
            cfield, stz1, vpar_edge, tmax=2e-7, forget_exact_path=True
        )
        tys_dn, _ = _call_direct(
            cfield, stz1, vpar_edge, tmax=2e-7, forget_exact_path=False
        )
        np.testing.assert_array_equal(tys_ep[0][0], tys_dn[0][0])

    def test_native_and_multi_stopping_criteria_and_zero_time_hit_shape(self):
        """Native and multi-criteria stopping, empty hit shape, and dt_save."""
        self.require_python_entry_point()
        _, eq, _ = _field_pair(FILE, "vac")
        self.set_gpu()

        # Native firm3dpp Min/Max criteria + multiple Max criteria order.
        stz = np.array([[0.95, 0.2, 0.0]])
        vpar = np.array([0.6 * V0])
        _, hits_multi = trace_particles_boozer(
            eq,
            stz,
            vpar,
            tmax=1e-6,
            mass=MASS,
            charge=CHARGE,
            Ekin=EKIN,
            ODE_solver="symplectic",
            dt=1e-7,
            stopping_criteria=[
                firm3dpp.MinToroidalFluxStoppingCriterion(0.05),
                firm3dpp.MaxToroidalFluxStoppingCriterion(0.9),
                firm3dpp.MaxToroidalFluxStoppingCriterion(0.8),
            ],
        )
        # s0=0.95 triggers criterion index 1 (Max 0.9) first -> -2, matching CPU.
        self.assertEqual(hits_multi[0].shape, (1, 6))
        self.assertEqual(float(hits_multi[0][0, 1]), -2.0)

        # s0=0.85 triggers criterion index 2 (Max 0.8) first -> -3.
        _, hits_tighter = trace_particles_boozer(
            eq,
            np.array([[0.85, 0.2, 0.0]]),
            vpar,
            tmax=1e-6,
            mass=MASS,
            charge=CHARGE,
            Ekin=EKIN,
            ODE_solver="symplectic",
            dt=1e-7,
            stopping_criteria=[
                firm3dpp.MinToroidalFluxStoppingCriterion(0.05),
                firm3dpp.MaxToroidalFluxStoppingCriterion(0.9),
                firm3dpp.MaxToroidalFluxStoppingCriterion(0.8),
            ],
        )
        self.assertEqual(hits_tighter[0].shape, (1, 6))
        self.assertEqual(float(hits_tighter[0][0, 1]), -3.0)

        # Zero-time particle with comm=None returns shape (0, 6) hits.
        _, zt_hits = trace_particles_boozer(
            eq,
            np.array([[0.4, 0.2, 0.0]]),
            vpar,
            tmax=0.0,
            ODE_solver="symplectic",
            comm=None,
        )
        self.assertEqual(zt_hits[0].shape, (0, 6))
        self.assertEqual(zt_hits[0][:, 1].shape, (0,))

        # Minor #4: Poincare accepts valid dt_save and rejects invalid dt_save / Nmaps.
        pp = PassingPoincare(
            eq,
            lam=0.05,
            sign_vpar=1,
            mass=MASS,
            charge=CHARGE,
            Ekin=EKIN,
            s_init=[0.35],
            thetas_init=[0.2],
            Nmaps=1,
            tmax=1e-4,
            solver_options={
                "ODE_solver": "symplectic",
                "dt": 1e-7,
                "dt_save": 2e-6,
            },
        )
        self.assertEqual(len(pp.s_all), 1)
        with self.assertRaises((ValueError, TypeError)):
            PassingPoincare(
                eq,
                lam=0.05,
                sign_vpar=1,
                mass=MASS,
                charge=CHARGE,
                Ekin=EKIN,
                s_init=[0.35],
                thetas_init=[0.2],
                Nmaps=1,
                tmax=1e-4,
                solver_options={
                    "ODE_solver": "symplectic",
                    "dt": 1e-7,
                    "dt_save": -1.0,
                },
            )
        with self.assertRaises((ValueError, TypeError)):
            PassingPoincare(
                eq,
                lam=0.05,
                sign_vpar=1,
                mass=MASS,
                charge=CHARGE,
                Ekin=EKIN,
                s_init=[0.35],
                thetas_init=[0.2],
                Nmaps=True,
                tmax=1e-4,
                solver_options={"ODE_solver": "symplectic", "dt": 1e-7},
            )

    def test_phase_overflow_boundary_and_earlier_stop_precedence(self):
        """Safe 4.5e15 boundary crossing and earlier stop precedence."""
        self.require_python_entry_point()
        self.set_gpu()
        constant_b = bmf.BoozerAnalytic(
            etabar=0.0, B0=1.0, N=0, G0=1.0, psi0=1.0, iota0=0.4, I0=0.0
        )
        cfield = CatapultBoozerField(constant_b, 6, 6, 6, precision="double")
        dt = 1e-7
        safe_limit = 4.5e15
        stz = np.array([[0.5, 0.0, 0.0]])
        vpar = np.array([0.5 * V0])

        # Measure the per-step zeta advance at a small angle.  The huge-angle
        # offsets below reuse this dynamics; measuring here keeps the expected
        # crossing index window independent of the field table.
        probe_tys, _, probe_status = _call_direct(
            cfield, stz, vpar, tmax=dt, dt=dt, roottol=1e-13,
            return_status=True,
        )
        np.testing.assert_array_equal(probe_status, [0])
        dzeta_periods = float(np.asarray(probe_tys[0])[-1, 3]) / (2.0 * np.pi)
        self.assertGreater(dzeta_periods, 0.0)
        self.assertLess(dzeta_periods, 1.0)

        # Increasing phase: q(0) = limit - 1.5 and q(1) just below limit, so
        # exactly one crossing (k = limit - 1) exists.  Pre-fix, ceil(q_b) ==
        # limit reported overflow and returned -3 with no hits.
        zeta0_increasing = 2.0 * np.pi * (safe_limit - 1.5)
        q0_increasing = zeta0_increasing / (2.0 * np.pi)
        self.assertLess(abs(q0_increasing - (safe_limit - 1.5)), 1.0)
        _, increasing_hits, increasing_status = _call_direct(
            cfield,
            np.array([[0.5, 0.0, zeta0_increasing]]),
            vpar,
            tmax=dt,
            dt=dt,
            roottol=1e-13,
            phases=[0.0],
            n_zetas=[1.0],
            m_thetas=[0.0],
            omegas=[-2.0 * np.pi * (0.8 - dzeta_periods) / dt],
            max_hits=4,
            phases_stop=False,
            stop_on_max_hits=True,
            return_status=True,
        )
        np.testing.assert_array_equal(increasing_status, [0])
        increasing_hits = np.asarray(increasing_hits[0], dtype=np.float64)
        self.assertEqual(increasing_hits.shape, (1, 6))
        self.assertEqual(float(increasing_hits[0, 1]), 0.0)

        # Symmetric decreasing negative boundary: q(0) = -limit + 1.5 and
        # q(1) just above -limit, so only k = -limit + 1 is crossed.
        zeta0_decreasing = -2.0 * np.pi * (safe_limit - 1.5)
        _, decreasing_hits, decreasing_status = _call_direct(
            cfield,
            np.array([[0.5, 0.0, zeta0_decreasing]]),
            vpar,
            tmax=dt,
            dt=dt,
            roottol=1e-13,
            phases=[0.0],
            n_zetas=[1.0],
            m_thetas=[0.0],
            omegas=[2.0 * np.pi * (1.2 + dzeta_periods) / dt],
            max_hits=4,
            phases_stop=False,
            stop_on_max_hits=True,
            return_status=True,
        )
        np.testing.assert_array_equal(decreasing_status, [0])
        decreasing_hits = np.asarray(decreasing_hits[0], dtype=np.float64)
        self.assertEqual(decreasing_hits.shape, (1, 6))
        self.assertEqual(float(decreasing_hits[0, 1]), 0.0)

        # A later overflow on plane 1 must not suppress plane 0's valid early
        # stop.  Plane 0 is linear and crosses at u = 2e-4; plane 1 needs the
        # overflowing index k = limit at u ~ 0.3-0.5.
        zeta0_overflow = 2.0 * np.pi * (safe_limit - 0.5)
        omega_overflow = -2.0 * np.pi * (1.2 - dzeta_periods) / dt
        _, precedence_hits, precedence_status = _call_direct(
            cfield,
            np.array([[0.5, 0.0, zeta0_overflow]]),
            vpar,
            tmax=dt,
            dt=dt,
            roottol=1e-13,
            phases=[0.4 * np.pi, 0.0],
            n_zetas=[0.0, 1.0],
            m_thetas=[0.0, 0.0],
            omegas=[-2.0 * np.pi / (0.001 * dt), omega_overflow],
            max_hits=4,
            phases_stop=True,
            stop_on_max_hits=True,
            return_status=True,
        )
        np.testing.assert_array_equal(precedence_status, [1])
        precedence_hits = np.asarray(precedence_hits[0], dtype=np.float64)
        self.assertEqual(precedence_hits.shape, (1, 6))
        self.assertEqual(float(precedence_hits[0, 1]), 0.0)
        np.testing.assert_allclose(
            precedence_hits[0, 0], 2e-4 * dt, rtol=1e-9, atol=0.0
        )

        # An earlier radial wall stop must also win over a later phase
        # overflow.  Probe the huge-angle orbit once so its radial direction
        # sets a bound crossed near the start of the step.
        _, _, cfield_real = _field_pair(FILE, "vac")
        wall_stz = np.array([[0.4, 0.2, zeta0_overflow]])
        wall_vpar = np.array([0.6 * V0])
        wall_probe, _, wall_probe_status = _call_direct(
            cfield_real,
            wall_stz,
            wall_vpar,
            tmax=dt,
            dt=dt,
            roottol=1e-13,
            return_status=True,
        )
        np.testing.assert_array_equal(wall_probe_status, [0])
        s0 = 0.4
        s1 = float(np.asarray(wall_probe[0])[-1, 1])
        self.assertNotEqual(s1, s0)
        if s1 > s0:
            wall_bounds = {"s_min": 0.0, "s_max": s0 + 0.05 * (s1 - s0)}
            expected_wall_status = -1
        else:
            wall_bounds = {"s_min": s0 + 0.05 * (s1 - s0), "s_max": 1.0}
            expected_wall_status = -2
        _, wall_hits, wall_status = _call_direct(
            cfield_real,
            wall_stz,
            wall_vpar,
            tmax=dt,
            dt=dt,
            roottol=1e-13,
            phases=[0.0],
            n_zetas=[1.0],
            m_thetas=[0.0],
            omegas=[omega_overflow],
            max_hits=4,
            phases_stop=True,
            stop_on_max_hits=True,
            return_status=True,
            **wall_bounds,
        )
        np.testing.assert_array_equal(wall_status, [expected_wall_status])
        wall_hits = np.asarray(wall_hits[0], dtype=np.float64)
        self.assertEqual(wall_hits.shape, (1, 6))
        self.assertEqual(float(wall_hits[0, 1]), float(expected_wall_status))
        self.assertLess(float(wall_hits[0, 0]), 0.5 * dt)

        # An unclipped search spanning [-2.3e15, +2.3e15] (total span
        # 4.6e15 >= 4.5e15, while |k| stays strictly below 4.5e15 everywhere
        # in the step) resolves its first safe phase crossing (status == 1)
        # instead of reporting a false span-based overflow.
        _, unclipped_hits, unclipped_status = _call_direct(
            cfield_real,
            np.array([[0.4, 0.2, -2.3e15 * 2.0 * np.pi]]),
            wall_vpar,
            tmax=dt,
            dt=dt,
            roottol=1e-13,
            phases=[0.0],
            n_zetas=[1.0],
            m_thetas=[0.0],
            omegas=[-4.6e15 * 2.0 * np.pi / dt],
            max_hits=1,
            phases_stop=True,
            stop_on_max_hits=True,
            return_status=True,
            s_min=0.0,
            s_max=1.0,
        )
        np.testing.assert_array_equal(unclipped_status, [1])
        unclipped_arr = np.asarray(unclipped_hits[0], dtype=np.float64)
        self.assertEqual(unclipped_arr.shape, (1, 6))
        self.assertEqual(float(unclipped_arr[0, 1]), 0.0)
        self.assertGreater(float(unclipped_arr[0, 0]), 0.0)
        self.assertLess(float(unclipped_arr[0, 0]), 1e-12 * dt)

    def test_advisories_wall_bisection_implicit_walls_warnings_and_edges(self):
        """Regression tests for A2, A3, A4, A6, A7, and A9 advisories."""
        self.require_python_entry_point()
        _, eq, cfield = _field_pair(FILE, "vac")
        self.set_gpu()

        # A2: Wall bisection uses 120 iterations, so a radial wall hit below
        # u < 2^-54 beats a later phase crossing in (u_wall, 2^-54) instead of
        # stalling at 2^-54 and losing the race to the phase plane.
        dt_race = 5e-6
        s0_race = 1e-5
        race_stz = np.array([[s0_race, 0.2, 0.0]])
        race_vpar = np.array([0.6 * V0])
        race_probe, _, race_probe_status = _call_direct(
            cfield,
            race_stz,
            race_vpar,
            tmax=dt_race,
            dt=dt_race,
            roottol=1e-13,
            return_status=True,
        )
        np.testing.assert_array_equal(race_probe_status, [0])
        s1_race = float(np.asarray(race_probe[0])[-1, 1])
        self.assertGreater(s1_race, s0_race)
        delta_s = 2.0 * math.ulp(s0_race)
        race_bounds = {"s_min": 0.0, "s_max": s0_race + delta_s}
        expected_race_wall = -1
        _, wall_only_hits, wall_only_status = _call_direct(
            cfield,
            race_stz,
            race_vpar,
            tmax=dt_race,
            dt=dt_race,
            roottol=1e-13,
            max_hits=1,
            return_status=True,
            **race_bounds,
        )
        np.testing.assert_array_equal(wall_only_status, [expected_race_wall])
        u_wall = float(np.asarray(wall_only_hits[0])[0, 0]) / dt_race
        self.assertGreater(u_wall, 0.0)
        self.assertLess(
            u_wall,
            2.0**-54,
            f"fixture must cross wall below 2^-54, got u_wall={u_wall:.3e}",
        )
        u_phase = 0.5 * (u_wall + 2.0**-54)
        self.assertLess(u_wall, u_phase)
        self.assertLess(u_phase, 2.0**-54)
        _, race_hits, race_status = _call_direct(
            cfield,
            race_stz,
            race_vpar,
            tmax=dt_race,
            dt=dt_race,
            roottol=1e-13,
            phases=[2.0 * np.pi * u_phase],
            n_zetas=[0.0],
            m_thetas=[0.0],
            omegas=[-2.0 * np.pi / dt_race],
            max_hits=2,
            phases_stop=True,
            stop_on_max_hits=True,
            return_status=True,
            **race_bounds,
        )
        np.testing.assert_array_equal(race_status, [expected_race_wall])
        race_arr = np.asarray(race_hits[0], dtype=np.float64)
        self.assertEqual(race_arr.shape, (1, 6))
        self.assertEqual(float(race_arr[0, 1]), float(expected_race_wall))

        # A3: trace_particles_boozer emits RuntimeWarning when a particle stops
        # on an implicit s=0 or s=1 table bound without a matching criterion
        # (both with max_hits=0 and with active phase planes), and stays quiet
        # when the matching Min/MaxToroidalFluxStoppingCriterion is supplied.
        stz_s1 = np.array([[1.0, 0.2, 0.0]])
        stz_s0 = np.array([[0.0, 0.2, 0.0]])
        vpar_one = np.array([0.6 * V0])
        base_boozer = {
            "tmax": 1e-6,
            "mass": MASS,
            "charge": CHARGE,
            "Ekin": EKIN,
            "ODE_solver": "symplectic",
            "dt": 1e-7,
            "roottol": 1e-12,
            "mode": "gc_vac",
            "axis": 0,
        }
        for label, seed, bound_str, crit in (
            ("s1_no_events", stz_s1, "s = 1.0", MaxToroidalFluxStoppingCriterion(1.0)),
            ("s0_no_events", stz_s0, "s = 0.0", MinToroidalFluxStoppingCriterion(0.0)),
        ):
            with self.subTest(implicit_wall=label):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    _, imp_hits = trace_particles_boozer(
                        eq, seed, vpar_one, stopping_criteria=[], **base_boozer
                    )
                self.assertEqual(np.asarray(imp_hits[0]).shape, (0, 6))
                imp_warns = [
                    w
                    for w in caught
                    if issubclass(w.category, RuntimeWarning)
                    and "implicit radial table boundary" in str(w.message)
                    and bound_str in str(w.message)
                ]
                self.assertTrue(imp_warns, [str(w.message) for w in caught])
                self.assertTrue(
                    os.path.samefile(imp_warns[0].filename, __file__),
                    f"warning pointed to {imp_warns[0].filename}:{imp_warns[0].lineno}",
                )
                with warnings.catch_warnings(record=True) as caught_explicit:
                    warnings.simplefilter("always")
                    _, exp_hits = trace_particles_boozer(
                        eq, seed, vpar_one, stopping_criteria=[crit], **base_boozer
                    )
                self.assertEqual(np.asarray(exp_hits[0]).shape, (1, 6))
                self.assertEqual(float(np.asarray(exp_hits[0])[0, 1]), -1.0)
                self.assertFalse(
                    any(
                        "implicit radial table boundary" in str(w.message)
                        for w in caught_explicit
                    ),
                    [str(w.message) for w in caught_explicit],
                )

        # A3 with active phase planes (max_hits > 0): unmapped wall row is
        # dropped and warned.
        with warnings.catch_warnings(record=True) as caught_ph:
            warnings.simplefilter("always")
            _, ph_hits = trace_particles_boozer(
                eq,
                stz_s1,
                vpar_one,
                phases=[0.0],
                n_zetas=[1.0],
                m_thetas=[0.0],
                omegas=[0.0],
                stopping_criteria=[],
                **base_boozer,
            )
        self.assertEqual(np.asarray(ph_hits[0]).shape, (0, 6))
        self.assertTrue(
            any(
                issubclass(w.category, RuntimeWarning)
                and "implicit radial table boundary" in str(w.message)
                and "s = 1.0" in str(w.message)
                for w in caught_ph
            ),
            [str(w.message) for w in caught_ph],
        )

        # A4: stop_status == -3 RuntimeWarning names phase-crossing overflow /
        # collapse in addition to Newton non-convergence.
        dt_small = 1e-7
        with warnings.catch_warnings(record=True) as caught_ov:
            warnings.simplefilter("always")
            _, _, ov_status = _call_direct(
                cfield,
                np.array([[0.4, 0.2, 2.0 * np.pi * (4.5e15 - 0.5)]]),
                vpar_one,
                tmax=dt_small,
                dt=dt_small,
                roottol=1e-13,
                phases=[0.0],
                n_zetas=[1.0],
                m_thetas=[0.0],
                omegas=[-2.0 * np.pi * 1.2 / dt_small],
                max_hits=1,
                phases_stop=True,
                stop_on_max_hits=True,
                return_status=True,
            )
        np.testing.assert_array_equal(ov_status, [-3])
        self.assertTrue(
            any(
                issubclass(w.category, RuntimeWarning)
                and "phase-crossing indexing overflowed or collapsed"
                in str(w.message)
                for w in caught_ov
            ),
            [str(w.message) for w in caught_ov],
        )

        # A6: boolean mus arrays and sequence/object bool elements are
        # explicitly rejected with ValueError across _validate_mus_array
        # callers (equilibrium, symplectic, Poincare, and WBA GPU tracers).
        stz_one = np.array([[0.4, 0.2, 0.0]])
        stz_two = np.array([[0.4, 0.2, 0.0], [0.5, 0.3, 0.1]])
        vpar_two = np.array([0.6 * V0, 0.5 * V0])
        for stz_m, vpar_m, bad_mus in (
            (stz_one, vpar_one, np.array([True])),
            (stz_one, vpar_one, [False]),
            (stz_two, vpar_two, [True, 0.0]),
            (stz_one, vpar_one, np.array([True], dtype=object)),
        ):
            with self.subTest(bad_mus=repr(bad_mus)):
                with self.assertRaisesRegex(ValueError, "bool"):
                    _call_direct(cfield, stz_m, vpar_m, tmax=0.0, mus=bad_mus)
                with self.assertRaisesRegex(ValueError, "bool"):
                    catapult_tracing.trace_particles_boozer_gpu(
                        cfield, stz_m, vpar_m, tmax=1e-7, mus=bad_mus
                    )
                if hasattr(catapult_tracing, "trace_poincare_boozer_gpu"):
                    with self.assertRaisesRegex(ValueError, "bool"):
                        catapult_tracing.trace_poincare_boozer_gpu(
                            cfield, stz_m, vpar_m, tmax=1e-7, mus=bad_mus
                        )
                if hasattr(catapult_tracing, "trace_wba_boozer_gpu"):
                    with self.assertRaisesRegex(ValueError, "bool"):
                        catapult_tracing.trace_wba_boozer_gpu(
                            cfield,
                            stz_m,
                            vpar_m,
                            tmax=1e-7,
                            dt_save=1e-7,
                            helicity_M=1,
                            helicity_N=0,
                            Ekin=EKIN,
                            mus=bad_mus,
                        )
        # Also exercise trace_wba_boozer_perturbed_gpu via _validate_mus_array.
        if hasattr(catapult_tracing, "trace_wba_boozer_perturbed_gpu"):
            saw = bmf.ShearAlfvenWavesSuperposition(
                [
                    bmf.ShearAlfvenHarmonic(
                        Phihat_value_or_tuple=([0.0, 1.0], [1e-6, 1e-6]),
                        Phim=1,
                        Phin=1,
                        omega=1e3,
                        phase=0.0,
                        B0=eq,
                    )
                ]
            )
            pfield = CatapultPerturbedBoozerField(
                saw, RES, RES, RES, precision="double"
            )
            for bad_mus in (np.array([True]), [False], np.array([True], dtype=object)):
                with (
                    self.subTest(perturbed_bad_mus=repr(bad_mus)),
                    self.assertRaisesRegex(ValueError, "bool"),
                ):
                    catapult_tracing.trace_wba_boozer_perturbed_gpu(
                        pfield,
                        stz_one,
                        vpar_one,
                        bad_mus,
                        tmax=1e-7,
                        dt_save=1e-7,
                        helicity_M=1,
                        helicity_N=0,
                        Ekin=EKIN,
                    )

        # A7 part 1: tmax/dt_save overflowing float64 does not raise
        # OverflowError on either empty or early-stopping non-empty batches.
        empty_stz = np.empty((0, 3), dtype=np.float64)
        empty_vpar = np.empty(0, dtype=np.float64)
        e_tys, e_hits = _call_direct(
            cfield,
            empty_stz,
            empty_vpar,
            tmax=1e300,
            dt_save=1e-20,
            forget_exact_path=False,
        )
        self.assertEqual((e_tys, e_hits), ([], []))
        s1_tys, _, s1_status = _call_direct(
            cfield,
            stz_s1,
            vpar_one,
            tmax=1e300,
            dt=1e-7,
            dt_save=1e-20,
            forget_exact_path=False,
            return_status=True,
        )
        np.testing.assert_array_equal(s1_status, [-1])
        self.assertEqual(np.asarray(s1_tys[0]).shape, (1, 5))

        # A7 part 2: wrong scalar types raise TypeError (matching docstrings)
        # while invalid numeric domain values continue to raise ValueError.
        for bad_kw in (
            {"dt": True},
            {"dt": "1e-7"},
            {"dt": Decimal("1e-7")},
            {"roottol": np.bool_(True)},
            {"tmax": True},
            {"tmax": "1e-6"},
        ):
            with self.subTest(type_err=bad_kw):
                with self.assertRaises(TypeError):
                    _call_direct(cfield, empty_stz, empty_vpar, **bad_kw)
                with self.assertRaises(TypeError):
                    trace_particles_boozer(
                        eq,
                        empty_stz,
                        empty_vpar,
                        ODE_solver="symplectic",
                        mode="gc_vac",
                        **bad_kw,
                    )
        for bad_dom in ({"dt": 0.0}, {"dt": float("nan")}, {"tmax": -1.0}):
            with self.subTest(value_err=bad_dom), self.assertRaises(ValueError):
                _call_direct(cfield, empty_stz, empty_vpar, **bad_dom)

        # A9a: max_hits=0 with vpars_stop=True, phases_stop=False skips phase
        # event search entirely (so an overflowing phase plane does not trigger
        # stop_status == -3), while enabling phases_stop=True does catch it.
        ov_stz = np.array([[0.4, 0.2, 2.0 * np.pi * (4.5e15 - 0.5)]])
        ov_omega = -2.0 * np.pi * 1.2 / dt_small
        _, skip_hits, skip_status = _call_direct(
            cfield,
            ov_stz,
            vpar_one,
            tmax=dt_small,
            dt=dt_small,
            roottol=1e-13,
            phases=[0.0],
            n_zetas=[1.0],
            m_thetas=[0.0],
            omegas=[ov_omega],
            vpars=[0.0],
            max_hits=0,
            phases_stop=False,
            vpars_stop=True,
            stop_on_max_hits=True,
            return_status=True,
        )
        np.testing.assert_array_equal(skip_status, [0])
        self.assertEqual(np.asarray(skip_hits[0]).shape, (0, 6))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            _, _, ctrl_status = _call_direct(
                cfield,
                ov_stz,
                vpar_one,
                tmax=dt_small,
                dt=dt_small,
                roottol=1e-13,
                phases=[0.0],
                n_zetas=[1.0],
                m_thetas=[0.0],
                omegas=[ov_omega],
                vpars=[0.0],
                max_hits=0,
                phases_stop=True,
                vpars_stop=False,
                stop_on_max_hits=True,
                return_status=True,
            )
        np.testing.assert_array_equal(ctrl_status, [-3])

        # A9c: max_hits (alone or combined with dense max_save_pts) whose
        # per-particle buffer exceeds total GPU VRAM raises ValueError instead
        # of CUDA OOM on non-empty batches across Python and native bindings.
        _, total_vram = firm3dpp.cuda_mem_get_info()
        if int(total_vram) < INT32_MAX * 6 * 8:
            with self.assertRaisesRegex(ValueError, "max_hits|VRAM"):
                _call_direct(
                    cfield, stz_one, vpar_one, tmax=1e-7, max_hits=INT32_MAX
                )
            for table in (False, True):
                with (
                    self.subTest(vram_table=table),
                    self.assertRaisesRegex(ValueError, "max_hits|VRAM"),
                ):
                    _call_native(
                        cfield,
                        stz_one,
                        vpar_one,
                        table=table,
                        nparticles=1,
                        tmax=np.array([1e-7]),
                        max_hits=INT32_MAX,
                    )
            # Combined VRAM check: each buffer fits alone, sum exceeds VRAM.
            borderline_hits = int(total_vram) // (6 * 8)
            if 0 < borderline_hits <= INT32_MAX:
                with self.assertRaisesRegex(ValueError, "combined|VRAM"):
                    _call_direct(
                        cfield,
                        stz_one,
                        vpar_one,
                        tmax=1e-4,
                        dt_save=1e-6,
                        forget_exact_path=False,
                        max_hits=borderline_hits,
                    )
                with self.assertRaisesRegex(ValueError, "combined|VRAM"):
                    _call_native(
                        cfield,
                        stz_one,
                        vpar_one,
                        table=True,
                        nparticles=1,
                        tmax=np.array([1e-4]),
                        forget_exact_path=False,
                        max_hits=borderline_hits,
                        max_save_pts=10000,
                    )

    def test_validation_parity_cached_nan_psip_and_native_vtang(self):
        """Cached-NaN and mismatched psip_cells plus native |vtang| parity."""
        self.require_python_entry_point()
        _, _, cfield = _field_pair(FILE, "vac")
        self.set_gpu()
        empty_stz = np.empty((0, 3), dtype=np.float64)
        empty_vpar = np.empty(0, dtype=np.float64)
        empty_tmax = np.empty(0, dtype=np.float64)
        nan_cells = np.full((cfield.ns, 4), np.nan, dtype=np.float64)
        bad_tables = (
            ("nan_cells", nan_cells),
            ("zero_rows", np.zeros((0, 4), dtype=np.float64)),
            ("short_rows", np.zeros((cfield.ns - 1, 4), dtype=np.float64)),
            ("tall_rows", np.zeros((cfield.ns + 1, 4), dtype=np.float64)),
        )
        for case_name, bad_cells in bad_tables:
            with (
                self.subTest(psip_case=case_name),
                mock.patch.object(cfield, "psip_cells", return_value=bad_cells),
            ):
                with self.assertRaises(ValueError):
                    trace_particles_boozer(
                        cfield,
                        empty_stz,
                        empty_vpar,
                        tmax=0.0,
                        ODE_solver="symplectic",
                    )
                with self.assertRaises(ValueError):
                    _call_direct(cfield, empty_stz, empty_vpar, tmax=0.0)
                for table in (False, True):
                    with (
                        self.subTest(table=table),
                        self.assertRaises(ValueError),
                    ):
                        _call_native(
                            cfield,
                            empty_stz,
                            empty_vpar,
                            table=table,
                            nparticles=0,
                            tmax=empty_tmax,
                            psip_cells=bad_cells,
                        )

        # |vtang| = 2 * V0 is rejected before any CUDA table setup: the raw
        # binding receives a deliberately wrong-size quad_pts buffer, so the
        # error can only come from validate_sympl_inputs.
        stz_one = np.array([[0.4, 0.2, 0.0]])
        for bad_speed in (2.0 * V0, -2.0 * V0):
            bad_vpar = np.array([bad_speed])
            with self.assertRaisesRegex(ValueError, "vtang|vtotal|mu"):
                firm3dpp.boozer_sympl_gpu_tracing(
                    np.zeros(1, dtype=np.float64),
                    cfield.srange,
                    cfield.trange,
                    cfield.zrange,
                    cfield.psip_cells(),
                    stz_one,
                    MASS,
                    CHARGE,
                    V0,
                    bad_vpar,
                    np.array([0.0]),
                    1e-7,
                    1e-13,
                    1e-6,
                    np.array([-1.0]),
                    cfield.psi0,
                    1,
                    [],
                    [],
                    [],
                    [],
                    [],
                    0,
                    0.0,
                    1.0,
                    False,
                    False,
                    True,
                    True,
                    True,
                    0,
                    True,
                )
            for table in (False, True):
                with (
                    self.subTest(bad_speed=bad_speed, table=table),
                    self.assertRaisesRegex(ValueError, "vtang|vtotal|mu"),
                ):
                    _call_native(
                        cfield,
                        stz_one,
                        bad_vpar,
                        table=table,
                        nparticles=1,
                        tmax=np.array([0.0]),
                    )
            with self.assertRaisesRegex(ValueError, "parallel_speeds|vtotal"):
                _call_direct(cfield, stz_one, bad_vpar, tmax=0.0)
            with self.assertRaisesRegex(ValueError, "parallel_speeds|vtotal"):
                trace_particles_boozer(
                    cfield,
                    stz_one,
                    bad_vpar,
                    tmax=0.0,
                    ODE_solver="symplectic",
                )


class TestGpuSymplecticMpiSymmetry(unittest.TestCase):
    """Rank-local MPI failures must raise symmetrically, not hang.

    Runs on a CPU-only build: the two-thread communicator exercises the real
    collectives, and the CUDA backend/table lookups are replaced by sentinels.
    """

    def setUp(self):
        firm3d.set_device("cpu")
        firm3d.clear_gpu_field_cache()
        self.addCleanup(firm3d.set_device, "cpu")
        self.addCleanup(firm3d.clear_gpu_field_cache)

    def _assert_poincare_packing_raises_symmetrically(
        self, factory, launch, backend_method, error_label
    ):
        backend = mock.MagicMock()
        getattr(backend, backend_method).return_value = (
            None,
            np.empty((0, 6), dtype=np.float64),
            np.empty(0, dtype=np.int32),
        )
        comms = _two_thread_comm()
        real_column_stack = np.column_stack

        def fail_on_rank_one(*args, **kwargs):
            if _current_thread_rank() == 1:
                raise MemoryError("injected Poincare packing failure")
            return real_column_stack(*args, **kwargs)

        def worker(rank):
            instance = factory()
            instance.comm = comms[rank]
            return launch(instance)

        with (
            mock.patch.object(np, "column_stack", side_effect=fail_on_rank_one),
            mock.patch.object(
                poincare_helpers, "get_gpu_backend", return_value=backend
            ),
            mock.patch.object(
                poincare_helpers, "require_cuda_available", return_value=None
            ),
            mock.patch.object(
                poincare_helpers,
                "get_catapult_boozer_field",
                return_value=mock.MagicMock(),
            ),
            mock.patch.object(
                poincare_helpers,
                "get_catapult_perturbed_field",
                return_value=mock.MagicMock(),
            ),
        ):
            _, errors = _run_two_threads(self, worker)
        for rank, error in enumerate(errors):
            self.assertIsInstance(
                error, RuntimeError, f"rank {rank} raised {error!r}"
            )
            self.assertIn("MemoryError", str(error))
            self.assertIn("rank 1", str(error))
            self.assertIn(error_label, str(error))

    def test_mpi_chunk_offset_and_poincare_packing_error_symmetry(self):
        """Chunked gather and all Poincare packers fail closed on both ranks."""
        # A1: wide rows are gathered in rank order across several chunks.
        comms = _two_thread_comm()

        def gather(rank):
            rows = np.arange(
                rank * 6, rank * 6 + 6, dtype=np.float64
            ).reshape(2, 3)
            return _allgather_array_chunked(
                comms[rank], rows, max_chunk_bytes=4 * 8
            )

        results, errors = _run_two_threads(self, gather)
        self.assertEqual(errors, [None, None])
        expected = np.arange(12, dtype=np.float64).reshape(4, 3)
        for rank, result in enumerate(results):
            np.testing.assert_array_equal(result, expected, err_msg=f"rank {rank}")

        # A2: a rank-local allocation failure in chunk preparation raises
        # RuntimeError on both threads instead of stranding the peer.
        comms = _two_thread_comm()
        real_empty = np.empty

        def fail_on_rank_one(*args, **kwargs):
            if _current_thread_rank() == 1:
                raise MemoryError("injected chunk allocation failure")
            return real_empty(*args, **kwargs)

        def gather_failing(rank):
            return _allgather_array_chunked(
                comms[rank],
                np.ones((2, 3), dtype=np.float64),
                max_chunk_bytes=4 * 8,
            )

        with mock.patch.object(np, "empty", side_effect=fail_on_rank_one):
            _, errors = _run_two_threads(self, gather_failing)
        for rank, error in enumerate(errors):
            self.assertIsInstance(
                error, RuntimeError, f"rank {rank} raised {error!r}"
            )
            self.assertIn("MemoryError", str(error))
            self.assertIn("rank 1", str(error))
            self.assertIn("allocation", str(error))

        # B: a rank-1 packing MemoryError in each GPU Poincare map is caught
        # by _mpi_checked, so both ranks see the same RuntimeError.
        field = mock.MagicMock(field_type="vac")
        self._assert_poincare_packing_raises_symmetrically(
            lambda: _bare_passing_poincare(field),
            lambda instance: instance._compute_passing_map_gpu(
                len(instance.s_init)
            ),
            "trace_poincare_boozer_gpu",
            "GPU passing Poincare launch",
        )
        self._assert_poincare_packing_raises_symmetrically(
            lambda: _bare_trapped_poincare(field),
            lambda instance: instance._compute_trapped_map_gpu(),
            "trace_poincare_boozer_gpu",
            "GPU trapped Poincare launch",
        )
        self._assert_poincare_packing_raises_symmetrically(
            _bare_passing_perturbed_poincare,
            lambda instance: instance._compute_passing_map_gpu(),
            "trace_poincare_boozer_perturbed_gpu",
            "GPU perturbed Poincare launch",
        )

    def test_mpi_r4_srange_chunk_poincare_gather_and_shard_bounds_symmetry(self):
        """No rank strands a peer across radial, gather, or shard setup."""
        # 1. Bad srange on rank 1 fails before rank 0 enters cold psip_cells().
        comms = _two_thread_comm()
        rank0_psip_called = []

        class _ColdField:
            def __init__(self, rank):
                self._gpu_lock = threading.Lock()
                self._psip_cells = None
                self.ns = 6
                self.srange = (
                    np.array([0.0, 1.0, 19.0])
                    if rank == 0
                    else np.array([0.0, 1.0, 20.0])
                )
                self.field = mock.MagicMock()
                self.field.psip = lambda: None

            def psip_cells(self):
                rank0_psip_called.append(_current_thread_rank())
                # Would deadlock if only rank 0 reached this collective.
                comms[0].allgather("cold_interp")
                return np.zeros((6, 4), dtype=np.float64)

        def warm_worker(rank):
            return _warm_symplectic_psip_cells(
                _ColdField(rank), comms[rank], "GPU symplectic setup"
            )

        _, errors = _run_two_threads(self, warm_worker)
        self.assertEqual(rank0_psip_called, [])
        for rank, err in enumerate(errors):
            self.assertIsInstance(err, RuntimeError, f"rank {rank} got {err!r}")
            self.assertIn("rank 1", str(err))

        # 2. _gather_gpu_poincare_results finishes every collective before any
        # rank unpacks splits/lists, so a rank-1 split error never hangs rank 0.
        comms = _two_thread_comm()
        real_split = np.split

        def fail_split_rank1(*args, **kwargs):
            if _current_thread_rank() == 1:
                raise MemoryError("injected ragged unpack failure")
            return real_split(*args, **kwargs)

        def gather_poincare(rank):
            local = (
                [np.array([float(rank), float(rank) + 0.5])],
                [np.array([0.1 * rank])],
                [np.array([1.0, 2.0])],
            )
            return _gather_gpu_poincare_results(comms[rank], local)

        with mock.patch.object(np, "split", side_effect=fail_split_rank1):
            results, errors = _run_two_threads(self, gather_poincare)
        self.assertIsNone(errors[0])
        self.assertIsInstance(errors[1], MemoryError)
        self.assertEqual(results[0][0], [[0.0, 0.5], [1.0, 1.5]])
        self.assertEqual(results[0][2], [[1, 2], [1, 2]])

        # 3. _mpi_gpu_dispatch_symplectic catches rank-local parallel_loop_bounds
        # failures symmetrically before any peer enters a collective.
        comms = _two_thread_comm()
        real_bounds = field_tracing.parallel_loop_bounds

        def fail_bounds_rank1(comm, n):
            if _current_thread_rank() == 1:
                raise RuntimeError("injected shard-bounds failure")
            return real_bounds(comm, n)

        def dispatch_worker(rank):
            return _mpi_gpu_dispatch_symplectic(
                comms[rank],
                4,
                lambda first, last: ([], []),
                label="symplectic dispatch",
            )

        with mock.patch.object(
            field_tracing, "parallel_loop_bounds", side_effect=fail_bounds_rank1
        ):
            _, errors = _run_two_threads(self, dispatch_worker)
        for rank, err in enumerate(errors):
            self.assertIsInstance(err, RuntimeError, f"rank {rank} got {err!r}")
            self.assertIn("rank 1", str(err))
            self.assertIn("shard-bounds", str(err))

        # 4. A rank-1 failure during scratch slicing in _allgather_array_chunked
        # occurs inside _mpi_checked before any peer enters Allgatherv.
        comms = _two_thread_comm()
        real_empty = np.empty

        class _FailingSliceArray(np.ndarray):
            def __getitem__(self, key):
                raise MemoryError("injected scratch slice failure")

        def scratch_fails_on_rank1(shape, *args, **kwargs):
            arr = real_empty(shape, *args, **kwargs)
            if _current_thread_rank() == 1 and isinstance(shape, int):
                return arr.view(_FailingSliceArray)
            return arr

        def gather_slice_fail(rank):
            return _allgather_array_chunked(
                comms[rank],
                np.ones((2, 3), dtype=np.float64),
                max_chunk_bytes=4 * 8,
            )

        with mock.patch.object(np, "empty", side_effect=scratch_fails_on_rank1):
            _, errors = _run_two_threads(self, gather_slice_fail)
        for rank, err in enumerate(errors):
            self.assertIsInstance(err, RuntimeError, f"rank {rank} got {err!r}")
            self.assertIn("MemoryError", str(err))
            self.assertIn("rank 1", str(err))

    def _run_custom_wba_warmup_case(self, bad_psip):
        comms = _two_thread_comm()
        i_barrier = threading.Barrier(2, timeout=2.0)
        i_calls = []
        i_calls_lock = threading.Lock()

        class _CustomWbaField:
            def __init__(self, rank):
                self._gpu_lock = threading.Lock()
                self._psip_cells = None
                self._I_cells = None
                self.ns = 6
                self.srange = np.array([0.0, 1.0, 19.0])
                self.vacuum = True
                self.field_type = ""
                self.field = mock.MagicMock()
                self.field.psip = lambda: None
                self.field.I = lambda: None
                self._rank = rank

            def psip_cells(self):
                if self._rank == 1:
                    return bad_psip
                return np.zeros((6, 4), dtype=np.float64)

            def I_cells(self):
                with i_calls_lock:
                    i_calls.append(self._rank)
                i_barrier.wait()
                return np.zeros((6, 4), dtype=np.float64)

        def warm_custom(rank):
            return poincare_helpers._warm_wba_radial_cells(
                _CustomWbaField(rank),
                comms[rank],
                perturbed=False,
                need_I=True,
                label="GPU WBA setup",
            )

        _, errors = _run_two_threads(self, warm_custom)
        self.assertEqual(sorted(i_calls), [0, 1])
        for rank, err in enumerate(errors):
            self.assertIsInstance(err, RuntimeError, f"rank {rank} got {err!r}")
            self.assertIn("rank 1", str(err))
            self.assertIn("psip_cells", str(err))
            self.assertNotIn("BrokenBarrierError", str(err))

    def _run_interp_wba_warmup_case(self, bri, case):
        comms = _two_thread_comm()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            eqs = [
                bmf.InterpolatedBoozerField(
                    bri,
                    3,
                    ns_interp=4,
                    ntheta_interp=4,
                    nzeta_interp=4,
                    initialize=["modB", "modB_derivs", "G", "iota"],
                )
                for _ in range(2)
            ]
        cfields = [
            CatapultBoozerField(eq, 4, 4, 4, precision="double", mode="gc_vac")
            for eq in eqs
        ]
        psip_eval_state = []
        if case == "cached_nan_psip":
            cfields[0]._psip_cells = np.zeros((4, 4), dtype=np.float64)
            cfields[1]._psip_cells = np.full((4, 4), np.nan, dtype=np.float64)
        else:
            orig_psip_r1 = eqs[1].psip

            def nan_psip_r1(orig=orig_psip_r1):
                psip_eval_state.append(
                    (bool(eqs[1].status_psip), bool(eqs[1].status_I))
                )
                vals = np.array(orig(), copy=True)
                vals[0, 0] = np.nan
                return vals

            eqs[1].psip = nan_psip_r1

        barriers = {
            "psip": threading.Barrier(2, timeout=2.0),
            "I": threading.Barrier(2, timeout=2.0),
        }
        built = []
        built_lock = threading.Lock()
        for rank_idx, eq in enumerate(eqs):
            orig_build = eq.build_detached_interpolant

            def make_spy(r_idx, fn):
                def spy(qty):
                    if qty in barriers:
                        barriers[qty].wait()
                    with built_lock:
                        built.append((r_idx, qty))
                    return fn(qty)

                return spy

            eq.build_detached_interpolant = make_spy(rank_idx, orig_build)

        def warm_interp(rank):
            return poincare_helpers._warm_wba_radial_cells(
                cfields[rank],
                comms[rank],
                perturbed=False,
                need_I=True,
                label="GPU WBA setup",
            )

        with mock.patch.object(
            bmf.InterpolatedBoozerField,
            "has_mpi_comm",
            lambda self: self in eqs,
            create=True,
        ):
            _, errors = _run_two_threads(self, warm_interp)

        self.assertIn((0, "I"), built)
        self.assertIn((1, "I"), built)
        self.assertTrue(all(eq.status_I for eq in eqs))
        if case == "cached_nan_psip":
            self.assertFalse(any(eq.status_psip for eq in eqs))
            self.assertNotIn("psip", [qty for _, qty in built])
        else:
            self.assertIn((0, "psip"), built)
            self.assertIn((1, "psip"), built)
            self.assertTrue(all(eq.status_psip for eq in eqs))
            self.assertEqual(psip_eval_state, [(True, True)])
            last_psip = max(i for i, (_, qty) in enumerate(built) if qty == "psip")
            first_I = min(i for i, (_, qty) in enumerate(built) if qty == "I")
            self.assertLess(last_psip, first_I)
        for rank, err in enumerate(errors):
            self.assertIsInstance(err, RuntimeError, f"rank {rank} got {err!r}")
            self.assertIn("rank 1", str(err))
            self.assertIn("psip", str(err))
            self.assertNotIn("BrokenBarrierError", str(err))

    def test_mpi_wba_warmup_fetches_I_before_validating_psip(self):
        """A rank-1 psip_cells failure never strands rank 0 inside cold I_cells()."""
        # 1. Custom field whose I_cells() performs a collective barrier while
        # rank 1's psip_cells() returns invalid data (NaN or wrong shape).
        for bad_label, bad_psip in (
            ("nan", np.full((6, 4), np.nan, dtype=np.float64)),
            ("shape", np.zeros((5, 4), dtype=np.float64)),
        ):
            with self.subTest(case=f"custom_{bad_label}"):
                self._run_custom_wba_warmup_case(bad_psip)

        # 2. Real vacuum-mode CatapultBoozerField over a non-vac cold MPI
        # InterpolatedBoozerField: both cached-NaN psip_cells on rank 1 and
        # rank-1 psip() evaluation NaN during boozer_1d_radial_cells must let
        # both ranks complete the collective status_I build without stranding.
        bri = bmf.BoozerRadialInterpolant(QA_FILE, 3)
        for case in ("cached_nan_psip", "eval_nan_psip"):
            with self.subTest(case=case):
                self._run_interp_wba_warmup_case(bri, case)


if HAS_HYPOTHESIS:

    @unittest.skipUnless(HAS_CUDA, "CUDA tracing support is not available")
    class TestGpuSymplecticHypothesis(_GpuSymplecticTestCase):
        @settings(max_examples=60, deadline=None)
        @given(case=st.sampled_from(_HYPOTHESIS_CASES))
        def test_degenerate_values_agree_across_bindings(self, case):
            name, value, valid = case
            _, eq, cfield = _field_pair(FILE, "vac")
            self.set_gpu()
            stz = np.empty((0, 3), dtype=np.float64)
            vpar = np.empty(0, dtype=np.float64)
            python_kwargs = {
                "tmax": 0.0,
                "dt": 1e-7,
                "roottol": 1e-13,
                "dt_save": 1e-6,
                "forget_exact_path": True,
                "vram_budget_bytes": 1,
            }
            dispatcher_kwargs = {
                "tmax": 0.0,
                "mass": MASS,
                "charge": CHARGE,
                "Ekin": EKIN,
                "ODE_solver": "symplectic",
                "dt": 1e-7,
                "roottol": 1e-13,
                "dt_save": 1e-6,
                "forget_exact_path": True,
                "mode": "gc_vac",
            }
            native_overrides = {}
            native_stz = stz
            native_vpar = vpar
            native_n = 0
            native_tmax = np.empty(0, dtype=np.float64)
            python_stz = stz
            python_vpar = vpar
            if name == "tmax":
                python_kwargs["tmax"] = value
                dispatcher_kwargs["tmax"] = value
                if isinstance(
                    value, (int, float, np.integer, np.floating)
                ) and not isinstance(value, (bool, np.bool_)):
                    native_stz = np.array([[0.4, 0.2, 0.0]])
                    native_vpar = np.array([0.6 * V0])
                    native_n = 1
                    native_tmax = np.array([value], dtype=np.float64)
                else:
                    # Pass uncoerced hostile value directly to native bindings.
                    native_tmax = value
            elif name == "vtang":
                # vtang is the positional parallel-speed array, so every entry
                # point needs one particle to exercise the |vtang| <= vtotal
                # gate (an empty batch has no element to reject).
                python_stz = np.array([[0.4, 0.2, 0.0]])
                python_vpar = np.array([value], dtype=np.float64)
                native_stz = python_stz
                native_vpar = python_vpar
                native_n = 1
                native_tmax = np.array([0.0], dtype=np.float64)
                python_kwargs["tmax"] = 0.0
                dispatcher_kwargs["tmax"] = 0.0
            else:
                native_overrides[name] = value
                if name in (
                    "dt",
                    "roottol",
                    "dt_save",
                    "s_min",
                    "s_max",
                    "max_hits",
                    "predictor_step",
                    "forget_exact_path",
                    "phases_stop",
                    "vpars_stop",
                    "stop_on_max_hits",
                ):
                    python_kwargs[name] = value
                if name in (
                    "dt",
                    "roottol",
                    "dt_save",
                    "predictor_step",
                    "forget_exact_path",
                    "phases_stop",
                    "vpars_stop",
                ):
                    dispatcher_kwargs[name] = value
            python_applies = name != "max_save_pts"
            # Dispatcher treats predictor_step=None as default True by design.
            dispatcher_applies = (
                name
                in (
                    "dt",
                    "roottol",
                    "dt_save",
                    "tmax",
                    "vtang",
                    "predictor_step",
                    "forget_exact_path",
                    "phases_stop",
                    "vpars_stop",
                )
                and not (name == "predictor_step" and value is None)
            )
            outcomes = {}
            if dispatcher_applies:
                try:
                    trace_particles_boozer(
                        eq, python_stz, python_vpar, **dispatcher_kwargs
                    )
                except (TypeError, ValueError, NotImplementedError):
                    outcomes["dispatcher"] = False
                else:
                    outcomes["dispatcher"] = True
            if python_applies:
                try:
                    _call_direct(
                        cfield, python_stz, python_vpar, **python_kwargs
                    )
                except (TypeError, ValueError, NotImplementedError):
                    outcomes["direct"] = False
                else:
                    outcomes["direct"] = True
            for table in (False, True):
                key = "native_table" if table else "native_raw"
                try:
                    _call_native(
                        cfield,
                        native_stz,
                        native_vpar,
                        table=table,
                        nparticles=native_n,
                        tmax=native_tmax,
                        **native_overrides,
                    )
                except (TypeError, ValueError, NotImplementedError):
                    outcomes[key] = False
                else:
                    outcomes[key] = True
            self.assertEqual(
                len(set(outcomes.values())),
                1,
                f"inconsistent acceptance for {name}={value!r}: {outcomes}",
            )
            self.assertEqual(
                next(iter(outcomes.values())),
                valid,
                f"{name}={value!r} accepted={outcomes}, expected {valid}",
            )

else:  # pragma: no cover - hypothesis is a test dependency

    @unittest.skip("hypothesis is not installed")
    class TestGpuSymplecticHypothesis(unittest.TestCase):
        def test_hypothesis_not_installed(self):
            pass


if __name__ == "__main__":
    unittest.main()
