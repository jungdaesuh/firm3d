"""GPU WBA chaos-detection parity, batching, and fail-closed tests."""

import functools
import math
import os
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
from scipy import optimize

import firm3d
import firm3dpp
from firm3d._core import device
from firm3d._core.device import get_catapult_boozer_field, get_gpu_backend
from firm3d.catapult import field as catapult_field
from firm3d.catapult import tracing as catapult_tracing
from firm3d.catapult.field import CatapultBoozerField, CatapultPerturbedBoozerField
from firm3d.catapult.tracing import (
    trace_wba_boozer_gpu,
    trace_wba_boozer_perturbed_gpu,
)
from firm3d.catapult.utils import field_eval_lock, warm_mpi_collective_quantities
from firm3d.field import boozermagneticfield as bmf
from firm3d.field.collisions import ThermalBackground
from firm3d.field.tracing import (
    trace_particles_boozer,
    trace_particles_boozer_perturbed,
)
from firm3d.trajectory_helpers import phase_space as phase_space_module
from firm3d.trajectory_helpers import poincare as poincare_module
from firm3d.trajectory_helpers._utils import (
    chi_eta_to_theta_zeta,
    compute_peta,
    compute_reference_Eprime,
    return_DA,
)
from firm3d.trajectory_helpers.phase_space import (
    MapEquilibrium,
    MapPhaseSpace,
    _allgather_array_chunked,
    _allgather_ragged_float64,
)
from firm3d.trajectory_helpers.poincare import (
    PassingPerturbedPoincare,
    PassingPoincare,
    TrappedPoincare,
    _warm_wba_radial_cells,
)
from firm3d.util import constants as const

try:
    from hypothesis import given, settings, strategies as st
    from hypothesis.stateful import (
        RuleBasedStateMachine,
        invariant,
        rule,
        run_state_machine_as_test,
    )

    HAS_HYPOTHESIS = True
except ImportError:  # pragma: no cover - only minimal CI environments
    given = settings = None
    st = None
    RuleBasedStateMachine = object
    invariant = rule = None
    run_state_machine_as_test = None
    HAS_HYPOTHESIS = False

WBA_BINDINGS = (
    "boozer_wba_gpu_tracing",
    "boozer_wba_gpu_tracing_with_table",
    "boozer_saw_wba_gpu_tracing",
    "boozer_saw_wba_gpu_tracing_with_table",
    "boozer_saw_nok_wba_gpu_tracing",
    "boozer_saw_nok_wba_gpu_tracing_with_table",
)
HAS_WBA = all(hasattr(firm3dpp, name) for name in WBA_BINDINGS)
HAS_CUDA = hasattr(firm3dpp, "boozer_gpu_tracing")
_LEGACY_GPU_INTERPOLATION = getattr(
    firm3dpp, "test_gpu_interpolation_double", None
)
if _LEGACY_GPU_INTERPOLATION is None:
    _LEGACY_GPU_INTERPOLATION = getattr(firm3dpp, "test_gpu_interpolation", None)
FILE = "examples/inputs/boozmn_aten_rescaled_low_res.nc"
AE = "./examples/tracing_with_AE/ae.npy"
RES = 12
MASS = const.ALPHA_PARTICLE_MASS
CHARGE = const.ALPHA_PARTICLE_CHARGE
EKIN = const.FUSION_ALPHA_PARTICLE_ENERGY
V0 = np.sqrt(2.0 * EKIN / MASS)
ZERO = ThermalBackground(
    lambda s: 0.0, lambda s: 1e3, 2 * const.PROTON_MASS, const.ELEMENTARY_CHARGE
)


@functools.cache
def equilibrium(kind):
    if kind == "full":
        bri = bmf.BoozerRadialInterpolant(FILE, 3, enforce_vacuum=False, no_K=False)
    else:
        vac = kind == "vac"
        bri = bmf.BoozerRadialInterpolant(FILE, 3, enforce_vacuum=vac, no_K=not vac)
    return bmf.InterpolatedBoozerField(
        bri, 3, ns_interp=RES, ntheta_interp=RES, nzeta_interp=RES
    )


def build_saw(kind, amp):
    eq = equilibrium(kind)
    return bmf.ShearAlfvenWavesSuperposition.from_ae3d(
        bmf.AE3DEigenvector.load_from_numpy(filename=AE), eq, amp, 1.7
    )


def assert_list_allclose(tc, got, expected, *, atol, rtol=0.0):
    tc.assertEqual(len(got), len(expected))
    for g, e in zip(got, expected):
        tc.assertEqual(len(g), len(e))
        np.testing.assert_allclose(
            np.asarray(g, dtype=np.float64),
            np.asarray(e, dtype=np.float64),
            rtol=rtol,
            atol=atol,
            equal_nan=True,
        )


def _launch_native_wba(
    cfield,
    *,
    table=None,
    nparticles,
    stz_init,
    vtang,
    tmax,
    dt_save=1e-6,
    max_samples=16,
    helicity_M=1,
    helicity_N=0,
    helicity_Mp=0,
    helicity_Np=-1,
    eval_mode=0,
    eval_indices=(-1,),
    hits_per_map=1,
    seg_tmax=0.0,
    max_hits=0,
    phases=(),
    n_zetas=(),
    m_thetas=(),
    omegas=(),
    vpars=(),
    phases_stop=False,
    vpars_stop=False,
    s_min=0.0,
    s_max=1.0,
    q=CHARGE,
    psi0=None,
    tol=1e-8,
    dt_in=None,
    quad_pts=None,
):
    """Call the raw or cached equilibrium WBA binding with explicit buffers."""
    entry = (
        firm3dpp.boozer_wba_gpu_tracing_with_table
        if table is not None
        else firm3dpp.boozer_wba_gpu_tracing
    )
    first_arg = table if table is not None else quad_pts
    if first_arg is None:
        first_arg = cfield.quad_info
    return entry(
        first_arg,
        srange=cfield.srange,
        trange=cfield.trange,
        zrange=cfield.zrange,
        psip_cells=cfield.psip_cells(),
        I_cells=cfield.I_cells(),
        stz_init=np.asarray(stz_init, dtype=np.float64),
        m=MASS,
        q=q,
        vtotal=V0,
        vtang=np.asarray(vtang, dtype=np.float64),
        tmax=np.asarray(tmax, dtype=np.float64),
        tol=tol,
        dt_in=np.full(nparticles, -1.0, dtype=np.float64) if dt_in is None else dt_in,
        mu_in=np.full(nparticles, -1.0, dtype=np.float64),
        psi0=cfield.psi0 if psi0 is None else psi0,
        nparticles=nparticles,
        phases=list(phases),
        n_zetas=list(n_zetas),
        m_thetas=list(m_thetas),
        omegas=list(omegas),
        vpars=list(vpars),
        max_hits=max_hits,
        s_min=s_min,
        s_max=s_max,
        phases_stop=phases_stop,
        vpars_stop=vpars_stop,
        vacuum=cfield.vacuum,
        dt_save=dt_save,
        max_samples=max_samples,
        helicity_M=helicity_M,
        helicity_N=helicity_N,
        helicity_Mp=helicity_Mp,
        helicity_Np=helicity_Np,
        eval_mode=eval_mode,
        eval_indices=list(eval_indices),
        hits_per_map=hits_per_map,
        seg_tmax=seg_tmax,
        record_energy=False,
    )


def _analytic_equilibrium(*, iota0=0.4, iota1=0.05):
    return bmf.BoozerAnalytic(
        etabar=0.0,
        B0=5.0,
        N=0,
        G0=1.0,
        psi0=0.5,
        iota0=iota0,
        iota1=iota1,
        K1=0.0,
        m=np.array([1]),
        n=np.array([0]),
        B0z=np.array([0.4]),
    )


def _assert_empty_wba_contract(test, launch):
    mode_one = {
        "eval_mode": 1,
        "eval_indices": [0],
        "hits_per_map": 1,
        "seg_tmax": 1e-4,
    }
    boundary = {
        "helicity_M": 2**53,
        "helicity_N": 2**53 - 1,
        "helicity_Mp": 1,
        "helicity_Np": 1,
    }
    phases = {"phases": [0.1], "n_zetas": [1.0], "m_thetas": [0.0], "omegas": [0.0]}
    for valid in ({}, mode_one, boundary, phases):
        result = launch(**valid)
        test.assertEqual(result[0].shape, (0, 7))
        test.assertEqual(result[5].shape, (0, 1))
    cases = (
        ("eval_mode", {**mode_one, "eval_mode": True}),
        ("hits_per_map", {"hits_per_map": True}),
        ("max_hits", {"max_hits": True}),
        ("helicity_M", {"helicity_M": True}),
        ("eval_indices", {"eval_indices": [True]}),
        ("hits_per_map", {"hits_per_map": 0}),
        ("seg_tmax", {"seg_tmax": np.nan}),
        (r"\b(q|charge)\b", {"q": 0.0}),
        ("psi0", {"psi0": 0.0}),
        ("phases.*finite", {**phases, "phases": [np.nan]}),
        ("matching lengths", {**phases, "phases": []}),
        (
            r"helicit.*2\*\*53",
            {**boundary, "helicity_M": 2**53 + 1, "helicity_N": 2**53},
        ),
    )
    for message, overrides in cases:
        with (
            test.subTest(invalid=overrides),
            test.assertRaisesRegex(ValueError, message),
        ):
            launch(**overrides)


def _psip_values_from_cells(cells):
    """Reconstruct the radial node values from sliding (ns, 4) spline cells."""
    cells = np.asarray(cells, dtype=np.float64)
    return np.concatenate(([cells[0, 0]], cells[:, 1:].reshape(-1)))


def _tabulated_iota(cfield):
    """Recover the tabulated iota(s) node values from a CATAPULT table."""
    ns, ntheta, nzeta = cfield.ns, cfield.ntheta, cfield.nzeta
    nrows, ncols, _ = cfield.quad_info.shape
    self_consistent = nrows == ns * ntheta * nzeta and ncols == cfield._expected_ncols()
    if not self_consistent:
        raise AssertionError("unexpected CATAPULT table layout")
    grid = np.empty((3 * ns + 1, 3 * ntheta + 1, 3 * nzeta + 1, ncols))
    for i in range(ns):
        for j in range(ntheta):
            for k in range(nzeta):
                cell = cfield.quad_info[(i * ntheta + j) * nzeta + k]
                for a in range(4):
                    for b in range(4):
                        for c in range(4):
                            grid[3 * i + a, 3 * j + b, 3 * k + c] = cell[
                                :, 16 * a + 4 * b + c
                            ]
    iota_col = 5 if cfield._expected_ncols() == 6 else 10
    return grid[:, 0, 0, iota_col]


def _check_table_generation_consistent(cfield, snapshot):
    """Assert psip_cells and the tabulated iota come from one generation."""
    if cfield.psip_cells().tobytes() != snapshot.tobytes():
        raise AssertionError("post-construction psip_cells mutated")
    iota = _tabulated_iota(cfield)
    s_nodes = np.linspace(0.0, 1.0, len(iota))
    iota0 = float(iota[0])
    iota1 = float(iota[-1] - iota[0])
    expected = cfield.psi0 * (s_nodes * iota0 + 0.5 * s_nodes**2 * iota1)
    np.testing.assert_allclose(
        _psip_values_from_cells(cfield.psip_cells()),
        expected,
        rtol=1e-12,
        atol=1e-12,
    )


def _assert_table_generation_consistent(tc, cfield, snapshot):
    _check_table_generation_consistent(cfield, snapshot)
    tc.assertEqual(cfield.psip_cells().tobytes(), snapshot.tobytes())


@unittest.skipUnless(HAS_CUDA, "CUDA tracing support not available")
class GpuWbaTestCase(unittest.TestCase):
    def test_all_wba_bindings_registered_on_cuda_build(self):
        missing = [name for name in WBA_BINDINGS if not hasattr(firm3dpp, name)]
        self.assertEqual(
            missing,
            [],
            "CUDA build is missing WBA bindings: " + ", ".join(missing),
        )
        self.assertTrue(
            hasattr(firm3dpp, "cuda_mem_get_info"),
            "CUDA build is missing cuda_mem_get_info",
        )

    def setUp(self):
        rng_state = np.random.get_state()
        self.addCleanup(np.random.set_state, rng_state)
        firm3d.set_device("cpu")
        firm3d.clear_gpu_field_cache()
        self.addCleanup(firm3d.set_device, "cpu")
        self.addCleanup(firm3d.clear_gpu_field_cache)

    def set_gpu(self, precision="double"):
        firm3d.set_device("gpu", precision=precision, resolution=RES)


class _BarrierComm:
    """Two-rank communicator over named threads; a missing call trips the timeout."""

    def __init__(self, size):
        self.size = size
        self._barrier = threading.Barrier(size, timeout=10)
        self._slots = {}
        self._calls = [0] * size
        self._lock = threading.Lock()

    @property
    def rank(self):
        return int(threading.current_thread().name)

    def allgather(self, value):
        with self._lock:
            index = self._calls[self.rank]
            self._calls[self.rank] += 1
            self._slots[(index, self.rank)] = value
        self._barrier.wait()
        with self._lock:
            values = [self._slots[(index, r)] for r in range(self.size)]
        self._barrier.wait()
        return values


class _ChunkGatherComm:
    """Replay each numeric gather from preconfigured per-rank arrays."""

    def __init__(self, *gathers, rank=0):
        self._gathers = iter(gathers)
        self.size = len(gathers[0])
        self.rank = rank
        self.max_chunk_bytes_seen = 0

    def allgather(self, value):
        if len(value) == 2:  # _mpi_checked status exchange
            return [value] * self.size
        local_n, trailing_shape, dtype_str, max_chunk_bytes = value
        self.payloads = next(self._gathers)
        self._flat = [payload.ravel() for payload in self.payloads]
        self._positions = [0] * self.size
        metadata = [
            (len(payload), payload.shape[1:], payload.dtype.str, max_chunk_bytes)
            for payload in self.payloads
        ]
        if metadata[self.rank] != (local_n, trailing_shape, dtype_str, max_chunk_bytes):
            raise AssertionError("local gather metadata does not match its payload")
        return metadata

    def Allgatherv(self, send, receive):
        recv, counts, displs, _ = receive
        self.max_chunk_bytes_seen = max(self.max_chunk_bytes_seen, recv.nbytes)
        if send.ndim != 1 or recv.ndim != 1 or sum(counts) != recv.size:
            raise AssertionError("expected flat MPI buffers and element counts")
        for rank, (count, offset) in enumerate(zip(counts, displs)):
            start = self._positions[rank]
            end = start + count
            chunk = self._flat[rank][start:end]
            if rank == self.rank:
                np.testing.assert_array_equal(send, chunk)
            recv[offset : offset + count] = chunk
            self._positions[rank] = end


def _run_ranks(test, comm, run_rank):
    """Run each fake rank to completion and return its exception, if any."""
    errors = [None] * comm.size

    def capture(rank):
        try:
            run_rank(rank)
        except Exception as exc:
            errors[rank] = exc

    threads = [
        threading.Thread(target=capture, args=(rank,), name=str(rank), daemon=True)
        for rank in range(comm.size)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(15)
        test.assertFalse(thread.is_alive(), f"rank {thread.name} did not finish")
    return errors


class TestWbaHostRegressions(unittest.TestCase):
    def test_two_concurrent_cold_builders_no_crash_and_single_build(self):
        ba = _analytic_equilibrium()
        eq = bmf.InterpolatedBoozerField(
            ba, 3, ns_interp=4, ntheta_interp=4, nzeta_interp=4, initialize=["iota"]
        )
        first_in_callback = threading.Event()
        second_in_warmup = threading.Event()
        second_in_callback = threading.Event()
        release = threading.Event()
        callback_threads = []
        tables = []
        errors = []
        original = ba._modB_impl

        def paused_modB(out):
            name = threading.current_thread().name
            callback_threads.append(name)
            if name == "first":
                first_in_callback.set()
                if not release.wait(10):
                    raise TimeoutError("first native modB callback was never released")
            else:
                second_in_callback.set()
            original(out)

        def has_mpi_comm():
            if threading.current_thread().name == "second":
                second_in_warmup.set()
            return True

        def build():
            try:
                warm_mpi_collective_quantities(eq, ("status_modB",))
                tables.append(CatapultBoozerField(eq, 4, 4, 4, precision="double"))
            except Exception as exc:
                errors.append(exc)

        first = threading.Thread(target=build, name="first", daemon=True)
        second = threading.Thread(target=build, name="second", daemon=True)
        self.assertFalse(eq.status_modB)
        with (
            mock.patch.object(ba, "_modB_impl", side_effect=paused_modB),
            mock.patch.object(eq, "has_mpi_comm", side_effect=has_mpi_comm),
        ):
            first.start()
            try:
                self.assertTrue(
                    first_in_callback.wait(5), "native modB callback did not run"
                )
                second.start()
                self.assertTrue(
                    second_in_warmup.wait(5), "second builder did not enter warm-up"
                )
                self.assertFalse(
                    second_in_callback.wait(0.5), "two cold modB builds overlapped"
                )
            finally:
                release.set()
                first.join(10)
                if second.ident is not None:
                    second.join(10)

        self.assertFalse(first.is_alive())
        self.assertFalse(second.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(callback_threads, ["first"])
        self.assertTrue(eq.status_modB)
        self.assertEqual(len(tables), 2)
        for table in tables:
            self.assertTrue(np.isfinite(table.quad_info).all())
            self.assertGreater(np.ptp(table.quad_info[:, 0, :]), 0.1)
            _assert_table_generation_consistent(self, table, table.psip_cells().copy())
        np.testing.assert_array_equal(tables[0].quad_info, tables[1].quad_info)
        np.testing.assert_array_equal(tables[0].psip_cells(), tables[1].psip_cells())

    def test_cold_builder_allows_concurrent_warm_reader(self):
        ba = _analytic_equilibrium()
        eq = bmf.InterpolatedBoozerField(
            ba,
            3,
            ns_interp=4,
            ntheta_interp=4,
            nzeta_interp=4,
            initialize=["iota"],
        )
        source_points = np.array([[0.4, 0.5, 0.6]])
        ba.set_points(source_points)
        reader_points = np.array([[0.25, 0.3, 0.0], [0.8, 1.7, 0.2]])
        eq.set_points(np.array([[0.5, 0.0, 0.0]]))
        expected_iota = 0.4 + 0.05 * reader_points[:, 0]
        build_entered = threading.Event()
        release = threading.Event()
        reader_done = threading.Event()
        reads = []
        errors = []
        original = ba._modB_impl

        def paused_modB(out):
            build_entered.set()
            if not release.wait(10):
                raise TimeoutError("detached modB build was never released")
            original(out)

        def warm():
            try:
                warm_mpi_collective_quantities(eq, ("status_modB",))
            except Exception as exc:
                errors.append(exc)

        def read_iota():
            try:
                with field_eval_lock(eq):
                    eq.set_points(reader_points)
                    reads.append(eq.iota()[:, 0].copy())
            except Exception as exc:
                errors.append(exc)
            finally:
                reader_done.set()

        builder = threading.Thread(target=warm, daemon=True)
        reader = threading.Thread(target=read_iota, daemon=True)
        self.assertTrue(eq.status_iota)
        self.assertFalse(eq.status_modB)
        with (
            mock.patch.object(eq, "has_mpi_comm", return_value=True),
            mock.patch.object(
                eq, "build_detached_interpolant", wraps=eq.build_detached_interpolant
            ) as detached,
            mock.patch.object(ba, "_modB_impl", side_effect=paused_modB),
        ):
            builder.start()
            try:
                self.assertTrue(
                    build_entered.wait(5), "detached modB build did not start"
                )
                reader.start()
                self.assertTrue(
                    reader_done.wait(5), "warm reader blocked behind cold build"
                )
                self.assertFalse(eq.status_modB)
                self.assertEqual(errors, [])
                self.assertEqual(len(reads), 1)
                np.testing.assert_allclose(reads[0], expected_iota, atol=1e-12, rtol=0)
            finally:
                release.set()
                builder.join(10)
                if reader.ident is not None:
                    reader.join(10)

        self.assertFalse(builder.is_alive())
        self.assertFalse(reader.is_alive())
        self.assertEqual(errors, [])
        self.assertTrue(eq.status_modB)
        detached.assert_called_once_with("modB")
        np.testing.assert_array_equal(ba.get_points(), source_points)
        np.testing.assert_array_equal(eq.get_points(), reader_points)
        np.testing.assert_allclose(eq.iota()[:, 0], expected_iota, atol=1e-12, rtol=0)
        np.testing.assert_allclose(
            eq.modB()[:, 0], 5.0 + 0.4 * np.cos(reader_points[:, 1]), atol=5e-4, rtol=0
        )

    def test_concurrent_set_points_during_cold_mpi_table_build(self):
        ba = _analytic_equilibrium()
        eq = bmf.InterpolatedBoozerField(
            ba,
            3,
            ns_interp=6,
            ntheta_interp=6,
            nzeta_interp=6,
            initialize=["iota"],
        )
        constant_pts = np.array([[0.5, 0.0, 0.0]], dtype=np.float64)
        original_modB = eq.modB
        trigger = threading.Event()
        second_done = threading.Event()
        errors = []

        def hooked_modB():
            if not trigger.is_set():
                trigger.set()
                # In the unlocked path the second thread replaces the grid
                # before the first quantity read resumes. In the locked path
                # this wait simply times out and the second thread runs after
                # boozer_interpolant() has finished.
                second_done.wait(0.5)
            return original_modB()

        eq.modB = hooked_modB

        def set_constant_points():
            if not trigger.wait(5.0):
                errors.append("table build never reached modB()")
                return
            try:
                with field_eval_lock(eq):
                    eq.set_points(constant_pts)
            except Exception as exc:  # pragma: no cover - diagnostic path
                errors.append(exc)
            finally:
                second_done.set()

        worker = threading.Thread(target=set_constant_points, name="setter")
        with mock.patch.object(
            type(eq), "has_mpi_comm", lambda self: True, create=True
        ):
            worker.start()
            try:
                cfield = CatapultBoozerField(eq, 8, 8, 8, precision="double")
            finally:
                worker.join(10)
        self.assertFalse(worker.is_alive())
        self.assertEqual(errors, [])
        modB = np.asarray(cfield.quad_info[:, 0, :], dtype=np.float64)
        spread = float(np.ptp(modB))
        self.assertGreater(
            spread,
            1e-3 * float(np.max(np.abs(modB))),
            "concurrent set_points corrupted the cold CATAPULT modB table",
        )

    def test_map_constructor_helicity_error_reaches_both_ranks(self):
        for constructor in (MapEquilibrium, MapPhaseSpace):
            with self.subTest(constructor=constructor.__name__):
                comm = _BarrierComm(2)

                def run_rank(rank, constructor=constructor, comm=comm):
                    field = _analytic_equilibrium()
                    extras = (
                        (field,)
                        if constructor is MapEquilibrium
                        else (SimpleNamespace(B0=field), 1, 1, 1.36e5)
                    )
                    M, N, Mp, Np = (1, 0, 1, 0) if rank == 0 else (1, 0, 0, -1)
                    constructor(
                        *extras,
                        MASS,
                        CHARGE,
                        EKIN,
                        helicity_M=M,
                        helicity_N=N,
                        helicity_Mp=Mp,
                        helicity_Np=Np,
                        comm=comm,
                        savedata=False,
                    )

                with mock.patch.object(phase_space_module, "min_volumemodB") as minimum:
                    errors = _run_ranks(self, comm, run_rank)
                minimum.assert_not_called()
                for error in errors:
                    self.assertIsInstance(error, RuntimeError)
                    self.assertRegex(str(error), r"rank 0 .*Jacobian")
                self.assertEqual(str(errors[0]), str(errors[1]))

    def test_passing_map_rejects_mismatched_mpi_participation(self):
        comm = _BarrierComm(2)

        def run_rank(rank):
            eq = bmf.InterpolatedBoozerField(
                _analytic_equilibrium(),
                3,
                ns_interp=4,
                ntheta_interp=4,
                nzeta_interp=4,
                initialize=["iota"],
            )
            eq.has_mpi_comm = lambda: rank == 0
            passing = PassingPoincare.__new__(PassingPoincare)
            passing.field = eq
            passing.comm = comm
            passing.Ekin = EKIN
            passing.mass = MASS
            passing.sign_vpar = 1
            passing.lam = 0.05
            passing.initialize_passing_map([0.5], [0.2])

        with mock.patch.object(poincare_module, "parallel_loop_bounds") as shard:
            errors = _run_ranks(self, comm, run_rank)
        shard.assert_not_called()
        for error in errors:
            self.assertIsInstance(error, RuntimeError)
            self.assertIn(
                "mismatched InterpolatedBoozerField MPI participation", str(error)
            )
        self.assertEqual(str(errors[0]), str(errors[1]))

    def test_invalid_helicity_symmetric_before_radial_warm(self):
        warm_calls = []

        def forbidden_warm(*args, **kwargs):
            warm_calls.append((args, kwargs))
            raise AssertionError("reached _warm_wba_radial_cells")

        errors = [None, None]
        comm = _BarrierComm(2)

        def run_rank(rank):
            m_eq = MapEquilibrium.__new__(MapEquilibrium)
            m_eq.B0 = object()
            m_eq.comm = comm
            m_eq.verbose = False
            m_eq.savedata = False
            m_eq.solver_options = {}
            m_eq.tol = 1e-9
            m_eq.mass = MASS
            m_eq.charge = CHARGE
            m_eq.Ekin = EKIN
            m_eq.helicity_N = "bad" if rank == 1 else 0
            m_eq.helicity_M = 1
            m_eq.helicity_Mp = 0
            m_eq.helicity_Np = -1
            m_eq.tmax = 1e-4
            m_eq.min_timestep = 1e-6
            m_eq.WBA_transit_indicies = [0]
            m_eq.s = [0.5]
            m_eq.thetas = [0.2]
            m_eq.zetas = [0.0]
            m_eq.vpar = [0.5 * V0]
            m_eq.mu = [0.1 * EKIN]
            try:
                m_eq.trace_particles(load_files=False)
            except Exception as exc:
                errors[rank] = exc

        with (
            mock.patch.object(phase_space_module, "is_gpu", return_value=True),
            mock.patch.object(
                phase_space_module, "require_cuda_available", return_value=None
            ),
            mock.patch.object(
                phase_space_module,
                "device_config",
                return_value={"precision": "double"},
            ),
            mock.patch.object(
                phase_space_module,
                "get_catapult_boozer_field",
                return_value=SimpleNamespace(dtype=np.float64),
            ),
            mock.patch.object(
                phase_space_module,
                "_warm_wba_radial_cells",
                side_effect=forbidden_warm,
            ),
        ):
            threads = [
                threading.Thread(target=run_rank, args=(rank,), name=str(rank))
                for rank in range(2)
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(15)
        self.assertTrue(all(not thread.is_alive() for thread in threads))
        self.assertEqual(warm_calls, [])
        for error in errors:
            self.assertIsInstance(error, RuntimeError)
            self.assertIn("helicity", str(error).lower())

    def test_mixed_generation_mutable_interpolated_field_rejected(self):
        ba = _analytic_equilibrium(iota0=0.4)
        interp = bmf.InterpolatedBoozerField(
            ba, 3, ns_interp=4, ntheta_interp=4, nzeta_interp=4,
            initialize=["iota"],
        )
        ba.set_iota0(0.85)
        with self.assertRaisesRegex(ValueError, "mutable source"):
            CatapultBoozerField(interp, 2, 2, 2, precision="double")

        ba_direct = _analytic_equilibrium(iota0=0.4)
        interp_direct = bmf.InterpolatedBoozerField(
            ba_direct, 3, ns_interp=4, ntheta_interp=4, nzeta_interp=4,
            initialize=["iota"],
        )
        ba_direct.iota0 = 0.85
        with self.assertRaisesRegex(ValueError, "mutable source"):
            CatapultBoozerField(interp_direct, 2, 2, 2, precision="double")

        ba_warm = _analytic_equilibrium(iota0=0.4)
        interp_warm = bmf.InterpolatedBoozerField(
            ba_warm,
            3,
            ns_interp=4,
            ntheta_interp=4,
            nzeta_interp=4,
            initialize=["modB", "modB_derivs", "G", "iota", "psip"],
        )
        before = CatapultBoozerField(interp_warm, 2, 2, 2, precision="double")
        snapshot = before.psip_cells().copy()
        ba_warm.set_iota0(0.85)
        after = CatapultBoozerField(interp_warm, 2, 2, 2, precision="double")
        _assert_table_generation_consistent(self, after, snapshot)
        np.testing.assert_array_equal(after.quad_info, before.quad_info)

    def test_aba_mutation_rejects_mixed_interpolants(self):
        ba = _analytic_equilibrium(iota0=0.4, iota1=0.0)
        # An empty initialize list selects the constructor's eager defaults.
        eq = bmf.InterpolatedBoozerField(
            ba, 3, ns_interp=4, ntheta_interp=4, nzeta_interp=4, initialize=["G"]
        )
        self.assertFalse(eq.status_iota)
        ba.set_iota0(0.85)
        eq.set_points(np.array([[0.5, 0.0, 0.0]]))
        np.testing.assert_allclose(eq.iota(), [[0.85]], atol=1e-12, rtol=0)
        ba.set_iota0(0.4)
        self.assertTrue(eq.status_iota)
        self.assertFalse(eq.status_psip)
        with self.assertRaisesRegex(ValueError, "mutable source"):
            CatapultBoozerField(eq, 4, 4, 4, precision="double")

    def test_nested_interpolant_rejects_mixed_source_generations(self):
        ba = _analytic_equilibrium(iota0=0.4)
        inner = bmf.InterpolatedBoozerField(
            ba, 3, ns_interp=4, ntheta_interp=4, nzeta_interp=4, initialize=["iota"]
        )
        ba.set_iota0(0.85)
        outer = bmf.InterpolatedBoozerField(
            inner, 3, ns_interp=4, ntheta_interp=4, nzeta_interp=4, initialize=["G"]
        )
        self.assertTrue(inner.status_iota)
        self.assertFalse(inner.status_psip)
        self.assertFalse(outer.status_iota)
        with self.assertRaisesRegex(ValueError, "mutable source"):
            CatapultBoozerField(outer, 4, 4, 4, precision="double")

    def test_cached_table_rechecks_mixed_source_generations(self):
        ba = _analytic_equilibrium(iota0=0.4)
        eq = bmf.InterpolatedBoozerField(
            ba, 3, ns_interp=4, ntheta_interp=4, nzeta_interp=4, initialize=["iota"]
        )
        lookup = functools.partial(
            get_catapult_boozer_field, eq, precision="double", resolution=(4, 4, 4)
        )
        # A field with no flux profile can populate the ordinary orbit cache
        # while the flux interpolant stays cold.
        with mock.patch.object(ba, "_psip_impl", side_effect=NotImplementedError):
            table = lookup()
            self.assertIs(lookup(), table)
        self.assertTrue(eq.status_modB)
        self.assertFalse(eq.status_psip)

        ba.set_iota0(0.85)
        with self.assertRaisesRegex(ValueError, "mutable source"):
            CatapultBoozerField(eq, 4, 4, 4, precision="double")
        with self.assertRaisesRegex(ValueError, "mutable source"):
            lookup()

    def test_unchanged_mutable_interpolant_allows_cpu_then_gpu_perturbed(self):
        ba = _analytic_equilibrium(iota0=0.4)
        eq = bmf.InterpolatedBoozerField(
            ba,
            3,
            ns_interp=4,
            ntheta_interp=4,
            nzeta_interp=4,
            initialize=["modB", "G", "iota"],
        )
        # Simulate native C++ perturbed evaluation warming diotads/I/dGds/dIds
        # directly through *_ref(), bypassing Python method wrappers.
        eq.set_points(np.array([[0.5, 0.2, 0.1]], dtype=np.float64))
        super(bmf.InterpolatedBoozerField, eq).diotads()
        super(bmf.InterpolatedBoozerField, eq).I()
        self.assertTrue(eq.status_diotads)
        self.assertNotIn("status_diotads", eq._quantity_generations)

        # Unchanged source must succeed for both equilibrium and perturbed GPU tables,
        # including after real native C++ perturbed evaluation via ShearAlfvenHarmonic.
        cfield = CatapultBoozerField(eq, 4, 4, 4, precision="double")
        self.assertEqual(cfield.quad_info.shape[0], 4 * 4 * 4)
        saw = bmf.ShearAlfvenWavesSuperposition(
            [bmf.ShearAlfvenHarmonic(5e2, 1, 1, 1.36e5, 0.0, eq)]
        )
        saw.set_points(np.array([[0.5, 0.2, 0.1, 0.0]], dtype=np.float64))
        saw.alpha()
        cpfield = CatapultPerturbedBoozerField(saw, 4, 4, 4, precision="double")
        self.assertEqual(cpfield.quad_info.shape[0], 4 * 4 * 4)

        # Mutating the source later must still fail closed on untracked warms.
        eq_mut = bmf.InterpolatedBoozerField(
            ba,
            3,
            ns_interp=4,
            ntheta_interp=4,
            nzeta_interp=4,
            initialize=["modB", "G", "iota"],
        )
        eq_mut.set_points(np.array([[0.5, 0.2, 0.1]], dtype=np.float64))
        super(bmf.InterpolatedBoozerField, eq_mut).diotads()
        ba.set_iota0(0.85)
        with self.assertRaisesRegex(ValueError, "mutable source"):
            CatapultBoozerField(eq_mut, 4, 4, 4, precision="double")

    def test_nested_mpi_source_warmed_symmetrically_before_sharding(self):
        inners = [
            bmf.InterpolatedBoozerField(
                _analytic_equilibrium(),
                3,
                ns_interp=4,
                ntheta_interp=4,
                nzeta_interp=4,
                initialize=["iota"],
            )
            for _ in range(2)
        ]
        outers = [
            bmf.InterpolatedBoozerField(
                inner,
                3,
                ns_interp=4,
                ntheta_interp=4,
                nzeta_interp=4,
                initialize=["iota"],
            )
            for inner in inners
        ]
        comm = _BarrierComm(2)
        built_inner = set()
        lock = threading.Lock()
        for rank_idx, inner in enumerate(inners):
            orig_build = inner.build_detached_interpolant

            def make_spy(r_idx, fn):
                def spy(qty):
                    with lock:
                        built_inner.add((r_idx, qty))
                    return fn(qty)

                return spy

            inner.build_detached_interpolant = make_spy(rank_idx, orig_build)

        errors = [None, None]

        def run_rank(r_idx):
            try:
                p = PassingPoincare.__new__(PassingPoincare)
                p.field = outers[r_idx]
                p.comm = comm
                p.Ekin = EKIN
                p.mass = MASS
                p.charge = CHARGE
                p.sign_vpar = 1
                p.lam = 0.05
                p.solver_options = {}
                p.initialize_passing_map([0.5], [0.2])
            except Exception as exc:
                errors[r_idx] = exc

        with mock.patch.object(
            bmf.InterpolatedBoozerField,
            "has_mpi_comm",
            lambda self: self in inners,
            create=True,
        ):
            threads = [
                threading.Thread(target=run_rank, args=(r,), name=str(r))
                for r in range(2)
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join(15)
        self.assertEqual(errors, [None, None])
        self.assertEqual(built_inner, {(0, "modB"), (1, "modB")})
        self.assertTrue(all(inner.status_modB for inner in inners))

    @unittest.skipUnless(HAS_WBA, "native WBA bindings are not available")
    def test_native_wba_rejects_numpy_bool_and_custom_index(self):
        cfield = CatapultBoozerField(
            _analytic_equilibrium(), 4, 4, 4, precision="double"
        )
        stz = np.empty((0, 3), dtype=np.float64)
        empty = np.empty(0, dtype=np.float64)

        class _CustomIdx:
            def __index__(self):
                return 1

        for kwargs in (
            {"eval_mode": np.bool_(True)},
            {"hits_per_map": np.bool_(True)},
            {"helicity_M": np.bool_(True)},
            {"dt_save": np.bool_(True)},
            {"helicity_M": _CustomIdx()},
            {"eval_mode": _CustomIdx()},
            {"dt_save": np.array(1e-6)},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                _launch_native_wba(
                    cfield,
                    nparticles=0,
                    stz_init=stz,
                    vtang=empty,
                    tmax=empty,
                    **kwargs,
                )

    def test_single_rank_accepts_legacy_field_table_provider(self):
        eq = _analytic_equilibrium()
        table = object()
        calls = []

        def legacy_get_table(field, *, mode=None, precision=None, resolution=None):
            calls.append((field, mode, precision, resolution))
            return table

        backend = SimpleNamespace(get_catapult_boozer_field=legacy_get_table)
        with mock.patch.object(device, "get_gpu_backend", return_value=backend):
            self.assertIs(
                get_catapult_boozer_field(
                    eq,
                    mode="gc_vac",
                    precision="double",
                    resolution=(4, 4, 4),
                    comm=None,
                ),
                table,
            )
        self.assertEqual(calls, [(eq, "gc_vac", "double", (4, 4, 4))])

    def test_orbit_table_accepts_field_without_poloidal_flux(self):
        class OrbitOnlyField(bmf.BoozerMagneticField):
            def _modB_impl(self, out):
                out.fill(5.0)

            def _modB_derivs_impl(self, out):
                out.fill(0.0)

            def _G_impl(self, out):
                out.fill(1.0)

            def _iota_impl(self, out):
                out.fill(0.4)

        custom = OrbitOnlyField(psi0=0.5)
        cfield = CatapultBoozerField(custom, 4, 4, 4, precision="double")
        self.assertEqual(cfield.quad_info.shape, (64, 6, 64))
        expected = np.broadcast_to(
            np.array([5.0, 0.0, 0.0, 0.0, 1.0, 0.4])[None, :, None],
            cfield.quad_info.shape,
        )
        np.testing.assert_array_equal(cfield.quad_info, expected)
        with self.assertRaisesRegex(
            (RuntimeError, NotImplementedError), "not implemented"
        ):
            cfield.psip_cells()

    @unittest.skipUnless(HAS_WBA, "native WBA bindings are not available")
    def test_wba_empty_batch_contract_python_and_raw(self):
        cfield = CatapultBoozerField(
            _analytic_equilibrium(), 4, 4, 4, precision="double"
        )
        stz = np.empty((0, 3))
        vpar = np.empty(0)

        def launch_python(*, q=CHARGE, psi0=cfield.psi0, **overrides):
            kwargs = {
                "tmax": 1e-6,
                "dt_save": 1e-6,
                "helicity_M": 1,
                "helicity_N": 0,
                "eval_indices": [-1],
            }
            kwargs.update(overrides)
            with mock.patch.object(cfield, "psi0", psi0):
                return trace_wba_boozer_gpu(cfield, stz, vpar, charge=q, **kwargs)

        for api, launch in (
            ("Python", launch_python),
            (
                "raw native",
                functools.partial(
                    _launch_native_wba,
                    cfield,
                    nparticles=0,
                    stz_init=stz,
                    vtang=vpar,
                    tmax=np.empty(0),
                ),
            ),
        ):
            with self.subTest(api=api):
                _assert_empty_wba_contract(self, launch)

    @unittest.skipUnless(HAS_WBA, "native WBA bindings are not available")
    def test_wba_rejects_zero_flux_or_charge_before_nonempty_launch(self):
        cfield = CatapultBoozerField(
            _analytic_equilibrium(), 4, 4, 4, precision="double"
        )
        stz = np.array([[0.5, 0.0, 0.0]])
        vpar = np.array([0.5 * V0])
        for q, psi0, message in (
            (0.0, cfield.psi0, r"\b(q|charge)\b"),
            (CHARGE, 0.0, "psi0"),
        ):
            with self.subTest(q=q, psi0=psi0):
                with (
                    mock.patch.object(cfield, "psi0", psi0),
                    self.assertRaisesRegex(ValueError, message),
                ):
                    trace_wba_boozer_gpu(
                        cfield,
                        stz,
                        vpar,
                        charge=q,
                        tmax=0.0,
                        dt_save=1e-6,
                        helicity_M=1,
                        helicity_N=0,
                    )
                with self.assertRaisesRegex(ValueError, message):
                    _launch_native_wba(
                        cfield,
                        nparticles=1,
                        stz_init=stz,
                        vtang=vpar,
                        tmax=np.zeros(1),
                        q=q,
                        psi0=psi0,
                    )

    @unittest.skipUnless(HAS_WBA, "native WBA bindings are not available")
    def test_raw_wba_rejects_nonfinite_table_and_zero_initial_step(self):
        cfield = CatapultBoozerField(
            _analytic_equilibrium(), 4, 4, 4, precision="double"
        )
        quad_pts = cfield.quad_info.copy()
        quad_pts[-1, -1, -1] = np.nan
        for n in (0, 1):
            kwargs = {
                "nparticles": n,
                "stz_init": np.tile([0.5, 0.0, 0.0], (n, 1)),
                "vtang": np.full(n, 0.5 * V0),
                "tmax": np.zeros(n),
            }
            with self.subTest(nparticles=n):
                with self.assertRaisesRegex(ValueError, "quad_pts.*finite"):
                    _launch_native_wba(cfield, quad_pts=quad_pts, **kwargs)
                with self.assertRaisesRegex(ValueError, "dt_in.*positive"):
                    _launch_native_wba(cfield, dt_in=np.array([0.0]), **kwargs)

    def test_allgather_array_chunked(self):
        cases = (
            (
                "float64-1d",
                [
                    np.arange(5, dtype=np.float64),
                    np.empty(0, dtype=np.float64),
                    np.arange(100, 103, dtype=np.float64),
                ],
                2 * 8,
            ),
            (
                "float64-2d",
                [
                    np.arange(15, dtype=np.float64).reshape(5, 3),
                    np.empty((0, 3), dtype=np.float64),
                    np.arange(100, 109, dtype=np.float64).reshape(3, 3),
                ],
                2 * 3 * 8,
            ),
            (
                "row wider than the byte cap",
                [
                    np.array([[1.0, 2.0, 3.0]]),
                    np.empty((0, 3), dtype=np.float64),
                    np.array([[4.0, 5.0, 6.0]]),
                ],
                16,
            ),
            (
                "int32-1d",
                [
                    np.arange(7, dtype=np.int32),
                    np.empty(0, dtype=np.int32),
                    np.arange(100, 105, dtype=np.int32),
                ],
                3 * 4,
            ),
            (
                "int32-2d",
                [
                    np.arange(8, dtype=np.int32).reshape(4, 2),
                    np.empty((0, 2), dtype=np.int32),
                    np.arange(100, 106, dtype=np.int32).reshape(3, 2),
                ],
                1 * 2 * 4,
            ),
            (
                "uint8-1d",
                [
                    np.arange(9, dtype=np.uint8),
                    np.empty(0, dtype=np.uint8),
                    np.arange(100, 104, dtype=np.uint8),
                ],
                2,
            ),
            (
                "uint8-2d",
                [
                    np.arange(10, dtype=np.uint8).reshape(5, 2),
                    np.empty((0, 2), dtype=np.uint8),
                    np.arange(100, 106, dtype=np.uint8).reshape(3, 2),
                ],
                1 * 2,
            ),
        )
        for label, payloads, max_chunk_bytes in cases:
            for rank, local in enumerate(payloads):
                with self.subTest(label=label, rank=rank):
                    comm = _ChunkGatherComm(payloads, rank=rank)
                    got = _allgather_array_chunked(
                        comm, local, max_chunk_bytes=max_chunk_bytes
                    )
                    expected = np.concatenate(payloads, axis=0)
                    self.assertEqual(got.dtype, expected.dtype)
                    self.assertEqual(got.shape, expected.shape)
                    self.assertEqual(got.tobytes(), expected.tobytes())
                    self.assertGreater(comm.max_chunk_bytes_seen, 0)
                    self.assertLessEqual(comm.max_chunk_bytes_seen, max_chunk_bytes)

    def test_allgather_ragged_float64(self):
        arrays = (
            [np.array([1.0, 2.0, 3.0]), np.empty(0)],
            [],
            [np.array([4.0]), np.array([5.0, 6.0])],
        )
        lengths = [np.array([len(a) for a in rank], dtype=np.int64) for rank in arrays]
        values = [np.concatenate(rank) if rank else np.empty(0) for rank in arrays]
        expected = [a for rank in arrays for a in rank]
        max_chunk_bytes = 16
        for rank, local in enumerate(arrays):
            with self.subTest(rank=rank):
                comm = _ChunkGatherComm(lengths, values, rank=rank)
                got = _allgather_ragged_float64(
                    comm, local, max_chunk_bytes=max_chunk_bytes
                )
                self.assertEqual(len(got), len(expected))
                for actual, array in zip(got, expected):
                    self.assertEqual(actual.dtype, np.float64)
                    np.testing.assert_array_equal(actual, array)
                self.assertGreater(comm.max_chunk_bytes_seen, 0)
                self.assertLessEqual(comm.max_chunk_bytes_seen, max_chunk_bytes)

    def test_cold_modB_warmed_symmetrically_before_sharding(self):
        def run_case(kind):
            eqs = [
                bmf.InterpolatedBoozerField(
                    _analytic_equilibrium(),
                    3,
                    ns_interp=4,
                    ntheta_interp=4,
                    nzeta_interp=4,
                    initialize=["iota"],
                )
                for _ in range(2)
            ]
            barrier = threading.Barrier(2, timeout=10)
            called = set()
            sharded = set()
            lock = threading.Lock()
            comm = _BarrierComm(2)
            parallel_bounds = poincare_module.parallel_loop_bounds

            def spy_detached(orig):
                def build(quantity):
                    if quantity == "modB":
                        with lock:
                            called.add(comm.rank)
                        barrier.wait()
                    return orig(quantity)

                return build

            for eq in eqs:
                self.assertFalse(eq.status_modB)
                eq.build_detached_interpolant = spy_detached(
                    eq.build_detached_interpolant
                )

            def check_before_shard(comm, n):
                self.assertTrue(eqs[comm.rank].status_modB)
                with lock:
                    sharded.add(comm.rank)
                return parallel_bounds(comm, n)

            def run_rank(rank):
                eq = eqs[rank]
                if kind == "passing":
                    p = PassingPoincare.__new__(PassingPoincare)
                    p.field = eq
                    p.comm = comm
                    p.Ekin = EKIN
                    p.mass = MASS
                    p.charge = CHARGE
                    p.sign_vpar = 1
                    p.lam = 0.05
                    p.solver_options = {}
                    p.initialize_passing_map([0.5], [0.2])
                else:
                    p = TrappedPoincare.__new__(TrappedPoincare)
                    p.field = eq
                    p.comm = comm
                    p.helicity_M = 1
                    p.helicity_N = 0
                    p.helicity_Mp = 0
                    p.helicity_Np = 1
                    p.s_init = [0.5]
                    p.etas_init = [0.0]
                    p.chi_mirror = 1.0
                    p.modBcrit = 4.0
                    p.initialize_trapped_map()

            with (
                mock.patch.object(
                    optimize,
                    "root_scalar",
                    return_value=SimpleNamespace(root=0.5, converged=True),
                ),
                mock.patch.object(
                    type(eqs[0]), "has_mpi_comm", lambda self: True, create=True
                ),
                mock.patch.object(
                    poincare_module,
                    "parallel_loop_bounds",
                    side_effect=check_before_shard,
                ),
            ):
                errors = _run_ranks(self, comm, run_rank)
            self.assertEqual(errors, [None, None])
            self.assertEqual(called, {0, 1})
            self.assertEqual(sharded, {0, 1})

        run_case("passing")
        run_case("trapped")

    def test_single_row_restart_files_load_as_2d(self):
        row = np.array([[0.5, 0.1, 0.2, 1.0e4, 1.0e6]], dtype=np.float64)
        with tempfile.TemporaryDirectory() as tmp:
            eq_prefix = os.path.join(tmp, "eq")
            eq_path = eq_prefix + "_initial_conditions.txt"
            np.savetxt(eq_path, row, delimiter=" ")
            ps_prefix = os.path.join(tmp, "ps")
            ps_path = ps_prefix + "_initial_conditions.txt"
            np.savetxt(ps_path, row, delimiter=" ")
            with (
                mock.patch.object(
                    phase_space_module, "min_volumemodB", return_value=1.0
                ),
                mock.patch.object(MapEquilibrium, "trace_particles", return_value=None),
                mock.patch.object(MapPhaseSpace, "trace_particles", return_value=None),
            ):
                m_eq = MapEquilibrium(
                    SimpleNamespace(),
                    MASS,
                    CHARGE,
                    EKIN,
                    helicity_N=0,
                    helicity_M=1,
                    savedata=True,
                    savepath=eq_prefix,
                    tmax=1e-5,
                    min_timestep=1e-6,
                    nconvergence_points=1,
                )
                m_ps = MapPhaseSpace(
                    SimpleNamespace(B0=object()),
                    1,
                    1,
                    1.36e5,
                    MASS,
                    CHARGE,
                    EKIN,
                    helicity_N=0,
                    helicity_M=1,
                    savedata=True,
                    file_name=ps_prefix,
                    tmax=1e-5,
                    min_timestep=1e-6,
                    convergence_points=1,
                )
        for instance in (m_eq, m_ps):
            self.assertEqual(np.asarray(instance.s).shape, (1,))
            self.assertEqual(np.asarray(instance.thetas).shape, (1,))
            self.assertEqual(np.asarray(instance.zetas).shape, (1,))
            self.assertEqual(np.asarray(instance.vpar).shape, (1,))
            self.assertEqual(np.asarray(instance.s)[0], 0.5)

    @unittest.skipUnless(
        _LEGACY_GPU_INTERPOLATION is not None,
        "legacy test_gpu_interpolation binding is not available",
    )
    def test_legacy_gpu_interpolation_rejects_bad_rhs(self):
        ba = _analytic_equilibrium()
        cfield = CatapultBoozerField(ba, 4, 4, 4, precision="double")
        loc = np.array([[0.5, 0.2, 0.1]], dtype=np.float64)
        loc.flags.writeable = False
        original = loc.copy()
        with self.assertRaises(ValueError):
            _LEGACY_GPU_INTERPOLATION(
                cfield.quad_info,
                cfield.srange,
                cfield.trange,
                cfield.zrange,
                loc,
                "bogus",
                1,
            )
        np.testing.assert_array_equal(loc, original)
        self.assertFalse(loc.flags.writeable)

    @unittest.skipUnless(
        _LEGACY_GPU_INTERPOLATION is not None,
        "legacy test_gpu_interpolation binding is not available",
    )
    def test_legacy_gpu_interpolation_rejects_12_column_index_overflow(self):
        # Grid ranges encode three intervals per cell. The 64-node grid fits
        # in a signed 32-bit index, but the full 12-column table does not.
        ranges = [np.array([0.0, 1.0, 3 * n + 1]) for n in (300, 100, 100)]
        with self.assertRaisesRegex(ValueError, "32-bit indexing"):
            _LEGACY_GPU_INTERPOLATION(
                np.empty(0), *ranges, np.empty((0, 3)), "boozer", 0
            )


class TestGpuWbaFastPaths(GpuWbaTestCase):
    def test_positive_fast_paths_use_cached_table_bindings(self):
        eq = equilibrium("vac")
        self.set_gpu()

        with mock.patch.object(
            firm3dpp,
            "boozer_wba_gpu_tracing_with_table",
            wraps=firm3dpp.boozer_wba_gpu_tracing_with_table,
        ) as spy_eq:
            poinc = PassingPoincare(
                eq,
                lam=0.05,
                sign_vpar=1,
                mass=MASS,
                charge=CHARGE,
                Ekin=EKIN,
                s_init=[0.3, 0.5],
                thetas_init=[0.2, 2.4],
                Nmaps=3,
                tmax=1e-4,
                helicity_M=1,
                helicity_N=0,
                chaos_detection=True,
                nconvergence_points=2,
                solver_options={"tol": 1e-9, "axis": 0},
            )
        self.assertGreaterEqual(spy_eq.call_count, 1)
        self.assertTrue(any(len(values) > 0 for values in poinc.DA_all))

        saw = bmf.ShearAlfvenHarmonic(5e2, 1, 1, 1.36e5, 0.0, eq)
        with mock.patch.object(
            firm3dpp,
            "boozer_saw_wba_gpu_tracing_with_table",
            wraps=firm3dpp.boozer_saw_wba_gpu_tracing_with_table,
        ) as spy_saw:
            pert = PassingPerturbedPoincare(
                saw,
                sign_vpar=1,
                mass=MASS,
                charge=CHARGE,
                Ekin=EKIN,
                lam=0.05,
                p0=np.array([[0.3, 0.2, 0.0]]),
                helicity_M=1,
                helicity_N=0,
                helicity_Mp=0,
                helicity_Np=1,
                s_init=[0.3, 0.45],
                chis_init=[0.2, 1.8],
                Nmaps=3,
                tmax=1e-4,
                chaos_detection=True,
                nconvergence_points=2,
                solver_options={"tol": 1e-9},
            )
        self.assertGreaterEqual(spy_saw.call_count, 1)
        self.assertTrue(any(len(values) > 0 for values in pert.DA_all))

        np.random.seed(3)
        with mock.patch.object(
            firm3dpp,
            "boozer_wba_gpu_tracing_with_table",
            wraps=firm3dpp.boozer_wba_gpu_tracing_with_table,
        ) as spy_map:
            MapEquilibrium(
                eq,
                MASS,
                CHARGE,
                EKIN,
                helicity_N=0,
                helicity_M=1,
                ns_points=2,
                particles_per_surface=2,
                nlambda_points=2,
                s_lims=[0.3, 0.5],
                savedata=False,
                tmax=2e-5,
                min_timestep=1e-6,
                nconvergence_points=2,
                tol=1e-9,
            )
        self.assertGreaterEqual(spy_map.call_count, 1)

        nok_eq = equilibrium("nok")
        nok_saw = bmf.ShearAlfvenHarmonic(5e2, 1, 1, 1.36e5, 0.0, nok_eq)
        np.random.seed(4)
        with mock.patch.object(
            firm3dpp,
            "boozer_saw_nok_wba_gpu_tracing_with_table",
            wraps=firm3dpp.boozer_saw_nok_wba_gpu_tracing_with_table,
        ) as spy_nok:
            MapPhaseSpace(
                nok_saw,
                1,
                1,
                1.36e5,
                MASS,
                CHARGE,
                EKIN,
                helicity_N=0,
                helicity_M=1,
                ns_points=2,
                particles_per_surface=2,
                nlambda_points=2,
                s_lims=[0.3, 0.5],
                savedata=False,
                tmax=2e-5,
                min_timestep=1e-6,
                convergence_points=2,
            )
        self.assertGreaterEqual(spy_nok.call_count, 1)


class TestGpuWbaParity(GpuWbaTestCase):
    def test_passing_wba_parity_vac_and_nok(self):
        for kind in ("vac", "nok"):
            with self.subTest(kind=kind):
                eq = equilibrium(kind)
                dt_save = 1e-7
                kw = {
                    "lam": 0.05,
                    "sign_vpar": 1,
                    "mass": MASS,
                    "charge": CHARGE,
                    "Ekin": EKIN,
                    "s_init": [0.3, 0.5],
                    "thetas_init": [0.2, 2.4],
                    "Nmaps": 10,
                    "tmax": 1e-4,
                    "helicity_M": 1,
                    "helicity_N": 0,
                    "chaos_detection": True,
                    "nconvergence_points": 2,
                    "solver_options": {"tol": 1e-9, "axis": 0, "dt_save": dt_save},
                }
                firm3d.set_device("cpu")
                cpu = PassingPoincare(eq, **kw)
                self.set_gpu()
                gpu = PassingPoincare(eq, **kw)
                assert_list_allclose(self, gpu.s_all, cpu.s_all, atol=1e-4)
                assert_list_allclose(self, gpu.thetas_all, cpu.thetas_all, atol=1e-3)
                assert_list_allclose(
                    self, gpu.vpars_all, cpu.vpars_all, atol=3e-3 * V0
                )
                self.assertEqual(gpu.DA_times, cpu.DA_times)
                self.assertTrue(
                    all(np.isfinite(np.asarray(v)).all() for v in gpu.DA_all)
                )

                # Compare GPU continuous uniform-grid WBA against a continuous
                # uniform-grid CPU trace at the exact crossing times (avoiding
                # the per-segment trapezoid discontinuity in CPU return-map
                # stitching).
                firm3d.set_device("cpu")
                pts = np.column_stack(
                    (kw["s_init"], kw["thetas_init"], np.zeros(len(kw["s_init"])))
                )
                t_cum = [np.cumsum(t) for t in gpu.t_all]
                res_tys, _ = trace_particles_boozer(
                    eq,
                    pts,
                    np.asarray(gpu.vpars_init, dtype=np.float64),
                    tmax=max(float(t[-1]) for t in t_cum) + 2.0 * dt_save,
                    mass=MASS,
                    charge=CHARGE,
                    Ekin=EKIN,
                    dt_save=dt_save,
                    forget_exact_path=False,
                    tol=1e-9,
                    axis=2,
                )
                ref_das = []
                for p, arr in enumerate(res_tys):
                    peta = compute_peta(
                        eq, arr[:, 1:4], arr[:, 4], MASS, CHARGE, 1, 0, 0, -1
                    )
                    p_das = []
                    for step in gpu.WBA_transit_steps:
                        n = int(np.floor(t_cum[p][step + 1] / dt_save + 1e-12)) + 1
                        _, da = return_DA(np.column_stack((arr[:n, 0], peta[:n])))
                        p_das.append(float(da))
                    ref_das.append(p_das)
                assert_list_allclose(self, gpu.DA_all, ref_das, atol=0.05)

    def test_trapped_wba_parity(self):
        eq = equilibrium("vac")
        eq.set_points(np.array([[0.4, 0.0, 0.0], [0.4, np.pi, 0.0]]))
        b_vals = np.abs(eq.modB().reshape(-1))
        lam = 1.0 / (0.5 * (b_vals[0] + b_vals[1]))
        dt_save = 2e-7
        kw = {
            "lam": float(lam),
            "mass": MASS,
            "charge": CHARGE,
            "Ekin": EKIN,
            "helicity_M": 1,
            "helicity_N": 0,
            "helicity_Mp": 0,
            "helicity_Np": 1,
            "ns_poinc": 2,
            "neta_poinc": 2,
            "Nmaps": 4,
            "tmax": 2e-4,
            "chaos_detection": True,
            "nconvergence_points": 2,
            "solver_options": {"tol": 1e-9, "axis": 0, "dt_save": dt_save},
        }
        firm3d.set_device("cpu")
        cpu = TrappedPoincare(eq, **kw)
        self.set_gpu()
        gpu = TrappedPoincare(eq, **kw)
        self.assertGreater(len(cpu.s_all), 0)
        assert_list_allclose(self, gpu.s_all, cpu.s_all, atol=2e-4)
        assert_list_allclose(self, gpu.chis_all, cpu.chis_all, atol=4e-3)
        assert_list_allclose(self, gpu.etas_all, cpu.etas_all, atol=4e-3)
        self.assertEqual(gpu.DA_times, cpu.DA_times)
        self.assertTrue(all(np.isfinite(np.asarray(v)).all() for v in gpu.DA_all))

        # Tight parity check against continuous uniform-grid CPU trace.
        firm3d.set_device("cpu")
        s0 = np.asarray([traj[0] for traj in gpu.s_all], dtype=np.float64)
        c0 = np.asarray([traj[0] for traj in gpu.chis_all], dtype=np.float64)
        e0 = np.asarray([traj[0] for traj in gpu.etas_all], dtype=np.float64)
        th0, ze0 = chi_eta_to_theta_zeta(c0, e0, 1, 0, 0, 1)
        pts = np.column_stack((s0, th0, ze0))
        t_cum = [np.cumsum(t) for t in gpu.t_all]
        res_tys, _ = trace_particles_boozer(
            eq,
            pts,
            np.zeros(len(s0), dtype=np.float64),
            tmax=max(float(t[-1]) for t in t_cum) + 2.0 * dt_save,
            mass=MASS,
            charge=CHARGE,
            Ekin=EKIN,
            dt_save=dt_save,
            forget_exact_path=False,
            tol=1e-9,
            axis=2,
        )
        ref_das = []
        for p, arr in enumerate(res_tys):
            peta = compute_peta(eq, arr[:, 1:4], arr[:, 4], MASS, CHARGE, 1, 0, 0, 1)
            p_das = []
            for step in gpu.WBA_transit_steps:
                n = int(np.floor(t_cum[p][step + 1] / dt_save + 1e-12)) + 1
                _, da = return_DA(np.column_stack((arr[:n, 0], peta[:n])))
                p_das.append(float(da))
            ref_das.append(p_das)
        assert_list_allclose(self, gpu.DA_all, ref_das, atol=0.1)

    def test_perturbed_wba_parity_single_and_multifrequency(self):
        eq = equilibrium("vac")
        waves = {
            "single": bmf.ShearAlfvenHarmonic(5e2, 1, 1, 1.36e5, 0.7, eq),
            "multi": bmf.ShearAlfvenWavesSuperposition(
                [
                    bmf.ShearAlfvenHarmonic(8e2, 1, 1, 1.2e5, 0.7, eq),
                    bmf.ShearAlfvenHarmonic(5e2, 2, 1, 1.8e5, 1.9, eq),
                ]
            ),
        }
        for label, saw in waves.items():
            with self.subTest(label=label):
                dt_save = 1e-7
                kw = {
                    "sign_vpar": 1,
                    "mass": MASS,
                    "charge": CHARGE,
                    "Ekin": EKIN,
                    "lam": 0.05,
                    "p0": np.array([[0.3, 0.2, 0.0]]),
                    "helicity_M": 1,
                    "helicity_N": 0,
                    "helicity_Mp": 0,
                    "helicity_Np": 1,
                    "s_init": [0.3, 0.45],
                    "chis_init": [0.2, 1.8],
                    "Nmaps": 10,
                    "tmax": 1e-4,
                    "dt_save": dt_save,
                    "chaos_detection": True,
                    "nconvergence_points": 2,
                    "solver_options": {"tol": 1e-9},
                }
                firm3d.set_device("cpu")
                cpu = PassingPerturbedPoincare(saw, **kw)
                self.set_gpu()
                gpu = PassingPerturbedPoincare(saw, **kw)
                assert_list_allclose(self, gpu.s_all, cpu.s_all, atol=3e-4)
                assert_list_allclose(self, gpu.chis_all, cpu.chis_all, atol=3e-3)
                assert_list_allclose(
                    self, gpu.vpars_all, cpu.vpars_all, atol=5e-3 * V0
                )
                self.assertEqual(gpu.DA_times, cpu.DA_times)
                self.assertTrue(
                    all(np.isfinite(np.asarray(v)).all() for v in gpu.DA_all)
                )

                # Verify exact uniform-grid WBA parity against a continuous CPU
                # perturbed trace sampled on the same dt_save grid.
                firm3d.set_device("cpu")
                th0, ze0 = chi_eta_to_theta_zeta(
                    np.asarray(kw["chis_init"], dtype=np.float64),
                    np.zeros(len(kw["s_init"]), dtype=np.float64),
                    1,
                    0,
                    0,
                    1,
                )
                pts = np.column_stack((kw["s_init"], th0, ze0))
                res_tys, _ = trace_particles_boozer_perturbed(
                    saw,
                    pts,
                    np.asarray(gpu.vpars_init, dtype=np.float64),
                    np.full(len(kw["s_init"]), gpu.mu, dtype=np.float64),
                    tmax=max(float(t[-1]) for t in gpu.t_all) + 2.0 * dt_save,
                    mass=MASS,
                    charge=CHARGE,
                    Ekin=EKIN,
                    dt_save=dt_save,
                    forget_exact_path=False,
                    tol=1e-9,
                    axis=2,
                )
                ref_das = []
                for p, arr in enumerate(res_tys):
                    stzt = np.column_stack((arr[:, 1:4], arr[:, 0]))
                    peta = compute_peta(
                        saw, stzt, arr[:, 4], MASS, CHARGE, 1, 0, 0, 1
                    )
                    p_das = []
                    for step in gpu.WBA_transit_steps:
                        n = int(np.floor(gpu.t_all[p][step + 1] / dt_save + 1e-12)) + 1
                        _, da = return_DA(np.column_stack((arr[:n, 0], peta[:n])))
                        p_das.append(float(da))
                    ref_das.append(p_das)
                assert_list_allclose(self, gpu.DA_all, ref_das, atol=0.1)

    def test_map_equilibrium_wba_parity(self):
        eq = equilibrium("vac")
        kw = {
            "mass": MASS,
            "charge": CHARGE,
            "Ekin": EKIN,
            "helicity_N": 0,
            "helicity_M": 1,
            "ns_points": 2,
            "particles_per_surface": 2,
            "nlambda_points": 2,
            "s_lims": [0.3, 0.5],
            "savedata": False,
            "tmax": 2e-5,
            "min_timestep": 1e-6,
            "nconvergence_points": 2,
            "tol": 1e-9,
        }
        firm3d.set_device("cpu")
        np.random.seed(17)
        cpu = MapEquilibrium(eq, **kw)
        self.set_gpu()
        np.random.seed(17)
        gpu = MapEquilibrium(eq, **kw)
        np.testing.assert_allclose(gpu.s0, cpu.s0, rtol=0, atol=1e-12)
        np.testing.assert_allclose(gpu.mu0, cpu.mu0, rtol=1e-10, atol=1e-8)
        np.testing.assert_allclose(gpu.final_times, cpu.final_times, atol=2e-7)
        np.testing.assert_allclose(
            gpu.DAs_at_loss, cpu.DAs_at_loss, atol=0.05, equal_nan=True
        )
        np.testing.assert_allclose(
            gpu.DA_at_tfinal, cpu.DA_at_tfinal, atol=0.05, equal_nan=True
        )
        assert_list_allclose(
            self, gpu.convergence_DAs, cpu.convergence_DAs, atol=0.05
        )

    def test_map_phase_space_wba_parity_fixed_and_eprime(self):
        eq = equilibrium("vac")
        saw = bmf.ShearAlfvenHarmonic(5e2, 1, 1, 1.36e5, 0.0, eq)
        eprime = compute_reference_Eprime(
            saw,
            np.array([[0.3, 0.2, 0.0]]),
            0.05,
            1,
            MASS,
            CHARGE,
            EKIN,
            1,
            0,
            0,
            -1,
            1,
            1,
            1.36e5,
        )
        base = {
            "Phin_max": 1,
            "Phim_max": 1,
            "omega": 1.36e5,
            "mass": MASS,
            "charge": CHARGE,
            "Ekin": EKIN,
            "helicity_N": 0,
            "helicity_M": 1,
            "ns_points": 2,
            "particles_per_surface": 2,
            "nlambda_points": 2,
            "s_lims": [0.3, 0.5],
            "savedata": False,
            "tmax": 2e-5,
            "min_timestep": 1e-6,
            "convergence_points": 2,
        }
        for label, extra in (("fixed", {}), ("eprime", {"Eprime": eprime})):
            with self.subTest(label=label):
                firm3d.set_device("cpu")
                np.random.seed(23)
                cpu = MapPhaseSpace(saw, **base, **extra)
                self.set_gpu()
                np.random.seed(23)
                gpu = MapPhaseSpace(saw, **base, **extra)
                np.testing.assert_allclose(
                    gpu.Plot_Radial, cpu.Plot_Radial, rtol=1e-10, atol=1e-12
                )
                np.testing.assert_allclose(
                    gpu.pitch, cpu.pitch, rtol=1e-9, atol=1e-12
                )
                np.testing.assert_allclose(
                    gpu.final_times, cpu.final_times, atol=3e-7
                )
                np.testing.assert_allclose(
                    gpu.Peta_init, cpu.Peta_init, rtol=1e-10, atol=1e-24
                )
                np.testing.assert_allclose(
                    gpu.Peta_mean, cpu.Peta_mean, rtol=1e-5, atol=1e-22
                )
                np.testing.assert_allclose(
                    gpu.E_init, cpu.E_init, rtol=1e-12, atol=1e-24
                )
                np.testing.assert_allclose(
                    gpu.E_mean, cpu.E_mean, rtol=1e-7, atol=1e-20
                )
                np.testing.assert_allclose(
                    gpu.DAs_at_loss, cpu.DAs_at_loss, atol=0.05, equal_nan=True
                )
                np.testing.assert_allclose(
                    gpu.DA_at_tfinal, cpu.DA_at_tfinal, atol=0.05, equal_nan=True
                )
                assert_list_allclose(
                    self, gpu.convergence_DAs, cpu.convergence_DAs, atol=0.05
                )


class TestGpuWbaBatching(GpuWbaTestCase):
    def _trace(self, cfield, stz, vpar, **kwargs):
        options = {
            "tmax": 5e-5,
            "dt_save": 1e-6,
            "helicity_M": 1,
            "helicity_N": 0,
            "helicity_Mp": 0,
            "helicity_Np": -1,
            "eval_mode": 0,
            "eval_indices": [3, -1],
            "mass": MASS,
            "charge": CHARGE,
            "Ekin": EKIN,
            "tol": 1e-9,
            "max_hits": 0,
        }
        options.update(kwargs)
        return trace_wba_boozer_gpu(cfield, stz, vpar, **options)

    def test_vram_batches_and_overflow_retry_match_unbatched(self):
        eq = equilibrium("vac")
        cfield = CatapultBoozerField(eq, RES, RES, RES, precision="double")
        stz = np.array(
            [[0.3, 0.2, 0.0], [0.45, 1.4, 0.0], [0.6, 2.5, 0.0]],
            dtype=np.float64,
        )
        vpar = np.array([0.5 * V0, 0.55 * V0, 0.6 * V0], dtype=np.float64)
        self.set_gpu()
        reference = self._trace(cfield, stz, vpar)
        batched = self._trace(
            cfield, stz, vpar, vram_budget_bytes=64, max_samples=None
        )
        retried = self._trace(
            cfield, stz, vpar, vram_budget_bytes=64, max_samples=2
        )
        for got in (batched, retried):
            for got_array, ref_array in zip(got, reference):
                np.testing.assert_array_equal(got_array, ref_array)
        np.testing.assert_array_equal(reference[4], np.zeros(3, dtype=np.int32))

    def test_poincare_hit_overflow_retry_matches_unbatched(self):
        eq = equilibrium("vac")
        cfield = CatapultBoozerField(eq, RES, RES, RES, precision="double")
        stz = np.array([[0.3, 0.2, 0.0], [0.45, 1.4, 0.0]], dtype=np.float64)
        vpar = np.array([0.5 * V0, 0.55 * V0], dtype=np.float64)
        options = {
            "tmax": 5e-4,
            "dt_save": 1e-6,
            "helicity_M": 1,
            "helicity_N": 0,
            "helicity_Mp": 0,
            "helicity_Np": -1,
            "eval_mode": 1,
            "eval_indices": [0, 1, 2],
            "hits_per_map": 1,
            "seg_tmax": 1e-4,
            "mass": MASS,
            "charge": CHARGE,
            "Ekin": EKIN,
            "tol": 1e-9,
            "phases": [0.0],
            "n_zetas": [1.0],
            "m_thetas": [0.0],
            "omegas": [0.0],
            "vpars": [0.0],
            "vpars_stop": True,
            "max_hits": 4,
            "s_min": 0.0,
            "s_max": 0.99,
        }
        self.set_gpu()
        reference = trace_wba_boozer_gpu(cfield, stz, vpar, **options)
        retried = trace_wba_boozer_gpu(
            cfield,
            stz,
            vpar,
            max_samples=1,
            vram_budget_bytes=64,
            **options,
        )
        for got_array, ref_array in zip(retried, reference):
            np.testing.assert_array_equal(got_array, ref_array)


class TestGpuWbaFailClosed(GpuWbaTestCase):
    def test_single_precision_and_collisional_chaos_rejected(self):
        eq = equilibrium("vac")
        cfield_single = CatapultBoozerField(
            eq, RES, RES, RES, precision="single"
        )
        stz = np.array([[0.3, 0.2, 0.0]])
        vpar = np.array([0.5 * V0])
        with self.assertRaisesRegex(NotImplementedError, "double precision"):
            trace_wba_boozer_gpu(
                cfield_single,
                stz,
                vpar,
                tmax=1e-4,
                dt_save=1e-6,
                helicity_M=1,
                helicity_N=0,
                Ekin=EKIN,
            )

        self.set_gpu()
        with self.assertRaisesRegex(NotImplementedError, "collisions"):
            PassingPoincare(
                eq,
                lam=0.05,
                sign_vpar=1,
                mass=MASS,
                charge=CHARGE,
                Ekin=EKIN,
                s_init=[0.3],
                thetas_init=[0.2],
                Nmaps=2,
                tmax=1e-4,
                helicity_M=1,
                helicity_N=0,
                chaos_detection=True,
                backgrounds=ZERO,
            )

    def test_bad_buffers_and_singular_helicities_rejected(self):
        eq = equilibrium("vac")
        cfield = CatapultBoozerField(eq, RES, RES, RES, precision="double")
        stz = np.array([[0.3, 0.2, 0.0]])
        vpar = np.array([0.5 * V0])
        self.set_gpu()
        base = {
            "tmax": 1e-4,
            "dt_save": 1e-6,
            "helicity_M": 1,
            "helicity_N": 0,
            "Ekin": EKIN,
        }
        with self.assertRaises(ValueError):
            trace_wba_boozer_gpu(cfield, stz, vpar, **{**base, "dt_save": 0.0})
        with self.assertRaises(ValueError):
            trace_wba_boozer_gpu(cfield, stz, vpar, **{**base, "max_samples": 0})
        with self.assertRaises(ValueError):
            trace_wba_boozer_gpu(
                cfield,
                stz,
                vpar,
                **{
                    **base,
                    "helicity_Mp": 1,
                    "helicity_Np": 0,
                },
            )
        with self.assertRaises(ValueError):
            trace_wba_boozer_gpu(
                cfield, stz, vpar, **{**base, "helicity_Mp": 0}
            )
        # eval_mode=1 requires positive finite seg_tmax even on empty batches.
        with self.assertRaises(ValueError):
            trace_wba_boozer_gpu(
                cfield,
                np.empty((0, 3), dtype=np.float64),
                np.empty(0, dtype=np.float64),
                **{**base, "eval_mode": 1, "seg_tmax": None},
            )
        # vram_budget_bytes must be positive non-bool integer or None.
        with self.assertRaises(ValueError):
            trace_wba_boozer_gpu(
                cfield, stz, vpar, **{**base, "vram_budget_bytes": 0}
            )
        with self.assertRaises(TypeError):
            trace_wba_boozer_gpu(
                cfield, stz, vpar, **{**base, "vram_budget_bytes": True}
            )
        # C++ rejects psip_cells whose element count does not equal 4 * n_x1.
        bad_psip = np.zeros((RES + 1, 4), dtype=np.float64)
        with self.assertRaisesRegex(ValueError, "psip_cells"):
            firm3dpp.boozer_wba_gpu_tracing(
                cfield.quad_info,
                cfield.srange,
                cfield.trange,
                cfield.zrange,
                bad_psip,
                None,
                np.empty((0, 3), dtype=np.float64),
                MASS,
                CHARGE,
                V0,
                np.empty(0, dtype=np.float64),
                np.empty(0, dtype=np.float64),
                1e-8,
                np.empty(0, dtype=np.float64),
                np.empty(0, dtype=np.float64),
                cfield.psi0,
                0,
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
                1e-6,
                16,
                1,
                0,
                0,
                -1,
                0,
                [-1],
                1,
                0.0,
                False,
            )
        # Dynamic VRAM budget query works and solver_options forwards override.
        free_bytes, total_bytes = firm3dpp.cuda_mem_get_info()
        self.assertGreater(free_bytes, 0)
        self.assertGreaterEqual(total_bytes, free_bytes)
        budget = 1024 * 1024
        real_trace_wba = catapult_tracing.trace_wba_boozer_gpu
        backend_cls = get_gpu_backend()
        with (
            mock.patch.object(
                catapult_tracing, "trace_wba_boozer_gpu", wraps=real_trace_wba
            ) as spy_budget,
            mock.patch.object(
                backend_cls,
                "trace_wba_boozer_gpu",
                side_effect=lambda *args, **kwargs: (
                    catapult_tracing.trace_wba_boozer_gpu(*args, **kwargs)
                ),
            ),
        ):
            pp_budget = PassingPoincare(
                eq,
                lam=0.05,
                sign_vpar=1,
                mass=MASS,
                charge=CHARGE,
                Ekin=EKIN,
                s_init=[0.3],
                thetas_init=[0.2],
                Nmaps=2,
                tmax=1e-4,
                helicity_M=1,
                helicity_N=0,
                chaos_detection=True,
                solver_options={
                    "tol": 1e-9,
                    "axis": 0,
                    "vram_budget_bytes": budget,
                },
            )
        self.assertGreaterEqual(spy_budget.call_count, 1)
        forwarded = [
            call.kwargs.get("vram_budget_bytes")
            for call in spy_budget.call_args_list
        ]
        self.assertIn(budget, forwarded)
        self.assertEqual(len(pp_budget.DA_all), 1)

    def test_empty_particle_batch_returns_clean_shapes(self):
        eq = equilibrium("vac")
        cfield = CatapultBoozerField(eq, RES, RES, RES, precision="double")
        self.set_gpu()
        out = trace_wba_boozer_gpu(
            cfield,
            np.empty((0, 3), dtype=np.float64),
            np.empty(0, dtype=np.float64),
            tmax=1e-4,
            dt_save=1e-6,
            helicity_M=1,
            helicity_N=0,
            Ekin=EKIN,
            eval_mode=0,
            eval_indices=[1, -1],
            max_hits=2,
        )
        self.assertEqual(out[0].shape, (0, 7))
        self.assertEqual(out[1].shape, (0, 2, 7))
        for array in out[2:5]:
            self.assertEqual(array.shape, (0,))
        for array in out[5:9]:
            self.assertEqual(array.shape, (0, 2))
        self.assertEqual(out[9].shape, (0, 12))

    def test_radial_cells_are_lazy_and_cached(self):
        eq = equilibrium("vac")
        with (
            mock.patch.object(
                catapult_field,
                "boozer_1d_radial_cells",
                wraps=catapult_field.boozer_1d_radial_cells,
            ) as spy,
            mock.patch.object(
                type(eq),
                "psip",
                side_effect=AssertionError("psip must stay lazy"),
            ),
            mock.patch.object(
                type(eq), "I", side_effect=AssertionError("I must stay lazy")
            ),
        ):
            cfield = CatapultBoozerField(eq, RES, RES, RES, precision="double")
            self.assertEqual(spy.call_count, 0)
            self.assertFalse(hasattr(cfield, "_psip_cells"))
            self.assertIsNone(cfield.I_cells())
        psip_cells = cfield.psip_cells()
        self.assertEqual(psip_cells.shape, (RES, 4))
        self.assertFalse(psip_cells.flags.writeable)
        self.assertIs(cfield.psip_cells(), psip_cells)
        self.assertTrue(np.all(np.isfinite(psip_cells)))

    def test_kahan_helicity_det_and_long_nominal_horizon_accepted(self):
        eq = equilibrium("vac")
        cfield = CatapultBoozerField(eq, RES, RES, RES, precision="double")
        stz = np.array([[0.3, 0.2, 0.0]], dtype=np.float64)
        vpar = np.array([0.5 * V0], dtype=np.float64)
        self.set_gpu()
        # Mathematically det = Mp*N - Np*M = -1, which cancels to 0 in naive
        # double arithmetic (M=2**27+1, N=2**27, Mp=2**27, Np=2**27-1).
        m_big = (1 << 27) + 1
        n_big = 1 << 27
        mp_big = 1 << 27
        np_big = (1 << 27) - 1
        out = trace_wba_boozer_gpu(
            cfield,
            stz,
            vpar,
            tmax=1e-5,
            dt_save=1e-6,
            helicity_M=m_big,
            helicity_N=n_big,
            helicity_Mp=mp_big,
            helicity_Np=np_big,
            eval_mode=0,
            eval_indices=[-1],
            Ekin=EKIN,
            tol=1e-9,
        )
        self.assertGreater(int(out[3][0]), 1)
        self.assertTrue(np.isfinite(out[9][0, 0]))

        # Long nominal horizon (tmax/dt_save > INT_MAX) with eval_mode=1 early
        # crossing stop must succeed with compact initial buffer.
        out_long = trace_wba_boozer_gpu(
            cfield,
            stz,
            vpar,
            tmax=1e3,
            dt_save=1e-7,
            helicity_M=1,
            helicity_N=0,
            helicity_Mp=0,
            helicity_Np=-1,
            eval_mode=1,
            eval_indices=[0],
            hits_per_map=1,
            seg_tmax=1e-4,
            Ekin=EKIN,
            tol=1e-9,
            phases=[0.0],
            n_zetas=[1.0],
            m_thetas=[0.0],
            omegas=[0.0],
            max_hits=2,
            phases_stop=True,
            max_samples=256,
        )
        self.assertGreaterEqual(int(out_long[2][0]), 1)

    def test_mutable_analytic_equilibrium_snapshots_radial_cells(self):
        ba = bmf.BoozerAnalytic(
            etabar=0.0, B0=5.0, N=0, G0=1.0, psi0=0.5, iota0=0.4, K1=0.0
        )
        c1 = CatapultBoozerField(ba, 8, 8, 8, precision="double")
        c2 = CatapultBoozerField(ba, 8, 8, 8, precision="double")
        p1_before = c1.psip_cells().copy()
        ba.set_iota0(0.85)
        np.testing.assert_array_equal(c2.psip_cells(), p1_before)
        np.testing.assert_array_equal(c1.psip_cells(), p1_before)

        ba_saw = bmf.BoozerAnalytic(
            etabar=0.0, B0=5.0, N=0, G0=1.0, psi0=0.5, iota0=0.4, K1=0.0
        )
        saw = bmf.ShearAlfvenWavesSuperposition(
            [bmf.ShearAlfvenHarmonic(5e2, 1, 1, 1.36e5, 0.0, ba_saw)]
        )
        cs1 = CatapultPerturbedBoozerField(saw, 8, 8, 8, precision="double")
        cs2 = CatapultPerturbedBoozerField(saw, 8, 8, 8, precision="double")
        sp1_before = cs1.psip_cells().copy()
        ba_saw.set_iota0(0.85)
        np.testing.assert_array_equal(cs2.psip_cells(), sp1_before)

        # InterpolatedBoozerField wrapping a mutable analytic source must also
        # snapshot radial cells at CatapultBoozerField construction time.
        ba_wrap = bmf.BoozerAnalytic(
            etabar=0.0, B0=5.0, N=0, G0=1.0, psi0=0.5, iota0=0.4, K1=0.0
        )
        ibf1 = bmf.InterpolatedBoozerField(
            ba_wrap, 3, ns_interp=4, ntheta_interp=4, nzeta_interp=4
        )
        ibf2 = bmf.InterpolatedBoozerField(
            ba_wrap, 3, ns_interp=4, ntheta_interp=4, nzeta_interp=4
        )
        cw1 = CatapultBoozerField(ibf1, 4, 4, 4, precision="double")
        cw2 = CatapultBoozerField(ibf2, 4, 4, 4, precision="double")
        w1_before = cw1.psip_cells().copy()
        ba_wrap.set_iota0(0.85)
        np.testing.assert_array_equal(cw2.psip_cells(), w1_before)
        np.testing.assert_array_equal(cw1.psip_cells(), w1_before)

        # Explicit mode override on finite-current equilibrium must be honored.
        nok_eq = equilibrium("nok")
        self.set_gpu()
        cf_forced = firm3d._core.device.get_catapult_boozer_field(
            nok_eq, mode="gc_vac", precision="double"
        )
        self.assertEqual(cf_forced.mode, "gc_vac")
        self.assertTrue(cf_forced.vacuum)

    def test_nonzero_helicity_N_full_equilibrium_and_forced_vac_saw(self):
        # Full finite-beta equilibrium with nonzero K and nonzero helicity_N.
        eq_full = equilibrium("full")
        cfield_full = CatapultBoozerField(
            eq_full, RES, RES, RES, precision="double", mode="gc"
        )
        stz = np.array([[0.35, 0.4, 0.1]], dtype=np.float64)
        vpar = np.array([0.55 * V0], dtype=np.float64)
        self.set_gpu()
        out_full = trace_wba_boozer_gpu(
            cfield_full,
            stz,
            vpar,
            tmax=1e-5,
            dt_save=1e-6,
            helicity_M=1,
            helicity_N=1,
            helicity_Mp=0,
            helicity_Np=1,
            eval_mode=0,
            eval_indices=[-1],
            Ekin=EKIN,
            tol=1e-9,
        )
        peta0_cpu = float(
            compute_peta(eq_full, stz, vpar, MASS, CHARGE, 1, 1, 0, 1)[0]
        )
        np.testing.assert_allclose(out_full[9][0, 0], peta0_cpu, rtol=1e-6, atol=1e-22)

        # Forced mode="gc_vac" on non-vac SAW sets I=0 consistently in peta.
        eq_nok = equilibrium("nok")
        saw_nok = bmf.ShearAlfvenWavesSuperposition(
            [bmf.ShearAlfvenHarmonic(5e2, 1, 1, 1.36e5, 0.0, eq_nok)]
        )
        csaw_vac = CatapultPerturbedBoozerField(
            saw_nok, RES, RES, RES, precision="double", mode="gc_vac"
        )
        eq_nok.set_points(stz)
        modB0 = float(eq_nok.modB()[0, 0])
        G0 = float(eq_nok.G()[0, 0])
        psip0 = float(eq_nok.psip()[0, 0])
        mu0 = np.array([(V0**2 - vpar[0] ** 2) / (2.0 * modB0)], dtype=np.float64)
        out_saw_vac = trace_wba_boozer_perturbed_gpu(
            csaw_vac,
            stz,
            vpar,
            mu0,
            tmax=5e-6,
            dt_save=1e-6,
            helicity_M=1,
            helicity_N=1,
            helicity_Mp=0,
            helicity_Np=1,
            eval_mode=0,
            eval_indices=[-1],
            record_energy=True,
            Ekin=EKIN,
            tol=1e-9,
        )
        # With I=0 forced for GC_BoozerVacuumSAW and Phi(s,t=0) evaluated at
        # t=0, p_eta0 uses G (without N*I). Check alpha=0 reference against I!=0.
        stzt0 = np.array([[stz[0, 0], stz[0, 1], stz[0, 2], 0.0]])
        saw_nok.set_points(stzt0)
        # Forced vacuum SAW sets I=0 consistently in both alpha (1/G) and peta
        # (omitting N*I): compute the exact vacuum-mode p_eta0 directly.
        iota0 = float(eq_nok.iota()[0, 0])
        phi0 = float(saw_nok.Phi()[0, 0])
        alpha_vac = -phi0 * ((1.0 * iota0 - 1.0) / 1.36e5) / G0
        denom = 1.0 * 1.0 - 1.0 * 0.0
        peta_expected = -(
            (1.0 * G0) * (MASS * vpar[0] / modB0 + CHARGE * alpha_vac)
            + CHARGE * (1.0 * eq_nok.psi0 * stz[0, 0] - 1.0 * psip0)
        ) / denom
        I0 = float(eq_nok.I()[0, 0])
        peta_with_I = (
            peta_expected
            - (1.0 * I0) * (MASS * vpar[0] / modB0 + CHARGE * alpha_vac) / denom
        )
        err_vac = abs(out_saw_vac[9][0, 0] - peta_expected)
        err_with_I = abs(out_saw_vac[9][0, 0] - peta_with_I)
        self.assertLess(err_vac, 1e-5 * abs(peta_expected) + 1e-22)
        if abs(I0) > 1e-8:
            self.assertLess(err_vac, err_with_I)

    def test_wall_start_and_late_wall_loss_classification(self):
        eq = equilibrium("vac")
        self.set_gpu()
        # A particle starting at s=1.0 produces sample_counts==0 and must be
        # classified as lost (lost_total == [1], never survivor).
        m_eq = MapEquilibrium.__new__(MapEquilibrium)
        m_eq.B0 = eq
        m_eq.comm = None
        m_eq.verbose = False
        m_eq.savedata = False
        m_eq.solver_options = {}
        m_eq.tol = 1e-9
        m_eq.mass = MASS
        m_eq.charge = CHARGE
        m_eq.Ekin = EKIN
        m_eq.helicity_M = 1
        m_eq.helicity_N = 0
        m_eq.helicity_Mp = 0
        m_eq.helicity_Np = -1
        m_eq.tmax = 1e-5
        m_eq.min_timestep = 1e-6
        m_eq.min_DA_time = 2e-6
        m_eq.plot_s = True
        m_eq.WBA_transit_indicies = [2]
        m_eq.s = [1.0]
        m_eq.thetas = [0.2]
        m_eq.zetas = [0.0]
        m_eq.vpar = [0.5 * V0]
        m_eq.mu = [0.1 * EKIN]
        m_eq.trace_particles(load_files=False)
        self.assertEqual(m_eq.lost_total, [1])
        self.assertTrue(np.isnan(m_eq.DA_at_tfinal[0]))
        self.assertTrue(np.isnan(m_eq.DAs_at_loss[0]))

        # MapPhaseSpace wall-start loss classification and loss filter.
        saw = bmf.ShearAlfvenHarmonic(5e2, 1, 1, 1.36e5, 0.0, eq)
        m_ps = MapPhaseSpace.__new__(MapPhaseSpace)
        m_ps.B0 = eq
        m_ps.saw = saw
        m_ps.comm = None
        m_ps.verbose = False
        m_ps.savedata = False
        m_ps.solver_options = {}
        m_ps.tol = 1e-9
        m_ps.mass = MASS
        m_ps.charge = CHARGE
        m_ps.Ekin = EKIN
        m_ps.nprime = 1
        m_ps.omega = 1.36e5
        m_ps.helicity_M = 1
        m_ps.helicity_N = 0
        m_ps.helicity_Mp = 0
        m_ps.helicity_Np = -1
        m_ps.tmax = 1e-5
        m_ps.min_timestep = 1e-6
        m_ps.min_DA_time = 2e-6
        m_ps.plot_s = True
        m_ps.WBA_transit_indicies = [2]
        m_ps.s = [1.0]
        m_ps.thetas = [0.2]
        m_ps.zetas = [0.0]
        m_ps.vpar = [0.5 * V0]
        m_ps.mus_per_mass = [0.1 * EKIN / MASS]
        m_ps.trace_particles()
        self.assertEqual(m_ps.lost_total, [1])
        self.assertTrue(np.isnan(m_ps.DA_at_tfinal[0]))
        self.assertTrue(np.isnan(m_ps.DAs_at_loss[0]))

        # Loss filter drops wall-start particle and keeps confined particle.
        pts = np.array([[0.3, 0.2, 0.0], [1.0, 0.2, 0.0]], dtype=np.float64)
        eq.set_points(pts)
        b_vals = eq.modB()[:, 0]
        vpars = np.array([0.8 * V0, 0.5 * V0], dtype=np.float64)
        mus_pm = (V0**2 - vpars**2) / (2.0 * b_vals)
        s_f, _, _, _, _ = m_ps.remove_equilibrium_lost_particles(pts, vpars, mus_pm)
        self.assertEqual(len(s_f), 1)
        np.testing.assert_allclose(s_f[0], 0.3, atol=1e-12)

        # Explicit late wall hit inside 5*min_timestep is still classified lost.
        m_eq.build_lists(
            [
                [
                    [0.95, 0.2, 0.0, 0.5 * V0, 0.0, 0.1 * EKIN],
                    [
                        m_eq.tmax - 0.5 * m_eq.min_timestep,
                        0.99,
                        0.2,
                        0.0,
                        0.5 * V0,
                        0.0,
                        3.0,
                    ],
                    [[], [], []],
                    True,
                ]
            ]
        )
        self.assertEqual(m_eq.lost_total, [1])
        self.assertTrue(np.isnan(m_eq.DA_at_tfinal[0]))

    def test_vram_budget_floor_eval_sizing_and_oom_backoff(self):
        # Default budget never exceeds free_bytes even on small or zero free VRAM.
        with mock.patch.object(
            firm3dpp, "cuda_mem_get_info", return_value=(4096, 1024 * 1024)
        ):
            budget = catapult_tracing._resolve_wba_vram_budget(None)
            self.assertEqual(budget, 2048)
        with mock.patch.object(
            firm3dpp, "cuda_mem_get_info", return_value=(0, 1024 * 1024)
        ):
            self.assertEqual(catapult_tracing._resolve_wba_vram_budget(None), 0)

        # Float ns must fail _warm_wba_radial_cells pre-check before native calls.
        class _FakeFloatNs:
            ns = 2.0
            srange = (0.0, 1.0, 7)
            field = equilibrium("vac")
            vacuum = True
            field_type = "vac"

        with self.assertRaises(ValueError):
            _warm_wba_radial_cells(
                _FakeFloatNs(), None, perturbed=False, need_I=False, label="test"
            )

        # Eval output buffers (n_evals * 32) bound batch size, and OOM halves chunks.
        chunk_sizes = []
        oom_once = {"raised": False}

        def fake_execute(indices, current):
            chunk_sizes.append(len(indices))
            if len(indices) > 1 and not oom_once["raised"]:
                oom_once["raised"] = True
                raise RuntimeError("cudaMalloc(peta_buf_d): out of memory")
            n = len(indices)
            return (
                np.zeros((n, 7), dtype=np.float64),
                np.zeros((n, 0, 7), dtype=np.float64),
                np.zeros(n, dtype=np.int32),
                np.ones(n, dtype=np.int32),
                np.zeros(n, dtype=np.int32),
                np.zeros((n, 100), dtype=np.float64),
                np.zeros((n, 100), dtype=np.float64),
                np.zeros((n, 100), dtype=np.float64),
                np.zeros((n, 100), dtype=np.float64),
                np.zeros((n, 12), dtype=np.float64),
            )

        # With n_evals=100, fixed_bytes >= 3456; budget=7500 forces batch_size <= 2.
        out = catapult_tracing._wba_run_batches(
            fake_execute,
            nparticles=4,
            max_hits=0,
            n_evals=100,
            tmax_arr=np.full(4, 1e-6),
            dt_save=1e-6,
            eval_mode=0,
            record_energy=False,
            max_samples=2,
            vram_budget_bytes=7500,
        )
        self.assertEqual(out[0].shape, (4, 7))
        self.assertTrue(oom_once["raised"])
        self.assertLessEqual(max(chunk_sizes), 2)
        self.assertIn(1, chunk_sizes)

    def test_cached_table_empty_batch_bindings(self):
        eq = equilibrium("vac")
        cfield = CatapultBoozerField(eq, RES, RES, RES, precision="double")
        psip = cfield.psip_cells()
        self.set_gpu()
        with cfield._launch_quad_pts() as tbl:
            out = firm3dpp.boozer_wba_gpu_tracing_with_table(
                tbl,
                cfield.srange,
                cfield.trange,
                cfield.zrange,
                psip,
                None,
                np.empty((0, 4), dtype=np.float64),
                MASS,
                CHARGE,
                V0,
                np.empty(0, dtype=np.float64),
                np.empty(0, dtype=np.float64),
                1e-8,
                np.empty(0, dtype=np.float64),
                np.empty(0, dtype=np.float64),
                cfield.psi0,
                0,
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
                1e-6,
                16,
                1,
                0,
                0,
                -1,
                0,
                [-1],
                1,
                0.0,
                False,
            )
            self.assertEqual(out[0].shape, (0, 7))
            self.assertEqual(out[5].shape, (0, 1))

    def test_python_wba_raw_dispatch_rejects_nonfinite_table(self):
        class RawTable(np.ndarray):
            pass

        cfield = CatapultBoozerField(
            _analytic_equilibrium(), 4, 4, 4, precision="double"
        )
        raw = cfield.quad_info.copy().view(RawTable)
        cfield.quad_info = raw
        self.assertIs(cfield.quad_info, raw)
        self.set_gpu()

        def trace():
            return trace_wba_boozer_gpu(
                cfield,
                np.array([[0.5, 0.0, 0.0]]),
                np.array([0.5 * V0]),
                tmax=0.0,
                dt_save=1e-6,
                helicity_M=1,
                helicity_N=0,
            )

        self.assertEqual(trace()[0].shape, (1, 7))
        raw[-1, -1, -1] = np.nan
        with self.assertRaisesRegex(ValueError, "quad_pts.*finite"):
            trace()

    def test_cached_wba_checks_contract_even_for_empty_batches(self):
        cfield = CatapultBoozerField(
            _analytic_equilibrium(), 4, 4, 4, precision="double"
        )
        self.set_gpu()
        with cfield.device_table() as table:
            launch = functools.partial(_launch_native_wba, cfield, table=table)
            empty_launch = functools.partial(
                launch,
                nparticles=0,
                stz_init=np.empty((0, 3)),
                vtang=np.empty(0),
                tmax=np.empty(0),
            )
            _assert_empty_wba_contract(self, empty_launch)
            with self.assertRaisesRegex(ValueError, "dt_in.*positive"):
                empty_launch(dt_in=np.array([0.0]))

            nonempty_launch = functools.partial(
                launch,
                nparticles=1,
                stz_init=np.array([[0.5, 0.0, 0.0]]),
                vtang=np.array([0.5 * V0]),
                tmax=np.zeros(1),
            )
            for message, override in (
                (r"\bq\b", {"q": 0.0}),
                ("psi0", {"psi0": 0.0}),
                ("dt_in.*positive", {"dt_in": np.array([0.0])}),
            ):
                with (
                    self.subTest(invalid=override),
                    self.assertRaisesRegex(ValueError, message),
                ):
                    nonempty_launch(**override)

    @unittest.skipUnless(
        _LEGACY_GPU_INTERPOLATION is not None,
        "legacy test_gpu_interpolation binding is not available",
    )
    def test_legacy_gpu_interpolation_accepts_readonly_locations(self):
        eq = _analytic_equilibrium()
        cfield = CatapultBoozerField(eq, 4, 4, 4, precision="double")
        loc = np.array([[0.35, 0.45, 0.6], [0.7, 2.0 * math.pi - 0.45, 1.2]])
        original = loc.copy()
        loc.flags.writeable = False
        eq.set_points(original)
        expected = np.hstack((eq.modB(), eq.modB_derivs(), eq.G(), eq.iota()))

        self.set_gpu()
        values = _LEGACY_GPU_INTERPOLATION(
            cfield.quad_info,
            cfield.srange,
            cfield.trange,
            cfield.zrange,
            loc,
            "boozer_vacuum",
            len(loc),
        )
        self.assertEqual(values.shape, (expected.size,))
        self.assertTrue(np.isfinite(values).all())
        np.testing.assert_allclose(values, expected.ravel(), atol=5e-5, rtol=0)
        np.testing.assert_array_equal(loc, original)
        self.assertFalse(loc.flags.writeable)

    def test_large_periodic_phase_localizes_same_stop(self):
        cfield = CatapultBoozerField(
            _analytic_equilibrium(), 4, 4, 4, precision="double"
        )
        self.set_gpu()
        phase = 1e20
        reduced = math.fmod(phase, 2.0 * math.pi)
        tmax = 1e-9
        omega = 2.0 * math.pi / tmax
        stz = np.array([[0.5, 0.2, 0.0]])
        vpar = np.array([0.5 * V0])

        def trace(target):
            endpoints, hits, counts, *_ = trace_wba_boozer_gpu(
                cfield,
                stz,
                vpar,
                tmax=tmax,
                dt_save=tmax / 16,
                helicity_M=1,
                helicity_N=0,
                phases=[target],
                n_zetas=[0.0],
                m_thetas=[0.0],
                omegas=[-omega],
                max_hits=4,
                phases_stop=True,
            )
            np.testing.assert_array_equal(counts, [1])
            hit = hits[0, 0]
            self.assertEqual(hit[1], 0.0)
            np.testing.assert_allclose(hit[0], reduced / omega, rtol=1e-12, atol=0)
            np.testing.assert_allclose(endpoints[0, 0], hit[0], rtol=1e-12, atol=0)
            # Native endpoints store (s cos(theta), s sin(theta)).
            radius = math.hypot(*endpoints[0, 1:3])
            np.testing.assert_allclose(radius, hit[2], rtol=1e-12, atol=1e-12)
            return endpoints, hit

        expected_endpoints, expected_hit = trace(reduced)
        endpoints, hit = trace(phase)
        np.testing.assert_array_equal(endpoints, expected_endpoints)
        np.testing.assert_array_equal(hit, expected_hit)

    def test_radial_exit_and_reentry_within_one_accepted_step(self):
        cfield = CatapultBoozerField(
            _analytic_equilibrium(), 4, 12, 4, precision="double"
        )
        step = 2e-8
        s0, theta0 = 0.5, math.pi - 0.025
        stz = np.array([[s0 * math.cos(theta0), s0 * math.sin(theta0), 0.0]])
        launch = functools.partial(
            _launch_native_wba,
            cfield,
            nparticles=1,
            stz_init=stz,
            vtang=np.array([0.5 * V0]),
            tmax=np.array([step]),
            dt_in=np.array([step]),
            dt_save=step / 8,
            tol=1e-4,
            max_hits=8,
        )
        self.set_gpu()

        # The orbit turns radially just after the start. Sample the dense
        # trajectory at the excursion and at the old fixed wall probes.
        fractions = np.array([0.1, 0.25, 0.5, 0.75])
        control_end, control_hits, control_counts, *_ = launch(
            phases=2.0 * math.pi * fractions,
            n_zetas=[0.0] * 4,
            m_thetas=[0.0] * 4,
            omegas=[-2.0 * math.pi / step] * 4,
        )
        np.testing.assert_array_equal(control_counts, [4])
        np.testing.assert_allclose(
            control_hits[0, :4, 0], fractions * step, rtol=1e-12, atol=0
        )
        np.testing.assert_allclose(control_end[0, 0], step, rtol=1e-12, atol=0)
        wall = 0.500005
        self.assertLess(s0, wall)
        self.assertGreater(control_hits[0, 0, 2], wall)
        self.assertTrue(np.all(control_hits[0, 1:4, 2] < wall))
        self.assertLess(math.hypot(*control_end[0, 1:3]), wall)

        endpoints, hits, counts, *_ = launch(s_max=wall)
        np.testing.assert_array_equal(counts, [1])
        t_hit, hit_index, s_hit = hits[0, 0, :3]
        self.assertEqual(hit_index, -1.0)
        self.assertGreater(t_hit, 0.0)
        self.assertLess(t_hit, fractions[0] * step)
        np.testing.assert_allclose(s_hit, wall, rtol=0, atol=1e-12)
        np.testing.assert_allclose(endpoints[0, 0], t_hit, rtol=1e-12, atol=0)
        radius = math.hypot(*endpoints[0, 1:3])
        np.testing.assert_allclose(radius, s_hit, rtol=1e-12, atol=1e-12)


class TestGpuWbaRound4Regressions(GpuWbaTestCase):
    def test_native_wba_validation_parity_raw_and_cached(self):
        eq = equilibrium("vac")
        cfield = CatapultBoozerField(eq, RES, RES, RES, precision="double")
        self.set_gpu()
        stz = np.array([[0.3, 0.0, 0.0]], dtype=np.float64)
        vtang = np.array([0.5 * V0], dtype=np.float64)
        empty_stz = np.empty((0, 3), dtype=np.float64)
        empty = np.empty(0, dtype=np.float64)
        cases = (
            ("negative tmax", {"tmax": np.array([-1.0])}),
            ("NaN tmax", {"tmax": np.array([np.nan])}),
            ("fractional helicity", {"helicity_M": 1.5}),
            ("negative eval index", {"eval_indices": [-2]}),
            (
                "hits_per_map overflow",
                {
                    "eval_mode": 1,
                    "eval_indices": [0],
                    "hits_per_map": 2**31,
                    "seg_tmax": 1e-4,
                },
            ),
            ("invalid eval_mode", {"eval_mode": -2}),
        )
        with cfield._launch_quad_pts() as table:
            for label, overrides in cases:
                with self.subTest(label=label):
                    nparticles = 1 if "tmax" in overrides else 0
                    kwargs = {
                        "nparticles": nparticles,
                        "stz_init": stz if nparticles else empty_stz,
                        "vtang": vtang if nparticles else empty,
                        "tmax": empty,
                        "eval_indices": [-1],
                    }
                    kwargs.update(overrides)
                    for table_arg in (None, table):
                        with self.assertRaises(ValueError):
                            _launch_native_wba(
                                cfield, table=table_arg, **kwargs
                            )

    def test_long_nominal_early_stop_eval_mode_zero(self):
        eq = equilibrium("vac")
        cfield = CatapultBoozerField(eq, RES, RES, RES, precision="double")
        stz = np.array([[0.3, 0.2, 0.0]], dtype=np.float64)
        vpar = np.array([0.5 * V0], dtype=np.float64)
        self.set_gpu()
        out = trace_wba_boozer_gpu(
            cfield,
            stz,
            vpar,
            tmax=3000.0,
            dt_save=1e-6,
            helicity_M=1,
            helicity_N=0,
            helicity_Mp=0,
            helicity_Np=-1,
            eval_mode=0,
            eval_indices=[0],
            phases=[0.0],
            n_zetas=[1.0],
            m_thetas=[0.0],
            omegas=[0.0],
            max_hits=1,
            phases_stop=True,
            Ekin=EKIN,
            tol=1e-9,
        )
        self.assertGreaterEqual(int(out[3][0]), 1)
        self.assertLess(int(out[3][0]), 2**31)

    def test_interior_wall_crossing_precedes_phase_stop(self):
        eq = equilibrium("vac")
        cfield = CatapultBoozerField(eq, RES, RES, RES, precision="double")
        s0 = 0.985
        theta0 = 1.5
        zeta0 = 0.4
        vpar0 = 0.05 * V0
        stz = np.array([[s0, theta0, zeta0]], dtype=np.float64)
        vpar = np.array([vpar0], dtype=np.float64)
        self.set_gpu()
        base = trace_wba_boozer_gpu(
            cfield,
            stz,
            vpar,
            tmax=1e-3,
            dt_save=1e-7,
            helicity_M=1,
            helicity_N=0,
            helicity_Mp=0,
            helicity_Np=-1,
            eval_mode=0,
            eval_indices=[-1],
            max_hits=1,
            Ekin=EKIN,
            tol=1e-9,
        )
        baseline_count = int(base[2][0])
        self.assertGreaterEqual(baseline_count, 1)
        self.assertEqual(float(base[1][0, 0, 1]), -1.0)
        t_wall = float(base[1][0, 0, 0])
        self.assertGreater(t_wall, 0.0)

        # Schedule the first time-only phase crossing just after the wall time.
        # If the crossing lands in the same accepted step, the wall still wins;
        # if it lands after the step, the particle has already stopped.
        omega = 2.0 * np.pi / (t_wall + max(1e-12, 0.05 * t_wall))
        out = trace_wba_boozer_gpu(
            cfield,
            stz,
            vpar,
            tmax=1e-3,
            dt_save=1e-7,
            helicity_M=1,
            helicity_N=0,
            helicity_Mp=0,
            helicity_Np=-1,
            eval_mode=0,
            eval_indices=[-1],
            phases=[0.0],
            n_zetas=[0.0],
            m_thetas=[0.0],
            omegas=[omega],
            max_hits=4,
            phases_stop=True,
            Ekin=EKIN,
            tol=1e-9,
        )
        count = int(out[2][0])
        self.assertEqual(count, 1)
        self.assertEqual(float(out[1][0, 0, 1]), -1.0)
        for endpoints, hits, *_ in (base, out):
            np.testing.assert_allclose(
                endpoints[0, 0], hits[0, 0, 0], rtol=1e-12, atol=0
            )
            radius = math.hypot(*endpoints[0, 1:3])
            np.testing.assert_allclose(radius, hits[0, 0, 2], rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(hits[0, 0, 2], 1.0, rtol=0.0, atol=1e-12)

        eq.set_points(stz)
        modB0 = float(eq.modB()[0, 0])
        mu_per_mass = (V0**2 - vpar0**2) / (2.0 * modB0)
        m_eq = MapEquilibrium.__new__(MapEquilibrium)
        m_eq.B0 = eq
        m_eq.comm = None
        m_eq.verbose = False
        m_eq.savedata = False
        m_eq.solver_options = {}
        m_eq.tol = 1e-9
        m_eq.mass = MASS
        m_eq.charge = CHARGE
        m_eq.Ekin = EKIN
        m_eq.helicity_M = 1
        m_eq.helicity_N = 0
        m_eq.helicity_Mp = 0
        m_eq.helicity_Np = -1
        m_eq.tmax = 10.0 * t_wall
        m_eq.min_timestep = max(1e-8, 0.01 * t_wall)
        m_eq.min_DA_time = 10.0 * t_wall
        m_eq.plot_s = True
        m_eq.WBA_transit_indicies = [0]
        m_eq.s = [s0]
        m_eq.thetas = [theta0]
        m_eq.zetas = [zeta0]
        m_eq.vpar = [vpar0]
        m_eq.mu = [MASS * mu_per_mass]
        m_eq.trace_particles(load_files=False)
        self.assertEqual(m_eq.lost_total, [1])
        self.assertTrue(np.isnan(m_eq.DA_at_tfinal[0]))

    def test_single_convergence_point_returns_one_entry(self):
        eq = equilibrium("vac")
        self.set_gpu()
        pp = PassingPoincare(
            eq,
            lam=0.05,
            sign_vpar=1,
            mass=MASS,
            charge=CHARGE,
            Ekin=EKIN,
            s_init=[0.3],
            thetas_init=[0.2],
            Nmaps=4,
            tmax=1e-4,
            helicity_M=1,
            helicity_N=0,
            chaos_detection=True,
            nconvergence_points=1,
            solver_options={"tol": 1e-9, "axis": 0},
        )
        self.assertEqual(pp.WBA_transit_steps, [3])
        self.assertEqual(len(pp.DA_all), 1)
        self.assertEqual(len(pp.DA_all[0]), 1)

        m_eq = MapEquilibrium(
            eq,
            MASS,
            CHARGE,
            EKIN,
            helicity_N=0,
            helicity_M=1,
            ns_points=1,
            particles_per_surface=1,
            nlambda_points=1,
            s_lims=[0.3, 0.5],
            savedata=False,
            tmax=2e-5,
            min_timestep=1e-6,
            nconvergence_points=1,
            tol=1e-9,
        )
        self.assertEqual(m_eq.WBA_transit_indicies, [19])
        self.assertEqual(len(m_eq.convergence_DAs), 1)
        self.assertEqual(len(m_eq.convergence_DAs[0]), 1)


if HAS_HYPOTHESIS:

    class _WbaGenerationStateMachine(RuleBasedStateMachine):
        """Exercise mutable-equilibrium, wrapper, and cache lifecycles."""

        def __init__(self):
            super().__init__()
            self.ba = _analytic_equilibrium(iota0=0.3, iota1=0.07)
            self.interp = bmf.InterpolatedBoozerField(
                self.ba,
                3,
                ns_interp=4,
                ntheta_interp=4,
                nzeta_interp=4,
            )
            self.fields = []

        @rule(iota0=st.floats(min_value=0.1, max_value=0.9))
        def mutate_iota0(self, iota0):
            self.ba.set_iota0(iota0)

        @rule(
            qty=st.sampled_from(
                ("modB", "modB_derivs", "G", "iota", "psip")
            )
        )
        def warm_qty(self, qty):
            getattr(self.interp, qty)()

        @rule(ns=st.integers(min_value=1, max_value=2))
        def build_catapult(self, ns):
            try:
                cfield = CatapultBoozerField(
                    self.interp, ns, ns, ns, precision="double"
                )
            except ValueError:
                return
            self.fields.append((cfield, cfield.psip_cells().copy()))

        @rule()
        def read_psip_cells(self):
            for cfield, snapshot in self.fields:
                self._check(cfield, snapshot)

        @rule()
        def clear_cache(self):
            firm3d.clear_gpu_field_cache()

        @staticmethod
        def _check(cfield, snapshot):
            _check_table_generation_consistent(cfield, snapshot)

        @invariant()
        def generations_stay_consistent(self):
            for cfield, snapshot in self.fields:
                self._check(cfield, snapshot)


    class TestWbaHypothesisContracts(unittest.TestCase):
        @classmethod
        def setUpClass(cls):
            eq = _analytic_equilibrium()
            cls.cfield = CatapultBoozerField(
                eq, 4, 4, 4, precision="double"
            )

        @settings(max_examples=25, deadline=None)
        @given(
            bad_eval=st.sampled_from([-2, 2, True]),
            bad_hits=st.sampled_from([0, -1, 2**31]),
            bad_helicity=st.sampled_from([1.5, -0.5, np.nan]),
            bad_index=st.sampled_from([-2, -3]),
            bad_tmax=st.sampled_from([-1.0, np.nan, np.inf]),
            selector=st.sampled_from(
                ("eval_mode", "hits", "helicity", "index", "tmax")
            ),
        )
        def test_empty_batch_python_native_contract_matrix(
            self,
            bad_eval,
            bad_hits,
            bad_helicity,
            bad_index,
            bad_tmax,
            selector,
        ):
            if not HAS_WBA:
                self.skipTest("native WBA binding is not available")
            cfield = self.cfield
            stz_empty = np.empty((0, 3), dtype=np.float64)
            empty = np.empty(0, dtype=np.float64)
            stz = stz_empty
            vtang = empty
            tmax_native = empty
            tmax_python = 1e-6
            python_kw = {
                "tmax": tmax_python,
                "dt_save": 1e-6,
                "helicity_M": 1,
                "helicity_N": 0,
                "helicity_Mp": 0,
                "helicity_Np": -1,
                "eval_mode": 0,
                "eval_indices": [-1],
                "hits_per_map": 1,
                "Ekin": EKIN,
            }
            native_kw = {
                "nparticles": 0,
                "stz_init": stz_empty,
                "vtang": empty,
                "tmax": empty,
                "helicity_M": 1,
                "helicity_N": 0,
                "helicity_Mp": 0,
                "helicity_Np": -1,
                "eval_mode": 0,
                "eval_indices": [-1],
                "hits_per_map": 1,
            }
            if selector in ("eval_mode", "hits"):
                for kwargs in (python_kw, native_kw):
                    kwargs.update(eval_mode=1, eval_indices=[0], seg_tmax=1e-4)
                    if selector == "eval_mode":
                        kwargs["eval_mode"] = bad_eval
                    else:
                        kwargs["hits_per_map"] = bad_hits
            elif selector == "helicity":
                python_kw["helicity_M"] = bad_helicity
                native_kw["helicity_M"] = float(bad_helicity)
            elif selector == "index":
                python_kw["eval_indices"] = [bad_index]
                native_kw["eval_indices"] = [bad_index]
            else:
                stz = np.array([[0.5, 0.0, 0.0]], dtype=np.float64)
                vtang = np.array([0.5 * V0], dtype=np.float64)
                tmax_native = np.array([bad_tmax], dtype=np.float64)
                python_kw["tmax"] = bad_tmax
                native_kw["nparticles"] = 1
                native_kw["stz_init"] = stz
                native_kw["vtang"] = vtang
                native_kw["tmax"] = tmax_native
            invalid_parameter = {
                "eval_mode": "eval_mode",
                "hits": "hits_per_map",
                "helicity": "helicity_M",
                "index": "eval_indices",
                "tmax": "tmax",
            }[selector]
            with self.assertRaisesRegex(ValueError, invalid_parameter):
                trace_wba_boozer_gpu(cfield, stz, vtang, **python_kw)
            with self.assertRaisesRegex(ValueError, invalid_parameter):
                _launch_native_wba(cfield, **native_kw)

        def test_stateful_mutable_generation_lifecycle(self):
            run_state_machine_as_test(
                _WbaGenerationStateMachine,
                settings=settings(
                    max_examples=25,
                    stateful_step_count=10,
                    deadline=None,
                ),
            )

else:

    @unittest.skip("hypothesis is not installed")
    class TestWbaHypothesisContracts(unittest.TestCase):
        def test_hypothesis_not_installed(self):
            pass


if __name__ == "__main__":
    unittest.main()
