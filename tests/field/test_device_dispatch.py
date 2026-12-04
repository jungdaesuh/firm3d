"""Device dispatch of the high-level Boozer tracers; parity tests need CUDA."""

import functools
import threading
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import firm3d
import firm3dpp
from firm3d._core import device
from firm3d.catapult import field as catapult_field
from firm3d.field import boozermagneticfield as bmf
from firm3d.field import collisions, tracing
from firm3d.util import constants as const

HAS_CUDA = hasattr(firm3dpp, "boozer_gpu_tracing")
BOOZMN = Path(__file__).parents[2] / "examples/inputs/boozmn_aten_rescaled_low_res.nc"
KINDS = ("", "saw_", "saw_nok_", "collision_")
KERNELS = [f"boozer_{kind}gpu_tracing" for kind in KINDS]
V0 = np.sqrt(2 * const.FUSION_ALPHA_PARTICLE_ENERGY / const.ALPHA_PARTICLE_MASS)
STZ = np.array([[0.3, 0.1, 0.2], [0.5, 2.0, 1.0]])
VPAR = V0 * np.array([0.6, -0.4])
TMAX = 1e-6


def background(density):
    return collisions.ThermalBackground(
        lambda s: density, lambda s: 1e4, 2 * const.PROTON_MASS, const.ELEMENTARY_CHARGE
    )


def analytic_field(**kwargs):
    base = bmf.BoozerAnalytic(0.0, 1.0, 0, 1.1, 0.8, 0.4)
    grid = {"ns_interp": 2, "ntheta_interp": 2, "nzeta_interp": 2}
    return bmf.InterpolatedBoozerField(base, 1, **grid, **kwargs)


@functools.cache
def shipped_field(field_type):
    bri = bmf.BoozerRadialInterpolant(
        str(BOOZMN), 3, enforce_vacuum=field_type == "vac", no_K=field_type == "nok"
    )
    grid = {"ns_interp": 15, "ntheta_interp": 15, "nzeta_interp": 15}
    field = bmf.InterpolatedBoozerField(bri, 3, **grid)
    assert field.field_type == field_type
    return field


def wave(field):
    return bmf.ShearAlfvenHarmonic(1e2, 1, 1, 1e5, 0.0, field)


def moments(field):
    field.set_points(np.ascontiguousarray(STZ))
    return (V0**2 - VPAR**2) / (2 * field.modB()[:, 0])


def run_boozer(field, tmax=TMAX, **kwargs):
    kwargs.setdefault("forget_exact_path", True)
    kwargs.update(tmax=tmax, tol=1e-8)
    return tracing.trace_particles_boozer(field, STZ, VPAR, **kwargs)


def run_perturbed(field, tmax=TMAX, **kwargs):
    kwargs.setdefault("forget_exact_path", True)
    kwargs.update(tmax=tmax, tol=1e-8)
    args = (wave(field), STZ, VPAR, moments(field))
    return tracing.trace_particles_boozer_perturbed(*args, **kwargs)


def run_collisions(field, tmax=TMAX, density=1e20, **kwargs):
    return collisions.trace_particles_boozer_with_collisions(
        field, STZ, VPAR, background(density), tmax=tmax, tol=1e-8, **kwargs
    )


RUNNERS = (run_boozer, run_perturbed, run_collisions)


class DispatchTestCase(unittest.TestCase):
    def setUp(self):
        device._reset_state()
        firm3d.clear_gpu_field_cache()
        self.addCleanup(device._reset_state)

    def patch(self, target, name, **kwargs):
        patcher = mock.patch.object(target, name, **kwargs)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def fake_kernels(self, side_effect):
        """Stand in for the CUDA bindings, so dispatch runs in CPU-only builds."""
        kwargs = {"create": True, "side_effect": side_effect}
        return [self.patch(firm3dpp, name, **kwargs) for name in KERNELS]


class TestDispatchWithoutCuda(DispatchTestCase):
    def setUp(self):
        super().setUp()
        self.kernels = self.fake_kernels(AssertionError("CUDA kernel launched"))

    def test_zero_tmax_matches_cpu_without_launching(self):
        field = analytic_field()
        saving = (run_boozer, {"forget_exact_path": False})
        for run, kwargs in [(run, {}) for run in RUNNERS] + [saving]:
            with self.subTest(run=run.__name__, **kwargs):
                firm3d.set_device("cpu")
                cpu = run(field, tmax=0.0, **kwargs)
                firm3d.set_device("gpu")
                gpu = run(field, tmax=0.0, **kwargs)
                for expected, actual in zip(cpu, gpu):
                    self.assertEqual(len(actual), len(expected))
                    for a, b in zip(actual, expected):
                        self.assertEqual(a.shape, b.shape)
                        np.testing.assert_allclose(a, b)
        for kernel in self.kernels:
            kernel.assert_not_called()

    def test_unsupported_options_fail_closed(self):
        field = analytic_field()
        firm3d.set_device("gpu")
        wide = {"forget_exact_path": False, "tmax": np.array([1e-6, 2e-6])}
        events = [
            {"phases": np.array([0.0])}, {"vpars": [0.0]}, {"axis": 1},
            {"stopping_criteria": [tracing.MaxToroidalFluxStoppingCriterion(0.5)]},
            {"stopping_criteria": [tracing.IterationStoppingCriterion(10)]},
            {"DP_hmin": 1e-10},
            {"abstol": 1e-8, "reltol": 1e-9},
        ]  # fmt: skip
        cases = [(r, k, NotImplementedError) for r in RUNNERS[:2] for k in events]
        cases += [
            (run_boozer, {"mode": "full"}, ValueError),
            (run_boozer, {"dt": 1e-9}, NotImplementedError),
            (run_boozer, wide, NotImplementedError),
            (
                run_boozer,
                {
                    "ODE_solver": "symplectic",
                    "stopping_criteria": [tracing.IterationStoppingCriterion(10)],
                },
                NotImplementedError,
            ),
            (run_perturbed, {"ODE_solver": "symplectic"}, NotImplementedError),
            (run_perturbed, {"mode": "full"}, ValueError),
            (run_perturbed, {"forget_exact_path": False}, NotImplementedError),
            (run_perturbed, {"dt_max": 1e-8}, NotImplementedError),
            (run_collisions, {"mode": "full"}, ValueError),
            (run_collisions, {"axis": 1}, NotImplementedError),
            (run_collisions, {"DP_hmin": 1e-10}, NotImplementedError),
            (run_collisions, {"tmax": -1.0}, ValueError),
        ]  # fmt: skip
        for run, kwargs, error in cases:
            with self.subTest(run=run.__name__, **kwargs), self.assertRaises(error):
                run(field, **kwargs)
        firm3d.set_device("gpu", precision="single")
        with self.assertRaisesRegex(ValueError, "double precision"):
            run_collisions(field)
        for kernel in self.kernels:
            kernel.assert_not_called()

    def test_table_is_built_once_across_traces(self):
        field = analytic_field()
        firm3d.set_device("gpu")
        wrapped = catapult_field.boozer_interpolant
        build = self.patch(catapult_field, "boozer_interpolant", wraps=wrapped)
        run_boozer(field, tmax=0.0)
        run_boozer(field, tmax=0.0)
        build.assert_called_once()


class ThreadComm:
    """Two-rank communicator over threads; a rank left waiting times out."""

    size = 2

    def __init__(self):
        self.barrier = threading.Barrier(self.size, timeout=30)
        self.slots = [None] * self.size

    @property
    def rank(self):
        return int(threading.current_thread().name)

    def allgather(self, value):
        self.slots[self.rank] = value
        self.barrier.wait()
        gathered = list(self.slots)
        self.barrier.wait()
        return gathered


def run_two_ranks(run, fields):
    comm = ThreadComm()
    errors = [None, None]

    def target(rank):
        try:
            run(fields[rank], comm=comm)
        except Exception as exc:
            errors[rank] = exc

    threads = [threading.Thread(target=target, args=(r,), name=str(r)) for r in (0, 1)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return errors


class TestMpiErrorSymmetry(DispatchTestCase):
    def assert_both_ranks_report_rank_0(self, errors, cause):
        for error in errors:
            self.assertIsInstance(error, RuntimeError)
            self.assertIn("first failure on rank 0", str(error))
            self.assertIn(cause, str(error))

    def test_launch_failure_reaches_the_peer(self):
        def launch(**kwargs):
            if threading.current_thread().name == "0":
                raise MemoryError("device out of memory")
            columns = 8 if "backgrounds" in kwargs else 7
            return np.zeros((kwargs["nparticles"], columns))

        self.fake_kernels(launch)
        firm3d.set_device("gpu")
        field = analytic_field()
        for run in RUNNERS:
            with self.subTest(run=run.__name__):
                errors = run_two_ranks(run, [field, field])
                self.assert_both_ranks_report_rank_0(errors, "device out of memory")

    def test_setup_failure_reaches_the_peer(self):
        self.fake_kernels(AssertionError("CUDA kernel launched"))
        firm3d.set_device("gpu")
        fields = [analytic_field(stellsym=False), analytic_field()]
        for run in RUNNERS:
            with self.subTest(run=run.__name__):
                errors = run_two_ranks(run, fields)
                self.assert_both_ranks_report_rank_0(errors, "NotImplementedError")


@unittest.skipUnless(HAS_CUDA, "firm3d was built without CUDA")
class TestGpuParity(DispatchTestCase):
    def trace_both(self, run, field, precision="double", **kwargs):
        """Run GPU first, then CPU to each particle's actual GPU stop time."""
        real = {name: getattr(firm3dpp, name) for name in KERNELS}
        spies = [self.patch(firm3dpp, n, wraps=f) for n, f in real.items()]
        firm3d.set_device("gpu", precision=precision)
        gpu = run(field, **kwargs)
        self.assertTrue(any(spy.called for spy in spies))
        for spy in spies:
            spy.reset_mock()
        firm3d.set_device("cpu")
        cpu_tys = [
            run(field, tmax=float(ty[-1, 0]), **kwargs)[0][i]
            for i, ty in enumerate(gpu[0])
        ]
        self.assertFalse(any(spy.called for spy in spies))
        firm3d.set_device("gpu", precision=precision)
        return (cpu_tys, None), gpu

    def assert_states_close(self, cpu, gpu, tol, min_t=TMAX):
        """Compare final (s, theta, zeta, vpar) at matched GPU stop time."""

        def state(res_tys):
            _, s, theta, zeta, vpar = np.array([ty[-1][:5] for ty in res_tys]).T
            x, y = s * np.cos(theta), s * np.sin(theta)
            return np.column_stack((x, y, np.cos(zeta), np.sin(zeta), vpar / V0))

        np.testing.assert_allclose(state(gpu), state(cpu), rtol=0, atol=tol)
        for actual in gpu:
            self.assertGreaterEqual(actual[-1, 0], min_t * (1 - 1e-6))

    def test_equilibrium(self):
        for field_type in ("vac", ""):
            for precision, tol in (("double", 1e-4), ("single", 1e-3)):
                with self.subTest(field_type=field_type, precision=precision):
                    (cpu, _), (gpu, hits) = self.trace_both(
                        run_boozer, shipped_field(field_type), precision
                    )
                    self.assertEqual([ty.shape for ty in gpu], [(2, 5)] * 2)
                    self.assertEqual([hit.size for hit in hits], [0, 0])
                    self.assert_states_close(cpu, gpu, tol)

    def test_perturbed(self):
        for field_type in ("vac", "nok"):
            with self.subTest(field_type=field_type):
                field = shipped_field(field_type)
                (cpu, _), (gpu, _) = self.trace_both(run_perturbed, field)
                self.assertEqual([ty.shape for ty in gpu], [(2, 6)] * 2)
                self.assert_states_close(cpu, gpu, 1e-4)
                for ty in gpu:
                    np.testing.assert_array_equal(ty[:, 5], ty[:, 0])
                # particles born outside the boundary give hit rows
                outside = STZ + np.array([0.8, 0.0, 0.0])
                args = (wave(field), outside, VPAR, moments(field), TMAX)
                _, hits = tracing.trace_particles_boozer_perturbed(
                    *args, forget_exact_path=True
                )
                self.assertEqual([hit.shape for hit in hits], [(1, 7)] * 2)

    def test_per_particle_tmax(self):
        tmax = np.array([0.0, TMAX])
        field = shipped_field("vac")
        for run, kwargs in zip(RUNNERS, ({}, {}, {"density": 0.0})):
            with self.subTest(run=run.__name__):
                firm3d.set_device("gpu")
                res_tys, _ = run(field, tmax=tmax, **kwargs)
                self.assertEqual(res_tys[0].shape, res_tys[1].shape)
                np.testing.assert_array_equal(res_tys[0][0], res_tys[0][-1])
                firm3d.set_device("cpu")
                expected = run(field, tmax=float(res_tys[1][-1, 0]), **kwargs)[0][1]
                self.assert_states_close([expected], res_tys[1:], 1e-4)

    def test_collisions(self):
        field = shipped_field("vac")
        # with an empty background the collisional kernel follows the CPU orbit
        (cpu, _), (gpu, _) = self.trace_both(run_collisions, field, density=0.0)
        self.assertEqual([ty.shape for ty in gpu], [(2, 6)] * 2)
        self.assert_states_close(cpu, gpu, 1e-4)
        np.testing.assert_allclose([ty[-1, 5] for ty in gpu], V0, rtol=1e-4)
        res_tys, _ = run_collisions(field)
        self.assertTrue(all(np.isfinite(ty).all() for ty in res_tys))
        _, hits = collisions.trace_particles_boozer_with_collisions(
            field, STZ[:1] + [0.8, 0, 0], VPAR[:1], background(1e20), tmax=TMAX
        )
        self.assertEqual([hit.shape for hit in hits], [(1, 7)])
