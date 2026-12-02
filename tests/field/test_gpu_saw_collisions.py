"""GPU perturbed tracing with collisions: SAW fields, parity and validation."""

import functools
import threading
import unittest
from unittest import mock

import numpy as np

import firm3d
import firm3dpp
from firm3d.catapult.field import CatapultPerturbedBoozerField as CField
from firm3d.catapult.tracing import (
    trace_particles_boozer_perturbed_with_collisions_gpu as trace_gpu,
)
from firm3d.field import boozermagneticfield as bmf
from firm3d.field.collisions import (
    ThermalBackground,
    trace_particles_boozer_perturbed_with_collisions as trace,
)
from firm3d.field.tracing import MaxToroidalFluxStoppingCriterion as MaxFlux
from firm3d.util import constants as const

HAS_CUDA = hasattr(firm3dpp, "boozer_saw_collision_gpu_tracing")
FILE = "examples/inputs/boozmn_aten_rescaled_low_res.nc"
AE = "./examples/tracing_with_AE/ae.npy"
RES, TMAX = 15, 1e-6
V0 = np.sqrt(2 * const.FUSION_ALPHA_PARTICLE_ENERGY / const.ALPHA_PARTICLE_MASS)
STZ = np.array([[0.3, 0.4, 0.7], [0.5, 2.0, 1.2]])
KERNELS = ("boozer_saw_collision_gpu_tracing", "boozer_saw_nok_collision_gpu_tracing")
ZERO = ThermalBackground(
    lambda s: 0.0, lambda s: 1e3, 2 * const.PROTON_MASS, const.ELEMENTARY_CHARGE
)
DENSE = ThermalBackground(
    lambda s: 1e25, lambda s: 10e3, const.ELECTRON_MASS, -const.ELEMENTARY_CHARGE
)


@functools.cache
def fields(kind):
    vac = kind == "vac"
    bri = bmf.BoozerRadialInterpolant(FILE, 3, enforce_vacuum=vac, no_K=not vac)
    eq = bmf.InterpolatedBoozerField(
        bri, 3, ns_interp=RES, ntheta_interp=RES, nzeta_interp=RES
    )
    saw = bmf.ShearAlfvenWavesSuperposition.from_ae3d(
        bmf.AE3DEigenvector.load_from_numpy(filename=AE), eq, 5e-3, 1.7
    )
    return saw, CField(saw, RES, RES, RES)


def moments(saw, stz, vpar, scales=None):
    saw.B0.set_points(stz)
    B = np.abs(np.asarray(saw.B0.modB(), dtype=np.float64).reshape(-1))
    mus = (V0**2 - vpar**2) / (2 * B)
    if scales is not None:
        mus = mus * np.asarray(scales, dtype=np.float64)
    return mus, np.sqrt(vpar**2 + 2 * mus * B)


def state(tys):
    a = np.array([t[-1] for t in tys], dtype=np.float64)
    return np.column_stack(
        (a[:, 1] * np.cos(a[:, 2]), a[:, 1] * np.sin(a[:, 2]),
         np.cos(a[:, 3]), np.sin(a[:, 3]), a[:, 4] / V0, a[:, 5] / V0)
    )


def cpu_at(field, stz, vpar, mus, times):
    return [
        trace(field, stz[j:j+1], vpar[j:j+1], mus[j:j+1], ZERO,
              tmax=float(times[j]), tol=1e-8)[0][0]
        for j in range(len(stz))
    ]


@unittest.skipUnless(HAS_CUDA, "CUDA support not available")
class Base(unittest.TestCase):
    def setUp(self):
        firm3d.set_device("cpu")
        firm3d.clear_gpu_field_cache()
        firm3d.set_device("gpu", precision="double", resolution=RES)
        self.addCleanup(firm3d.set_device, "cpu")
        self.addCleanup(firm3d.clear_gpu_field_cache)
        self.spies = []
        for name in KERNELS:
            p = mock.patch.object(firm3dpp, name, wraps=getattr(firm3dpp, name))
            self.spies.append(p.start())
            self.addCleanup(p.stop)

    def use_cpu(self):
        firm3d.set_device("cpu")


class TestZeroDensityParity(Base):
    def test_vacuum_and_nok_match_cpu(self):
        vpar = 0.5 * V0 * np.ones(2)
        for kind in ("vac", "nok"):
            saw, cfield = fields(kind)
            mus, v0 = moments(saw, STZ, vpar)
            gpu, hits = trace(cfield, STZ, vpar, mus, ZERO, tmax=TMAX, tol=1e-8)
            self.assertTrue(any(spy.called for spy in self.spies))
            self.assertEqual([t.shape for t in gpu], [(2, 6)] * 2)
            self.assertEqual([h.shape for h in hits], [(0,)] * 2)
            speed = np.array([t[-1, 5] for t in gpu])
            self.assertGreater(np.max(np.abs(speed - v0)), 1e-6 * V0)
            for spy in self.spies:
                spy.reset_mock()
            self.use_cpu()
            cpu = cpu_at(saw, STZ, vpar, mus, [t[-1, 0] for t in gpu])
            self.assertFalse(any(spy.called for spy in self.spies))
            np.testing.assert_allclose(state(gpu), state(cpu), rtol=0, atol=1e-4)
            np.testing.assert_allclose(speed, [t[-1, 5] for t in cpu], rtol=1e-5)


class TestCollisions(Base):
    def test_seeds_reproduce_and_energy_slows(self):
        saw, cfield = fields("vac")
        rng = np.random.default_rng(0)
        stz = np.column_stack(
            (
                np.full(16, 0.3),
                rng.uniform(0, 2 * np.pi, 16),
                rng.uniform(0, 2 * np.pi, 16),
            )
        )
        vpar = 0.5 * V0 * np.ones(16)
        mus, v0 = moments(saw, stz, vpar)
        runs = []
        for seed in (7, 7, 8):
            out, _ = trace(
                cfield, stz, vpar, mus, DENSE, tmax=TMAX, tol=1e-8,
                rng_seed=seed,
            )
            runs.append(np.array([t[-1] for t in out]))
        self.assertTrue(np.all(np.isfinite(runs[0])))
        np.testing.assert_array_equal(runs[0], runs[1])
        self.assertTrue(np.any(runs[0] != runs[2]))
        self.assertLess(np.mean(runs[0][:, 5]), 0.98 * np.mean(v0))

        stz = np.array([[1.05, 0.1, 0.2], [1.1, 2.0, 1.0]])
        vpar = 0.5 * V0 * np.ones(2)
        mus, _ = moments(saw, stz, vpar)
        res, hits = trace(cfield, stz, vpar, mus, DENSE, tmax=TMAX, tol=1e-8)
        self.assertEqual([t.shape for t in res], [(2, 6)] * 2)
        self.assertEqual([h.shape for h in hits], [(1, 7)] * 2)
        for hit in hits:
            self.assertEqual(hit[0, 1], -1.0)
            self.assertGreaterEqual(hit[0, 2], 1.0)


class TestTimePaths(Base):
    def test_zero_tmax_does_not_launch(self):
        saw, cfield = fields("vac")
        vpar = V0 * np.array([0.5, -0.3, 0.8])
        stz = np.vstack((STZ, [[0.4, 1.0, 0.3]]))
        mus, v0 = moments(saw, stz, vpar, scales=[0.6, 1.4, 2.2])
        for fn in (trace, trace_gpu):
            res, hits = fn(cfield, stz, vpar, mus, ZERO, tmax=0.0, tol=1e-8)
            self.assertFalse(any(spy.called for spy in self.spies))
            self.assertEqual([t.shape for t in res], [(2, 6)] * 3)
            self.assertEqual([h.shape for h in hits], [(0,)] * 3)
            for ty, v0_j in zip(res, v0):
                np.testing.assert_array_equal(ty[0], ty[-1])
                self.assertEqual(ty[0, 0], 0.0)
                np.testing.assert_allclose(ty[:, 5], v0_j, rtol=1e-12)
        # Zero-duration stationary batch must not require positive speed.
        z_res, _ = trace(
            cfield, STZ, np.zeros(2), np.zeros(2), ZERO, tmax=0.0, tol=1e-8
        )
        np.testing.assert_array_equal([t[-1, 5] for t in z_res], [0.0, 0.0])
        # Mixed batch: stationary zero-tmax particle 0 must not block particle 1.
        vpar_mix = np.array([0.0, 0.5 * V0])
        mus_mix = np.array([0.0, mus[1]])
        for fn in (trace, trace_gpu):
            mix_res, _ = fn(
                cfield, STZ, vpar_mix, mus_mix, ZERO, tmax=[0.0, TMAX], tol=1e-8
            )
            np.testing.assert_array_equal(mix_res[0][:, 5], [0.0, 0.0])
            self.assertGreater(mix_res[1][-1, 0], 0.0)

        saw, cfield = fields("vac")
        vpar = 0.5 * V0 * np.ones(2)
        mus, v0 = moments(saw, STZ, vpar, scales=[0.7, 1.5])
        gpu, _ = trace(cfield, STZ, vpar, mus, ZERO, tmax=[0.0, TMAX], tol=1e-8)
        np.testing.assert_array_equal(gpu[0][0], gpu[0][-1])
        np.testing.assert_allclose(gpu[0][:, 5], v0[0], rtol=1e-12)
        self.use_cpu()
        cpu = cpu_at(saw, STZ[1:], vpar[1:], mus[1:], [gpu[1][-1, 0]])
        np.testing.assert_allclose(state(gpu[1:]), state(cpu), rtol=0, atol=1e-4)


class ThreadComm:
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


def run_two_ranks(run, args):
    comm, errors = ThreadComm(), [None, None]

    def target(rank):
        try:
            run(args[rank], comm=comm)
        except Exception as exc:
            errors[rank] = exc

    threads = [
        threading.Thread(target=target, args=(r,), name=str(r)) for r in (0, 1)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return errors


class TestValidation(Base):
    def assert_rank_0(self, errors, cause):
        for error in errors:
            self.assertIsInstance(error, RuntimeError)
            self.assertIn("first failure on rank 0", str(error))
            self.assertIn(cause, str(error))

    def test_fail_closed(self):
        saw, cfield = fields("vac")
        vpar = 0.5 * V0 * np.ones(2)
        mus, _ = moments(saw, STZ, vpar)
        single = CField(saw, RES, RES, RES, precision="single")
        cases = [
            ({"perturbed_field": single}, ValueError),
            ({"mus": -np.abs(mus)}, ValueError),
            ({"ode_solver": "symplectic"}, NotImplementedError),
            ({"DP_hmin": 1e-12}, NotImplementedError),
            ({"stopping_criteria": [MaxFlux(0.5)]}, NotImplementedError),
            ({"backgrounds": []}, ValueError),
            ({"mode": "gc"}, ValueError),
            ({"tmax": -1.0}, ValueError),
            ({"tmax": np.nan}, ValueError),
            ({"tol": np.nan}, ValueError),
            ({"parallel_speeds": np.array([np.nan, 0.0])}, ValueError),
            ({"mus": np.array([np.nan, 0.0])}, ValueError),
        ]
        base = {
            "perturbed_field": cfield, "stz_inits": STZ, "parallel_speeds": vpar,
            "mus": mus, "backgrounds": ZERO, "tmax": TMAX, "tol": 1e-8,
        }
        for overrides, error in cases:
            with self.subTest(overrides=overrides), self.assertRaises(error):
                trace(**dict(base, **overrides))
        for bad in (
            {"tmax": np.nan},
            {"dt": np.nan},
            {"Ekin": np.nan},
            {"tol": np.nan},
        ):
            with self.subTest(bad_gpu=bad), self.assertRaises(ValueError):
                trace_gpu(
                    cfield, STZ, vpar, mus, ZERO,
                    **dict({"tmax": TMAX, "tol": 1e-8}, **bad),
                )
        firm3d.set_device("gpu", precision="single")
        with self.assertRaisesRegex(ValueError, "double precision"):
            trace(saw, STZ, vpar, mus, ZERO, tmax=TMAX, tol=1e-8)

    def test_mpi_errors_are_symmetric(self):
        saw, cfield = fields("vac")
        vpar = 0.5 * V0 * np.ones(2)
        mus, _ = moments(saw, STZ, vpar)
        run = lambda rank_mus, comm: trace(
            cfield, STZ, vpar, rank_mus, ZERO, tmax=TMAX, tol=1e-8, comm=comm
        )
        self.assert_rank_0(run_two_ranks(run, [-mus, mus]), "ValueError")
        real = firm3dpp.boozer_saw_collision_gpu_tracing

        def launch(**kwargs):
            if threading.current_thread().name == "0":
                raise MemoryError("device out of memory")
            return real(**kwargs)

        with mock.patch.object(
            firm3dpp, "boozer_saw_collision_gpu_tracing", side_effect=launch
        ):
            errors = run_two_ranks(
                lambda _field, comm: run(mus, comm), [cfield, cfield]
            )
        self.assert_rank_0(errors, "device out of memory")
