"""Batched GPU Poincare return-map tests and collisional Poincare parity."""

import functools
import unittest
from unittest import mock

import numpy as np

import firm3d
import firm3dpp
from firm3d.catapult.field import (
    CatapultBoozerField,
    CatapultPerturbedBoozerField,
)
from firm3d.catapult.tracing import (
    trace_poincare_boozer_gpu,
    trace_poincare_boozer_perturbed_gpu,
)
from firm3d.field import boozermagneticfield as bmf
from firm3d.field.collisions import ThermalBackground
from firm3d.trajectory_helpers._utils import compute_peta
from firm3d.trajectory_helpers.poincare import (
    PassingPerturbedPoincare,
    PassingPoincare,
    TrappedPoincare,
)
from firm3d.util import constants as const

HAS_CUDA = hasattr(firm3dpp, "boozer_poincare_gpu_tracing")
FILE = "examples/inputs/boozmn_aten_rescaled_low_res.nc"
AE = "./examples/tracing_with_AE/ae.npy"
RES = 15
MASS = const.ALPHA_PARTICLE_MASS
CHARGE = const.ALPHA_PARTICLE_CHARGE
EKIN = const.FUSION_ALPHA_PARTICLE_ENERGY
V0 = np.sqrt(2.0 * EKIN / MASS)
ZERO = ThermalBackground(
    lambda s: 0.0, lambda s: 1e3, 2 * const.PROTON_MASS, const.ELEMENTARY_CHARGE
)
DENSE_ION = ThermalBackground(
    lambda s: 5e21, lambda s: 10e3, 2 * const.PROTON_MASS, const.ELEMENTARY_CHARGE
)


@functools.cache
def equilibrium(kind):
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


def _assert_traj_list_close(tc, got, expected, *, atol, rtol=0.0):
    tc.assertEqual(len(got), len(expected))
    for g, e in zip(got, expected):
        tc.assertEqual(len(g), len(e))
        np.testing.assert_allclose(
            np.asarray(g, dtype=np.float64),
            np.asarray(e, dtype=np.float64),
            rtol=rtol,
            atol=atol,
        )


class TestCpuCollisionalPoincare(unittest.TestCase):
    """CPU-only tests for optional collisional Poincare maps."""

    def setUp(self):
        firm3d.set_device("cpu")

    def test_passing_poincare_zero_density_matches_collisionless(self):
        eq = equilibrium("vac")
        kw = {
            "lam": 0.05,
            "sign_vpar": 1,
            "mass": MASS,
            "charge": CHARGE,
            "Ekin": EKIN,
            "s_init": [0.3, 0.5],
            "thetas_init": [0.2, 2.4],
            "Nmaps": 3,
            "tmax": 1e-4,
            "solver_options": {"tol": 1e-9, "axis": 0},
        }
        ref = PassingPoincare(eq, **kw)
        coll = PassingPoincare(eq, backgrounds=ZERO, rng_seed=3, **kw)
        self.assertTrue(all(len(s) == 4 for s in coll.s_all))
        _assert_traj_list_close(self, coll.s_all, ref.s_all, atol=1e-5)
        _assert_traj_list_close(self, coll.thetas_all, ref.thetas_all, atol=1e-4)
        _assert_traj_list_close(self, coll.vpars_all, ref.vpars_all, atol=1e-3 * V0)
        _assert_traj_list_close(self, coll.t_all, ref.t_all, atol=1e-7)

    def test_perturbed_poincare_zero_density_and_phase_restore(self):
        eq = equilibrium("vac")
        saws = [
            (
                "py_harmonic",
                bmf.ShearAlfvenHarmonic(5e2, 1, 1, 1.36e5, 0.0, eq),
                1,
                0,
            ),
            ("cpp_harmonic", build_saw("vac", 5e-3)[0], 1, 4),
        ]
        for label, saw, hm, hn in saws:
            with self.subTest(label=label):
                kw = {
                    "sign_vpar": 1,
                    "mass": MASS,
                    "charge": CHARGE,
                    "Ekin": EKIN,
                    "lam": 0.05,
                    "p0": np.array([[0.3, 0.2, 0.0]]),
                    "helicity_M": hm,
                    "helicity_N": hn,
                    "helicity_Mp": 0,
                    "helicity_Np": 1,
                    "s_init": [0.3, 0.45],
                    "chis_init": [0.2, 1.8],
                    "Nmaps": 2,
                    "tmax": 1e-4,
                    "solver_options": {"tol": 1e-9},
                }
                ref = PassingPerturbedPoincare(saw, **kw)
                self.assertEqual(float(saw.phase), 0.0)
                coll = PassingPerturbedPoincare(saw, backgrounds=ZERO, rng_seed=5, **kw)
                self.assertEqual(float(saw.phase), 0.0)
                self.assertTrue(all(len(s) == 3 for s in coll.s_all))
                _assert_traj_list_close(self, coll.s_all, ref.s_all, atol=2e-5)
                _assert_traj_list_close(self, coll.chis_all, ref.chis_all, atol=2e-4)
                _assert_traj_list_close(
                    self, coll.vpars_all, ref.vpars_all, atol=2e-3 * V0
                )
                _assert_traj_list_close(self, coll.t_all, ref.t_all, atol=2e-7)

    def test_collisional_chaos_detection_and_bad_options_fail_closed(self):
        eq = equilibrium("vac")
        base_kw = {
            "lam": 0.05,
            "sign_vpar": 1,
            "mass": MASS,
            "charge": CHARGE,
            "Ekin": EKIN,
            "s_init": [0.3],
            "thetas_init": [0.2],
            "Nmaps": 2,
            "tmax": 1e-4,
            "backgrounds": ZERO,
        }
        with self.assertRaises(NotImplementedError):
            PassingPoincare(
                eq, helicity_M=1, helicity_N=0, chaos_detection=True, **base_kw
            )
        with self.assertRaises(TypeError):
            PassingPoincare(eq, solver_options={"unknown_opt": 1}, **base_kw)
        with self.assertRaises(ValueError):
            PassingPoincare(
                eq,
                solver_options={"ODE_solver": "boost", "ode_solver": "rk45"},
                **base_kw,
            )
        with self.assertRaisesRegex(ValueError, "backgrounds=None"):
            PassingPoincare(eq, **{**base_kw, "backgrounds": []})
        # C++ solver config error (DP_hmin > max_step) must raise, not
        # silently break the map loop.
        with self.assertRaises(RuntimeError):
            PassingPoincare(
                eq, solver_options={"DP_hmin": 1e-1}, **base_kw
            )
        # Zero-map CPU validation accepts axis=None, rejects float axis=0.0,
        # axis=99, abstol=NaN, and rejects mode='gc' on perturbed collisional.
        z_none = PassingPoincare(
            eq,
            **{
                **base_kw,
                "Nmaps": 0,
                "backgrounds": None,
                "solver_options": {"axis": None},
            },
        )
        self.assertEqual(z_none.s_all, [[0.3]])
        for bad_axis in (99, 0.0, True):
            with self.assertRaises(ValueError):
                PassingPoincare(
                    eq,
                    **{
                        **base_kw,
                        "Nmaps": 0,
                        "backgrounds": None,
                        "solver_options": {"axis": bad_axis},
                    },
                )
        with self.assertRaises(ValueError):
            PassingPoincare(
                eq,
                **{
                    **base_kw,
                    "Nmaps": 0,
                    "backgrounds": None,
                    "solver_options": {"abstol": np.nan},
                },
            )
        saw_vac = bmf.ShearAlfvenHarmonic(5e2, 1, 1, 1.36e5, 0.0, eq)
        with self.assertRaises(ValueError):
            PassingPerturbedPoincare(
                saw_vac,
                sign_vpar=1,
                mass=MASS,
                charge=CHARGE,
                helicity_M=1,
                helicity_N=0,
                Ekin=EKIN,
                lam=0.05,
                p0=np.array([[0.3, 0.2, 0.0]]),
                s_init=[0.3],
                chis_init=[0.2],
                Nmaps=1,
                backgrounds=ZERO,
                solver_options={"mode": "gc"},
            )

    def test_cpu_perturbed_preserves_nonzero_wave_phase_offsets(self):
        eq = equilibrium("vac")
        w0 = bmf.ShearAlfvenHarmonic(8e2, 1, 1, 1.36e5, 0.0, eq)
        w1 = bmf.ShearAlfvenHarmonic(6e2, 2, 1, 1.36e5, 0.0, eq)
        saw_zero = bmf.ShearAlfvenWavesSuperposition([w0, w1])

        w0_off = bmf.ShearAlfvenHarmonic(8e2, 1, 1, 1.36e5, 0.7, eq)
        w1_off = bmf.ShearAlfvenHarmonic(6e2, 2, 1, 1.36e5, 1.9, eq)
        saw_off = bmf.ShearAlfvenWavesSuperposition([w0_off, w1_off])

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
            "s_init": [0.35],
            "chis_init": [0.4],
            "Nmaps": 2,
            "tmax": 1e-4,
            "solver_options": {"tol": 1e-9},
        }
        p_zero = PassingPerturbedPoincare(saw_zero, **kw)
        p_off = PassingPerturbedPoincare(saw_off, **kw)
        self.assertAlmostEqual(float(saw_off.get_wave(0).phase), 0.7, places=15)
        self.assertAlmostEqual(float(saw_off.get_wave(1).phase), 1.9, places=15)
        self.assertGreater(
            np.max(np.abs(np.asarray(p_zero.s_all) - np.asarray(p_off.s_all))),
            1e-5,
        )

    def test_cpu_perturbed_eprime_mu_zero_vpar_advances_time(self):
        eq = equilibrium("vac")
        eq.set_points(np.array([[0.3, 0.2, 0.0]]))
        modB0 = float(eq.modB()[0, 0])
        mu0 = EKIN / (MASS * modB0)
        peta_zero = float(
            compute_peta(
                eq,
                np.array([[0.3, 0.2, 0.0]]),
                np.array([0.0]),
                MASS,
                CHARGE,
                1,
                0,
                helicity_Mp=0,
                helicity_Np=1,
            )[0]
        )
        omega = 2.0e6
        eprime_v0 = float((-1.0) * (MASS * mu0 * modB0) - omega * peta_zero)
        saw = bmf.ShearAlfvenHarmonic(0.0, 1, 1, omega, 0.0, eq)
        # Supplying Ekin alongside Eprime/mu must still derive speed from mu,
        # not zero parallel velocity, so integration reaches a crossing.
        for extra in ({}, {"Ekin": EKIN}):
            with self.subTest(extra=extra):
                poinc = PassingPerturbedPoincare(
                    saw,
                    sign_vpar=1,
                    mass=MASS,
                    charge=CHARGE,
                    helicity_M=1,
                    helicity_N=0,
                    helicity_Mp=0,
                    helicity_Np=1,
                    Eprime=eprime_v0,
                    mu=mu0,
                    s_init=[0.3],
                    chis_init=[0.2],
                    Nmaps=1,
                    tmax=1e-4,
                    solver_options={"tol": 1e-8},
                    **extra,
                )
                self.assertAlmostEqual(poinc.vpars_init[0], 0.0, places=12)
                self.assertEqual(len(poinc.t_all), 1)
                self.assertGreater(len(poinc.t_all[0]), 1)
                self.assertGreater(poinc.t_all[0][1], 0.0)

    def test_cpu_collisional_nonzero_density_and_mpi_empty_rank(self):
        eq = equilibrium("vac")
        kw = {
            "lam": 0.05,
            "sign_vpar": 1,
            "mass": MASS,
            "charge": CHARGE,
            "Ekin": EKIN,
            "s_init": [0.3, 0.5],
            "thetas_init": [0.2, 1.5],
            "Nmaps": 3,
            "tmax": 1e-4,
            "solver_options": {"tol": 1e-9, "axis": 0},
        }
        cfree = PassingPoincare(eq, **kw)
        c1 = PassingPoincare(eq, backgrounds=DENSE_ION, rng_seed=17, **kw)
        c2 = PassingPoincare(eq, backgrounds=DENSE_ION, rng_seed=17, **kw)
        c3 = PassingPoincare(eq, backgrounds=DENSE_ION, rng_seed=18, **kw)
        self.assertTrue(all(len(v) == 4 for v in c1.vpars_all))
        _assert_traj_list_close(self, c1.s_all, c2.s_all, atol=0.0)
        _assert_traj_list_close(self, c1.vpars_all, c2.vpars_all, atol=0.0)
        self.assertGreater(
            np.max(np.abs(np.asarray(c1.vpars_all) - np.asarray(c3.vpars_all))),
            1e2,
        )
        self.assertGreater(
            np.max(np.abs(np.asarray(c1.vpars_all) - np.asarray(cfree.vpars_all))),
            1e2,
        )

        # Rank 0 of 2 with 1 particle gets parallel_loop_bounds
        # (0, 0) (genuinely empty), while peer rank 1 owns the particle. Verify
        # up-front validation and peer tracing-error propagation without entering
        # the results gather.
        class _FakeEmptyRankComm:
            size = 2
            rank = 0

            def __init__(self, peer_trace_failure=None):
                self._peer_trace_failure = peer_trace_failure
                self._init_payloads = [[0.5 * V0], [0.3], [0.2]]
                self._init_idx = 0
                self._peer_buffer = np.empty(0)
                self._peer_offset = 0
                self._allocation_pending = False
                self.status_gathers = 0
                self.result_gathers = 0

            def allgather(self, x):
                if isinstance(x, tuple) and len(x) == 5 and x[0] == "interp_prewarm":
                    return [x, x]
                if isinstance(x, tuple) and len(x) == 4:
                    _, trailing_shape, dtype, cap = x
                    if self._init_idx == 0:
                        peer = np.asarray(self._init_payloads, dtype=dtype).T
                        self._init_idx = len(self._init_payloads)
                    else:
                        peer = np.empty((0,) + trailing_shape, dtype=dtype)
                        self.result_gathers += 1
                    self._peer_buffer = peer.ravel()
                    self._peer_offset = 0
                    self._allocation_pending = True
                    return [x, (len(peer), peer.shape[1:], peer.dtype.str, cap)]
                if isinstance(x, tuple) and len(x) == 2:
                    if self._allocation_pending:
                        self._allocation_pending = False
                        return [x, x]
                    # Constructor, seed, and buffer preparation checks do not
                    # count toward the two tracing-phase status exchanges.
                    if (
                        self._init_idx < len(self._init_payloads)
                        or self.status_gathers == 2
                    ):
                        return [x, x]
                    self.status_gathers += 1
                    # Call 1 is validation _mpi_checked; call 2 is tracing _mpi_checked.
                    if (
                        self._peer_trace_failure is not None
                        and self.status_gathers == 2
                    ):
                        return [x, (self._peer_trace_failure, None)]
                    return [x, x]
                if self._init_idx < len(self._init_payloads):
                    peer = self._init_payloads[self._init_idx]
                    self._init_idx += 1
                    return [x, peer]
                self.result_gathers += 1
                return [x, []]

            def Allgatherv(self, send, receive):
                recv, counts, displs, _ = receive
                recv[displs[0] : displs[0] + counts[0]] = send
                end = self._peer_offset + counts[1]
                recv[displs[1] : displs[1] + counts[1]] = self._peer_buffer[
                    self._peer_offset : end
                ]
                self._peer_offset = end

        comm_val = _FakeEmptyRankComm()
        with self.assertRaisesRegex(RuntimeError, "backgrounds is empty"):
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
                comm=comm_val,
                backgrounds=[],
            )
        self.assertEqual(comm_val.status_gathers, 1)
        self.assertEqual(comm_val.result_gathers, 0)

        # Simulate peer rank 1 failing during tracing (status gather #2):
        # empty rank 0 must raise from tracing _mpi_checked with 0 result gathers.
        comm_fail = _FakeEmptyRankComm(peer_trace_failure="RuntimeError: DP_hmin")
        with self.assertRaisesRegex(RuntimeError, "DP_hmin"):
            PassingPoincare(
                eq,
                lam=0.05,
                sign_vpar=1,
                mass=MASS,
                charge=CHARGE,
                Ekin=EKIN,
                s_init=[0.3],
                thetas_init=[0.2],
                Nmaps=1,
                tmax=1e-4,
                comm=comm_fail,
                backgrounds=ZERO,
            )
        self.assertEqual(comm_fail.status_gathers, 2)
        self.assertEqual(comm_fail.result_gathers, 0)


@unittest.skipUnless(HAS_CUDA, "CUDA support not available")
class TestBatchedGpuPoincare(unittest.TestCase):
    def setUp(self):
        firm3d.set_device("cpu")
        firm3d.clear_gpu_field_cache()
        self.addCleanup(firm3d.set_device, "cpu")
        self.addCleanup(firm3d.clear_gpu_field_cache)

    def test_passing_poincare_parity_single_launch_and_peta(self):
        for kind in ("vac", "nok"):
            with self.subTest(kind=kind):
                eq = equilibrium(kind)
                kw = {
                    "lam": 0.05,
                    "sign_vpar": 1,
                    "mass": MASS,
                    "charge": CHARGE,
                    "Ekin": EKIN,
                    "s_init": [0.3, 0.5, 0.4],
                    "thetas_init": [0.2, 2.5, 2.0 * np.pi],
                    "Nmaps": 4,
                    "tmax": 1e-4,
                    "helicity_M": 1,
                    "helicity_N": 0,
                    "solver_options": {"tol": 1e-9, "axis": 0},
                }
                firm3d.set_device("cpu")
                cpu = PassingPoincare(eq, **kw)

                firm3d.set_device("gpu", precision="double", resolution=RES)
                with mock.patch.object(
                    firm3dpp,
                    "boozer_poincare_gpu_tracing",
                    wraps=firm3dpp.boozer_poincare_gpu_tracing,
                ) as spy:
                    gpu = PassingPoincare(eq, **kw)
                self.assertEqual(spy.call_count, 1)
                self.assertTrue(all(len(s) == 5 for s in gpu.s_all))
                _assert_traj_list_close(self, gpu.s_all, cpu.s_all, atol=5e-5)
                _assert_traj_list_close(
                    self, gpu.thetas_all, cpu.thetas_all, atol=5e-4
                )
                _assert_traj_list_close(
                    self, gpu.vpars_all, cpu.vpars_all, atol=3e-3 * V0
                )
                _assert_traj_list_close(self, gpu.t_all, cpu.t_all, atol=5e-7)
                # CPU samples peta at res_tys[-1] (tau_last before crossing);
                # GPU evaluates peta on the exact zeta=0 crossing plane.
                # Verify exact t=0 parity and exact crossing-plane parity
                # against compute_peta evaluated on CPU's crossing points.
                for idx, (g, c) in enumerate(zip(gpu.peta_all, cpu.peta_all)):
                    self.assertEqual(len(g), len(c))
                    np.testing.assert_allclose(g[0], c[0], rtol=1e-12, atol=0)
                    pts_cpu = np.column_stack(
                        (
                            cpu.s_all[idx],
                            cpu.thetas_all[idx],
                            np.zeros(len(cpu.s_all[idx]), dtype=np.float64),
                        )
                    )
                    peta_at_crossings = compute_peta(
                        eq,
                        pts_cpu,
                        np.asarray(cpu.vpars_all[idx], dtype=np.float64),
                        MASS,
                        CHARGE,
                        1,
                        0,
                        helicity_Mp=cpu.helicity_Mp,
                        helicity_Np=cpu.helicity_Np,
                    )
                    np.testing.assert_allclose(
                        np.asarray(g, dtype=np.float64),
                        peta_at_crossings,
                        rtol=1e-4,
                        atol=1e-22,
                    )
                # compute_frequencies matches CPU with axis=0 and preserves
                # CPU's ValueError guard when axis=2 is requested.
                firm3d.set_device("cpu")
                wt_c, wz_c, _ = cpu.compute_frequencies()
                wt_g, wz_g, _ = gpu.compute_frequencies()
                np.testing.assert_allclose(wt_g, wt_c, rtol=1e-3, atol=1e-3)
                np.testing.assert_allclose(wz_g, wz_c, rtol=1e-3, atol=1e-3)

                # Default solver_options (omitted axis -> axis=2
                # wrapping) matches CPU wrapped theta and raises in
                # compute_frequencies on both CPU and GPU.
                kw_def = {**kw, "solver_options": {"tol": 1e-9}}
                firm3d.set_device("cpu")
                cpu_def = PassingPoincare(eq, **kw_def)
                with self.assertRaises(ValueError):
                    cpu_def.compute_frequencies()
                firm3d.set_device("gpu", precision="double", resolution=RES)
                gpu_def = PassingPoincare(eq, **kw_def)
                _assert_traj_list_close(
                    self, gpu_def.s_all, cpu_def.s_all, atol=5e-5
                )
                _assert_traj_list_close(
                    self, gpu_def.thetas_all, cpu_def.thetas_all, atol=5e-4
                )
                with self.assertRaises(ValueError):
                    gpu_def.compute_frequencies()
                gpu_ax2 = PassingPoincare(
                    eq, **{**kw, "solver_options": {"tol": 1e-9, "axis": 2}}
                )
                with self.assertRaises(ValueError):
                    gpu_ax2.compute_frequencies()

    def test_passing_early_stops_match_cpu(self):
        eq = equilibrium("vac")
        # Include an exterior s=0.995 seed (immediate MaxToroidalFlux stop) and
        # an interior seed under tight tmax so early truncation is tested.
        kw = {
            "lam": 0.05,
            "sign_vpar": 1,
            "mass": MASS,
            "charge": CHARGE,
            "Ekin": EKIN,
            "s_init": [0.3, 0.995],
            "thetas_init": [0.2, 0.2],
            "Nmaps": 4,
            "tmax": 1e-4,
            "solver_options": {"tol": 1e-9, "axis": 0},
        }
        firm3d.set_device("cpu")
        cpu = PassingPoincare(eq, **kw)
        firm3d.set_device("gpu", precision="double", resolution=RES)
        gpu = PassingPoincare(eq, **kw)
        self.assertEqual(len(cpu.s_all[1]), 1)
        self.assertEqual(len(gpu.s_all[1]), 1)
        _assert_traj_list_close(self, gpu.s_all, cpu.s_all, atol=5e-5)
        _assert_traj_list_close(self, gpu.t_all, cpu.t_all, atol=5e-7)

        # Short tmax truncates every particle cleanly on both CPU and GPU.
        kw_short = {**kw, "s_init": [0.3], "thetas_init": [0.2], "tmax": 1e-7}
        firm3d.set_device("cpu")
        cpu_s = PassingPoincare(eq, **kw_short)
        firm3d.set_device("gpu", precision="double", resolution=RES)
        gpu_s = PassingPoincare(eq, **kw_short)
        self.assertEqual(len(cpu_s.s_all[0]), 1)
        self.assertEqual(len(gpu_s.s_all[0]), 1)

    def test_trapped_poincare_parity_single_launch(self):
        eq = equilibrium("vac")
        eq.set_points(np.array([[0.4, 0.0, 0.0], [0.4, np.pi, 0.0]]))
        b_vals = np.abs(eq.modB().reshape(-1))
        lam = 1.0 / (0.5 * (b_vals[0] + b_vals[1]))
        kw = {
            "lam": float(lam),
            "mass": MASS,
            "charge": CHARGE,
            "Ekin": EKIN,
            "helicity_M": 1,
            "helicity_N": 0,
            "helicity_Mp": 0,
            "helicity_Np": 1,
            "ns_poinc": 3,
            "neta_poinc": 2,
            "Nmaps": 2,
            "tmax": 2e-4,
            "solver_options": {"tol": 1e-9, "axis": 0},
        }
        for opts in ({"tol": 1e-9, "axis": 0}, {"tol": 1e-9}):
            with self.subTest(opts=opts):
                run_kw = {**kw, "solver_options": opts}
                firm3d.set_device("cpu")
                cpu = TrappedPoincare(eq, **run_kw)
                self.assertGreater(len(cpu.s_all), 0)

                firm3d.set_device("gpu", precision="double", resolution=RES)
                with mock.patch.object(
                    firm3dpp,
                    "boozer_poincare_gpu_tracing",
                    wraps=firm3dpp.boozer_poincare_gpu_tracing,
                ) as spy:
                    gpu = TrappedPoincare(eq, **run_kw)
                self.assertEqual(spy.call_count, 1)
                _assert_traj_list_close(self, gpu.s_all, cpu.s_all, atol=1e-4)
                _assert_traj_list_close(self, gpu.chis_all, cpu.chis_all, atol=2e-3)
                _assert_traj_list_close(self, gpu.etas_all, cpu.etas_all, atol=2e-3)
                _assert_traj_list_close(self, gpu.t_all, cpu.t_all, atol=2e-6)

    def test_passing_perturbed_poincare_amplitude_sweep_parity(self):
        eq = equilibrium("vac")
        results = {}
        for amp in (0.0, 5e2):
            with self.subTest(amp=amp):
                saw = bmf.ShearAlfvenHarmonic(amp, 1, 1, 1.36e5, 0.0, eq)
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
                    "Nmaps": 3,
                    "tmax": 1e-4,
                    "solver_options": {"tol": 1e-9},
                }
                firm3d.set_device("cpu")
                cpu = PassingPerturbedPoincare(saw, **kw)

                firm3d.set_device("gpu", precision="double", resolution=RES)
                with mock.patch.object(
                    firm3dpp,
                    "boozer_saw_poincare_gpu_tracing",
                    wraps=firm3dpp.boozer_saw_poincare_gpu_tracing,
                ) as spy:
                    gpu = PassingPerturbedPoincare(saw, **kw)
                self.assertEqual(spy.call_count, 1)
                self.assertTrue(all(len(s) == 4 for s in gpu.s_all))
                _assert_traj_list_close(self, gpu.s_all, cpu.s_all, atol=1e-4)
                _assert_traj_list_close(self, gpu.chis_all, cpu.chis_all, atol=1e-3)
                _assert_traj_list_close(self, gpu.etas_all, cpu.etas_all, atol=1e-3)
                _assert_traj_list_close(
                    self, gpu.vpars_all, cpu.vpars_all, atol=5e-3 * V0
                )
                _assert_traj_list_close(self, gpu.t_all, cpu.t_all, atol=1e-6)
                results[amp] = gpu

        # Nonzero wave amplitude must measurably perturb the return map.
        s0 = np.asarray(results[0.0].s_all)
        s1 = np.asarray(results[5e2].s_all)
        self.assertGreater(np.max(np.abs(s1 - s0)), 1e-4)

        # Multi-harmonic ShearAlfvenWavesSuperposition (noK) matches CPU
        # across multiple maps and restores every harmonic's phase cleanly.
        super_saw = build_saw("nok", 5e-3)
        super_kw = {
            "sign_vpar": 1,
            "mass": MASS,
            "charge": CHARGE,
            "Ekin": EKIN,
            "lam": 0.05,
            "p0": np.array([[0.3, 0.2, 0.0]]),
            "helicity_M": 1,
            "helicity_N": 4,
            "helicity_Mp": 0,
            "helicity_Np": 1,
            "s_init": [0.3, 0.45],
            "chis_init": [0.2, 1.8],
            "Nmaps": 3,
            "tmax": 1e-4,
            "solver_options": {"tol": 1e-9},
        }
        firm3d.set_device("cpu")
        cpu_sup = PassingPerturbedPoincare(super_saw, **super_kw)
        self.assertFalse(hasattr(super_saw, "phase"))
        self.assertTrue(
            all(
                float(super_saw.get_wave(k).phase) == 0.0
                for k in range(len(super_saw))
            )
        )
        firm3d.set_device("gpu", precision="double", resolution=RES)
        gpu_sup = PassingPerturbedPoincare(super_saw, **super_kw)
        self.assertTrue(all(len(s) == 4 for s in gpu_sup.s_all))
        _assert_traj_list_close(self, gpu_sup.s_all, cpu_sup.s_all, atol=1e-4)
        _assert_traj_list_close(self, gpu_sup.chis_all, cpu_sup.chis_all, atol=1e-3)
        _assert_traj_list_close(self, gpu_sup.etas_all, cpu_sup.etas_all, atol=1e-3)
        _assert_traj_list_close(
            self, gpu_sup.vpars_all, cpu_sup.vpars_all, atol=5e-3 * V0
        )
        _assert_traj_list_close(self, gpu_sup.t_all, cpu_sup.t_all, atol=1e-6)

        # C++ ShearAlfvenHarmonic extracted from a superposition also works.
        cpp_saw = build_saw("vac", 5e-3)[0]
        firm3d.set_device("cpu")
        cpu_cpp = PassingPerturbedPoincare(cpp_saw, **super_kw)
        firm3d.set_device("gpu", precision="double", resolution=RES)
        gpu_cpp = PassingPerturbedPoincare(cpp_saw, **super_kw)
        self.assertTrue(all(len(s) == 4 for s in gpu_cpp.s_all))
        _assert_traj_list_close(self, gpu_cpp.s_all, cpu_cpp.s_all, atol=1e-4)
        _assert_traj_list_close(self, gpu_cpp.chis_all, cpu_cpp.chis_all, atol=1e-3)
        _assert_traj_list_close(self, gpu_cpp.t_all, cpu_cpp.t_all, atol=1e-6)

    def test_collisional_gpu_poincare_parity_and_determinism(self):
        eq = equilibrium("vac")

        # Equilibrium zero-density parity + single-launch check
        eq_kw = {
            "lam": 0.05,
            "sign_vpar": 1,
            "mass": MASS,
            "charge": CHARGE,
            "Ekin": EKIN,
            "s_init": [0.3, 0.5],
            "thetas_init": [0.2, 2.1],
            "Nmaps": 3,
            "tmax": 1e-4,
            "backgrounds": ZERO,
            "rng_seed": 7,
            "solver_options": {"tol": 1e-9, "axis": 0},
        }
        firm3d.set_device("cpu")
        cpu_eq = PassingPoincare(eq, **eq_kw)
        firm3d.set_device("gpu", precision="double", resolution=RES)
        with mock.patch.object(
            firm3dpp,
            "boozer_collision_poincare_gpu_tracing",
            wraps=firm3dpp.boozer_collision_poincare_gpu_tracing,
        ) as spy_eq:
            gpu_eq = PassingPoincare(eq, **eq_kw)
        self.assertEqual(spy_eq.call_count, 1)
        self.assertTrue(all(len(s) == 4 for s in gpu_eq.s_all))
        _assert_traj_list_close(self, gpu_eq.s_all, cpu_eq.s_all, atol=5e-5)
        _assert_traj_list_close(
            self, gpu_eq.thetas_all, cpu_eq.thetas_all, atol=5e-4
        )
        _assert_traj_list_close(
            self, gpu_eq.vpars_all, cpu_eq.vpars_all, atol=3e-3 * V0
        )
        _assert_traj_list_close(self, gpu_eq.t_all, cpu_eq.t_all, atol=5e-7)

        # Perturbed zero-density CPU-vs-GPU parity + single-launch check
        saw_vac = bmf.ShearAlfvenHarmonic(5e2, 1, 1, 1.36e5, 0.0, eq)
        pert_zero_kw = {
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
            "Nmaps": 3,
            "tmax": 1e-4,
            "backgrounds": ZERO,
            "rng_seed": 9,
            "solver_options": {"tol": 1e-9},
        }
        firm3d.set_device("cpu")
        cpu_pz = PassingPerturbedPoincare(saw_vac, **pert_zero_kw)
        firm3d.set_device("gpu", precision="double", resolution=RES)
        with mock.patch.object(
            firm3dpp,
            "boozer_saw_collision_poincare_gpu_tracing",
            wraps=firm3dpp.boozer_saw_collision_poincare_gpu_tracing,
        ) as spy_pz:
            gpu_pz = PassingPerturbedPoincare(saw_vac, **pert_zero_kw)
        self.assertEqual(spy_pz.call_count, 1)
        self.assertTrue(all(len(s) == 4 for s in gpu_pz.s_all))
        _assert_traj_list_close(self, gpu_pz.s_all, cpu_pz.s_all, atol=1e-4)
        _assert_traj_list_close(self, gpu_pz.chis_all, cpu_pz.chis_all, atol=1e-3)
        _assert_traj_list_close(
            self, gpu_pz.vpars_all, cpu_pz.vpars_all, atol=5e-3 * V0
        )
        _assert_traj_list_close(self, gpu_pz.t_all, cpu_pz.t_all, atol=1e-6)

        # Perturbed (noK, multi-harmonic superposition) nonzero-density
        # determinism + seed sensitivity + divergence from collisionless.
        saw = build_saw("nok", 5e-3)
        saw_kw = {
            "sign_vpar": 1,
            "mass": MASS,
            "charge": CHARGE,
            "Ekin": EKIN,
            "lam": 0.05,
            "p0": np.array([[0.3, 0.2, 0.0]]),
            "helicity_M": 1,
            "helicity_N": 4,
            "helicity_Mp": 0,
            "helicity_Np": 1,
            "s_init": [0.3, 0.45],
            "chis_init": [0.2, 1.8],
            "Nmaps": 3,
            "tmax": 1e-4,
            "solver_options": {"tol": 1e-9},
        }
        cfree = PassingPerturbedPoincare(saw, **saw_kw)
        c1 = PassingPerturbedPoincare(
            saw, backgrounds=DENSE_ION, rng_seed=11, **saw_kw
        )
        c2 = PassingPerturbedPoincare(
            saw, backgrounds=DENSE_ION, rng_seed=11, **saw_kw
        )
        c3 = PassingPerturbedPoincare(
            saw, backgrounds=DENSE_ION, rng_seed=12, **saw_kw
        )
        self.assertTrue(all(len(v) == 4 for v in c1.vpars_all))
        _assert_traj_list_close(self, c1.s_all, c2.s_all, atol=0.0)
        _assert_traj_list_close(self, c1.vpars_all, c2.vpars_all, atol=0.0)
        self.assertGreater(
            np.max(
                np.abs(
                    np.asarray(c1.vpars_all) - np.asarray(c3.vpars_all)
                )
            ),
            1e2,
        )
        self.assertGreater(
            np.max(
                np.abs(
                    np.asarray(c1.vpars_all) - np.asarray(cfree.vpars_all)
                )
            ),
            1e2,
        )
        self.assertTrue(np.all(np.isfinite(np.asarray(c1.s_all))))

    def test_fail_closed_nmaps_zero_and_direct_helpers(self):
        eq = equilibrium("vac")
        base_kw = {
            "lam": 0.05,
            "sign_vpar": 1,
            "mass": MASS,
            "charge": CHARGE,
            "Ekin": EKIN,
            "s_init": [0.3],
            "thetas_init": [0.2],
            "Nmaps": 2,
            "tmax": 1e-4,
        }

        firm3d.set_device("gpu", precision="single", resolution=RES)
        with self.assertRaises(ValueError):
            PassingPoincare(eq, **base_kw)

        firm3d.set_device("gpu", precision="double", resolution=RES)
        with self.assertRaises(NotImplementedError):
            PassingPoincare(
                eq,
                helicity_M=1,
                helicity_N=0,
                chaos_detection=True,
                backgrounds=ZERO,
                **base_kw,
            )
        with self.assertRaises(NotImplementedError):
            PassingPoincare(
                eq,
                backgrounds=ZERO,
                solver_options={"ODE_solver": "symplectic"},
                **base_kw,
            )
        with self.assertRaises(NotImplementedError):
            PassingPoincare(
                eq,
                helicity_M=1,
                helicity_N=0,
                chaos_detection=True,
                solver_options={"ODE_solver": "symplectic"},
                **base_kw,
            )
        with self.assertRaises(NotImplementedError):
            PassingPoincare(eq, solver_options={"DP_hmin": 1e-10}, **base_kw)
        with self.assertRaises(NotImplementedError):
            PassingPoincare(
                eq, solver_options={"ode_solver": "boost"}, **base_kw
            )
        with self.assertRaises(ValueError):
            PassingPoincare(
                eq,
                backgrounds=ZERO,
                solver_options={"ODE_solver": "boost", "ode_solver": "dormand_prince"},
                **base_kw,
            )
        with self.assertRaisesRegex(ValueError, "backgrounds=None"):
            PassingPoincare(eq, backgrounds=[], **base_kw)

        # Direct Catapult* fields are rejected with actionable TypeError.
        cfield = CatapultBoozerField(eq, RES, RES, RES, precision="double")
        with self.assertRaises(TypeError):
            PassingPoincare(cfield, **base_kw)
        with self.assertRaises(TypeError):
            TrappedPoincare(
                cfield,
                helicity_M=1,
                helicity_N=0,
                mass=MASS,
                charge=CHARGE,
                Ekin=EKIN,
                lam=0.2,
                Nmaps=1,
            )
        saw = build_saw("vac", 5e-3)
        csaw = CatapultPerturbedBoozerField(saw, RES, RES, RES, precision="double")
        with self.assertRaises(TypeError):
            PassingPerturbedPoincare(
                csaw,
                sign_vpar=1,
                mass=MASS,
                charge=CHARGE,
                helicity_M=1,
                helicity_N=0,
                Ekin=EKIN,
                lam=0.05,
                p0=np.array([[0.3, 0.2, 0.0]]),
                Nmaps=1,
            )
        # PassingPerturbedPoincare rejects axis in solver_options
        # and rejects mode='gc' on collisional GPU identically to CPU.
        saw_single = bmf.ShearAlfvenHarmonic(5e2, 1, 1, 1.36e5, 0.0, eq)
        with self.assertRaises(NotImplementedError):
            PassingPerturbedPoincare(
                saw_single,
                sign_vpar=1,
                mass=MASS,
                charge=CHARGE,
                helicity_M=1,
                helicity_N=0,
                Ekin=EKIN,
                lam=0.05,
                p0=np.array([[0.3, 0.2, 0.0]]),
                s_init=[0.3],
                chis_init=[0.2],
                Nmaps=1,
                solver_options={"axis": 2},
            )
        with self.assertRaises(ValueError):
            PassingPerturbedPoincare(
                saw_single,
                sign_vpar=1,
                mass=MASS,
                charge=CHARGE,
                helicity_M=1,
                helicity_N=0,
                Ekin=EKIN,
                lam=0.05,
                p0=np.array([[0.3, 0.2, 0.0]]),
                s_init=[0.3],
                chis_init=[0.2],
                Nmaps=1,
                backgrounds=ZERO,
                solver_options={"mode": "gc"},
            )
        # Unequal launch planes (even by 5e-13) fail closed on GPU.
        with self.assertRaises(NotImplementedError):
            PassingPerturbedPoincare(
                saw_single,
                sign_vpar=1,
                mass=MASS,
                charge=CHARGE,
                helicity_M=1,
                helicity_N=0,
                helicity_Mp=1,
                helicity_Np=1,
                Ekin=EKIN,
                lam=0.05,
                p0=np.array([[0.3, 0.2, 0.0]]),
                s_init=[0.3, 0.3],
                chis_init=[0.0, 5e-13],
                Nmaps=1,
            )
        # Explicit Eprime/mu (with or without ignored Ekin) works on
        # GPU with vpar_init == 0 by deriving vtotal from perpendicular speed.
        eq.set_points(np.array([[0.3, 0.2, 0.0]]))
        modB0 = float(eq.modB()[0, 0])
        mu0 = EKIN / (MASS * modB0)
        peta_zero = float(
            compute_peta(
                eq,
                np.array([[0.3, 0.2, 0.0]]),
                np.array([0.0]),
                MASS,
                CHARGE,
                1,
                0,
                helicity_Mp=0,
                helicity_Np=1,
            )[0]
        )
        omega_v0 = 2.0e6
        eprime_v0 = float((-1.0) * (MASS * mu0 * modB0) - omega_v0 * peta_zero)
        v0_saw = bmf.ShearAlfvenHarmonic(0.0, 1, 1, omega_v0, 0.0, eq)
        for extra in ({}, {"Ekin": EKIN}):
            v0_gpu = PassingPerturbedPoincare(
                v0_saw,
                sign_vpar=1,
                mass=MASS,
                charge=CHARGE,
                helicity_M=1,
                helicity_N=0,
                helicity_Mp=0,
                helicity_Np=1,
                Eprime=eprime_v0,
                mu=mu0,
                s_init=[0.3],
                chis_init=[0.2],
                Nmaps=1,
                tmax=1e-4,
                solver_options={"tol": 1e-8},
                **extra,
            )
            self.assertAlmostEqual(v0_gpu.vpars_init[0], 0.0, places=12)
            self.assertEqual(len(v0_gpu.t_all), 1)
            self.assertGreater(len(v0_gpu.t_all[0]), 1)
            self.assertGreater(v0_gpu.t_all[0][1], 0.0)

        # Nmaps=0 returns initial points without launching CUDA.
        with mock.patch.object(
            firm3dpp,
            "boozer_poincare_gpu_tracing",
            wraps=firm3dpp.boozer_poincare_gpu_tracing,
        ) as spy:
            zero_map = PassingPoincare(eq, **{**base_kw, "Nmaps": 0})
        self.assertEqual(spy.call_count, 0)
        self.assertEqual(zero_map.s_all, [[0.3]])

        # Direct catapult helpers validate bad Ekin, charge, max_hits, s, backgrounds.
        with self.assertRaises(ValueError):
            trace_poincare_boozer_gpu(
                cfield,
                np.array([[-0.1, 0.0, 0.0]]),
                np.array([0.5 * V0]),
                tmax=1e-4,
                phases=[0.0],
                n_zetas=[1.0],
                m_thetas=[0.0],
                omegas=[0.0],
                max_hits=4,
            )
        with self.assertRaises(ValueError):
            trace_poincare_boozer_gpu(
                cfield,
                np.empty((0, 3)),
                np.empty(0),
                Ekin=0.0,
                phases=[0.0],
                n_zetas=[1.0],
                m_thetas=[0.0],
                omegas=[0.0],
                max_hits=4,
            )
        with self.assertRaises(ValueError):
            trace_poincare_boozer_gpu(
                cfield,
                np.empty((0, 3)),
                np.empty(0),
                charge=0.0,
                phases=[0.0],
                n_zetas=[1.0],
                m_thetas=[0.0],
                omegas=[0.0],
                max_hits=4,
            )
        with self.assertRaises(TypeError):
            trace_poincare_boozer_gpu(
                cfield,
                np.empty((0, 3)),
                np.empty(0),
                phases=[0.0],
                n_zetas=[1.0],
                m_thetas=[0.0],
                omegas=[0.0],
                max_hits=2.5,
            )
        with self.assertRaisesRegex(ValueError, "backgrounds=None"):
            trace_poincare_boozer_gpu(
                cfield,
                np.empty((0, 3)),
                np.empty(0),
                phases=[0.0],
                n_zetas=[1.0],
                m_thetas=[0.0],
                omegas=[0.0],
                max_hits=4,
                backgrounds=[],
            )
        # Invalid scalar tmax must fail even on an empty batch.
        for bad_tmax in (-1.0, np.nan):
            with self.assertRaises(ValueError):
                trace_poincare_boozer_gpu(
                    cfield,
                    np.empty((0, 3)),
                    np.empty(0),
                    tmax=bad_tmax,
                    phases=[0.0],
                    n_zetas=[1.0],
                    m_thetas=[0.0],
                    omegas=[0.0],
                    max_hits=4,
                )
        # Endpoints are converted to Boozer (s, theta, zeta), not
        # pseudo-Cartesian (s*cos(theta), s*sin(theta), zeta).
        ep_t0, _, cnt_t0 = trace_poincare_boozer_gpu(
            cfield,
            np.array([[0.4, 2.5, 0.3]]),
            np.array([0.8 * V0]),
            tmax=0.0,
            phases=[0.0],
            n_zetas=[1.0],
            m_thetas=[0.0],
            omegas=[0.0],
            max_hits=2,
        )
        self.assertEqual(int(cnt_t0[0]), 0)
        np.testing.assert_allclose(ep_t0[0, 1:4], [0.4, 2.5, 0.3], atol=1e-12)
        ep_nz, hits_nz, cnt_nz = trace_poincare_boozer_gpu(
            cfield,
            np.array([[0.4, 2.5, 0.0]]),
            np.array([0.8 * V0]),
            tmax=2e-5,
            phases=[0.0],
            n_zetas=[1.0],
            m_thetas=[0.0],
            omegas=[0.0],
            max_hits=2,
            phases_stop=True,
        )
        self.assertEqual(int(cnt_nz[0]), 1)
        np.testing.assert_allclose(ep_nz[0, 1], hits_nz[0, 0, 2], atol=5e-3)
        hit_theta_wrapped = np.arctan2(
            np.sin(hits_nz[0, 0, 3]), np.cos(hits_nz[0, 0, 3])
        )
        np.testing.assert_allclose(ep_nz[0, 2], hit_theta_wrapped, atol=0.1)
        ep, hits, cnt = trace_poincare_boozer_gpu(
            cfield,
            np.empty((0, 3)),
            np.empty(0),
            tmax=1e-4,
            phases=[0.0],
            n_zetas=[1.0],
            m_thetas=[0.0],
            omegas=[0.0],
            max_hits=4,
        )
        self.assertEqual(ep.shape, (0, 7))
        self.assertEqual(hits.shape, (0, 4, 7))
        self.assertEqual(cnt.shape, (0,))

        ep_s, hits_s, cnt_s = trace_poincare_boozer_perturbed_gpu(
            csaw,
            np.empty((0, 3)),
            np.empty(0),
            np.empty(0),
            tmax=1e-4,
            phases=[0.0],
            n_zetas=[1.0],
            m_thetas=[0.0],
            omegas=[saw.omega],
            max_hits=4,
        )
        self.assertEqual(ep_s.shape, (0, 7))
        self.assertEqual(hits_s.shape, (0, 4, 7))
        self.assertEqual(cnt_s.shape, (0,))
        ep_z, hits_z, cnt_z = trace_poincare_boozer_perturbed_gpu(
            csaw,
            np.array([[0.3, 0.2, 0.0]]),
            np.array([0.5 * V0]),
            np.array([0.0]),
            tmax=0.0,
            phases=[0.0],
            n_zetas=[1.0],
            m_thetas=[0.0],
            omegas=[saw.omega],
            max_hits=4,
        )
        self.assertEqual(ep_z.shape, (1, 7))
        self.assertEqual(hits_z.shape, (1, 4, 7))
        self.assertEqual(int(cnt_z[0]), 0)


if __name__ == "__main__":
    unittest.main()
