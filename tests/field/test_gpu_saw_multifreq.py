"""Multi-frequency, nonzero-phase GPU SAW tracing parity and validation."""

import functools
import unittest
from unittest import mock

import numpy as np

import firm3d
import firm3dpp
from firm3d.catapult.field import CatapultPerturbedBoozerField
from firm3d.catapult.tracing import (
    trace_particles_boozer_perturbed_gpu,
    trace_particles_boozer_perturbed_with_collisions_gpu,
)
from firm3d.field import boozermagneticfield as bmf
from firm3d.field.collisions import (
    ThermalBackground,
    trace_particles_boozer_perturbed_with_collisions,
)
from firm3d.field.tracing import trace_particles_boozer_perturbed
from firm3d.trajectory_helpers.poincare import (
    PassingPerturbedPoincare,
    _reduce_saw_phase,
    _saw_at_time,
)
from firm3d.util import constants as const

HAS_CUDA = hasattr(firm3dpp, "boozer_saw_gpu_tracing")
FILE = "examples/inputs/boozmn_aten_rescaled_low_res.nc"
AE = "./examples/tracing_with_AE/ae.npy"
RES, TMAX = 15, 1e-6
MASS = const.ALPHA_PARTICLE_MASS
CHARGE = const.ALPHA_PARTICLE_CHARGE
V0 = np.sqrt(2 * const.FUSION_ALPHA_PARTICLE_ENERGY / MASS)
OMEGAS = np.array([1.2e5, 2.7e5])
PHASES = np.array([0.4, -1.1])
STZ = np.array([[0.3, 0.4, 0.7], [0.5, 2.0, 1.2]])
ZERO = ThermalBackground(
    lambda s: 0.0, lambda s: 1e3, 2 * const.PROTON_MASS, const.ELEMENTARY_CHARGE
)


@functools.cache
def equilibrium(kind):
    vac = kind == "vac"
    bri = bmf.BoozerRadialInterpolant(FILE, 3, enforce_vacuum=vac, no_K=not vac)
    return bmf.InterpolatedBoozerField(
        bri, 3, ns_interp=RES, ntheta_interp=RES, nzeta_interp=RES
    )


def rephase(wave, omega, phase, B0):
    s = [float(x) for x in wave.phihat.get_s_basis()]
    phihat = [float(wave.phihat(x)) for x in s]
    return bmf.ShearAlfvenHarmonic(
        (s, phihat), wave.Phim, wave.Phin, omega, phase, B0
    )


_CACHED_FIELDS = []


@functools.cache
def saw_field(kind):
    eq = equilibrium(kind)
    base = bmf.ShearAlfvenWavesSuperposition.from_ae3d(
        bmf.AE3DEigenvector.load_from_numpy(filename=AE), eq, 5e-3, 1.7
    )
    saw = bmf.ShearAlfvenWavesSuperposition(
        [
            rephase(base.get_wave(0), OMEGAS[0], PHASES[0], eq),
            rephase(base.get_wave(1), OMEGAS[1], PHASES[1], eq),
        ]
    )
    cfield = CatapultPerturbedBoozerField(saw, RES, RES, RES)
    _CACHED_FIELDS.append(cfield)
    return saw, cfield


def tearDownModule():
    for cfield in _CACHED_FIELDS:
        cfield.release_gpu_table()
    _CACHED_FIELDS.clear()
    saw_field.cache_clear()
    equilibrium.cache_clear()
    firm3d.clear_gpu_field_cache()


def moments(saw, stz, vpar):
    saw.B0.set_points(stz)
    B = np.abs(np.asarray(saw.B0.modB(), dtype=np.float64).reshape(-1))
    return (V0**2 - vpar**2) / (2 * B)


def pseudo_cartesian(stz):
    out = np.array(stz, dtype=np.float64)
    out[:, 0] = stz[:, 0] * np.cos(stz[:, 1])
    out[:, 1] = stz[:, 0] * np.sin(stz[:, 1])
    return out


def final_state(res_tys):
    final = np.array([traj[-1][:5] for traj in res_tys], dtype=np.float64)
    x1 = final[:, 1] * np.cos(final[:, 2])
    x2 = final[:, 1] * np.sin(final[:, 2])
    return np.column_stack(
        (x1, x2, np.cos(final[:, 3]), np.sin(final[:, 3]), final[:, 4] / V0)
    )


def derivative_args(cfield, stz, vpar, time, dtype=np.float64):
    return (
        cfield.quad_info.astype(dtype),
        cfield.srange,
        cfield.trange,
        cfield.zrange,
        cfield.saw_omegas,
        cfield.saw_srange,
        cfield.saw_m,
        cfield.saw_n,
        cfield.saw_phihats.astype(dtype),
        cfield.saw_nharmonics,
        np.array(stz, dtype=dtype, order="C"),
        np.ascontiguousarray(vpar, dtype=dtype),
        np.ascontiguousarray(time, dtype=dtype),
        V0,
        MASS,
        CHARGE,
        cfield.psi0,
        len(stz),
    )


@unittest.skipUnless(HAS_CUDA, "CUDA support not available")
class TestSawDerivatives(unittest.TestCase):
    def setUp(self):
        firm3d.set_device("cpu")

    def test_derivatives_multi_freq_nonzero_phase(self):
        # Choose s values interior to the 0.02-spaced piecewise-linear Phihat
        # intervals so float32 rounding does not straddle a slope-jump knot.
        stz = np.array([[0.31, 0.4, 0.7], [0.51, 2.0, 1.2], [0.71, -1.0, 0.2]])
        vpar = np.array([0.4 * V0, -0.3 * V0, 0.1 * V0])
        time = np.array([1e-5, 2e-5, 3e-5])
        for kind, rhs in (("vac", "vacuum_saw"), ("nok", "nok_saw")):
            with self.subTest(kind=kind):
                saw, cfield = saw_field(kind)
                fn = (
                    firm3dpp.test_derivatives_saw
                    if kind == "vac"
                    else firm3dpp.test_derivatives_saw_nok
                )
                gpu = fn(
                    *derivative_args(cfield, stz, vpar, time), cfield.saw_phases
                ).reshape((len(stz), 4))
                cpu = np.array(
                    [
                        firm3dpp.simsopt_derivs_saw(
                            saw, stz[i], MASS, CHARGE, V0, vpar[i], time[i], rhs
                        )
                        for i in range(len(stz))
                    ],
                    dtype=np.float64,
                )
                np.testing.assert_allclose(gpu, cpu, rtol=1e-10, atol=1e-10)

                f32 = fn(
                    *derivative_args(cfield, stz, vpar, time, dtype=np.float32),
                    cfield.saw_phases,
                ).reshape((len(stz), 4))
                self.assertEqual(f32.dtype, np.float32)
                scale = np.max(np.abs(gpu), axis=0) + 1e-16
                self.assertLess(np.max(np.abs(gpu - f32) / scale), 1e-5)

                # Nonzero phases and the second frequency must change the RHS.
                zero_phase = fn(
                    *derivative_args(cfield, stz, vpar, time), None
                ).reshape((len(stz), 4))
                self.assertGreater(
                    np.max(np.abs(zero_phase - gpu)),
                    1e-8 * (1.0 + np.max(np.abs(gpu))),
                )

                args = list(derivative_args(cfield, stz, vpar, time))
                args[4] = np.array([OMEGAS[0], OMEGAS[0]])
                same_omega = fn(*args, cfield.saw_phases).reshape((len(stz), 4))
                self.assertGreater(
                    np.max(np.abs(same_omega - gpu)),
                    1e-8 * (1.0 + np.max(np.abs(gpu))),
                )

    def test_scalar_omega_backward_compatible(self):
        _, cfield = saw_field("vac")
        stz, vpar = STZ[:1], np.array([0.4 * V0])
        time = np.array([1e-5])
        args = list(derivative_args(cfield, stz, vpar, time))
        args[4] = float(OMEGAS[0])
        scalar = firm3dpp.test_derivatives_saw(*args)
        args = list(derivative_args(cfield, stz, vpar, time))
        args[4] = np.array([OMEGAS[0], OMEGAS[0]])
        array = firm3dpp.test_derivatives_saw(*args)
        np.testing.assert_array_equal(scalar, array)

        args = list(derivative_args(cfield, stz, vpar, time))
        args[4] = OMEGAS
        scalar_phase = firm3dpp.test_derivatives_saw(*args, 0.4)
        args = list(derivative_args(cfield, stz, vpar, time))
        args[4] = OMEGAS
        array_phase = firm3dpp.test_derivatives_saw(*args, np.array([0.4, 0.4]))
        np.testing.assert_array_equal(scalar_phase, array_phase)

    def test_fail_closed(self):
        _, cfield = saw_field("vac")
        stz, vpar = STZ[:1], np.array([0.4 * V0])
        time = np.array([1e-5])
        cases = {
            "zero": 0.0,
            "nan": np.nan,
            "inf": np.inf,
            "short": np.array([1e5]),
            "second zero": np.array([1e5, 0.0]),
            "2-D": np.ones((1, 2)),
        }
        for name, omega in cases.items():
            with self.subTest(name):
                args = list(derivative_args(cfield, stz, vpar, time))
                args[4] = omega
                with self.assertRaises(ValueError):
                    firm3dpp.test_derivatives_saw(*args)

        for name, phases in {
            "empty": [],
            "nan": [0.0, np.nan],
            "inf": [0.0, np.inf],
            "2-D": np.zeros((1, 2)),
        }.items():
            with self.subTest(phase=name):
                args = list(derivative_args(cfield, stz, vpar, time)) + [phases]
                with self.assertRaises(ValueError):
                    firm3dpp.test_derivatives_saw(*args)

        with self.subTest("non-contiguous phihats"):
            args = list(derivative_args(cfield, stz, vpar, time))
            args[8] = np.array(cfield.saw_phihats, order="F")
            with self.assertRaises(ValueError):
                firm3dpp.test_derivatives_saw(*args)

        # Single- and double-precision reciprocal overflow, true underflow, and
        # overflow must all fail closed on both vacuum and nok derivative calls.
        for label, dtype, bad_omega, bad_phase in (
            ("f64 reciprocal overflow", np.float64, 1e-310, None),
            ("f32 reciprocal overflow", np.float32, 1e-45, None),
            (
                "f32 rounded-omega reciprocal overflow",
                np.float32,
                (2.0**-128) * (1.0 + 1e-7),
                None,
            ),
            ("f32 underflow to zero", np.float32, 1e-46, None),
            ("f32 omega overflow", np.float32, 1e39, None),
        ):
            for fn_name in ("test_derivatives_saw", "test_derivatives_saw_nok"):
                with self.subTest(label=label, fn=fn_name):
                    args = list(derivative_args(cfield, stz, vpar, time, dtype=dtype))
                    args[4] = bad_omega
                    with self.assertRaises(ValueError):
                        getattr(firm3dpp, fn_name)(*args, bad_phase)

        # Very large finite phases (1e20 rad) must use accurate argument
        # reduction so CPU and GPU agree in both float64 and float32.
        eq = equilibrium("vac")
        saw_ref, _ = saw_field("vac")
        huge_phases = np.array([1e20, -1e20])
        huge_saw = bmf.ShearAlfvenWavesSuperposition(
            [
                rephase(saw_ref.get_wave(0), OMEGAS[0], huge_phases[0], eq),
                rephase(saw_ref.get_wave(1), OMEGAS[1], huge_phases[1], eq),
            ]
        )
        pt = np.array([[0.31, 0.4, 0.7]])
        vp = np.array([0.4 * V0])
        tt = np.array([1e-5])
        cpu_huge = np.asarray(
            firm3dpp.simsopt_derivs_saw(
                huge_saw,
                pt[0].tolist(),
                MASS,
                CHARGE,
                V0,
                float(vp[0]),
                float(tt[0]),
                "vacuum_saw",
            ),
            dtype=np.float64,
        )
        gpu_huge64 = np.asarray(
            firm3dpp.test_derivatives_saw(
                *derivative_args(cfield, pt, vp, tt, dtype=np.float64),
                huge_phases,
            ),
            dtype=np.float64,
        )
        gpu_huge32 = np.asarray(
            firm3dpp.test_derivatives_saw(
                *derivative_args(cfield, pt, vp, tt, dtype=np.float32),
                huge_phases,
            ),
            dtype=np.float64,
        )
        scale_huge = np.max(np.abs(cpu_huge)) + 1e-16
        self.assertLess(np.max(np.abs(gpu_huge64 - cpu_huge)) / scale_huge, 1e-6)
        self.assertLess(np.max(np.abs(gpu_huge32 - cpu_huge)) / scale_huge, 1e-4)

        # Finite phases beyond FLT_MAX reduce mod 2*pi in double before float32 cast.
        f32_large = firm3dpp.test_derivatives_saw(
            *derivative_args(cfield, pt, vp, tt, dtype=np.float32),
            np.array([1e40, -1e40], dtype=np.float64),
        )
        self.assertTrue(np.all(np.isfinite(f32_large)))

        # Large finite phases reduced modulo 2*pi on host stay accurate in f32.
        large_phase = cfield.saw_phases + 2.0 * np.pi * 10000.0
        ref32 = firm3dpp.test_derivatives_saw(
            *derivative_args(cfield, stz, vpar, time, dtype=np.float32),
            cfield.saw_phases,
        )
        big32 = firm3dpp.test_derivatives_saw(
            *derivative_args(cfield, stz, vpar, time, dtype=np.float32),
            large_phase,
        )
        scale = np.max(np.abs(ref32)) + 1e-16
        self.assertLess(np.max(np.abs(big32 - ref32)) / scale, 1e-5)

        # Empty public trace_particles_boozer_perturbed rejects f64 1e-310.
        firm3d.set_device("gpu", precision="double", resolution=RES)
        try:
            bad_saw = bmf.ShearAlfvenWavesSuperposition(
                [rephase(saw_ref.get_wave(0), 1e-310, 0.0, eq)]
            )
            with self.assertRaises(ValueError):
                trace_particles_boozer_perturbed(
                    bad_saw,
                    np.empty((0, 3), dtype=np.float64),
                    np.empty(0, dtype=np.float64),
                    np.empty(0, dtype=np.float64),
                    tmax=1e-6,
                    forget_exact_path=True,
                )
        finally:
            firm3d.set_device("cpu")
            firm3d.clear_gpu_field_cache()

        # Empty tracing batches still validate SAW frequency and phase inputs.
        empty_f64 = np.empty(0, dtype=np.float64)
        with self.assertRaises(ValueError):
            firm3dpp.boozer_saw_gpu_tracing(
                quad_pts=cfield.quad_info,
                srange=cfield.srange,
                trange=cfield.trange,
                zrange=cfield.zrange,
                saw_omega=0.0,
                saw_srange=cfield.saw_srange,
                saw_m=cfield.saw_m,
                saw_n=cfield.saw_n,
                saw_phihats=cfield.saw_phihats,
                saw_nharmonics=cfield.saw_nharmonics,
                stz_init=np.empty((0, 3), dtype=np.float64),
                m=MASS,
                q=CHARGE,
                vtotal=V0,
                vtang=empty_f64,
                tmax=empty_f64,
                tol=1e-8,
                dt_in=empty_f64,
                mu_in=empty_f64,
                psi0=cfield.psi0,
                nparticles=0,
            )


@unittest.skipUnless(HAS_CUDA, "CUDA support not available")
class TestSawTracing(unittest.TestCase):
    def setUp(self):
        firm3d.clear_gpu_field_cache()
        firm3d.set_device("cpu")
        self.addCleanup(firm3d.set_device, "cpu")
        self.addCleanup(firm3d.clear_gpu_field_cache)

    def test_multi_freq_nonzero_phase_saw_gpu(self):
        vpar = 0.5 * V0 * np.ones(len(STZ))
        for kind, precision, kernels in (
            ("vac", "double", ("boozer_saw_gpu_tracing",)),
            ("nok", "double", ("boozer_saw_nok_gpu_tracing",)),
            ("vac", "single", ("boozer_saw_gpu_tracing",)),
        ):
            with self.subTest(kind=kind, precision=precision):
                saw, cfield = saw_field(kind)
                if precision == "single":
                    cfield = CatapultPerturbedBoozerField(
                        saw, RES, RES, RES, precision="single"
                    )
                mus = moments(saw, STZ, vpar)
                firm3d.set_device("gpu", precision=precision, resolution=RES)
                with mock.patch.object(
                    firm3dpp, kernels[0], wraps=getattr(firm3dpp, kernels[0])
                ) as spy:
                    gpu, _ = trace_particles_boozer_perturbed_gpu(
                        cfield, STZ, vpar, mus, tmax=TMAX, tol=1e-8
                    )
                    self.assertTrue(spy.called)
                    if precision == "double":
                        spy.reset_mock()
                        gpu_dispatch, _ = trace_particles_boozer_perturbed(
                            saw,
                            STZ,
                            vpar,
                            mus,
                            tmax=TMAX,
                            tol=1e-8,
                            forget_exact_path=True,
                        )
                        self.assertTrue(spy.called)
                        np.testing.assert_allclose(
                            final_state(gpu_dispatch),
                            final_state(gpu),
                            rtol=0,
                            atol=1e-12,
                        )

                firm3d.set_device("cpu")
                cpu = [
                    trace_particles_boozer_perturbed(
                        saw,
                        STZ[i : i + 1],
                        vpar[i : i + 1],
                        mus[i : i + 1],
                        tmax=float(ty[-1, 0]),
                        tol=1e-9,
                        forget_exact_path=True,
                    )[0][0]
                    for i, ty in enumerate(gpu)
                ]
                atol = 1e-5 if precision == "double" else 1e-3
                np.testing.assert_allclose(
                    final_state(gpu), final_state(cpu), rtol=0, atol=atol
                )

                if precision == "double":
                    # Negative control: zeroing wave phases must shift the trace
                    # well beyond the parity tolerance.
                    eq = equilibrium(kind)
                    zero_saw = bmf.ShearAlfvenWavesSuperposition(
                        [
                            rephase(saw.get_wave(0), OMEGAS[0], 0.0, eq),
                            rephase(saw.get_wave(1), OMEGAS[1], 0.0, eq),
                        ]
                    )
                    zero_cfield = CatapultPerturbedBoozerField(
                        zero_saw, RES, RES, RES
                    )
                    gpu_zero, _ = trace_particles_boozer_perturbed_gpu(
                        zero_cfield, STZ, vpar, mus, tmax=TMAX, tol=1e-8
                    )
                    self.assertGreater(
                        np.max(np.abs(final_state(gpu_zero) - final_state(gpu))),
                        1e-4,
                    )

    def test_zero_density_collisional_parity(self):
        vpar = 0.5 * V0 * np.ones(2)
        for kind in ("vac", "nok"):
            with self.subTest(kind=kind):
                saw, cfield = saw_field(kind)
                mus = moments(saw, STZ, vpar)
                firm3d.set_device("gpu", precision="double", resolution=RES)
                gpu, _ = trace_particles_boozer_perturbed_with_collisions_gpu(
                    cfield, STZ, vpar, mus, ZERO, tmax=TMAX, tol=1e-8
                )
                firm3d.set_device("cpu")
                cpu = [
                    trace_particles_boozer_perturbed_with_collisions(
                        saw,
                        STZ[i : i + 1],
                        vpar[i : i + 1],
                        mus[i : i + 1],
                        ZERO,
                        tmax=float(ty[-1, 0]),
                        tol=1e-9,
                    )[0][0]
                    for i, ty in enumerate(gpu)
                ]
                np.testing.assert_allclose(
                    final_state(gpu), final_state(cpu), rtol=0, atol=1e-4
                )

    def test_multi_freq_nonzero_phase_saw_poincare_gpu(self):
        kw = {
            "sign_vpar": 1,
            "mass": MASS,
            "charge": CHARGE,
            "Ekin": const.FUSION_ALPHA_PARTICLE_ENERGY,
            "lam": 0.05,
            "p0": np.array([[0.3, 0.2, 0.0]]),
            "helicity_M": 1,
            "helicity_N": 4,
            "helicity_Mp": 0,
            "helicity_Np": 1,
            "s_init": [0.3, 0.45],
            "chis_init": [0.2, 1.8],
            "Nmaps": 15,
            "tmax": 1e-4,
            "solver_options": {"tol": 1e-10},
        }
        for kind, kernel in (
            ("vac", "boozer_saw_poincare_gpu_tracing"),
            ("nok", "boozer_saw_nok_poincare_gpu_tracing"),
        ):
            with self.subTest(kind=kind):
                saw, _ = saw_field(kind)
                phases_before = np.array(
                    [float(saw.get_wave(i).phase) for i in range(len(saw))]
                )
                firm3d.set_device("cpu")
                cpu = PassingPerturbedPoincare(saw, **kw)
                firm3d.set_device("gpu", precision="double", resolution=RES)
                with mock.patch.object(
                    firm3dpp, kernel, wraps=getattr(firm3dpp, kernel)
                ) as spy:
                    gpu = PassingPerturbedPoincare(saw, **kw)
                self.assertEqual(spy.call_count, 1)
                np.testing.assert_allclose(
                    np.asarray(gpu.s_all), np.asarray(cpu.s_all),
                    rtol=0, atol=1e-5,
                )
                np.testing.assert_allclose(
                    np.asarray(gpu.chis_all), np.asarray(cpu.chis_all),
                    rtol=0, atol=1e-4,
                )
                np.testing.assert_allclose(
                    np.asarray(gpu.t_all), np.asarray(cpu.t_all),
                    rtol=0, atol=1e-9,
                )
                np.testing.assert_array_equal(
                    [float(saw.get_wave(i).phase) for i in range(len(saw))],
                    phases_before,
                )
                # Separate negative controls: changing only harmonic 2's
                # frequency OR zeroing only the phases must each shift the map.
                eq = equilibrium(kind)
                freq_alt = bmf.ShearAlfvenWavesSuperposition(
                    [
                        rephase(saw.get_wave(0), OMEGAS[0], PHASES[0], eq),
                        rephase(saw.get_wave(1), OMEGAS[0], PHASES[1], eq),
                    ]
                )
                phase_alt = bmf.ShearAlfvenWavesSuperposition(
                    [
                        rephase(saw.get_wave(0), OMEGAS[0], 0.0, eq),
                        rephase(saw.get_wave(1), OMEGAS[1], 0.0, eq),
                    ]
                )
                for ctrl_name, alt_saw in (
                    ("frequency-only", freq_alt),
                    ("phase-only", phase_alt),
                ):
                    with self.subTest(kind=kind, control=ctrl_name):
                        alt_gpu = PassingPerturbedPoincare(alt_saw, **kw)
                        self.assertGreater(
                            np.max(
                                np.abs(
                                    np.asarray(alt_gpu.s_all)
                                    - np.asarray(gpu.s_all)
                                )
                            ),
                            1e-4,
                        )

    def test_six_harmonics_multi_warp_iteration_parity(self):
        """Exercise >4 harmonics so the 4-lane warp loop runs multiple passes."""
        eq = equilibrium("vac")
        base = bmf.ShearAlfvenWavesSuperposition.from_ae3d(
            bmf.AE3DEigenvector.load_from_numpy(filename=AE), eq, 5e-3, 1.7
        )
        omegas6 = np.array([1.1e5, 1.7e5, 2.3e5, 2.9e5, 3.5e5, 4.1e5])
        phases6 = np.array([0.2, -0.5, 1.3, -1.7, 2.4, -2.9])
        waves6 = [
            rephase(base.get_wave(i % len(base)), omegas6[i], phases6[i], eq)
            for i in range(6)
        ]
        saw6 = bmf.ShearAlfvenWavesSuperposition(waves6)
        cfield6 = CatapultPerturbedBoozerField(saw6, RES, RES, RES)
        self.addCleanup(cfield6.release_gpu_table)
        stz = np.array([[0.31, 0.4, 0.7], [0.51, 2.0, 1.2]])
        vpar = np.array([0.5 * V0, -0.45 * V0])
        time = np.array([0.0, 2e-5])
        cpu_d = np.array(
            [
                firm3dpp.simsopt_derivs_saw(
                    saw6,
                    stz[i].tolist(),
                    MASS,
                    CHARGE,
                    V0,
                    float(vpar[i]),
                    float(time[i]),
                    "vacuum_saw",
                )
                for i in range(len(stz))
            ],
            dtype=np.float64,
        )
        gpu_d64 = np.asarray(
            firm3dpp.test_derivatives_saw(
                *derivative_args(cfield6, stz, vpar, time, dtype=np.float64),
                cfield6.saw_phases,
            ),
            dtype=np.float64,
        ).reshape(-1, 4)
        gpu_d32 = np.asarray(
            firm3dpp.test_derivatives_saw(
                *derivative_args(cfield6, stz, vpar, time, dtype=np.float32),
                cfield6.saw_phases,
            ),
            dtype=np.float64,
        ).reshape(-1, 4)
        scale = np.max(np.abs(cpu_d)) + 1e-16
        self.assertLess(np.max(np.abs(gpu_d64 - cpu_d)) / scale, 1e-6)
        self.assertLess(np.max(np.abs(gpu_d32 - cpu_d)) / scale, 1e-4)

        mus = moments(saw6, stz, vpar)
        gpu_res, _ = trace_particles_boozer_perturbed_gpu(
            cfield6, stz, vpar, mus, tmax=TMAX, tol=1e-8
        )
        cpu_res = [
            trace_particles_boozer_perturbed(
                saw6,
                stz[i : i + 1],
                vpar[i : i + 1],
                mus[i : i + 1],
                tmax=float(gpu_res[i][-1, 0]),
                tol=1e-8,
                forget_exact_path=True,
            )[0][0]
            for i in range(len(stz))
        ]
        np.testing.assert_allclose(
            final_state(gpu_res), final_state(cpu_res), rtol=0, atol=1e-5
        )


@unittest.skipUnless(HAS_CUDA, "CUDA support not available")
class TestSawBoundary(unittest.TestCase):
    def setUp(self):
        firm3d.set_device("cpu")
        self.saw, self.cfield = saw_field("vac")

    def test_tracing_scalar_omega_without_phases(self):
        stz = STZ[:1]
        vpar = np.array([0.5 * V0])
        mus = moments(self.saw, stz, vpar)
        kwargs = {
            "quad_pts": self.cfield.quad_info,
            "srange": self.cfield.srange,
            "trange": self.cfield.trange,
            "zrange": self.cfield.zrange,
            "saw_srange": self.cfield.saw_srange,
            "saw_m": self.cfield.saw_m,
            "saw_n": self.cfield.saw_n,
            "saw_phihats": self.cfield.saw_phihats,
            "saw_nharmonics": self.cfield.saw_nharmonics,
            "stz_init": pseudo_cartesian(stz),
            "m": MASS,
            "q": CHARGE,
            "vtotal": V0,
            "vtang": vpar,
            "tmax": np.array([1e-7]),
            "tol": 1e-8,
            "dt_in": np.array([-1.0]),
            "mu_in": mus,
            "psi0": self.cfield.psi0,
            "nparticles": 1,
        }
        scalar = firm3dpp.boozer_saw_gpu_tracing(saw_omega=OMEGAS[0], **kwargs)
        array = firm3dpp.boozer_saw_gpu_tracing(
            saw_omega=np.array([OMEGAS[0], OMEGAS[0]]), **kwargs
        )
        np.testing.assert_allclose(scalar, array, rtol=0, atol=0)

    def test_zero_harmonic_normalizes_unchecked_srange(self):
        stz = STZ[:1]
        vpar = np.array([0.5 * V0])
        mus = moments(self.saw, stz, vpar)
        out = firm3dpp.boozer_saw_gpu_tracing(
            quad_pts=self.cfield.quad_info,
            srange=self.cfield.srange,
            trange=self.cfield.trange,
            zrange=self.cfield.zrange,
            saw_omega=np.empty(0, dtype=np.float64),
            saw_srange=(0.0, 0.0, 1e30),
            saw_m=np.empty(0, dtype=np.int32),
            saw_n=np.empty(0, dtype=np.int32),
            saw_phihats=np.empty(0, dtype=np.float64),
            saw_nharmonics=0,
            stz_init=pseudo_cartesian(stz),
            m=MASS,
            q=CHARGE,
            vtotal=V0,
            vtang=vpar,
            tmax=np.array([1e-7]),
            tol=1e-8,
            dt_in=np.array([-1.0]),
            mu_in=mus,
            psi0=self.cfield.psi0,
            nparticles=1,
        )
        self.assertEqual(len(out), 7)
        self.assertTrue(np.all(np.isfinite(out)))

    def test_cpu_poincare_saw_at_time_preserves_shift_for_large_phases(self):
        eq = equilibrium("vac")
        for huge_phase in (1e20, -1e20):
            with self.subTest(phase=huge_phase):
                w = rephase(self.saw.get_wave(0), 1000.0, huge_phase, eq)
                sup = bmf.ShearAlfvenWavesSuperposition([w])
                shifted = _saw_at_time(sup, 1e-3)
                orig_red = _reduce_saw_phase(huge_phase)
                diff = (shifted.peek_wave(0).phase - orig_red + np.pi) % (
                    2.0 * np.pi
                ) - np.pi
                self.assertAlmostEqual(diff, 1.0, places=12)
                self.assertEqual(w.phase, huge_phase)

    def test_gpu_helpers_reject_32bit_index_overflow_and_empty_raw_saw(self):
        empty_f64 = np.empty(0, dtype=np.float64)
        # Grid with 64 * n_cells <= INT_MAX (1.728e9) but 64 * n_cells * 10 > INT_MAX
        # must fail the 32-bit indexing check before buffer validation.
        big_range = (0.0, 1.0, 3 * 300 + 1)
        with self.assertRaisesRegex(ValueError, "32-bit indexing"):
            firm3dpp.test_derivatives_saw(
                empty_f64,
                big_range,
                big_range,
                big_range,
                self.cfield.saw_omegas,
                self.cfield.saw_srange,
                self.cfield.saw_m,
                self.cfield.saw_n,
                self.cfield.saw_phihats,
                self.cfield.saw_nharmonics,
                empty_f64,
                empty_f64,
                empty_f64,
                V0,
                MASS,
                CHARGE,
                self.cfield.psi0,
                0,
                self.cfield.saw_phases,
            )
        with self.assertRaisesRegex(ValueError, "32-bit indexing"):
            firm3dpp.test_timestep_saw(
                empty_f64,
                big_range,
                big_range,
                big_range,
                self.cfield.saw_omegas,
                self.cfield.saw_srange,
                self.cfield.saw_m,
                self.cfield.saw_n,
                self.cfield.saw_phihats,
                self.cfield.saw_nharmonics,
                empty_f64,
                MASS,
                CHARGE,
                V0,
                empty_f64,
                empty_f64,
                1e-8,
                self.cfield.psi0,
                0,
                self.cfield.saw_phases,
            )

        # Huge particle counts near INT_MAX must fail 32-bit kernel indexing checks.
        huge_n = (1 << 31) - 1
        with self.assertRaisesRegex(ValueError, "32-bit kernel indexing"):
            firm3dpp.test_derivatives_saw(
                self.cfield.quad_info,
                self.cfield.srange,
                self.cfield.trange,
                self.cfield.zrange,
                self.cfield.saw_omegas,
                self.cfield.saw_srange,
                self.cfield.saw_m,
                self.cfield.saw_n,
                self.cfield.saw_phihats,
                self.cfield.saw_nharmonics,
                empty_f64,
                empty_f64,
                empty_f64,
                V0,
                MASS,
                CHARGE,
                self.cfield.psi0,
                huge_n,
                self.cfield.saw_phases,
            )
        with self.assertRaisesRegex(ValueError, "32-bit kernel indexing"):
            firm3dpp.test_timestep_saw(
                self.cfield.quad_info,
                self.cfield.srange,
                self.cfield.trange,
                self.cfield.zrange,
                self.cfield.saw_omegas,
                self.cfield.saw_srange,
                self.cfield.saw_m,
                self.cfield.saw_n,
                self.cfield.saw_phihats,
                self.cfield.saw_nharmonics,
                empty_f64,
                MASS,
                CHARGE,
                V0,
                empty_f64,
                empty_f64,
                1e-8,
                self.cfield.psi0,
                huge_n,
                self.cfield.saw_phases,
            )

        # Strided particle buffers must still be rejected on empty raw SAW calls.
        strided_stz = np.zeros((4, 3), dtype=np.float64)[::2]
        with self.assertRaisesRegex(ValueError, "C-contiguous"):
            firm3dpp.boozer_saw_gpu_tracing(
                quad_pts=self.cfield.quad_info,
                srange=self.cfield.srange,
                trange=self.cfield.trange,
                zrange=self.cfield.zrange,
                saw_omega=self.cfield.saw_omegas,
                saw_srange=self.cfield.saw_srange,
                saw_m=self.cfield.saw_m,
                saw_n=self.cfield.saw_n,
                saw_phihats=self.cfield.saw_phihats,
                saw_nharmonics=self.cfield.saw_nharmonics,
                stz_init=strided_stz,
                m=MASS,
                q=CHARGE,
                vtotal=V0,
                vtang=empty_f64,
                tmax=empty_f64,
                tol=1e-8,
                dt_in=empty_f64,
                mu_in=empty_f64,
                psi0=self.cfield.psi0,
                nparticles=0,
                saw_phases=self.cfield.saw_phases,
            )

        # Valid empty raw-array SAW tracing and Poincare calls return empty cleanly.
        empty_trace = firm3dpp.boozer_saw_gpu_tracing(
            quad_pts=self.cfield.quad_info,
            srange=self.cfield.srange,
            trange=self.cfield.trange,
            zrange=self.cfield.zrange,
            saw_omega=self.cfield.saw_omegas,
            saw_srange=self.cfield.saw_srange,
            saw_m=self.cfield.saw_m,
            saw_n=self.cfield.saw_n,
            saw_phihats=self.cfield.saw_phihats,
            saw_nharmonics=self.cfield.saw_nharmonics,
            stz_init=np.empty((0, 3), dtype=np.float64),
            m=MASS,
            q=CHARGE,
            vtotal=V0,
            vtang=empty_f64,
            tmax=empty_f64,
            tol=1e-8,
            dt_in=empty_f64,
            mu_in=empty_f64,
            psi0=self.cfield.psi0,
            nparticles=0,
            saw_phases=self.cfield.saw_phases,
        )
        self.assertEqual(len(empty_trace), 0)

        ep, hits, counts = firm3dpp.boozer_saw_poincare_gpu_tracing(
            self.cfield.quad_info,
            self.cfield.srange,
            self.cfield.trange,
            self.cfield.zrange,
            self.cfield.saw_omegas,
            self.cfield.saw_srange,
            self.cfield.saw_m,
            self.cfield.saw_n,
            self.cfield.saw_phihats,
            self.cfield.saw_nharmonics,
            np.empty((0, 3), dtype=np.float64),
            MASS,
            CHARGE,
            V0,
            empty_f64,
            empty_f64,
            1e-8,
            empty_f64,
            empty_f64,
            self.cfield.psi0,
            0,
            [0.0],
            [1.0],
            [0.0],
            [0.0],
            [],
            4,
            0.0,
            1.0,
            False,
            False,
            self.cfield.saw_phases,
        )
        self.assertEqual(ep.shape, (0, 7))
        self.assertEqual(hits.shape, (0, 4, 7))
        self.assertEqual(counts.shape, (0,))
