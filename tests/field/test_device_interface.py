"""
Tests for the DESC-style device interface and its GPU fast paths.

The CPU-only tests pin down the configuration state machine, the fail-closed
validation of CPU options that the GPU kernels cannot honour, the field cache,
and the MPI sharding of particles.  The CUDA tests exercise the positive fast
path: the CPU entry points must call the CUDA kernels, the field cache must be
reused and invalidated, and the orbits must agree with the CPU tracer.
"""

import functools
import gc
import os
import tempfile
import types
import unittest
import weakref
from pathlib import Path
from unittest import mock

import numpy as np

import firm3d
import firm3dpp
from firm3d._core import device
from firm3d.catapult import field as catapult_field_mod
from firm3d.catapult.field import (
    CatapultBoozerField,
    CatapultPerturbedBoozerField,
)
from firm3d.catapult.tracing import trace_particles_boozer_gpu
from firm3d.field.boozermagneticfield import (
    BoozerAnalytic,
    BoozerRadialInterpolant,
    InterpolatedBoozerField,
    ShearAlfvenHarmonic,
    ShearAlfvenWavesSuperposition,
)
from firm3d.field.collisions import (
    ThermalBackground,
    trace_particles_boozer_perturbed_with_collisions,
    trace_particles_boozer_with_collisions,
)
from firm3d.field.tracing import (
    IterationStoppingCriterion,
    MaxToroidalFluxStoppingCriterion,
    MinToroidalFluxStoppingCriterion,
    trace_particles_boozer,
    trace_particles_boozer_perturbed,
)
from firm3d.saw.ae3d import AE3DEigenvector
from firm3d.util.constants import (
    ALPHA_PARTICLE_CHARGE as CHARGE,
)
from firm3d.util.constants import (
    ALPHA_PARTICLE_MASS as MASS,
)
from firm3d.util.constants import (
    ELEMENTARY_CHARGE,
    FUSION_ALPHA_PARTICLE_ENERGY as ENERGY,
    PROTON_MASS,
)

HAS_CUDA = hasattr(firm3dpp, "test_gpu_interpolation")
ROOT = Path(__file__).resolve().parents[2]
INPUTS = ROOT / "examples" / "inputs"
AE_FILE = ROOT / "examples" / "tracing_with_AE" / "ae.npy"
VELOCITY = np.sqrt(2 * ENERGY / MASS)
RESOLUTION = 9

# Captured before any test can change the process-wide device.
_INITIAL_CONFIG = dict(firm3d.device_config())


def _input(name):
    return str(INPUTS / name)


@functools.cache
def _analytic_field():
    """A small analytic vacuum equilibrium and its interpolant."""
    base = BoozerAnalytic(etabar=0.0, B0=1.0, N=0, G0=1.1, psi0=1.0, iota0=0.4)
    field = InterpolatedBoozerField(
        base, 3, ns_interp=8, ntheta_interp=8, nzeta_interp=8
    )
    return base, field


@functools.cache
def _non_stellarator_symmetric_field():
    base = BoozerAnalytic(etabar=0.0, B0=1.0, N=0, G0=1.1, psi0=1.0, iota0=0.4)
    field = InterpolatedBoozerField(
        base,
        3,
        ns_interp=8,
        ntheta_interp=8,
        nzeta_interp=8,
        stellsym=False,
    )
    return base, field


@functools.cache
def _vacuum_field():
    bri = BoozerRadialInterpolant(
        _input("boozmn_ariescs_low_res.nc"), 3, enforce_vacuum=True
    )
    field = InterpolatedBoozerField(
        bri,
        3,
        ns_interp=RESOLUTION,
        ntheta_interp=RESOLUTION,
        nzeta_interp=RESOLUTION,
    )
    return bri, field


@functools.cache
def _nok_field():
    bri = BoozerRadialInterpolant(_input("boozmn_aten_rescaled.nc"), 3, no_K=True)
    field = InterpolatedBoozerField(
        bri,
        3,
        ns_interp=RESOLUTION,
        ntheta_interp=RESOLUTION,
        nzeta_interp=RESOLUTION,
    )
    return bri, field


@functools.cache
def _finite_beta_field():
    # from_booz_xform with ns=8 is much faster than computing K on the full
    # 200-surface boozmn grid, while still producing a genuine field_type="".
    return InterpolatedBoozerField.from_booz_xform(
        _input("boozmn_beta2.5_QA.nc"),
        degree=3,
        ns=8,
        ntheta=8,
        nzeta=8,
        no_K=False,
        write_boozmn=False,
    )


def _harmonic(field, phase=0.0, omega=1e5):
    return ShearAlfvenHarmonic(1e3, 2, 1, omega, phase, field)


def _saw_from_ae(field):
    return ShearAlfvenWavesSuperposition.from_ae3d(
        eigenvector=AE3DEigenvector.load_from_numpy(filename=str(AE_FILE)),
        B0=field,
        max_dB_normal_by_B0=5e-3,
        minor_radius_meters=1.7,
    )


def _launch_particles(nparticles=24, seed=7):
    rng = np.random.default_rng(seed)
    stz = np.column_stack(
        [
            rng.uniform(0.2, 0.55, nparticles),
            rng.uniform(0.0, 2 * np.pi, nparticles),
            rng.uniform(0.0, 2 * np.pi, nparticles),
        ]
    )
    vpar = rng.uniform(-0.25, 0.25, nparticles) * VELOCITY
    return stz, vpar


def _final_states(res_tys):
    """Final (t, x1, x2, zeta, vpar) rows, with x1, x2 pseudo-Cartesian."""
    final = np.array([traj[-1] for traj in res_tys], dtype=np.float64)
    s = final[:, 1].copy()
    theta = final[:, 2].copy()
    final[:, 1] = s * np.cos(theta)
    final[:, 2] = s * np.sin(theta)
    return final


def _assert_orbits_close(testcase, cpu, gpu, tmax):
    kept = (cpu[:, 0] >= 0.9 * tmax) & (gpu[:, 0] >= 0.9 * tmax)
    testcase.assertGreaterEqual(
        int(np.count_nonzero(kept)),
        max(1, len(kept) // 2),
        "too few particles survived on both CPU and GPU to compare orbits",
    )
    np.testing.assert_allclose(
        gpu[kept, 1:3],
        cpu[kept, 1:3],
        rtol=5e-2,
        atol=5e-2,
        err_msg="GPU and CPU pseudo-Cartesian positions differ",
    )
    np.testing.assert_allclose(
        gpu[kept, 4],
        cpu[kept, 4],
        rtol=5e-2,
        atol=5e-2 * VELOCITY,
        err_msg="GPU and CPU parallel speeds differ",
    )


def _fake_cuda_module():
    return types.SimpleNamespace(boozer_gpu_tracing=lambda **kwargs: None)


class _DeviceTestCase(unittest.TestCase):
    """Save and restore all process-wide device state around each test."""

    def setUp(self):
        self._saved_env = {
            key: os.environ.get(key)
            for key in ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER")
        }
        self._saved_config = dict(getattr(device, "_config", {}))
        self._saved_cuda_initialized = getattr(device, "_cuda_initialized", False)
        self._saved_bound_gpuid = getattr(device, "_bound_gpuid", None)
        self._saved_orig_visible = getattr(device, "_original_visible_devices", None)
        self._saved_last_visible = getattr(
            device, "_last_written_visible_devices", None
        )
        firm3d.set_device("cpu")
        firm3d.clear_gpu_field_cache()

    def tearDown(self):
        firm3d.set_device("cpu")
        config = getattr(device, "_config", None)
        if config is not None:
            config.clear()
            config.update(self._saved_config)
        device._cuda_initialized = self._saved_cuda_initialized
        device._bound_gpuid = self._saved_bound_gpuid
        device._original_visible_devices = self._saved_orig_visible
        device._last_written_visible_devices = self._saved_last_visible
        for key, value in self._saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        firm3d.clear_gpu_field_cache()

    def _patch_cuda_available(self):
        patcher = mock.patch.object(device, "firm3dpp", _fake_cuda_module())
        patcher.start()
        self.addCleanup(patcher.stop)


class TestDeviceState(_DeviceTestCase):
    def test_default_device_is_cpu(self):
        self.assertEqual(_INITIAL_CONFIG["kind"], "cpu")
        self.assertEqual(
            set(_INITIAL_CONFIG),
            {"kind", "gpuid", "precision", "resolution"},
        )

    def test_device_config_returns_a_copy(self):
        before = firm3d.device_config()
        returned = firm3d.device_config()
        returned["kind"] = "gpu"
        returned["precision"] = "single"
        returned["resolution"] = (1, 1, 1)
        self.assertEqual(firm3d.device_config(), before)
        self.assertEqual(firm3d.get_device(), "cpu")

    def test_invalid_kind_leaves_config_unchanged(self):
        before = firm3d.device_config()
        for kind in ("tpu", 123):
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                firm3d.set_device(kind)
            self.assertEqual(firm3d.device_config(), before)

    def test_cpu_rejects_gpu_only_options(self):
        cases = (
            {"gpuid": 0},
            {"precision": "single"},
            {"resolution": 10},
        )
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                firm3d.set_device("cpu", **kwargs)
            self.assertEqual(firm3d.get_device(), "cpu")

    def test_invalid_gpuid_is_rejected(self):
        self._patch_cuda_available()
        for gpuid in (-1, True, "0"):
            with self.subTest(gpuid=gpuid), self.assertRaises(ValueError):
                firm3d.set_device("gpu", gpuid=gpuid)
            self.assertEqual(firm3d.get_device(), "cpu")

    def test_invalid_resolution_is_rejected(self):
        self._patch_cuda_available()
        for resolution in (0, -5, True, (5, 5), (5, 0, 5)):
            with self.subTest(resolution=resolution), self.assertRaises(ValueError):
                firm3d.set_device("gpu", resolution=resolution)
            self.assertEqual(firm3d.get_device(), "cpu")

    def test_missing_cuda_fails_closed(self):
        with (
            mock.patch.object(device, "firm3dpp", types.SimpleNamespace()),
            self.assertRaises(RuntimeError),
        ):
            firm3d.set_device("gpu")
        self.assertEqual(firm3d.get_device(), "cpu")

    def test_empty_visible_devices_fails_closed(self):
        self._patch_cuda_available()
        with (
            mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}),
            self.assertRaises(RuntimeError),
        ):
            firm3d.set_device("gpu")
        self.assertEqual(firm3d.get_device(), "cpu")

    def test_cpu_device_does_not_clobber_visible_devices(self):
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"}):
            firm3d.set_device("cpu")
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "0")

    def test_gpuid_cannot_change_after_cuda_initialization(self):
        self._patch_cuda_available()
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"}):
            device._cuda_initialized = True
            device._bound_gpuid = 0
            with self.assertRaises(RuntimeError):
                firm3d.set_device("gpu", gpuid=1)
            firm3d.set_device("gpu", gpuid=0)
        self.assertEqual(firm3d.get_device(), "gpu")
        self.assertEqual(firm3d.device_config()["gpuid"], 0)

    def test_max_toroidal_flux_criterion_records_its_bound(self):
        criterion = MaxToroidalFluxStoppingCriterion(1.0)
        self.assertEqual(criterion.max_s, 1.0)


class TestGPUFailClosedOptions(_DeviceTestCase):
    def setUp(self):
        super().setUp()
        self._patch_cuda_available()
        firm3d.set_device("gpu", resolution=(6, 6, 6))
        self.field = _analytic_field()[1]
        self.stz, self.vpar = _launch_particles(2, seed=3)
        self.saw = _harmonic(self.field)
        self.field.set_points(self.stz)
        self.mus = (VELOCITY**2 - self.vpar**2) / (2 * self.field.modB()[:, 0])
        self.background = ThermalBackground(
            n_profile=lambda s: 1e25,
            T_profile=lambda s: 1e3,
            mass=2 * PROTON_MASS,
            charge=ELEMENTARY_CHARGE,
        )

    def _trace(self, field=None, **kwargs):
        return trace_particles_boozer(
            self.field if field is None else field,
            self.stz,
            self.vpar,
            **kwargs,
        )

    def _trace_perturbed(self, saw=None, **kwargs):
        return trace_particles_boozer_perturbed(
            self.saw if saw is None else saw,
            self.stz,
            self.vpar,
            self.mus,
            **kwargs,
        )

    def test_equilibrium_rejects_unsupported_options(self):
        cases = (
            ("symplectic", {"ODE_solver": "symplectic"}),
            ("dt", {"dt": 1e-7}),
            ("roottol", {"roottol": 1e-8}),
            ("predictor_step", {"predictor_step": True}),
            ("DP_hmin", {"DP_hmin": 1e-10}),
            ("axis 0", {"axis": 0}),
            ("axis 1", {"axis": 1}),
            ("unequal tolerances", {"abstol": 1e-6, "reltol": 1e-8}),
            ("phases", {"phases": [0.0]}),
            ("vpars", {"vpars": [0.0]}),
            ("phases_stop", {"phases_stop": True}),
            ("vpars_stop", {"vpars_stop": True}),
            (
                "non-boundary max flux",
                {"stopping_criteria": [MaxToroidalFluxStoppingCriterion(0.5)]},
            ),
            (
                "iteration",
                {"stopping_criteria": [IterationStoppingCriterion(10)]},
            ),
            (
                "multiple criteria",
                {
                    "stopping_criteria": [
                        MaxToroidalFluxStoppingCriterion(1.0),
                        MinToroidalFluxStoppingCriterion(0.01),
                    ]
                },
            ),
        )
        for name, kwargs in cases:
            with self.subTest(name=name), self.assertRaises(NotImplementedError):
                self._trace(**kwargs)

    def test_equilibrium_rejects_per_particle_energy(self):
        Ekin = np.array([1.0, 2.0]) * ENERGY
        with self.assertRaises(NotImplementedError):
            self._trace(Ekin=Ekin)

    def test_equilibrium_rejects_non_stellarator_symmetric_field(self):
        field = _non_stellarator_symmetric_field()[1]
        with self.assertRaises(NotImplementedError):
            self._trace(field=field)

    def test_equilibrium_requires_resolution_for_analytic_field(self):
        firm3d.set_device("gpu")
        base = BoozerAnalytic(etabar=1.2, B0=1.0, N=0, G0=1.1, psi0=1.0, iota0=0.4)
        with self.assertRaises(ValueError):
            self._trace(field=base)

    def test_perturbed_rejects_unsupported_options(self):
        cases = (
            ("forget_exact_path", {"forget_exact_path": False}),
            ("dt_max", {"dt_max": 1e-6}),
        )
        for name, kwargs in cases:
            with self.subTest(name=name), self.assertRaises(NotImplementedError):
                self._trace_perturbed(**kwargs)

    def test_perturbed_rejects_nonzero_phase(self):
        saw = _harmonic(self.field, phase=0.5)
        with self.assertRaises(NotImplementedError):
            self._trace_perturbed(saw=saw)

    def test_perturbed_rejects_multiple_frequencies(self):
        saw = ShearAlfvenWavesSuperposition(
            [
                _harmonic(self.field, omega=1e5),
                _harmonic(self.field, omega=2e5),
            ]
        )
        with self.assertRaises(NotImplementedError):
            self._trace_perturbed(saw=saw)

    def test_perturbed_rejects_nonuniform_radial_grid(self):
        saw = ShearAlfvenHarmonic(
            ([0.0, 0.1, 0.5, 1.0], [1e3, 2e3, 1e3, 0.0]),
            2,
            1,
            1e5,
            0.0,
            self.field,
        )
        with self.assertRaises(NotImplementedError):
            self._trace_perturbed(saw=saw)

    def _trace_collisions(self, **kwargs):
        return trace_particles_boozer_with_collisions(
            self.field,
            self.stz,
            self.vpar,
            self.background,
            **kwargs,
        )

    def test_collisions_reject_single_precision(self):
        firm3d.set_device("gpu", precision="single")
        with self.assertRaises(ValueError):
            self._trace_collisions()

    def test_collisions_reject_unsupported_options(self):
        cases = (
            ("DP_hmin", {"DP_hmin": 1e-10}),
            (
                "non-boundary max flux",
                {"stopping_criteria": [MaxToroidalFluxStoppingCriterion(0.8)]},
            ),
        )
        for name, kwargs in cases:
            with self.subTest(name=name), self.assertRaises(NotImplementedError):
                self._trace_collisions(**kwargs)

    def test_perturbed_collisions_reject_gpu(self):
        with self.assertRaises(NotImplementedError):
            trace_particles_boozer_perturbed_with_collisions(
                self.saw,
                self.stz,
                self.vpar,
                self.mus,
                self.background,
            )


class _FakeComm:
    """A one-rank view of a communicator whose other ranks answer directly."""

    def __init__(self, rank, size, nparticles):
        self.rank = rank
        self.size = size
        self.nparticles = nparticles
        self.calls = 0

    def _bounds(self, rank):
        idxs = [i * self.nparticles // self.size for i in range(self.size + 1)]
        return idxs[rank], idxs[rank + 1]

    def _expected(self, call, rank):
        if call in (0, 1):
            return None
        first, last = self._bounds(rank)
        if call == 2:
            return [np.array([[float(i)]]) for i in range(first, last)]
        return [np.asarray([]) for _ in range(first, last)]

    def allgather(self, value):
        call = self.calls
        self.calls += 1
        expected = self._expected(call, self.rank)
        if call in (0, 1):
            if value != expected:
                raise AssertionError(
                    f"rank {self.rank} sent unexpected failure payload {value!r}"
                )
            return [None for _ in range(self.size)]
        if len(value) != len(expected) or any(
            not np.array_equal(got, want) for got, want in zip(value, expected)
        ):
            raise AssertionError(f"rank {self.rank} sent the wrong local slice")
        return [self._expected(call, rank) for rank in range(self.size)]


class TestFakeMPISharding(_DeviceTestCase):
    def setUp(self):
        super().setUp()
        self._patch_cuda_available()
        firm3d.set_device("gpu", resolution=(5, 5, 5))
        self.field = _analytic_field()[1]

    @staticmethod
    def _fake_trace(cfield, stz, parallel_speeds, **kwargs):
        indices = [int(round(float(z) * 1000)) for z in np.asarray(stz)[:, 2]]
        tys = [np.array([[float(i)]]) for i in indices]
        hits = [np.asarray([]) for _ in indices]
        return tys, hits

    def test_particles_are_split_and_concatenated_in_rank_order(self):
        for size, nparticles in ((3, 10), (5, 2)):
            stz = np.column_stack(
                [
                    np.full(nparticles, 0.3),
                    np.zeros(nparticles),
                    np.arange(nparticles) * 1e-3,
                ]
            )
            vpar = np.zeros(nparticles)
            for rank in range(size):
                comm = _FakeComm(rank, size, nparticles)
                first, last = comm._bounds(rank)
                with self.subTest(size=size, nparticles=nparticles, rank=rank):
                    with mock.patch.object(
                        device.get_gpu_backend(),
                        "trace_particles_boozer_gpu",
                        side_effect=self._fake_trace,
                    ) as spy:
                        tys, hits = trace_particles_boozer(
                            self.field,
                            stz,
                            vpar,
                            comm=comm,
                        )
                    if first == last:
                        spy.assert_not_called()
                    else:
                        spy.assert_called_once()
                        sent = spy.call_args.args[1]
                        np.testing.assert_array_equal(
                            sent[:, 2], stz[first:last, 2]
                        )
                    self.assertEqual(
                        [int(traj[0, 0]) for traj in tys],
                        list(range(nparticles)),
                    )
                    self.assertEqual(len(hits), nparticles)

    def test_mpi_rank_failure_is_gathered_and_reraised_without_hanging(self):
        class _FailingComm:
            def __init__(self, rank, size):
                self.rank = rank
                self.size = size
                self.allgather_calls = 0

            def allgather(self, value):
                self.allgather_calls += 1
                if self.allgather_calls == 1:
                    return [None, None]
                if self.allgather_calls == 2:
                    return ["RuntimeError: simulated OOM", None]
                raise AssertionError("third allgather must not run after failure")

        stz = np.array([[0.3, 0.0, 0.0], [0.4, 0.0, 0.1]])
        vpar = np.zeros(2)

        for rank, should_fail in ((0, True), (1, False)):
            comm = _FailingComm(rank, 2)
            side_effect = (
                RuntimeError("simulated OOM") if should_fail else self._fake_trace
            )
            with (
                self.subTest(rank=rank),
                mock.patch.object(
                    device.get_gpu_backend(),
                    "trace_particles_boozer_gpu",
                    side_effect=side_effect,
                ),
                self.assertRaisesRegex(RuntimeError, "failed on 1 of 2 rank"),
            ):
                trace_particles_boozer(self.field, stz, vpar, comm=comm)
            self.assertEqual(comm.allgather_calls, 2)

    def test_mpi_setup_failure_is_gathered_without_hanging(self):
        class _SetupFailComm:
            def __init__(self, rank):
                self.rank = rank
                self.size = 2
                self.calls = 0

            def allgather(self, value):
                self.calls += 1
                return ["ValueError: simulated setup error", None]

        comm = _SetupFailComm(0)
        with (
            mock.patch.object(
                device.get_gpu_backend(),
                "get_catapult_boozer_field",
                side_effect=ValueError("simulated setup error"),
            ),
            self.assertRaisesRegex(RuntimeError, "setup failed on 1 of 2 rank"),
        ):
            trace_particles_boozer(
                self.field,
                np.array([[0.3, 0.0, 0.0]]),
                np.array([0.0]),
                comm=comm,
            )
        self.assertEqual(comm.calls, 1)


class TestCacheSafetyAndDeviceBindings(_DeviceTestCase):
    def setUp(self):
        super().setUp()
        self._patch_cuda_available()

    def test_gpuid_indexes_existing_cuda_visible_devices_list(self):
        os.environ["CUDA_VISIBLE_DEVICES"] = "2,5"
        firm3d.set_device("gpu", gpuid=1)
        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "5")
        # Repeating the same gpuid before CUDA init must still index "2,5".
        firm3d.set_device("gpu", gpuid=1)
        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "5")
        firm3d.set_device("gpu", gpuid=0)
        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "2")

        with self.assertRaises(ValueError):
            firm3d.set_device("gpu", gpuid=2)

    def test_mutable_boozer_analytic_is_not_cached_across_mutations(self):
        firm3d.set_device("gpu", resolution=(2, 2, 2))
        field = BoozerAnalytic(0.0, 1.0, 0, 1.0, 0.1, 0.4)
        c1 = device.get_catapult_boozer_field(field)
        field.set_B0(1.5)
        c2 = device.get_catapult_boozer_field(field)
        self.assertIsNot(c1, c2)
        self.assertFalse(np.array_equal(c1.quad_info, c2.quad_info))

    def test_nonfinite_analytic_table_is_rejected_before_upload(self):
        firm3d.set_device("gpu", resolution=(2, 2, 2))
        singular = BoozerAnalytic(0.5, 1.0, 0, 1.0, 0.1, 0.4)
        with self.assertRaises(ValueError):
            device.get_catapult_boozer_field(singular)

    def test_cached_interpolated_field_is_garbage_collected(self):
        firm3d.set_device("gpu", resolution=(2, 2, 2))
        ba = BoozerAnalytic(0.0, 1.0, 0, 1.0, 0.1, 0.4)
        ibf = InterpolatedBoozerField(
            ba, 3, ns_interp=2, ntheta_interp=2, nzeta_interp=2
        )
        ref = weakref.ref(ibf)
        cfield = device.get_catapult_boozer_field(ibf)
        self.assertIs(device.get_catapult_boozer_field(ibf), cfield)
        del cfield
        del ibf
        gc.collect()
        self.assertIsNone(ref())

    def test_direct_catapult_launch_marks_cuda_initialized(self):
        firm3d.set_device("gpu", gpuid=0, resolution=(2, 2, 2))
        ba = BoozerAnalytic(0.0, 1.0, 0, 1.0, 0.1, 0.4)
        cfield = CatapultBoozerField(ba, 2, 2, 2)
        with mock.patch.object(
            firm3dpp,
            "boozer_gpu_tracing",
            return_value=np.zeros((1, 7), dtype=np.float64),
            create=True,
        ):
            trace_particles_boozer_gpu(
                cfield,
                np.array([[0.3, 0.0, 0.0]]),
                np.array([0.0]),
                tmax=1e-6,
                forget_exact_path=True,
            )
        self.assertTrue(device._cuda_initialized)
        with self.assertRaises(RuntimeError):
            firm3d.set_device("gpu", gpuid=1)

    def test_wave_b0_reassignment_invalidates_perturbed_cache(self):
        firm3d.set_device("gpu", resolution=(2, 2, 2))
        ibf1 = InterpolatedBoozerField(
            BoozerAnalytic(0.0, 1.0, 0, 1.0, 0.1, 0.4),
            3,
            ns_interp=2,
            ntheta_interp=2,
            nzeta_interp=2,
        )
        ibf2 = InterpolatedBoozerField(
            BoozerAnalytic(0.0, 2.0, 0, 1.0, 0.1, 0.4),
            3,
            ns_interp=2,
            ntheta_interp=2,
            nzeta_interp=2,
        )
        wave = ShearAlfvenHarmonic(1e3, 1, 1, 1e5, 0.0, ibf1)
        c1 = device.get_catapult_perturbed_field(wave)
        wave.B0 = ibf2
        c2 = device.get_catapult_perturbed_field(wave)
        self.assertIsNot(c1, c2)
        self.assertIs(c2.B0, ibf2)

    def test_direct_catapult_perturbed_rejects_nonzero_phase_and_bad_srange(self):
        _, field = _analytic_field()
        bad_wave = ShearAlfvenHarmonic(1e3, 1, 1, 1e5, 0.5, field)
        with self.assertRaises(NotImplementedError):
            CatapultPerturbedBoozerField(
                ShearAlfvenWavesSuperposition([bad_wave]), 2, 2, 2
            )
        sub_s = InterpolatedBoozerField(
            BoozerAnalytic(0.0, 1.0, 0, 1.0, 0.1, 0.4),
            3,
            srange=(0.1, 0.9, 4),
            ntheta_interp=4,
            nzeta_interp=4,
        )
        firm3d.set_device("gpu", resolution=(2, 2, 2))
        with self.assertRaises(NotImplementedError):
            device.resolve_gpu_resolution(sub_s, resolution=(2, 2, 2))
        with self.assertRaises(NotImplementedError):
            CatapultBoozerField(sub_s, 2, 2, 2)
        shifted_phi = firm3dpp.Phihat([0.4, 0.7, 1.0], [1.0, 1.0, 1.0])
        shifted_wave = firm3dpp.ShearAlfvenHarmonic(
            shifted_phi, 1, 1, 1e5, 0.0, field
        )
        with self.assertRaises(NotImplementedError):
            CatapultPerturbedBoozerField(
                ShearAlfvenWavesSuperposition([shifted_wave]), 2, 2, 2
            )

    def test_input_normalization_and_exact_fail_closed_checks(self):
        _, field = _analytic_field()
        firm3d.set_device("gpu", resolution=(2, 2, 2))
        # NumPy 1-element zero array must not bypass the phases guard.
        with self.assertRaises(NotImplementedError):
            trace_particles_boozer(
                field,
                [[0.3, 0.0, 0.0]],
                [0.0],
                phases=np.array([0.0]),
            )
        # Unequal abstol/reltol even within 1e-12 must fail closed.
        with self.assertRaises(NotImplementedError):
            trace_particles_boozer(
                field,
                [[0.3, 0.0, 0.0]],
                [0.0],
                abstol=1e-8,
                reltol=1e-8 * (1.0 + 1e-13),
            )
        # 2D parallel_speeds and negative tmax must be rejected.
        with self.assertRaises(ValueError):
            trace_particles_boozer(
                field,
                [[0.3, 0.0, 0.0]],
                np.zeros((1, 1)),
            )
        with self.assertRaises(ValueError):
            trace_particles_boozer(
                field,
                [[0.3, 0.0, 0.0]],
                [0.0],
                tmax=-1e-6,
            )
        # Negative mus must be rejected (never reach kernel sentinel -1).
        wave = ShearAlfvenHarmonic(1e3, 1, 1, 1e5, 0.0, field)
        with self.assertRaises(ValueError):
            trace_particles_boozer_perturbed(
                wave,
                [[0.3, 0.0, 0.0]],
                [0.0],
                [-1.0],
                forget_exact_path=True,
            )
        # 0-D NumPy Ekin and nested list stz_inits must be accepted.
        with mock.patch.object(
            device.get_gpu_backend(),
            "trace_particles_boozer_gpu",
            return_value=([np.zeros((2, 5))], [np.asarray([])]),
        ) as spy:
            tys, _ = trace_particles_boozer(
                field,
                [[0.3, 0.0, 0.0]],
                [0.0],
                Ekin=np.asarray(ENERGY),
                tmax=1e-6,
                forget_exact_path=False,
            )
        spy.assert_called_once()
        self.assertEqual(len(tys), 1)
        # Zero-duration tmax must return consistent initial state without GPU launch.
        for forget in (True, False):
            with mock.patch.object(
                device.get_gpu_backend(),
                "trace_particles_boozer_gpu",
            ) as zero_spy:
                ztys, zhits = trace_particles_boozer(
                    field,
                    [[1.0, 0.0, 0.0]],
                    [0.0],
                    tmax=0.0,
                    forget_exact_path=forget,
                )
            zero_spy.assert_not_called()
            self.assertEqual(ztys[0].shape, (1, 5))
            self.assertEqual(zhits[0].size, 0)


@unittest.skipUnless(HAS_CUDA, "CUDA not available")
class TestGPUIntegration(_DeviceTestCase):
    def setUp(self):
        super().setUp()
        firm3d.set_device("gpu", resolution=RESOLUTION)
        self.stz, self.vpar = _launch_particles(24, seed=11)
        self.background = ThermalBackground(
            n_profile=lambda s: 1e25,
            T_profile=lambda s: 1e3,
            mass=2 * PROTON_MASS,
            charge=ELEMENTARY_CHARGE,
        )

    def _trace_cpu(self, field, tmax, forget_exact_path, stz=None, vpar=None):
        firm3d.set_device("cpu")
        return trace_particles_boozer(
            field,
            self.stz if stz is None else stz,
            self.vpar if vpar is None else vpar,
            tmax=tmax,
            mass=MASS,
            charge=CHARGE,
            Ekin=ENERGY,
            stopping_criteria=[MaxToroidalFluxStoppingCriterion(1.0)],
            abstol=1e-8,
            reltol=1e-8,
            forget_exact_path=forget_exact_path,
        )

    def _trace_gpu(self, field, tmax, forget_exact_path, stz=None, vpar=None):
        firm3d.set_device("gpu", resolution=RESOLUTION)
        return trace_particles_boozer(
            field,
            self.stz if stz is None else stz,
            self.vpar if vpar is None else vpar,
            tmax=tmax,
            mass=MASS,
            charge=CHARGE,
            Ekin=ENERGY,
            stopping_criteria=[MaxToroidalFluxStoppingCriterion(1.0)],
            abstol=1e-8,
            reltol=1e-8,
            forget_exact_path=forget_exact_path,
        )

    def test_cpu_entry_points_call_the_cuda_kernels(self):
        field = _vacuum_field()[1]
        saw = _harmonic(field)
        field.set_points(self.stz)
        mus = (VELOCITY**2 - self.vpar**2) / (2 * field.modB()[:, 0])
        kwargs = {
            "tmax": 1e-6,
            "mass": MASS,
            "charge": CHARGE,
            "Ekin": ENERGY,
            "tol": 1e-8,
        }
        with (
            mock.patch.object(
                firm3dpp, "boozer_gpu_tracing", wraps=firm3dpp.boozer_gpu_tracing
            ) as equilibrium_spy,
            mock.patch.object(
                firm3dpp,
                "boozer_saw_gpu_tracing",
                wraps=firm3dpp.boozer_saw_gpu_tracing,
            ) as saw_vac_spy,
            mock.patch.object(
                firm3dpp,
                "boozer_saw_nok_gpu_tracing",
                wraps=firm3dpp.boozer_saw_nok_gpu_tracing,
            ) as saw_nok_spy,
            mock.patch.object(
                firm3dpp,
                "boozer_collision_gpu_tracing",
                wraps=firm3dpp.boozer_collision_gpu_tracing,
            ) as collision_spy,
        ):
            trace_particles_boozer(field, self.stz, self.vpar, **kwargs)
            self.assertGreaterEqual(equilibrium_spy.call_count, 1)

            trace_particles_boozer_perturbed(
                saw,
                self.stz,
                self.vpar,
                mus,
                forget_exact_path=True,
                **kwargs,
            )
            self.assertGreaterEqual(saw_vac_spy.call_count, 1)

            nok = _nok_field()[1]
            nok_saw = _harmonic(nok)
            nok.set_points(self.stz)
            nok_mus = (VELOCITY**2 - self.vpar**2) / (2 * nok.modB()[:, 0])
            trace_particles_boozer_perturbed(
                nok_saw,
                self.stz,
                self.vpar,
                nok_mus,
                forget_exact_path=True,
                **kwargs,
            )
            self.assertGreaterEqual(saw_nok_spy.call_count, 1)

            trace_particles_boozer_with_collisions(
                field,
                self.stz,
                self.vpar,
                self.background,
                tmax=1e-6,
                mass=MASS,
                charge=CHARGE,
                Ekin=ENERGY,
                tol=1e-8,
            )
            self.assertGreaterEqual(collision_spy.call_count, 1)

            firm3d.set_device("cpu")
            equilibrium_spy.reset_mock()
            trace_particles_boozer(field, self.stz, self.vpar, **kwargs)
            self.assertEqual(equilibrium_spy.call_count, 0)

    def test_vacuum_orbits_match_cpu_for_both_path_modes(self):
        field = _vacuum_field()[1]
        self.assertEqual(field.field_type, "vac")
        tmax = 2e-5
        for forget_exact_path in (True, False):
            with self.subTest(forget_exact_path=forget_exact_path):
                cpu_tys, _ = self._trace_cpu(field, tmax, forget_exact_path)
                gpu_tys, _ = self._trace_gpu(field, tmax, forget_exact_path)
                _assert_orbits_close(
                    self,
                    _final_states(cpu_tys),
                    _final_states(gpu_tys),
                    tmax,
                )

    def test_vacuum_single_precision_runs_and_differs_from_double(self):
        field = _vacuum_field()[1]
        tmax = 2e-5
        firm3d.set_device("gpu", precision="double", resolution=RESOLUTION)
        double_tys, _ = trace_particles_boozer(
            field,
            self.stz,
            self.vpar,
            tmax=tmax,
            mass=MASS,
            charge=CHARGE,
            Ekin=ENERGY,
            abstol=1e-8,
            reltol=1e-8,
            forget_exact_path=True,
        )
        firm3d.set_device("gpu", precision="single", resolution=RESOLUTION)
        single_tys, _ = trace_particles_boozer(
            field,
            self.stz,
            self.vpar,
            tmax=tmax,
            mass=MASS,
            charge=CHARGE,
            Ekin=ENERGY,
            abstol=1e-8,
            reltol=1e-8,
            forget_exact_path=True,
        )
        double = _final_states(double_tys)
        single = _final_states(single_tys)
        self.assertTrue(np.all(np.isfinite(single)))
        self.assertTrue(np.any(single[:, 1:5] != double[:, 1:5]))

    def test_nok_orbits_match_cpu(self):
        field = _nok_field()[1]
        self.assertEqual(field.field_type, "nok")
        tmax = 2e-5
        cpu_tys, _ = self._trace_cpu(field, tmax, True)
        gpu_tys, _ = self._trace_gpu(field, tmax, True)
        _assert_orbits_close(self, _final_states(cpu_tys), _final_states(gpu_tys), tmax)

    def test_finite_beta_orbits_match_cpu(self):
        field = _finite_beta_field()
        self.assertEqual(field.field_type, "")
        # The full-K CPU right-hand side is much more expensive than the
        # vacuum/nok ones, so keep this parity case small.
        stz, vpar = _launch_particles(4, seed=11)
        tmax = 5e-6
        cpu_tys, _ = self._trace_cpu(field, tmax, True, stz=stz, vpar=vpar)
        gpu_tys, _ = self._trace_gpu(field, tmax, True, stz=stz, vpar=vpar)
        _assert_orbits_close(self, _final_states(cpu_tys), _final_states(gpu_tys), tmax)

    def test_gpu_field_cache_is_reused_and_invalidated(self):
        field = _vacuum_field()[1]
        trace_kwargs = {
            "tmax": 1e-6,
            "mass": MASS,
            "charge": CHARGE,
            "Ekin": ENERGY,
            "tol": 1e-8,
            "forget_exact_path": True,
        }
        firm3d.clear_gpu_field_cache()
        with mock.patch.object(
            catapult_field_mod,
            "boozer_interpolant",
            wraps=catapult_field_mod.boozer_interpolant,
        ) as interpolant:
            firm3d.set_device("gpu", precision="double", resolution=RESOLUTION)
            trace_particles_boozer(field, self.stz, self.vpar, **trace_kwargs)
            trace_particles_boozer(field, self.stz, self.vpar, **trace_kwargs)
            self.assertEqual(interpolant.call_count, 1)

            firm3d.set_device("gpu", precision="single", resolution=RESOLUTION)
            trace_particles_boozer(field, self.stz, self.vpar, **trace_kwargs)
            self.assertEqual(interpolant.call_count, 2)

            firm3d.clear_gpu_field_cache()
            trace_particles_boozer(field, self.stz, self.vpar, **trace_kwargs)
            self.assertEqual(interpolant.call_count, 3)

    def _perturbed_orbits(self, field, saw):
        tmax = 1e-6
        field.set_points(self.stz)
        mus = (VELOCITY**2 - self.vpar**2) / (2 * field.modB()[:, 0])
        kwargs = {
            "tmax": tmax,
            "mass": MASS,
            "charge": CHARGE,
            "Ekin": ENERGY,
            "tol": 1e-8,
            "forget_exact_path": True,
        }
        firm3d.set_device("cpu")
        cpu_tys, _ = trace_particles_boozer_perturbed(
            saw, self.stz, self.vpar, mus, **kwargs
        )
        firm3d.set_device("gpu", resolution=RESOLUTION)
        gpu_tys, _ = trace_particles_boozer_perturbed(
            saw, self.stz, self.vpar, mus, **kwargs
        )
        return _final_states(cpu_tys), _final_states(gpu_tys), tmax

    def test_perturbed_saw_orbits_match_cpu_for_vacuum_and_nok(self):
        for name, builder in (("vac", _vacuum_field), ("nok", _nok_field)):
            with self.subTest(field_type=name):
                field = builder()[1]
                saw = _saw_from_ae(field)
                cpu, gpu, tmax = self._perturbed_orbits(field, saw)
                _assert_orbits_close(self, cpu, gpu, tmax)

    def test_single_saw_harmonic_orbits_match_cpu(self):
        field = _vacuum_field()[1]
        saw = _harmonic(field, phase=0.0)
        cpu, gpu, tmax = self._perturbed_orbits(field, saw)
        _assert_orbits_close(self, cpu, gpu, tmax)

    def _collision_format(self, field):
        Ekin = 0.01 * ENERGY
        v0 = np.sqrt(2 * Ekin / MASS)
        stz, _ = _launch_particles(12, seed=5)
        vpar = 0.5 * v0 * np.ones(len(stz))
        firm3d.set_device("gpu", precision="double", resolution=RESOLUTION)
        res_tys, res_hits = trace_particles_boozer_with_collisions(
            field,
            stz,
            vpar,
            self.background,
            tmax=2e-6,
            mass=MASS,
            charge=CHARGE,
            Ekin=Ekin,
            tol=1e-8,
            rng_seed=0,
        )
        self.assertEqual(len(res_tys), len(stz))
        self.assertEqual(len(res_hits), len(stz))
        for traj in res_tys:
            self.assertEqual(traj.shape, (2, 6))
            self.assertEqual(traj.dtype, np.float64)
            self.assertTrue(np.all(np.isfinite(traj)))
        for hit in res_hits:
            self.assertIn(hit.shape, ((), (0,), (1, 7)))
            if hit.size:
                self.assertEqual(hit.shape, (1, 7))
                self.assertEqual(hit[0, 1], -1.0)
                self.assertTrue(np.all(np.isfinite(hit)))
        speeds = np.array([traj[-1, 5] for traj in res_tys])
        self.assertTrue(np.all(np.isfinite(speeds)))
        self.assertLess(np.mean(speeds), v0)

    def test_collisions_on_vacuum_and_nok_fields_match_cpu_format(self):
        for builder in (_vacuum_field, _nok_field):
            with self.subTest(field_type=builder()[1].field_type):
                self._collision_format(builder()[1])

        # And the CPU tracer must produce the same layout for the same call.
        field = _vacuum_field()[1]
        Ekin = 0.01 * ENERGY
        stz, _ = _launch_particles(4, seed=5)
        v0 = np.sqrt(2 * Ekin / MASS)
        firm3d.set_device("cpu")
        cpu_tys, cpu_hits = trace_particles_boozer_with_collisions(
            field,
            stz,
            0.5 * v0 * np.ones(len(stz)),
            self.background,
            tmax=2e-6,
            mass=MASS,
            charge=CHARGE,
            Ekin=Ekin,
            tol=1e-8,
            rng_seed=0,
        )
        for traj in cpu_tys:
            self.assertEqual(traj.shape, (2, 6))
            self.assertEqual(traj.dtype, np.float64)
        for hit in cpu_hits:
            self.assertIn(hit.shape, ((), (0,), (1, 7)))

    def test_direct_catapult_field_uses_gpu_while_device_is_cpu(self):
        field = _vacuum_field()[1]
        cfield = CatapultBoozerField(field, RESOLUTION, RESOLUTION, RESOLUTION)
        firm3d.set_device("cpu")
        with mock.patch.object(
            firm3dpp, "boozer_gpu_tracing", wraps=firm3dpp.boozer_gpu_tracing
        ) as spy:
            res_tys, res_hits = trace_particles_boozer(
                cfield,
                self.stz,
                self.vpar,
                tmax=1e-6,
                mass=MASS,
                charge=CHARGE,
                Ekin=ENERGY,
                tol=1e-8,
                forget_exact_path=True,
            )
        self.assertEqual(firm3d.get_device(), "cpu")
        self.assertGreaterEqual(spy.call_count, 1)
        self.assertEqual(len(res_tys), len(self.stz))
        self.assertEqual(len(res_hits), len(self.stz))

    def test_empty_batches_return_empty_lists(self):
        field = _vacuum_field()[1]
        empty_stz = np.empty((0, 3))
        empty_vpar = np.empty(0)
        firm3d.set_device("gpu", precision="double", resolution=RESOLUTION)

        self.assertEqual(
            trace_particles_boozer(
                field,
                empty_stz,
                empty_vpar,
                mass=MASS,
                charge=CHARGE,
                Ekin=ENERGY,
            ),
            ([], []),
        )

        saw = _harmonic(field)
        self.assertEqual(
            trace_particles_boozer_perturbed(
                saw,
                empty_stz,
                empty_vpar,
                np.empty(0),
                mass=MASS,
                charge=CHARGE,
                Ekin=ENERGY,
                forget_exact_path=True,
            ),
            ([], []),
        )

        self.assertEqual(
            trace_particles_boozer_with_collisions(
                field,
                empty_stz,
                empty_vpar,
                self.background,
                mass=MASS,
                charge=CHARGE,
                Ekin=ENERGY,
            ),
            ([], []),
        )

    def test_perturbed_gpu_matches_cpu_6col_and_7col_shapes(self):
        field = _vacuum_field()[1]
        saw = _harmonic(field)
        stz = np.array([[0.99, 0.0, 0.0], [0.25, 0.1, 0.1]])
        vpar = np.array([0.5 * VELOCITY, 0.5 * VELOCITY])
        field.set_points(stz)
        modB = field.modB()[:, 0]
        mus = (VELOCITY**2 - vpar**2) / (2.0 * modB)

        firm3d.set_device("gpu", precision="double", resolution=RESOLUTION)
        gpu_tys, gpu_hits = trace_particles_boozer_perturbed(
            saw,
            stz,
            vpar,
            mus,
            tmax=2e-4,
            mass=MASS,
            charge=CHARGE,
            Ekin=ENERGY,
            tol=1e-8,
            forget_exact_path=True,
        )
        for ty in gpu_tys:
            self.assertEqual(ty.shape, (2, 6))
            np.testing.assert_allclose(ty[:, 5], ty[:, 0])
        self.assertTrue(
            any(hit.size > 0 for hit in gpu_hits),
            "expected at least one boundary hit to verify 7-column hit layout",
        )
        for hit in gpu_hits:
            if hit.size:
                self.assertEqual(hit.shape, (1, 7))
                np.testing.assert_allclose(hit[:, 6], hit[:, 0])

    def test_saved_vacuum_json_field_and_per_particle_tmax_work_on_gpu(self):
        field = _vacuum_field()[1]
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = str(Path(tmpdir) / "vac_field.json")
            field.to_json(json_path)
            loaded = InterpolatedBoozerField.from_json(json_path)

        firm3d.set_device("gpu", precision="double")
        stz = self.stz[:4]
        vpar = self.vpar[:4]
        tmax_vec = np.array([1e-6, 2e-6, 1.5e-6, 2.5e-6])
        tys, hits = trace_particles_boozer(
            loaded,
            stz,
            vpar,
            tmax=tmax_vec,
            mass=MASS,
            charge=CHARGE,
            Ekin=ENERGY,
            tol=1e-8,
            forget_exact_path=True,
        )
        self.assertEqual(len(tys), 4)
        self.assertEqual(len(hits), 4)

        # Also verify per-particle tmax in collisions and tmax=0 saved paths.
        coll_tys, coll_hits = trace_particles_boozer_with_collisions(
            loaded,
            stz,
            vpar,
            self.background,
            tmax=tmax_vec,
            mass=MASS,
            charge=CHARGE,
            Ekin=ENERGY,
            tol=1e-8,
        )
        self.assertEqual(len(coll_tys), 4)
        for ty in coll_tys:
            self.assertEqual(ty.shape, (2, 6))

        zero_tys, zero_hits = trace_particles_boozer(
            loaded,
            stz,
            vpar,
            tmax=0.0,
            mass=MASS,
            charge=CHARGE,
            Ekin=ENERGY,
            tol=1e-8,
            forget_exact_path=False,
        )
        for ty, hit in zip(zero_tys, zero_hits):
            self.assertEqual(ty.shape, (1, 5))
            self.assertEqual(hit.size, 0)
