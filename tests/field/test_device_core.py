"""Device selection and GPU table caching; table building needs no GPU."""

import gc
import os
import tempfile
import threading
import unittest
import weakref
from types import SimpleNamespace
from unittest import mock

import numpy as np

import firm3d
import firm3dpp
from firm3d._core import device
from firm3d.catapult import field as catapult_field
from firm3d.field.boozermagneticfield import (
    BoozerAnalytic,
    InterpolatedBoozerField,
    ShearAlfvenHarmonic,
    ShearAlfvenWavesSuperposition,
)

RES = (2, 3, 4)


def analytic(etabar=0.0, B0=1.0, **kwargs):
    return BoozerAnalytic(etabar, B0, 0, 1.1, 0.8, 0.4, **kwargs)


def interpolated(field=None, **kwargs):
    kwargs.setdefault("ns_interp", 2)
    return InterpolatedBoozerField(
        field or analytic(), 1, ntheta_interp=2, nzeta_interp=2, **kwargs
    )


def harmonic(B0, phihat=1.0, omega=1e5, phase=0.0):
    return ShearAlfvenHarmonic(phihat, 1, 1, omega, phase, B0)


class DeviceTestCase(unittest.TestCase):
    def setUp(self):
        device._reset_state()
        firm3d.clear_gpu_field_cache()
        env = mock.patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        self.addCleanup(device._reset_state)
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)

    def with_cuda(self):
        """Pretend the extension was built with CUDA bindings."""
        patch = mock.patch.object(
            firm3dpp, "boozer_gpu_tracing", object(), create=True
        )
        patch.start()
        self.addCleanup(patch.stop)


class TestDeviceConfig(DeviceTestCase):
    def test_default_is_cpu_and_config_is_a_copy(self):
        self.assertEqual(firm3d.get_device(), "cpu")
        self.assertFalse(device.is_gpu())
        cfg = firm3d.device_config()
        cfg["kind"] = "gpu"
        self.assertEqual(
            firm3d.device_config(),
            {"kind": "cpu", "gpuid": None, "precision": "double", "resolution": None},
        )

    def test_gpu_arguments_are_normalized(self):
        self.with_cuda()
        firm3d.set_device("GPU", precision=np.float32, resolution=[2, 3, 4])
        self.assertTrue(device.is_gpu())
        self.assertEqual(firm3d.device_config()["precision"], "single")
        self.assertEqual(firm3d.device_config()["resolution"], RES)

    def test_invalid_arguments_leave_state_untouched(self):
        self.with_cuda()
        os.environ["CUDA_VISIBLE_DEVICES"] = "2,5"
        firm3d.set_device("gpu", 1, precision="single", resolution=4)
        before = firm3d.device_config()
        gpu = {"kind": "gpu"}
        bad_calls = [
            {"kind": "tpu"}, {"kind": None}, {**gpu, "gpuid": -1},
            {**gpu, "gpuid": True}, {**gpu, "gpuid": 1.0},
            {**gpu, "gpuid": 2},  # out of range for "2,5"
            {**gpu, "precision": "half"}, {**gpu, "precision": None},
            {**gpu, "precision": np.int32}, {**gpu, "resolution": 0},
            {**gpu, "resolution": (2, 2)}, {**gpu, "resolution": (2, 2, True)},
            {**gpu, "resolution": "4"}, {"kind": "cpu", "gpuid": 0},
            {"kind": "cpu", "precision": "single"}, {"kind": "cpu", "resolution": 4},
        ]  # fmt: skip
        for kwargs in bad_calls:
            with self.subTest(**kwargs):
                with self.assertRaises(ValueError):
                    firm3d.set_device(**kwargs)
                self.assertEqual(firm3d.device_config(), before)
                self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "5")


class TestCudaVisibleDevices(DeviceTestCase):
    def test_gpuid_indexes_the_original_slurm_list(self):
        self.with_cuda()
        os.environ["CUDA_VISIBLE_DEVICES"] = "2,5"
        for gpuid, expected in [(1, "5"), (0, "2"), (1, "5")]:
            firm3d.set_device("gpu", gpuid)
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], expected)
        firm3d.set_device("cpu")
        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "5")
        # An external rewrite becomes the new list to index into.
        os.environ["CUDA_VISIBLE_DEVICES"] = "7,8"
        firm3d.set_device("gpu", 1)
        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "8")

    def test_without_a_list_gpuid_is_written_directly(self):
        self.with_cuda()
        firm3d.set_device("gpu", 3)
        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "3")
        self.assertEqual(os.environ["CUDA_DEVICE_ORDER"], "PCI_BUS_ID")

    def test_fails_closed(self):
        for visible, bindings in [("", True), (" , ", True), ("0", False)]:
            with self.subTest(visible=visible, bindings=bindings):
                os.environ["CUDA_VISIBLE_DEVICES"] = visible
                module = firm3dpp if bindings else SimpleNamespace()
                with (
                    mock.patch.object(device, "firm3dpp", module),
                    mock.patch.object(
                        firm3dpp, "boozer_gpu_tracing", object(), create=True
                    ),
                    self.assertRaises(RuntimeError),
                ):
                    firm3d.set_device("gpu")
                self.assertEqual(firm3d.get_device(), "cpu")
                self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], visible)

    def test_gpuid_is_locked_after_cuda_initialization(self):
        self.with_cuda()
        os.environ["CUDA_VISIBLE_DEVICES"] = "2,5"
        firm3d.set_device("gpu", 1)
        device.mark_cuda_initialized()
        with self.assertRaises(RuntimeError):
            firm3d.set_device("gpu", 0)
        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "5")
        firm3d.set_device("gpu", 1, precision="single")
        self.assertEqual(firm3d.device_config()["precision"], "single")


class TestFieldCache(DeviceTestCase):
    def test_immutable_table_is_reused_and_collected(self):
        field = interpolated()
        table = device.get_catapult_boozer_field(field)
        self.assertIs(device.get_catapult_boozer_field(field), table)
        refs = weakref.ref(field), weakref.ref(table)
        del field, table
        gc.collect()
        self.assertEqual([ref() for ref in refs], [None, None])

    def test_clear_cache_invalidates_repeatedly(self):
        field = interpolated()
        for _ in range(3):
            table = device.get_catapult_boozer_field(field)
            firm3d.clear_gpu_field_cache()
            self.assertIsNot(device.get_catapult_boozer_field(field), table)

    def test_mutable_field_is_not_cached(self):
        field = analytic()
        table = device.get_catapult_boozer_field(field, resolution=RES)
        field.set_B0(2.0)
        fresh = device.get_catapult_boozer_field(field, resolution=RES)
        np.testing.assert_allclose(fresh.quad_info[:, 0], 2 * table.quad_info[:, 0])

    def test_wave_B0_reassignment_invalidates(self):
        first, second = interpolated(), interpolated(analytic(B0=2.0))
        wave = harmonic(first)
        table = device.get_catapult_perturbed_field(wave)
        self.assertIs(device.get_catapult_perturbed_field(wave), table)
        wave.B0 = second
        self.assertIs(device.get_catapult_perturbed_field(wave).B0, second)

    def test_non_finite_table_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "NaN or infinite"):
            device.get_catapult_boozer_field(analytic(etabar=0.5), resolution=RES)


class TestEquilibriumCompatibility(DeviceTestCase):
    def test_nok_field_never_evaluates_K(self):
        field = analytic(I0=0.1)
        self.assertEqual(field.field_type, "nok")
        failing = mock.Mock(side_effect=AssertionError("K evaluated"))
        with mock.patch.object(field, "K", failing), mock.patch.object(
            field, "K_derivs", failing
        ):
            table = device.get_catapult_boozer_field(field, resolution=RES)
        self.assertEqual(table.mode, "gc_nok")
        self.assertEqual(table.quad_info.shape[1], 12)
        np.testing.assert_allclose(table.quad_info[:, 6], 0.1)  # I
        np.testing.assert_array_equal(table.quad_info[:, -3:], 0.0)  # K, K_derivs

    def test_saved_vacuum_field_builds_without_I(self):
        field = interpolated()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "field.json")
            field.to_json(path)
            loaded = InterpolatedBoozerField.from_json(path)
        with mock.patch.object(loaded, "I", side_effect=AssertionError("I")):
            table = device.get_catapult_boozer_field(loaded)
        self.assertEqual(table.mode, "gc_vac")
        np.testing.assert_allclose(
            table.quad_info, device.get_catapult_boozer_field(field).quad_info
        )

    def test_unsupported_inputs_fail_closed(self):
        field = interpolated()
        offset = firm3dpp.Phihat([0.2, 0.6, 1.0], [1.0, 1.0, 1.0])
        nonuniform = ([0.0, 0.1, 1.0], [0.0, 1.0, 1.0])
        cases = {
            "stellsym": interpolated(stellsym=False),
            "s_range": interpolated(srange=(0.1, 0.9, 4)),
            "non-uniform s": harmonic(field, nonuniform),
            "s_min > 0": firm3dpp.ShearAlfvenHarmonic(offset, 1, 1, 1e5, 0.0, field),
        }
        for name, case in cases.items():
            with self.subTest(name), self.assertRaises(NotImplementedError):
                if isinstance(case, InterpolatedBoozerField):
                    device.get_catapult_boozer_field(case)
                else:
                    device.get_catapult_perturbed_field(case)

    def test_multi_frequency_nonzero_phase_are_supported(self):
        field = interpolated()
        waves = ShearAlfvenWavesSuperposition(
            [harmonic(field, phase=0.3), harmonic(field, omega=2e5, phase=-0.7)]
        )
        table = device.get_catapult_perturbed_field(waves)
        np.testing.assert_array_equal(table.saw_omegas, [1e5, 2e5])
        np.testing.assert_array_equal(table.saw_phases, [0.3, -0.7])
        with self.assertRaisesRegex(ValueError, "multiple wave frequencies"):
            _ = table.saw_omega

    def test_wave_fingerprint_separates_omega_and_phase(self):
        field = interpolated()
        wave = harmonic(field, phase=0.1)
        first = device.get_catapult_perturbed_field(wave)
        self.assertIs(first, device.get_catapult_perturbed_field(wave))
        wave.phase = 0.2
        second = device.get_catapult_perturbed_field(wave)
        self.assertIsNot(first, second)
        wave.phase = 0.1
        wave.omega = 2e5
        third = device.get_catapult_perturbed_field(wave)
        self.assertIsNot(first, third)
        self.assertIsNot(second, third)

    def test_bad_omega_and_phase_fail_closed(self):
        field = interpolated()
        bad = {
            "zero omega": harmonic(field, omega=0.0),
            "nan omega": harmonic(field, omega=np.nan),
            "inf omega": harmonic(field, omega=np.inf),
            "f64 reciprocal overflow": harmonic(field, omega=1e-310),
            "nan phase": harmonic(field, phase=np.nan),
            "inf phase": harmonic(field, phase=np.inf),
            "second omega zero": ShearAlfvenWavesSuperposition(
                [harmonic(field), harmonic(field, omega=0.0)]
            ),
        }
        for name, wave in bad.items():
            with self.subTest(name), self.assertRaises(ValueError):
                device.get_catapult_perturbed_field(wave)

    def test_phase_mutation_during_build_cannot_poison_cache(self):
        field = interpolated()
        wave = harmonic(field, phase=0.1)
        real_interp = catapult_field.boozer_saw_interpolant

        def mutating_interp(*args, **kwargs):
            wave.phase = 0.2
            return real_interp(*args, **kwargs)

        with mock.patch.object(
            catapult_field, "boozer_saw_interpolant", side_effect=mutating_interp
        ):
            built = device.get_catapult_perturbed_field(wave)
        np.testing.assert_array_equal(built.saw_phases, [0.1])
        wave.phase = 0.1
        cached = device.get_catapult_perturbed_field(wave)
        self.assertIs(cached, built)
        np.testing.assert_array_equal(cached.saw_phases, [0.1])

    def test_mpi_asymmetric_wave_validation_and_cache_hit(self):
        class TwoRankComm:
            size = 2

            def __init__(self):
                self.barrier = threading.Barrier(2, timeout=10)
                self.slots = [None, None]

            @property
            def rank(self):
                return int(threading.current_thread().name)

            def allgather(self, value):
                self.slots[self.rank] = value
                self.barrier.wait()
                out = list(self.slots)
                self.barrier.wait()
                return out

        def run_ranks(fn):
            results, errors = [None, None], [None, None]

            def worker(r):
                try:
                    results[r] = fn(r)
                except Exception as exc:
                    errors[r] = exc

            threads = [
                threading.Thread(target=worker, args=(r,), name=str(r)) for r in (0, 1)
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            return results, errors

        real_interp = catapult_field.boozer_saw_interpolant

        # Case 1: Rank 1 fails wave validation; Rank 0 must NOT enter
        # boozer_saw_interpolant (which would trigger MPI_Allgatherv).
        comm1 = TwoRankComm()
        fields1 = [interpolated(), interpolated()]
        waves1 = [harmonic(fields1[0]), harmonic(fields1[1], omega=0.0)]
        entered = []

        def collective_interp1(*args, **kwargs):
            entered.append(comm1.rank)
            comm1.allgather("interp")
            return real_interp(*args, **kwargs)

        with mock.patch.object(
            catapult_field, "boozer_saw_interpolant", side_effect=collective_interp1
        ):
            _, errs1 = run_ranks(
                lambda r: device.get_catapult_perturbed_field(waves1[r], comm=comm1)
            )
        self.assertEqual(entered, [])
        for err in errs1:
            self.assertIsInstance(err, RuntimeError)
            self.assertIn("first failure on rank 1", str(err))
            self.assertIn("ValueError", str(err))

        # Case 2: Rank 0 already has a warm cache entry while Rank 1 misses;
        # both ranks must build collectively rather than deadlocking.
        comm2 = TwoRankComm()
        fields2 = [interpolated(), interpolated()]
        waves2 = [
            harmonic(fields2[0], phase=0.25),
            harmonic(fields2[1], phase=0.25),
        ]
        device.get_catapult_perturbed_field(waves2[0])  # warm rank 0 only
        entered2 = []

        def collective_interp2(*args, **kwargs):
            entered2.append(comm2.rank)
            comm2.allgather("interp")
            return real_interp(*args, **kwargs)

        with mock.patch.object(
            catapult_field, "boozer_saw_interpolant", side_effect=collective_interp2
        ):
            res2, errs2 = run_ranks(
                lambda r: device.get_catapult_perturbed_field(waves2[r], comm=comm2)
            )
        self.assertEqual(errs2, [None, None])
        self.assertEqual(sorted(entered2), [0, 1])
        for cf in res2:
            np.testing.assert_array_equal(cf.saw_phases, [0.25])

        # Case 3: Superposition with stored points must use peek_wave during
        # preflight so it does not trigger B0 lazy evaluation before allgather.
        comm3 = TwoRankComm()
        fields3 = [interpolated(), interpolated()]
        saws3 = [
            ShearAlfvenWavesSuperposition([harmonic(fields3[0], phase=0.3)]),
            ShearAlfvenWavesSuperposition(
                [harmonic(fields3[1], omega=0.0, phase=0.3)]
            ),
        ]
        # Give rank 0's superposition stored points (evaluating only vacuum
        # flux quantities iota/G/diotads, leaving status_dGds False on vacuum).
        saws3[0].set_points(np.array([[0.25, 0.1, 0.2, 0.0]]))
        self.assertFalse(fields3[0].status_dGds)
        with mock.patch.object(
            catapult_field, "boozer_saw_interpolant", side_effect=collective_interp1
        ):
            _, errs3 = run_ranks(
                lambda r: device.get_catapult_perturbed_field(saws3[r], comm=comm3)
            )
        self.assertFalse(fields3[0].status_dGds)
        for err in errs3:
            self.assertIsInstance(err, RuntimeError)
            self.assertIn("first failure on rank 1", str(err))

        # Case 4: Mismatched InterpolatedBoozerField lazy-cache flags across MPI
        # ranks must fail closed symmetrically instead of entering mismatched
        # MPI_Allgatherv collectives inside boozer_saw_interpolant.
        comm4 = TwoRankComm()
        fields4 = [interpolated(), interpolated()]
        fields4[0].status_dGds = True
        fields4[1].status_dGds = False
        waves4 = [
            harmonic(fields4[0], phase=0.4),
            harmonic(fields4[1], phase=0.4),
        ]
        entered4 = []

        def collective_interp4(*args, **kwargs):
            entered4.append(comm4.rank)
            return real_interp(*args, **kwargs)

        with (
            mock.patch.object(
                InterpolatedBoozerField, "has_mpi_comm", return_value=True
            ),
            mock.patch.object(
                catapult_field, "boozer_saw_interpolant", side_effect=collective_interp4
            ),
        ):
            _, errs4 = run_ranks(
                lambda r: device.get_catapult_perturbed_field(waves4[r], comm=comm4)
            )
        self.assertEqual(entered4, [])
        for err in errs4:
            self.assertIsInstance(err, RuntimeError)
            self.assertIn("mismatched InterpolatedBoozerField", str(err))

    def test_concurrent_builds_serialize_shared_b0_and_respect_clear_cache(self):
        field = interpolated()
        wave = harmonic(field, phase=0.15)
        real_interp = catapult_field.boozer_saw_interpolant

        # Part A: Concurrent builds on the same B0 at distinct resolutions must
        # serialize access to B0.set_points so neither reads the other's grid.
        active = 0
        overlap = False
        state_lock = threading.Lock()
        first_entered = threading.Event()

        def checking_interp(*args, **kwargs):
            nonlocal active, overlap
            with state_lock:
                active += 1
                if active > 1:
                    overlap = True
            first_entered.set()
            # Yield briefly so an unserialized second thread would enter now.
            threading.Event().wait(0.05)
            try:
                return real_interp(*args, **kwargs)
            finally:
                with state_lock:
                    active -= 1

        results, errors = [None, None], [None, None]
        resolutions = [(2, 2, 2), (3, 3, 3)]

        def build_worker(idx):
            try:
                results[idx] = device.get_catapult_perturbed_field(
                    wave, resolution=resolutions[idx]
                )
            except Exception as exc:
                errors[idx] = exc

        with mock.patch.object(
            catapult_field, "boozer_saw_interpolant", side_effect=checking_interp
        ):
            t0 = threading.Thread(target=build_worker, args=(0,))
            t1 = threading.Thread(target=build_worker, args=(1,))
            t0.start()
            self.assertTrue(first_entered.wait(timeout=5))
            t1.start()
            t0.join()
            t1.join()

        self.assertEqual(errors, [None, None])
        self.assertFalse(overlap)
        self.assertEqual(results[0].srange[2], 3 * 2 + 1)
        self.assertEqual(results[1].srange[2], 3 * 3 + 1)

        # Part B: Calling clear_gpu_field_cache() while a build is in flight
        # must prevent the stale build from repopulating the cache.
        device.clear_gpu_field_cache()
        entered_build = threading.Event()
        release_build = threading.Event()

        def paused_interp(*args, **kwargs):
            entered_build.set()
            release_build.wait(timeout=5)
            return real_interp(*args, **kwargs)

        stale_result = [None]

        def slow_builder():
            stale_result[0] = device.get_catapult_perturbed_field(
                wave, resolution=(2, 2, 2)
            )

        with mock.patch.object(
            catapult_field, "boozer_saw_interpolant", side_effect=paused_interp
        ):
            tb = threading.Thread(target=slow_builder)
            tb.start()
            self.assertTrue(entered_build.wait(timeout=5))
            device.clear_gpu_field_cache()
            release_build.set()
            tb.join()

        self.assertIsNotNone(stale_result[0])
        self.assertEqual(getattr(wave, "_catapult_tables", {}), {})
        fresh = device.get_catapult_perturbed_field(wave, resolution=(2, 2, 2))
        self.assertIsNot(fresh, stale_result[0])

        # Part C: Cached field arrays and metadata are read-only, and attribute
        # replacement cannot poison subsequent cache hits.
        with self.assertRaises(ValueError):
            fresh.saw_phases[0] = 99.0
        with self.assertRaises(AttributeError):
            fresh.saw_nharmonics = 2
        with self.assertRaises(AttributeError):
            fresh.saw_srange = (0.0, 2.0, 2)
        fresh.saw_phases = np.array([99.0], dtype=np.float64)
        rebuilt = device.get_catapult_perturbed_field(wave, resolution=(2, 2, 2))
        self.assertIsNot(rebuilt, fresh)
        np.testing.assert_array_equal(rebuilt.saw_phases, [0.15])

        # Part D: Native firm3dpp.ShearAlfvenHarmonic builds cleanly (even if B0
        # is reassigned during an MPI exchange), and a shared-B0 two-rank comm
        # never deadlocks on field_eval_lock.
        field2 = interpolated()
        native_w = firm3dpp.ShearAlfvenHarmonic(
            firm3dpp.Phihat([0.0, 1.0], [1.0, 1.0]), 1, 1, 1e4, 0.25, field
        )

        class ReassignComm:
            size = 1

            def allgather(self, val):
                native_w.B0 = field2
                return [val]

        built_native = device.get_catapult_perturbed_field(
            native_w, comm=ReassignComm()
        )
        self.assertIs(built_native.B0, field)

        barrier = threading.Barrier(2, timeout=5)
        slots = [None, None]

        class SharedB0Comm:
            size = 2

            def allgather(self, val):
                r = int(threading.current_thread().name)
                slots[r] = val
                barrier.wait()
                out = list(slots)
                barrier.wait()
                return out

        sc = SharedB0Comm()
        shared_wave = harmonic(field, phase=0.35)
        out_shared, errs_shared = [None, None], [None, None]

        def run_shared(r):
            try:
                out_shared[r] = device.get_catapult_perturbed_field(
                    shared_wave, comm=sc
                )
            except Exception as exc:
                errs_shared[r] = exc

        threads = [
            threading.Thread(target=run_shared, args=(r,), name=str(r))
            for r in (0, 1)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errs_shared, [None, None])
        self.assertIsNotNone(out_shared[0])
        self.assertIsNotNone(out_shared[1])
