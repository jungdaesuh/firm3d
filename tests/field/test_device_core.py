"""Device selection and GPU table caching; table building needs no GPU."""

import gc
import os
import tempfile
import unittest
import weakref
from types import SimpleNamespace
from unittest import mock

import numpy as np

import firm3d
import firm3dpp
from firm3d._core import device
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


def harmonic(B0, phihat=1.0, omega=0.0, phase=0.0):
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
        two_omegas = [harmonic(field), harmonic(field, omega=1e3)]
        cases = {
            "stellsym": interpolated(stellsym=False),
            "s_range": interpolated(srange=(0.1, 0.9, 4)),
            "phase": harmonic(field, phase=0.3),
            "omega": ShearAlfvenWavesSuperposition(two_omegas),
            "non-uniform s": harmonic(field, nonuniform),
            "s_min > 0": firm3dpp.ShearAlfvenHarmonic(offset, 1, 1, 0.0, 0.0, field),
        }
        for name, case in cases.items():
            with self.subTest(name), self.assertRaises(NotImplementedError):
                if isinstance(case, InterpolatedBoozerField):
                    device.get_catapult_boozer_field(case)
                else:
                    device.get_catapult_perturbed_field(case)
