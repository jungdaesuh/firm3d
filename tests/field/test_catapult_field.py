import contextlib
import copy
import os
import pickle
import unittest
import warnings
from pathlib import Path
from unittest import mock

import numpy as np

import firm3dpp
from firm3d.catapult.field import CatapultBoozerField, CatapultPerturbedBoozerField
from firm3d.catapult.tracing import (
    save_trajectories_boozer_gpu,
    trace_particles_boozer_gpu,
    trace_particles_boozer_perturbed_gpu,
)
from firm3d.catapult.utils import (
    _grid3,
    _repack_cells,
    boozer_interpolant,
    boozer_saw_interpolant,
)
from firm3d.field.boozermagneticfield import (
    BoozerRadialInterpolant,
    ShearAlfvenHarmonic,
    ShearAlfvenWavesSuperposition,
)
from firm3d.field.tracing import trace_particles_boozer
from firm3d.saw.ae3d import AE3DEigenvector

TEST_DIR = (Path(__file__).parent / ".." / "test_files").resolve()
EXAMPLES_DIR = (Path(__file__).parent / ".." / ".." / "examples").resolve()
filename_vac = str(TEST_DIR / "boozmn_LandremanPaul2021_QA_lowres.nc")
filename_mhd = str(TEST_DIR / "boozmn_n3are_R7.75B5.7.nc")
filename_ae = str(EXAMPLES_DIR / "tracing_with_AE" / "ae.npy")

RESOLUTION = (2, 3, 4)


def get_saw(field):
    return ShearAlfvenWavesSuperposition.from_ae3d(
        eigenvector=AE3DEigenvector.load_from_numpy(filename=filename_ae),
        B0=field,
        max_dB_normal_by_B0=5e-3,
        minor_radius_meters=1.7,
    )


def repack_by_loops(quad_info, n1, n2, n3, dtype):
    """
    Reference cell layout, one table entry at a time.
    """
    n2_pts, n3_pts = 3 * n2 + 1, 3 * n3 + 1
    ncols = quad_info.shape[1]
    cells = np.empty((n1 * n2 * n3, ncols, 64))
    for c1 in range(n1):
        for c2 in range(n2):
            for c3 in range(n3):
                cell = c1 * n2 * n3 + c2 * n3 + c3
                for i in range(4):
                    for j in range(4):
                        for k in range(4):
                            row = (
                                n2_pts * n3_pts * (3 * c1 + i)
                                + n3_pts * (3 * c2 + j)
                                + 3 * c3
                                + k
                            )
                            cells[cell, :, 16 * i + 4 * j + k] = quad_info[row]
    return cells.astype(dtype)


class TestInterpolantLayout(unittest.TestCase):
    """
    The memory layout of the tables the kernels read.
    """

    def test_grid_ordering(self):
        ns, nt, nz = 4, 5, 6
        s = np.linspace(0.0, 1.0, ns)
        theta = np.linspace(0.0, np.pi, nt)
        zeta = np.linspace(0.0, 0.5 * np.pi, nz)
        expected = np.empty((ns * nt * nz, 3))
        for i in range(ns):
            for j in range(nt):
                for k in range(nz):
                    expected[nt * nz * i + nz * j + k] = s[i], theta[j], zeta[k]
        np.testing.assert_array_equal(_grid3(s, theta, zeta), expected)

    def test_repack_matches_loops(self):
        # unequal cell counts, so that swapped axes cannot go unnoticed
        cells = (2, 3, 4)
        nrows = np.prod([3 * n + 1 for n in cells])
        rng = np.random.default_rng(0)
        for dtype in (np.float64, np.float32):
            for ncols in (6, 10, 12):
                with self.subTest(dtype=dtype.__name__, ncols=ncols):
                    quad_info = rng.standard_normal((nrows, ncols))
                    packed = _repack_cells(quad_info, *cells, dtype)
                    expected = repack_by_loops(quad_info, *cells, dtype)
                    self.assertEqual(packed.dtype, dtype)
                    self.assertTrue(packed.flags.c_contiguous)
                    self.assertTrue(np.array_equal(packed, expected))

    def test_repack_rejects(self):
        cells = (1, 2, 3)
        nrows = 4 * 7 * 10
        for shape in ((nrows - 1, 6), (nrows + 1, 6), (nrows,)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                _repack_cells(np.zeros(shape), *cells, np.float64)
        # five points along an axis do not make a whole number of cubic cells
        with self.assertRaises(ValueError):
            _repack_cells(np.zeros((5 * 7 * 10, 6)), *cells, np.float64)
        with self.assertRaises(ValueError):
            _repack_cells(np.zeros((nrows, 6)), -1, 2, 3, np.float64)

    def test_repack_zero_cells(self):
        # a single point along an axis is an empty table, not an error
        packed = _repack_cells(np.zeros((1 * 7 * 10, 6)), 0, 2, 3, np.float32)
        self.assertEqual(packed.shape, (0, 6, 64))
        self.assertEqual(packed.dtype, np.float32)

    def test_boozer_interpolant_output(self):
        cases = (
            (True, 6, BoozerRadialInterpolant(filename_vac, 3, enforce_vacuum=True)),
            (False, 12, BoozerRadialInterpolant(filename_mhd, 3)),
        )
        for vacuum, ncols, field in cases:
            for dtype in (np.float64, np.float32):
                with self.subTest(vacuum=vacuum, dtype=dtype.__name__):
                    quad_info = boozer_interpolant(
                        field, field.nfp, *RESOLUTION, vacuum=vacuum, dtype=dtype
                    )[3]
                    self.assertEqual(
                        quad_info.shape, (np.prod(RESOLUTION), ncols, 64)
                    )
                    self.assertEqual(quad_info.dtype, dtype)
                    self.assertTrue(quad_info.flags.c_contiguous)
                    self.assertTrue(np.all(np.isfinite(quad_info)))


class TestCatapultBoozerField(unittest.TestCase):
    """
    Building the field objects needs no GPU, so these run in the CPU suite.
    """

    def setUp(self):
        self.field = BoozerRadialInterpolant(filename_vac, 3, enforce_vacuum=True)

    def test_matches_interpolant(self):
        cfield = CatapultBoozerField(self.field, *RESOLUTION)
        srange, trange, zrange, quad_info, maxJ = boozer_interpolant(
            self.field, self.field.nfp, *RESOLUTION, vacuum=True
        )
        self.assertEqual(cfield.srange, srange)
        self.assertEqual(cfield.trange, trange)
        self.assertEqual(cfield.zrange, zrange)
        np.testing.assert_array_equal(cfield.quad_info, quad_info)
        self.assertEqual(cfield.maxJ, maxJ)
        self.assertEqual(cfield.dtype, np.float64)
        self.assertEqual(cfield.precision, "double")
        self.assertTrue(cfield.vacuum)
        self.assertEqual(cfield.field_type, "vac")
        self.assertEqual(cfield.nfp, self.field.nfp)
        self.assertEqual(cfield.psi0, self.field.psi0)

    def test_single_precision(self):
        double = CatapultBoozerField(self.field, *RESOLUTION)
        single = CatapultBoozerField(self.field, *RESOLUTION, precision="single")
        self.assertEqual(single.dtype, np.float32)
        self.assertEqual(single.precision, "single")
        np.testing.assert_array_equal(
            single.quad_info, double.quad_info.astype(np.float32)
        )
        self.assertEqual(
            CatapultBoozerField(self.field, *RESOLUTION, precision=np.float32).dtype,
            np.float32,
        )

    def test_finite_beta(self):
        field = BoozerRadialInterpolant(filename_mhd, 3)
        cfield = CatapultBoozerField(field, *RESOLUTION)
        self.assertFalse(cfield.vacuum)
        self.assertEqual(cfield.field_type, "")

    def test_rejects(self):
        with self.assertRaises(ValueError):
            CatapultBoozerField(self.field, *RESOLUTION, precision="half")
        # a perturbed field belongs to CatapultPerturbedBoozerField
        with self.assertRaises(TypeError):
            CatapultBoozerField(get_saw(self.field), *RESOLUTION)
        cfield = CatapultBoozerField(self.field, *RESOLUTION)
        stz = np.array([[0.5, 0.0, 0.0]])
        vpar = np.array([1e6])
        # the tracers take a tabulated field, not the field it was built from
        with self.assertRaises(TypeError):
            trace_particles_boozer_gpu(self.field, stz, vpar)
        # CATAPULT takes one kinetic energy for all particles
        with self.assertRaises(ValueError):
            trace_particles_boozer_gpu(cfield, stz, vpar, Ekin=np.array([1e6]))


class TestCatapultPerturbedBoozerField(unittest.TestCase):
    def setUp(self):
        self.field = BoozerRadialInterpolant(filename_vac, 3, enforce_vacuum=True)
        self.saw = get_saw(self.field)

    def test_matches_interpolant(self):
        cfield = CatapultPerturbedBoozerField(self.saw, *RESOLUTION)
        srange, trange, zrange, quad_info, maxJ = boozer_saw_interpolant(
            self.field, self.field.nfp, *RESOLUTION
        )
        self.assertEqual(
            (cfield.srange, cfield.trange, cfield.zrange), (srange, trange, zrange)
        )
        np.testing.assert_array_equal(cfield.quad_info, quad_info)
        self.assertEqual(cfield.maxJ, maxJ)
        self.assertIs(cfield.B0, self.field)
        self.assertTrue(cfield.vacuum)
        self.assertEqual(cfield.psi0, self.field.psi0)
        self.assertEqual(cfield.saw_nharmonics, len(self.saw))
        self.assertEqual(cfield.saw_phihats.shape[1], len(self.saw))
        self.assertEqual(cfield.saw_omega, self.saw.get_wave(0).omega)

    def test_rejects(self):
        # an equilibrium belongs to CatapultBoozerField
        with self.assertRaises(TypeError):
            CatapultPerturbedBoozerField(self.field, *RESOLUTION)

    def _wave(self, base, omega, phase):
        s = [float(x) for x in base.phihat.get_s_basis()]
        phihat = [float(base.phihat(x)) for x in s]
        return ShearAlfvenHarmonic((s, phihat), base.Phim, base.Phin, omega, phase,
                                   self.field)

    def test_multi_frequency_nonzero_phase(self):
        base = self.saw.get_wave(0)
        waves = ShearAlfvenWavesSuperposition(
            [self._wave(base, 1.2e5, 0.4), self._wave(base, 2.7e5, -1.1)]
        )
        cfield = CatapultPerturbedBoozerField(waves, *RESOLUTION)
        np.testing.assert_array_equal(cfield.saw_omegas, [1.2e5, 2.7e5])
        np.testing.assert_array_equal(cfield.saw_phases, [0.4, -1.1])
        with self.assertRaisesRegex(ValueError, "multiple wave frequencies"):
            _ = cfield.saw_omega

    def test_single_frequency_saw_omega_is_scalar(self):
        cfield = CatapultPerturbedBoozerField(self.saw, *RESOLUTION)
        self.assertEqual(cfield.saw_omega, float(cfield.saw_omegas[0]))
        self.assertIsInstance(cfield.saw_omega, float)
        np.testing.assert_array_equal(
            cfield.saw_phases,
            [float(self.saw.get_wave(i).phase) for i in range(len(self.saw))],
        )

    def test_bad_wave_values_fail_closed(self):
        base = self.saw.get_wave(0)
        cases = {
            "zero omega": (self._wave(base, 0.0, 0.0), "double"),
            "nan omega": (self._wave(base, np.nan, 0.0), "double"),
            "inf omega": (self._wave(base, np.inf, 0.0), "double"),
            "nan phase": (self._wave(base, 1e5, np.nan), "double"),
            "inf phase": (self._wave(base, 1e5, np.inf), "double"),
            "f64 reciprocal overflow": (self._wave(base, 1e-310, 0.0), "double"),
            "f32 reciprocal overflow": (self._wave(base, 1e-45, 0.0), "single"),
            "f32 rounded-omega reciprocal overflow": (
                self._wave(base, (2.0**-128) * (1.0 + 1e-7), 0.0),
                "single",
            ),
            "f32 underflow to zero": (self._wave(base, 1e-46, 0.0), "single"),
            "f32 omega overflow": (self._wave(base, 1e39, 0.0), "single"),
        }
        for name, (wave, precision) in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                CatapultPerturbedBoozerField(
                    ShearAlfvenWavesSuperposition([wave]), *RESOLUTION,
                    precision=precision,
                )

        # Finite float64 phases larger than FLT_MAX reduce mod 2*pi in double
        # on the host before casting to float32, so single precision accepts them.
        large_phase_wave = self._wave(base, 1e5, 1e40)
        single_large = CatapultPerturbedBoozerField(
            ShearAlfvenWavesSuperposition([large_phase_wave]),
            *RESOLUTION,
            precision="single",
        )
        np.testing.assert_array_equal(single_large.saw_phases, [1e40])
        self.assertFalse(single_large.saw_phases.flags.writeable)
        self.assertFalse(single_large.saw_omegas.flags.writeable)
        self.assertFalse(single_large.saw_phihats.flags.writeable)
        with self.assertRaises(ValueError):
            single_large.saw_phases[0] = 0.0

        # Legacy scalar-saw_omega pickle state restores saw_omegas and saw_phases.
        state = single_large.__getstate__()
        state.pop("saw_omegas", None)
        state.pop("saw_phases", None)
        state["saw_omega"] = 1e5
        restored = CatapultPerturbedBoozerField.__new__(CatapultPerturbedBoozerField)
        restored.__setstate__(state)
        self.assertEqual(restored.saw_omega, 1e5)
        np.testing.assert_array_equal(restored.saw_omegas, [1e5])
        np.testing.assert_array_equal(restored.saw_phases, [0.0])
        self.assertFalse(restored.saw_phases.flags.writeable)

    def test_single_precision(self):
        double = CatapultPerturbedBoozerField(self.saw, *RESOLUTION)
        single = CatapultPerturbedBoozerField(self.saw, *RESOLUTION, precision="single")
        self.assertEqual(single.dtype, np.float32)
        self.assertEqual(single.saw_phihats.dtype, np.float32)
        np.testing.assert_array_equal(
            single.quad_info, double.quad_info.astype(np.float32)
        )
        np.testing.assert_array_equal(
            single.saw_phihats, double.saw_phihats.astype(np.float32)
        )

    def test_refused_before_launch(self):
        # what the kernels cannot take is refused in Python, before any launch
        equilibrium = CatapultBoozerField(self.field, *RESOLUTION)
        perturbed = CatapultPerturbedBoozerField(self.saw, *RESOLUTION)
        stz = np.array([[0.5, 0.0, 0.0], [0.4, 1.0, 2.0]])
        vpar = np.array([1e6, -1e6])
        mus = np.array([1e6, 1e6])

        # each tracer and saver keeps to its kind of field, on both backends
        with self.assertRaises(TypeError):
            trace_particles_boozer_gpu(perturbed, stz, vpar)
        with self.assertRaises(TypeError):
            save_trajectories_boozer_gpu(
                perturbed, stz, vpar, 1e-6, 1e-7, 1.0, 1.0, 1e6, 1e-8
            )
        with self.assertRaises(TypeError):
            trace_particles_boozer_perturbed_gpu(equilibrium, stz, vpar, mus)
        with self.assertRaises(TypeError):
            trace_particles_boozer(self.saw, stz, vpar)

        # a per-particle array of the wrong length would be read past its
        # end by the kernel: one case per path that checks it
        with self.assertRaises(ValueError):
            trace_particles_boozer_gpu(
                equilibrium, stz, vpar[:1], forget_exact_path=True
            )
        with self.assertRaises(ValueError):
            trace_particles_boozer_gpu(
                equilibrium, stz[:, :2], vpar, forget_exact_path=True
            )
        with self.assertRaises(ValueError):
            trace_particles_boozer_gpu(
                equilibrium, stz, vpar, tmax=np.ones(1), forget_exact_path=True
            )
        with self.assertRaises(ValueError):
            trace_particles_boozer_perturbed_gpu(perturbed, stz, vpar, mus[:1])

        # and anything non-finite, which would crash the kernel: one case per
        # check (a per-particle array, the positions, the speed)
        with self.assertRaises(ValueError):
            trace_particles_boozer_gpu(
                equilibrium, stz, np.array([1e6, np.nan]), forget_exact_path=True
            )
        with self.assertRaises(ValueError):
            trace_particles_boozer_gpu(
                equilibrium, stz * np.nan, vpar, forget_exact_path=True
            )
        with self.assertRaises(ValueError):
            trace_particles_boozer_gpu(
                equilibrium, stz, vpar, Ekin=np.nan, forget_exact_path=True
            )

        # trajectories need one tmax for all particles, and cannot yet be
        # saved in a perturbed field
        with self.assertRaises(NotImplementedError):
            trace_particles_boozer_gpu(
                equilibrium, stz, vpar, tmax=np.array([1e-6, 2e-6])
            )
        with self.assertRaises(NotImplementedError):
            trace_particles_boozer_perturbed_gpu(
                perturbed, stz, vpar, mus, forget_exact_path=False
            )


def cuda_device_available():
    """Whether CUDA bindings are present and a visible GPU is not masked out."""
    if not hasattr(firm3dpp, "DeviceInterpolantTable"):
        return False
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        toks = [t.strip() for t in visible.split(",") if t.strip()]
        if not toks or toks[0].startswith("-") or toks[0] == "NoDevFiles":
            return False
    return os.path.exists("/dev/nvidiactl")


class FakeTable:
    """Stands in for the device table and records what was uploaded."""

    def __init__(self, uploads, info, *ranges):
        self.info, self.ranges, self.released = info.copy(), ranges, False
        uploads.append(self)

    def release(self):
        self.released = True

    def empty(self):
        return self.released

    def is_valid(self):
        return not self.released


class TestDeviceTableLifecycle(unittest.TestCase):
    """
    When the device copy of a table is uploaded, reused and freed. The table
    classes and kernels are faked, except in the last test, which needs a GPU.
    """

    @classmethod
    def setUpClass(cls):
        cls.field = BoozerRadialInterpolant(filename_vac, 3, enforce_vacuum=True)
        cls.saw = get_saw(cls.field)
        cls.stz = np.array([[0.5, 0.1, 0.2], [0.4, 1.0, 2.0]])
        cls.vpar = np.array([1e6, -1e6])

    def fake_gpu(self):
        uploads, launched = [], []

        def kernel(**kwargs):
            launched.append(kwargs["quad_pts"])
            return np.zeros(7 * kwargs["nparticles"])

        def table(*args):
            return FakeTable(uploads, *args)

        patcher = mock.patch.multiple(
            firm3dpp,
            create=True,
            DeviceInterpolantTable=table,
            DeviceInterpolantTableF32=table,
            boozer_gpu_tracing=kernel,
            boozer_saw_gpu_tracing=kernel,
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        return uploads, launched

    def trace(self, cfield):
        if isinstance(cfield, CatapultPerturbedBoozerField):
            return trace_particles_boozer_perturbed_gpu(
                cfield, self.stz, self.vpar, np.full(2, 1e11), tmax=1e-7, Ekin=1e-13
            )
        return trace_particles_boozer_gpu(
            cfield, self.stz, self.vpar, tmax=1e-7, forget_exact_path=True
        )

    def test_quad_info_is_a_read_only_view(self):
        cfield = CatapultBoozerField(self.field, *RESOLUTION)
        expected = cfield.quad_info.copy()
        view = cfield.quad_info
        self.assertFalse(view.flags.writeable)
        with self.assertRaises(ValueError):
            view[0] = 0.0
        with self.assertRaises(ValueError):
            view.flags.writeable = True
        # relabelling one view in place must not leak into the next
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            view.shape = (view.size,)
            view.strides = (0,)
        self.assertEqual(cfield.quad_info.strides, expected.strides)
        np.testing.assert_array_equal(cfield.quad_info, expected)
        # nor may the caller's own array alias what will be uploaded
        mine = expected.copy()
        cfield.quad_info = mine
        mine[:] = 0.0
        np.testing.assert_array_equal(cfield.quad_info, expected)

    def test_one_upload_serves_repeated_traces(self):
        uploads, launched = self.fake_gpu()
        for source, cls in (
            (self.field, CatapultBoozerField),
            (self.saw, CatapultPerturbedBoozerField),
        ):
            for precision in ("double", "single"):
                with self.subTest(kind=cls.__name__, precision=precision):
                    uploads.clear()
                    launched.clear()
                    cfield = cls(source, *RESOLUTION, precision=precision)
                    self.assertEqual(uploads, [])
                    self.trace(cfield)
                    self.trace(cfield)
                    (table,) = uploads
                    self.assertEqual(launched, [table, table])
                    self.assertIs(cfield.gpu_table(), table)
                    self.assertEqual(table.info.dtype, cfield.dtype)
                    np.testing.assert_array_equal(table.info, cfield.quad_info.ravel())
                    self.assertEqual(
                        table.ranges, (cfield.srange, cfield.trange, cfield.zrange)
                    )

    def test_release_replace_and_copy(self):
        uploads, launched = self.fake_gpu()
        cfield = CatapultBoozerField(self.field, *RESOLUTION)
        cfield.release_gpu_table()  # nothing uploaded yet
        first = cfield.gpu_table()
        cfield.release_gpu_table()
        cfield.release_gpu_table()
        self.assertTrue(first.released)
        self.trace(cfield)
        second = launched[-1]
        self.assertIsNot(second, first)
        self.assertFalse(second.released)

        # a handle freed behind the cache's back is not handed to a kernel
        second.release()
        third = cfield.gpu_table()
        self.assertIsNot(third, second)

        # new samples free the old table at once and are what gets uploaded
        doubled = 2 * cfield.quad_info
        cfield.quad_info = doubled
        self.assertTrue(third.released)
        np.testing.assert_array_equal(cfield.gpu_table().info, doubled.ravel())

        # copies and pickles own their own allocation
        original = cfield.gpu_table()
        bare = copy.copy(cfield)
        bare.field = None  # the equilibrium itself cannot be pickled
        for clone in (copy.copy(cfield), pickle.loads(pickle.dumps(bare))):
            table = clone.gpu_table()
            self.assertIsNot(table, original)
            clone.release_gpu_table()
            self.assertTrue(table.released)
            self.assertFalse(original.released)
        self.assertEqual(len(uploads), 6)

    def test_uncacheable_and_failed_uploads(self):
        uploads, launched = self.fake_gpu()
        cfield = CatapultBoozerField(self.field, *RESOLUTION)
        good = cfield.quad_info

        # a table of another dtype is passed through, never silently converted
        other = good.astype(np.float32)
        cfield.quad_info = other
        with self.assertRaises(ValueError):
            cfield.gpu_table()
        self.trace(cfield)
        self.assertIs(launched[-1], other)
        self.assertEqual(uploads, [])

        # a failed upload reaches the caller, leaving nothing half cached
        cfield.quad_info = good
        error = RuntimeError("no CUDA device")
        with (
            mock.patch.object(firm3dpp, "DeviceInterpolantTable", side_effect=error),
            self.assertRaisesRegex(RuntimeError, "no CUDA device"),
        ):
            self.trace(cfield)
        self.trace(cfield)
        self.assertIs(launched[-1], uploads[-1])

    @unittest.skipUnless(cuda_device_available(), "needs a CUDA build and a GPU")
    def test_cached_table_matches_host_upload(self):
        finite_beta = BoozerRadialInterpolant(filename_mhd, 3)
        for source, cls in (
            (self.field, CatapultBoozerField),
            (finite_beta, CatapultBoozerField),
            (self.saw, CatapultPerturbedBoozerField),
        ):
            for precision in ("double", "single"):
                with self.subTest(source=source, precision=precision):
                    cfield = cls(source, *RESOLUTION, precision=precision)
                    cached = self.trace(cfield)[0]
                    table = cfield.gpu_table()
                    again = self.trace(cfield)[0]
                    self.assertIs(cfield.gpu_table(), table)
                    cfield.release_gpu_table()
                    self.assertTrue(table.empty())
                    # the reference hands the kernel the host array each launch
                    with mock.patch.object(
                        cls,
                        "_launch_quad_pts",
                        lambda f: contextlib.nullcontext(f.quad_info),
                    ):
                        host = self.trace(cfield)[0]
                    np.testing.assert_array_equal(cached, host)
                    np.testing.assert_array_equal(again, host)


if __name__ == "__main__":
    unittest.main()
