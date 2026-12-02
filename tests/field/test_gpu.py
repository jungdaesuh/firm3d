# import time
import unittest
import numpy as np
import firm3dpp

try:
    from simsopt.field.tracing import (
        IterationStoppingCriterion as SimsoptIterationStoppingCriterion,
    )
    from simsopt.geo import SurfaceRZFourier

    from simsopt.field import (
        BiotSavart,
        InterpolatedField,
        SurfaceClassifier,
        coils_via_symmetries,
        load_coils_from_makegrid_file,
        trace_particles,
    )

    HAS_SIMSOPT = True
except Exception:
    HAS_SIMSOPT = False
    InterpolatedField = type(None)
from firm3d.catapult.utils import (
    boozer_interpolant,
    boozer_saw_interpolant,
    cartesian_interpolant,
)
from firm3d.field.boozermagneticfield import (
    BoozerRadialInterpolant,
    InterpolatedBoozerField,
    ShearAlfvenWavesSuperposition,
)
from firm3d.field.tracing import (
    IterationStoppingCriterion,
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
    FUSION_ALPHA_PARTICLE_ENERGY as ENERGY,
)
from firm3d.catapult.field import (
    CatapultBoozerField,
    CatapultCartesianField,
    CatapultPerturbedBoozerField,
)
from firm3d.catapult.tracing import (
    save_trajectories_boozer_gpu,
    trace_particles_boozer_gpu,
    trace_particles_boozer_perturbed_gpu,
    trace_particles_cartesian_gpu,
)
from firm3d.trajectory_helpers import compute_loss_fraction

HAS_CUDA = hasattr(firm3dpp, "test_gpu_interpolation")
n_test_pts = 10000


def check_single_precision(testcase, run, tmax, columns, factor=3.0):
    """
    Single precision holds to the orbits' own sensitivity: run(precision, tol)
    returns the (nparticles, 5) final states, and per column the median and
    90th percentile of |single - double| are within factor of those of
    |double at tol/10 - double|. That the single precision kernel ran at all
    is checked by the states differing: were a float32 array converted to
    double by the wrong binding, they would be identical.
    """
    out64 = run("double", 1e-8)
    out32 = run("single", 1e-8)
    tighter = run("double", 1e-9)
    diff = out32[:, columns] - out64[:, columns]
    reference = tighter[:, columns] - out64[:, columns]
    testcase.assertTrue(np.any(diff != 0), "single precision matched double exactly")
    survived = out64[:, 0] >= 0.999 * tmax
    testcase.assertTrue(survived.any())
    testcase.assertTrue(np.all(out32[survived, 0] >= 0.999 * tmax))
    for c in range(diff.shape[1]):
        for q in (50, 90):
            got = np.percentile(np.abs(diff[:, c]), q)
            ref = np.percentile(np.abs(reference[:, c]), q)
            testcase.assertLessEqual(
                got,
                factor * ref + 1e-12,
                f"column {columns[c]}, p{q}: {got:.3e} exceeds {factor} x {ref:.3e}",
            )


def pseudo_cartesian(stz):
    """(s, theta, zeta) rows as the (s cos theta, s sin theta, zeta) the kernel uses."""
    return np.column_stack(
        (stz[:, 0] * np.cos(stz[:, 1]), stz[:, 0] * np.sin(stz[:, 1]), stz[:, 2])
    )


def final_states(res_tys, boozer=True):
    """
    The last row of each trajectory, (t, s, theta, zeta, vpar), with the
    position in pseudo-Cartesian coordinates when boozer is True, so that
    theta's branch cut cannot separate two nearby states.
    """
    final = np.array([traj[-1] for traj in res_tys])
    if boozer:
        final[:, 1:4] = pseudo_cartesian(final[:, 1:4])
    return final


def sample_test_points(n_test_pts):
    np.random.seed(1)
    # generate test points
    s = np.random.uniform(low=0, high=1.1, size=(n_test_pts, 1))
    t = np.random.uniform(low=0, high=2 * np.pi, size=(n_test_pts, 1))
    z = np.random.uniform(low=0, high=2 * np.pi, size=(n_test_pts, 1))
    stz = np.hstack((s, t, z))
    return stz


def get_field(boozmn_filename, n_metagrid_pts, vacuum):
    bri = BoozerRadialInterpolant(boozmn_filename, 3, enforce_vacuum=vacuum)
    nfp = bri.nfp
    degree = 3
    field = InterpolatedBoozerField(
        bri,
        degree,
        ns_interp=n_metagrid_pts,
        ntheta_interp=n_metagrid_pts,
        nzeta_interp=n_metagrid_pts,
    )
    # Even though bri isn't used further in this script, we need to return it,
    # or else it is garbage-collected, resulting in an error.
    return bri, field, nfp


def cartesian_rhs(position, vpar, field, mass, charge, velocity):
    field.set_points_cyl(position.reshape(-1, 3))
    B = field.B()
    GradAbsB = field.GradAbsB()
    AbsB = np.linalg.norm(B[0])

    BcrossGradAbsB = [0] * 3
    BcrossGradAbsB[0] = B[0, 1] * GradAbsB[0, 2] - B[0, 2] * GradAbsB[0, 1]
    BcrossGradAbsB[1] = B[0, 2] * GradAbsB[0, 0] - B[0, 0] * GradAbsB[0, 2]
    BcrossGradAbsB[2] = B[0, 0] * GradAbsB[0, 1] - B[0, 1] * GradAbsB[0, 0]

    v_perp2 = velocity**2 - vpar**2
    mu = v_perp2 / (2 * AbsB)
    fak1 = vpar / AbsB
    fak2 = (mass / (charge * AbsB**3)) * (0.5 * v_perp2 + vpar**2)

    out = [0] * 4
    for i in range(3):
        out[i] = fak1 * B[0, i] + fak2 * BcrossGradAbsB[i]
    out[3] = -mu * np.sum([B[0, i] * GradAbsB[0, i] for i in range(3)]) / AbsB
    return out


class CATAPULTField:
    def __init__(
        self, field, ns, ntheta, nzeta, nfp, saw_filename=None, sc_classifier=None
    ):

        ### Set up interpolant grid
        self.field_type = None
        # if this is a SAW, get the underlying field
        if isinstance(field, ShearAlfvenWavesSuperposition):
            assert saw_filename is not None, (
                "SAW filename must be provided when testing derivatives with SAW"
            )

            self.saw_nharmonics = 5
            ## load saw data as arrays
            saw_data = np.load(saw_filename, allow_pickle=True)
            saw_data = saw_data[()]
            self.saw_omega = field.get_wave(0).omega
            s = field.get_wave(0).phihat.get_s_basis()
            self.saw_srange = (s[0], s[-1], len(s))

            self.saw_m = [field.get_wave(i).Phim for i in range(self.saw_nharmonics)]
            self.saw_n = [field.get_wave(i).Phin for i in range(self.saw_nharmonics)]
            self.saw_phihats = np.ascontiguousarray(
                np.column_stack(
                    [
                        np.array([field.get_wave(i).phihat(s_val) for s_val in s])
                        for i in range(self.saw_nharmonics)
                    ]
                )
            )
            self.saw_field = field
            field = field.B0
            range0, range1, range2, quad_info, maxJ = boozer_saw_interpolant(
                field, nfp, ns, ntheta, nzeta
            )
            self.field_type = (
                "boozer_saw_vacuum" if field.field_type == "vac" else "boozer_saw_nok"
            )
        elif isinstance(field, InterpolatedField):  # cartesian field
            range0, range1, range2, quad_info = cartesian_interpolant(
                field, sc_classifier
            )
            self.field_type = "cartesian_vacuum"
        else:  # the field is an InterpolatedBoozerField (unperturbed)
            if field.field_type == "vac":
                range0, range1, range2, quad_info, maxJ = boozer_interpolant(
                    field, nfp, ns, ntheta, nzeta, vacuum=True
                )
                self.field_type = "boozer_vacuum"
            elif field.field_type == "":  # implies finite beta
                range0, range1, range2, quad_info, maxJ = boozer_interpolant(
                    field, nfp, ns, ntheta, nzeta, vacuum=False
                )
                self.field_type = "boozer"
            else:
                raise ValueError("Field type not recognized")

        # set psi0 if in Boozer coordinates
        self.psi0 = None
        if self.field_type != "cartesian_vacuum":
            self.psi0 = field.psi0

        self.field = field
        self.ns = ns
        self.ntheta = ntheta
        self.nzeta = nzeta
        self.nfp = nfp

        self.range0 = range0
        self.range1 = range1
        self.range2 = range2

        self.quad_info = quad_info  # record interpolant data

    def compute_gpu_interpolant(self, stz, dtype=np.float64):
        # dtype selects the single or double precision kernel; the interpolant
        # data and evaluation points must both carry it (noconvert bindings).
        # test_gpu_interpolation converts (s, theta) to pseudo-Cartesian IN
        # PLACE in the array it is given, so always pass a copy.
        gpu_interpolation = firm3dpp.test_gpu_interpolation(
            self.quad_info.astype(dtype),
            self.range0,
            self.range1,
            self.range2,
            np.array(stz, dtype=dtype, order="C"),
            self.field_type,
            stz.shape[0],
        )
        gpu_interpolation = gpu_interpolation.reshape((stz.shape[0], -1))

        # remove surface classifier column
        if self.field_type == "cartesian_vacuum":
            gpu_interpolation = gpu_interpolation[:, 0:6]

        return gpu_interpolation

    def compute_cpu_interpolant(self, stz):
        self.field.set_points(stz)
        if self.field_type == "cartesian_vacuum":
            self.field.set_points_cyl(stz)
            cpu_interpolation = np.hstack(
                (self.field.B_cyl(), self.field.GradAbsB_cyl())
            )
        elif self.field_type in ["boozer_saw_vacuum", "boozer_saw_nok"]:
            cpu_interpolation = np.hstack(
                (
                    self.field.modB(),
                    self.field.modB_derivs(),
                    self.field.G(),
                    self.field.dGds(),
                    self.field.I(),
                    self.field.dIds(),
                    self.field.iota(),
                    self.field.diotads(),
                )
            )
        elif self.field_type == "boozer_vacuum":
            cpu_interpolation = np.hstack(
                (
                    self.field.modB(),
                    self.field.modB_derivs(),
                    self.field.G(),
                    self.field.iota(),
                )
            )
        elif self.field_type == "boozer":
            cpu_interpolation = np.hstack(
                (
                    self.field.modB(),
                    self.field.modB_derivs(),
                    self.field.G(),
                    self.field.dGds(),
                    self.field.I(),
                    self.field.dIds(),
                    self.field.iota(),
                    self.field.K(),
                    self.field.K_derivs(),
                )
            )
        else:
            raise ValueError("Field type not recognized in cpu interpolant")

        return cpu_interpolation

    def interpolant_parity_points(self, n=1000):
        """
        Interior points away from the axis and the symmetry planes (where the
        pseudo-Cartesian round trip is well conditioned), the eight exact
        corners of the tabulated box, and points just outside it in s.
        """
        period = 2 * np.pi / self.nfp
        rng = np.random.default_rng(7)
        pts = np.column_stack(
            (
                rng.uniform(0.05, 0.95, n),
                rng.uniform(0.05 * np.pi, 0.95 * np.pi, n),
                rng.uniform(0.05 * period, 0.95 * period, n),
            )
        )
        corners = [
            [s, theta, zeta]
            for s in (0.0, 1.0)
            for theta in (0.0, np.pi)
            for zeta in (0.0, period)
        ]
        outside = [
            [s, theta, zeta]
            for s in (1.001, 1.05)
            for theta in (0.0, np.pi / 3, np.pi)
            for zeta in (0.0, period)
        ]
        return np.vstack((pts, corners, outside))

    def test_interpolant_parity(self, tol64=1e-12, tol32=1e-5):
        stz = self.interpolant_parity_points()
        cpu_interpolation = self.compute_cpu_interpolant(stz)
        ok = True
        for dtype, tol in ((np.float64, tol64), (np.float32, tol32)):
            gpu_interpolation = self.compute_gpu_interpolant(stz, dtype=dtype)
            if gpu_interpolation.dtype != dtype:
                print(f"parity: {dtype} call returned {gpu_interpolation.dtype}")
                ok = False
            if not np.allclose(
                gpu_interpolation, cpu_interpolation, rtol=tol, atol=tol
            ):
                error = np.abs(cpu_interpolation - gpu_interpolation) / (
                    np.abs(cpu_interpolation) + 1
                )
                row_idx = np.unravel_index(np.argmax(error), error.shape)[0]
                print(f"parity failed at {tol}: stz={stz[row_idx]}")
                print("cpu:", cpu_interpolation[row_idx])
                print("gpu:", gpu_interpolation[row_idx])
                ok = False
        return ok

    def test_interpolant(self, stz, tol):
        gpu_interpolation = self.compute_gpu_interpolant(stz)
        cpu_interpolation = self.compute_cpu_interpolant(stz)

        gpu_error_is_small = np.allclose(
            gpu_interpolation, cpu_interpolation, rtol=tol, atol=tol
        )
        error = np.abs(cpu_interpolation - gpu_interpolation) / (
            np.abs(cpu_interpolation) + 1
        )
        if error.max() > tol:
            print("tolerance not satisfied in interpolant")
            row_idx = np.unravel_index(np.argmax(error), error.shape)[0]
            print(row_idx)
            print("stz:", stz[row_idx, :])
            print("cpu:", cpu_interpolation[row_idx, :])
            print("gpu:", gpu_interpolation[row_idx, :])
            print("error:", error[row_idx, :])
        return gpu_error_is_small

    def compute_gpu_derivatives(self, stz, vpar, vtotal, time=None, dtype=np.float64):
        # dtype selects the single or double precision kernel; every T-typed
        # array (interpolant data, positions, vpar, time, SAW phihats) must
        # carry it, since the bindings are noconvert
        quad_info = self.quad_info.astype(dtype)
        # np.array (not ascontiguousarray) so a float64 call never aliases the
        # caller's array: the derivative kernels convert positions in place
        stz = np.array(stz, dtype=dtype, order="C")
        vpar = np.ascontiguousarray(vpar, dtype=dtype)
        if time is not None:
            time = np.ascontiguousarray(time, dtype=dtype)
        saw_phihats = (
            self.saw_phihats.astype(dtype) if hasattr(self, "saw_phihats") else None
        )
        if self.field_type == "boozer_vacuum" or self.field_type == "boozer":
            gpu_derivs_dbl = firm3dpp.test_derivatives_boozer(
                quad_info,
                self.range0,
                self.range1,
                self.range2,
                stz.copy(),
                vpar,
                vtotal,
                MASS,
                CHARGE,
                self.psi0,
                stz.shape[0],
                vacuum=(self.field_type == "boozer_vacuum"),
            )
        elif self.field_type == "boozer_saw_vacuum":
            gpu_derivs_dbl = firm3dpp.test_derivatives_saw(
                quad_info,
                self.range0,
                self.range1,
                self.range2,
                self.saw_omega,
                self.saw_srange,
                self.saw_m,
                self.saw_n,
                saw_phihats,
                self.saw_nharmonics,
                stz,
                vpar,
                time,
                vtotal,
                MASS,
                CHARGE,
                self.psi0,
                stz.shape[0],
            )
        elif self.field_type == "boozer_saw_nok":
            gpu_derivs_dbl = firm3dpp.test_derivatives_saw_nok(
                quad_info,
                self.range0,
                self.range1,
                self.range2,
                self.saw_omega,
                self.saw_srange,
                self.saw_m,
                self.saw_n,
                saw_phihats,
                self.saw_nharmonics,
                stz,
                vpar,
                time,
                vtotal,
                MASS,
                CHARGE,
                self.psi0,
                stz.shape[0],
            )
        elif self.field_type == "cartesian_vacuum":
            gpu_derivs_dbl = firm3dpp.test_derivatives_cartesian(
                quad_info,
                self.range0,
                self.range1,
                self.range2,
                stz.copy(),
                vpar,
                vtotal,
                MASS,
                CHARGE,
                stz.shape[0],
            )
        else:
            raise ValueError(
                f"GPU derivative computation not implemented for this field \
                type: {self.field_type}"
            )

        return gpu_derivs_dbl.reshape((stz.shape[0], 4))

    def compute_gpu_derivatives_custom_saw(
        self, stz, vpar, vtotal, time, saw_srange, saw_phihats, dtype=np.float64
    ):
        """SAW RHS with caller-supplied radial samples, to probe index edges."""
        quad_info = self.quad_info.astype(dtype)
        stz = np.array(stz, dtype=dtype, order="C")
        vpar = np.ascontiguousarray(vpar, dtype=dtype)
        time = np.ascontiguousarray(time, dtype=dtype)
        saw_phihats = np.ascontiguousarray(saw_phihats, dtype=dtype)
        args = (
            quad_info,
            self.range0,
            self.range1,
            self.range2,
            self.saw_omega,
            tuple(float(x) for x in saw_srange),
            self.saw_m,
            self.saw_n,
            saw_phihats,
            self.saw_nharmonics,
            stz,
            vpar,
            time,
            vtotal,
            MASS,
            CHARGE,
            self.psi0,
            stz.shape[0],
        )
        if self.field_type == "boozer_saw_vacuum":
            out = firm3dpp.test_derivatives_saw(*args)
        elif self.field_type == "boozer_saw_nok":
            out = firm3dpp.test_derivatives_saw_nok(*args)
        else:
            raise ValueError(f"not a SAW field: {self.field_type}")
        return out.reshape((stz.shape[0], 4))

    def test_saw_range_single_precision(self):
        """
        Probe radial-index regressions:
        - (0.1, 1.0, 13) at s=0.025 (negative-index OOB if rounded in float),
        - (0, 1, 11) at s=float32(0.7) with a nonlinear profile so selecting
          interval 6 vs 7 produces a distinct radial slope,
        - (0, 0.5, 94) at exact upper endpoint s=0.5 (must clamp to zero slope),
        - (0, 1e-46, 2) narrow spacing at s=0.3 (must stay finite, no 0/0 NaN).
        """
        stz = np.array(
            [
                [0.025, 0.0, 0.0],
                [0.7, 0.0, 0.0],
                [0.5, np.pi / 3, 0.1],
                [0.3, np.pi / 4, 0.2],
            ]
        )
        velocity = np.sqrt(2 * ENERGY / MASS)
        vpar = np.full(stz.shape[0], 0.3 * velocity)
        time = np.array([0.0, 1e-5, 2e-5, 3e-5])
        nh = self.saw_nharmonics
        harm = np.arange(1, nh + 1, dtype=float)
        s11 = np.linspace(0.0, 1.0, 11)
        # Piecewise-kinked profile around s=0.7 so row 6 and row 7 have
        # opposite slopes (selecting the wrong interval fails loudly).
        prof11 = np.where(s11 <= 0.7, (s11 - 0.5) ** 2, 0.04 - 5.0 * (s11 - 0.7))
        cases = [
            ((0.1, 1.0, 13), np.linspace(0.1, 1.0, 13)[:, None] * harm),
            ((0.0, 1.0, 11), prof11[:, None] * harm),
            ((0.0, 0.5, 94), np.linspace(0.0, 1.0, 94)[:, None] * harm),
            ((0.0, 1e-46, 2), np.ones((2, nh), dtype=float)),
        ]
        for srange, phihats in cases:
            f64 = self.compute_gpu_derivatives_custom_saw(
                stz, vpar, velocity, time, srange, phihats
            )
            f32 = self.compute_gpu_derivatives_custom_saw(
                stz, vpar, velocity, time, srange, phihats, dtype=np.float32
            )
            assert f32.dtype == np.float32
            assert np.all(np.isfinite(f64)), f"non-finite f64 for srange={srange}"
            assert np.all(np.isfinite(f32)), f"non-finite f32 for srange={srange}"
            scale = np.max(np.abs(f64), axis=0) + 1e-16
            error = np.abs(f64 - f32) / scale
            assert error.max() < 1e-3, f"srange={srange}, max_err={error.max()}"

        # Verify exact upper endpoint s=0.5 on 94-sample [0, 0.5] clamps to
        # zero radial slope (matches a constant profile equal to the last row).
        s_ep = np.array([[0.5, np.pi / 3, 0.1]])
        v_ep = np.array([0.3 * velocity])
        t_ep = np.array([2e-5])
        ramp94 = np.linspace(0.0, 1.0, 94)[:, None] * harm
        const94 = np.ones((94, 1)) * ramp94[-1:, :]
        for dt in (np.float64, np.float32):
            d_ramp = self.compute_gpu_derivatives_custom_saw(
                s_ep, v_ep, velocity, t_ep, (0.0, 0.5, 94), ramp94, dtype=dt
            )
            d_const = self.compute_gpu_derivatives_custom_saw(
                s_ep, v_ep, velocity, t_ep, (0.0, 0.5, 94), const94, dtype=dt
            )
            np.testing.assert_allclose(d_ramp, d_const, rtol=1e-6, atol=1e-12)

    def compute_cpu_derivatives(self, stz, vpar, vtotal, time=None):
        if self.field_type == "boozer_vacuum" or self.field_type == "boozer":
            cpu_derivs = np.empty((stz.shape[0], 4))
            for i in range(stz.shape[0]):
                cpu_derivs[i, :] = firm3dpp.simsopt_derivs_boozer(
                    self.field,
                    stz[i, :],
                    MASS,
                    CHARGE,
                    vtotal,
                    vpar[i],
                    vacuum=(self.field_type == "boozer_vacuum"),
                )
        elif self.field_type in ["boozer_saw_vacuum", "boozer_saw_nok"]:
            assert time is not None, (
                "time array must be provided when testing derivatives with SAW"
            )
            cpu_derivs = np.empty((stz.shape[0], 4))
            for i in range(stz.shape[0]):
                cpu_derivs[i, :] = firm3dpp.simsopt_derivs_saw(
                    self.saw_field,
                    stz[i, :],
                    MASS,
                    CHARGE,
                    vtotal,
                    vpar[i],
                    time[i],
                    "vacuum_saw"
                    if self.field_type == "boozer_saw_vacuum"
                    else "nok_saw",
                )
        elif self.field_type == "cartesian_vacuum":
            cpu_derivs = np.empty((stz.shape[0], 4))
            for i in range(stz.shape[0]):
                cpu_derivs[i, :] = cartesian_rhs(
                    stz[i, :], vpar[i], self.field, MASS, CHARGE, vtotal
                )
        else:
            raise ValueError(
                f"CPU derivative computation not implemented for this \
                field type: {self.field_type}"
            )

        return cpu_derivs

    def test_derivatives(self, stz, vpar, vtotal, tol, time=None):
        gpu_derivs = self.compute_gpu_derivatives(stz, vpar, vtotal, time=time)
        cpu_derivs = self.compute_cpu_derivatives(stz, vpar, vtotal, time=time)

        gpu_error_is_small = np.allclose(gpu_derivs, cpu_derivs, rtol=tol, atol=tol)
        error = np.abs(cpu_derivs - gpu_derivs) / (np.abs(cpu_derivs) + 1)
        if not gpu_error_is_small:
            row_idx = np.unravel_index(np.argmax(error), error.shape)[0]
            print("stz:", stz[row_idx, :])
            print("cpu:", cpu_derivs[row_idx, :])
            print("gpu:", gpu_derivs[row_idx, :])
            print("rel error:", error[row_idx, :])

        return gpu_error_is_small

    def test_precision(self, stz, vpar, vtotal, time=None, tol=1e-3):
        """Single vs double precision kernels, column-scale normalized so
        sign-changing components do not inflate the relative error at their
        zero crossings. Measured on A100/CUDA 12.9: interpolant 2e-6 to 1e-5,
        derivatives 4e-6 across all RHS paths, against float32 eps 1.2e-7."""
        ok = True
        for name, f64, f32 in (
            (
                "interpolant",
                self.compute_gpu_interpolant(stz),
                self.compute_gpu_interpolant(stz, dtype=np.float32),
            ),
            (
                "derivatives",
                self.compute_gpu_derivatives(stz, vpar, vtotal, time=time),
                self.compute_gpu_derivatives(
                    stz, vpar, vtotal, time=time, dtype=np.float32
                ),
            ),
        ):
            # a float64 result here means the float32 inputs were silently
            # upcast by a double-only binding, which is what this guards
            if f32.dtype != np.float32:
                print(f"{name}: float32 call returned {f32.dtype}, bindings upcast")
                ok = False
            scale = np.max(np.abs(f64), axis=0) + 1e-16
            error = np.abs(f64 - f32) / scale
            print(f"max error in {name} precision comparison: {error.max()}")
            if error.max() > tol:
                row_idx = np.unravel_index(np.argmax(error), error.shape)[0]
                print("stz:", stz[row_idx, :])
                print("f64:", f64[row_idx, :])
                print("f32:", f32[row_idx, :])
                ok = False
        return ok

    def compute_gpu_timestep(self, stz, vpar, vtotal, time, psi0):
        if self.field_type == "boozer_vacuum" or self.field_type == "boozer":
            last_time = firm3dpp.test_timestep_boozer(
                quad_pts=self.quad_info,
                srange=self.range0,
                trange=self.range1,
                zrange=self.range2,
                stz_init=stz,
                m=MASS,
                q=CHARGE,
                vtotal=vtotal,
                vtang=vpar,
                tol=1e-9,
                psi0=psi0,
                nparticles=stz.shape[0],
                vacuum=(self.field_type == "boozer_vacuum"),
            )
        elif self.field_type == "boozer_saw_vacuum":
            assert time is not None, (
                "time array must be provided when testing timesteps with SAW"
            )
            last_time = firm3dpp.test_timestep_saw(
                quad_pts=self.quad_info,
                srange=self.range0,
                trange=self.range1,
                zrange=self.range2,
                saw_omega=self.saw_omega,
                saw_srange=self.saw_srange,
                saw_m=self.saw_m,
                saw_n=self.saw_n,
                saw_phihats=self.saw_phihats,
                saw_nharmonics=self.saw_nharmonics,
                stz_init=stz,
                m=MASS,
                q=CHARGE,
                vtotal=vtotal,
                vtang=vpar,
                time=time,
                tol=1e-9,
                psi0=psi0,
                nparticles=stz.shape[0],
            )
        elif self.field_type == "boozer_saw_nok":
            assert time is not None, (
                "time array must be provided when testing timesteps with SAW"
            )
            last_time = firm3dpp.test_timestep_saw_nok(
                quad_pts=self.quad_info,
                srange=self.range0,
                trange=self.range1,
                zrange=self.range2,
                saw_omega=self.saw_omega,
                saw_srange=self.saw_srange,
                saw_m=self.saw_m,
                saw_n=self.saw_n,
                saw_phihats=self.saw_phihats,
                saw_nharmonics=self.saw_nharmonics,
                stz_init=stz,
                m=MASS,
                q=CHARGE,
                vtotal=vtotal,
                vtang=vpar,
                time=time,
                tol=1e-9,
                psi0=psi0,
                nparticles=stz.shape[0],
            )
        elif self.field_type == "cartesian_vacuum":
            last_time = firm3dpp.test_timestep_cartesian(
                quad_pts=self.quad_info,
                rrange=self.range0,
                phirange=self.range1,
                zrange=self.range2,
                loc_init=stz,
                m=MASS,
                q=CHARGE,
                vtotal=vtotal,
                vtang=vpar,
                tol=1e-9,
                nparticles=stz.shape[0],
            )
        else:
            raise ValueError(
                f"GPU timestep computation not implemented for this \
                field type: {self.field_type}"
            )

        last_time = np.reshape(last_time, (stz.shape[0], 5))
        if self.field_type != "cartesian_vacuum":
            # transform to pseudocylindrical coordinates for comparison with CPU results
            last_time = np.array(
                [
                    [x[0], x[1] * np.cos(x[2]), x[1] * np.sin(x[2]), x[3], x[4]]
                    for x in last_time
                ]
            )
        return last_time

    def compute_cpu_timesteps(self, stz, vpar, vtotal, time, psi0):
        if self.field_type == "boozer_vacuum" or self.field_type == "boozer":
            cpu_positions = np.empty((stz.shape[0], 5))
            gc_tys, gc_zeta_hits = trace_particles_boozer(
                self.field,
                stz,
                vpar,
                mass=MASS,
                charge=CHARGE,
                Ekin=ENERGY,
                tol=1e-9,
                stopping_criteria=[IterationStoppingCriterion(1)],
                forget_exact_path=True,
            )
        elif self.field_type in ["boozer_saw_vacuum", "boozer_saw_nok"]:
            cpu_positions = np.empty((stz.shape[0], 5))
            self.field.set_points(stz)
            mu_init = (vtotal**2 - vpar**2) / (2 * self.field.modB()[:, 0])
            gc_tys, gc_zeta_hits = trace_particles_boozer_perturbed(
                self.saw_field,
                stz,
                vpar,
                mu_init,
                tmax=1e-2,
                mass=MASS,
                charge=CHARGE,
                tol=1e-9,
                stopping_criteria=[IterationStoppingCriterion(1)],
                forget_exact_path=True,
            )
        elif self.field_type == "cartesian_vacuum":
            # convert r, phi, z to x, y, z for CPU tracing
            rphiz = stz
            r = rphiz[:, 0].reshape(-1, 1)
            phi = rphiz[:, 1].reshape(-1, 1)
            z = rphiz[:, 2].reshape(-1, 1)
            x = r * np.cos(phi)
            y = r * np.sin(phi)
            xyz = np.hstack((x, y, z))
            gc_tys, gc_zeta_hits = trace_particles(
                self.field,
                xyz,
                vpar,
                mass=MASS,
                charge=CHARGE,
                Ekin=ENERGY,
                tol=1e-9,
                stopping_criteria=[SimsoptIterationStoppingCriterion(1)],
                forget_exact_path=True,
            )
        else:
            raise ValueError(
                f"CPU timestep computation not implemented for this \
                field type: {self.field_type}"
            )

        cpu_positions = np.array([x[-1] for x in gc_tys])

        if self.field_type != "cartesian_vacuum":
            # transform to pseudocylindrical coordinates for comparison with GPU results
            cpu_positions = np.array(
                [
                    [
                        x[0],
                        x[1] * np.cos(x[2]),
                        x[1] * np.sin(x[2]),
                        np.fmod(x[3], 2 * np.pi) + 2 * np.pi * (x[3] < 0),
                        x[4],
                    ]
                    for x in cpu_positions
                ]
            )
        return cpu_positions

    def test_timestep(self, stz, vpar, vtotal, time, psi0, tol):
        gpu_final_positions = self.compute_gpu_timestep(stz, vpar, vtotal, time, psi0)

        cpu_positions = self.compute_cpu_timesteps(stz, vpar, vtotal, time, psi0)

        gpu_error_is_small = np.allclose(
            gpu_final_positions, cpu_positions, rtol=tol, atol=tol
        )
        error = np.abs(cpu_positions - gpu_final_positions) / (
            np.abs(cpu_positions) + 1
        )
        if not gpu_error_is_small:
            row_idx = np.unravel_index(np.argmax(error), error.shape)[0]
            print("stz:", stz[row_idx, :])
            print("cpu:", cpu_positions[row_idx, :])
            print("gpu:", gpu_final_positions[row_idx, :])
            print("error:", error[row_idx, :])

        return gpu_error_is_small

    def compute_gpu_trajectories(self, stz, vpar, vtotal, tmax, dt_save, psi0):

        if self.field_type == "boozer_vacuum":
            trajectories = save_trajectories_boozer_gpu(
                field=CatapultBoozerField(self.field, self.ns, self.ntheta, self.nzeta),
                stz_inits=stz.copy(),
                parallel_speeds=vpar.copy(),
                tmax=tmax,
                dt_save=dt_save,
                mass=MASS,
                charge=CHARGE,
                vtotal=vtotal,
                tol=1e-9,
            )
        else:
            raise NotImplementedError(
                f"GPU trajectory computation not implemented for \
            this field type: {self.field_type}"
            )
        return trajectories

    def compute_gpu_final_pos(self, stz, vpar, vtotal, tmax, psi0):

        if self.field_type == "boozer_vacuum":
            s = stz[:, 0]
            theta = stz[:, 1]
            x1 = s * np.cos(theta)
            x2 = s * np.sin(theta)
            stz[:, 0] = x1
            stz[:, 1] = x2
            final_pos = firm3dpp.boozer_gpu_tracing(
                quad_pts=self.quad_info,
                srange=self.range0,
                trange=self.range1,
                zrange=self.range2,
                stz_init=stz.copy(),
                m=MASS,
                q=CHARGE,
                vtotal=vtotal,
                vtang=vpar.copy(),
                tmax=[tmax] * stz.shape[0],
                tol=1e-9,
                psi0=psi0,
                dt_in=-np.ones(stz.shape[0]),
                mu_in=-np.ones(stz.shape[0]),
                nparticles=stz.shape[0],
                vacuum=True,
            )
        else:
            raise NotImplementedError(
                f"GPU final position computation not implemented\
             for this field type: {self.field_type}"
            )
        final_pos = np.reshape(final_pos, (stz.shape[0], 7))
        return final_pos

    def test_trajectory_saving(self, stz, vpar, vtotal, tmax, dt_save, psi0):
        gpu_trajectories = self.compute_gpu_trajectories(
            stz, vpar, vtotal, tmax, dt_save, psi0
        )
        final_pos_traj = np.array([trajectory[-1] for trajectory in gpu_trajectories])

        gpu_final_pos = self.compute_gpu_final_pos(stz, vpar, vtotal, tmax, psi0)
        # save_trajectories_boozer_gpu returns Boozer coordinates, while
        # boozer_gpu_tracing returns pseudo-Cartesian (x1, x2): compare in Boozer
        x1, x2 = gpu_final_pos[:, 1].copy(), gpu_final_pos[:, 2].copy()
        gpu_final_pos[:, 1] = np.hypot(x1, x2)
        gpu_final_pos[:, 2] = np.arctan2(x2, x1)

        gpu_error_is_small = np.allclose(
            final_pos_traj[:, 0:5], gpu_final_pos[:, 0:5], rtol=1e-9, atol=1e-9
        )
        error = np.abs(final_pos_traj[:, 0:5] - gpu_final_pos[:, 0:5]) / (
            np.abs(gpu_final_pos[:, 0:5]) + 1
        )

        if not gpu_error_is_small:
            row_idx = np.unravel_index(np.argmax(error), error.shape)[0]
            print("stz:", stz[row_idx, :])
            print("vpar:", vpar[row_idx])
            print("gpu final pos:", gpu_final_pos[row_idx, :])
            print("gpu traj final pos:", final_pos_traj[row_idx, :])
            print("error:", error[row_idx, :])

        return gpu_error_is_small


@unittest.skipUnless(HAS_CUDA, "CUDA support not available")
class TestGPUTracingBoozerVacuum(unittest.TestCase):
    def setUp(self):
        self.n_metagrid_pts = 15
        self.filename = "examples/inputs/boozmn_aten_rescaled_low_res.nc"
        self.vacuum = True
        self.bri, self.field, self.nfp = get_field(
            self.filename, self.n_metagrid_pts, self.vacuum
        )
        self.stz = sample_test_points(n_test_pts)

        self.VELOCITY = np.sqrt(2 * ENERGY / MASS)
        self.vpar_init = np.random.uniform(-self.VELOCITY, self.VELOCITY, (n_test_pts,))

        self.tol = 1e-8

        self.field = CATAPULTField(
            self.field,
            ns=self.n_metagrid_pts,
            ntheta=self.n_metagrid_pts,
            nzeta=self.n_metagrid_pts,
            nfp=self.nfp,
        )

    def test_interpolant(self):
        is_small = self.field.test_interpolant(self.stz, 1e-8)
        self.assertTrue(is_small)

    def test_interpolant_parity(self):
        self.assertTrue(self.field.test_interpolant_parity())

    def test_derivatives(self):
        is_small = self.field.test_derivatives(
            self.stz, self.vpar_init, self.VELOCITY, 1e-8
        )
        self.assertTrue(is_small)

    def test_precision(self):
        self.assertTrue(
            self.field.test_precision(self.stz, self.vpar_init, self.VELOCITY)
        )

    def test_timestep(self):
        is_small = self.field.test_timestep(
            self.stz, self.vpar_init, self.VELOCITY, None, self.field.psi0, 1e-8
        )
        self.assertTrue(is_small)

    def test_trajectory_saving(self):
        tmax = 2e-8
        dt_save = 1e-8

        is_small = self.field.test_trajectory_saving(
            self.stz, self.vpar_init, self.VELOCITY, tmax, dt_save, self.field.psi0
        )
        self.assertTrue(is_small)

    def test_one_particle_batch(self):
        # A one-particle launch leaves the other seven slots of the block
        # invalid; interpolate() must not read their unwritten indices/weights.
        field = self.field.field
        res = self.n_metagrid_pts
        stz = np.array([[0.3, 0.2, 0.1]])
        vpar = np.array([0.1 * self.VELOCITY])
        for precision in ("double", "single"):
            cfield = CatapultBoozerField(field, res, res, res, precision=precision)
            res_tys, _ = trace_particles_boozer_gpu(
                cfield,
                stz,
                vpar,
                tmax=1e-7,
                mass=MASS,
                charge=CHARGE,
                Ekin=ENERGY,
                tol=1e-8,
                forget_exact_path=True,
            )
            self.assertEqual(len(res_tys), 1)
            self.assertTrue(np.all(np.isfinite(res_tys[0])))

    def test_single_precision_deadline(self):
        # tmax=0.01 must not round down to 0.009999999776 in float and stop
        # one accepted step before the requested deadline.
        field = self.field.field
        res = self.n_metagrid_pts
        cfield = CatapultBoozerField(field, res, res, res, precision="single")
        stz = np.array([[0.3, 0.2, 0.1]])
        vpar = np.array([0.1 * self.VELOCITY])
        res_tys, _ = trace_particles_boozer_gpu(
            cfield,
            stz,
            vpar,
            tmax=0.01,
            mass=MASS,
            charge=CHARGE,
            Ekin=ENERGY,
            tol=1e-8,
            forget_exact_path=True,
        )
        self.assertGreaterEqual(res_tys[0][-1, 0], 0.01)

    def test_single_precision_tracing(self):
        field = self.field.field
        res = self.n_metagrid_pts
        inside = self.stz[:, 0] < 1.0
        stz = self.stz[inside][:200]
        vpar = self.vpar_init[inside][:200]

        def run(precision, tol):
            cfield = CatapultBoozerField(field, res, res, res, precision=precision)
            res_tys, _ = trace_particles_boozer_gpu(
                cfield,
                stz,
                vpar,
                tmax=1e-6,
                mass=MASS,
                charge=CHARGE,
                Ekin=ENERGY,
                tol=tol,
                forget_exact_path=True,
            )
            return final_states(res_tys)

        check_single_precision(self, run, 1e-6, [1, 2, 4])

    def test_cpu_format(self):
        # trace_particles_boozer_gpu returns what trace_particles_boozer
        # does: per particle, (t, s, theta, zeta, vpar) rows from t = 0 to
        # the final state, and a (t, -1, s, theta, zeta, vpar) hit when lost
        field = self.field.field
        res = self.n_metagrid_pts
        stz = self.stz[:500]
        vpar = self.vpar_init[:500]
        tmax = 1e-5
        kwargs = {
            "mass": MASS,
            "charge": CHARGE,
            "Ekin": ENERGY,
            "tol": 1e-8,
        }
        cfield = CatapultBoozerField(field, res, res, res)
        # the kernel's own state, one row per particle, to check the rows against
        state = np.array(
            [
                traj[-1]
                for traj in save_trajectories_boozer_gpu(
                    cfield, stz, vpar, tmax, tmax, MASS, CHARGE, self.VELOCITY, 1e-8
                )
            ]
        )
        lost = state[:, 0] < tmax

        res_tys, res_hits = trace_particles_boozer_gpu(
            cfield, stz, vpar, tmax, forget_exact_path=True, **kwargs
        )
        self.assertEqual(len(res_tys), len(stz))
        for i in range(len(stz)):
            self.assertEqual(res_tys[i].shape, (2, 5))
            self.assertEqual(res_tys[i].dtype, np.float64)
            np.testing.assert_array_equal(res_tys[i][0], [0, *stz[i], vpar[i]])
            np.testing.assert_array_equal(res_tys[i][1], state[i, :5])
            if lost[i]:
                self.assertEqual(res_hits[i].shape, (1, 6))
                self.assertEqual(res_hits[i][0, 1], -1)
                np.testing.assert_array_equal(res_hits[i][0, 2:], state[i, 1:5])
            else:
                self.assertEqual(res_hits[i].shape, (0,))
        self.assertTrue(lost.any() and not lost.all())
        # and the CPU post-processing takes it as is
        times, loss_frac = compute_loss_fraction(res_tys, tmin=1e-7, tmax=tmax)
        self.assertAlmostEqual(loss_frac[-1], lost.mean())

        # with trajectories: the same initial row, rows at successive save
        # times, and the same final state
        dt_save = 2e-6
        res_tys, res_hits = trace_particles_boozer_gpu(
            cfield, stz, vpar, tmax, dt_save=dt_save, **kwargs
        )
        for i in range(len(stz)):
            t = res_tys[i][:, 0]
            self.assertEqual(t[0], 0)
            self.assertTrue(np.all(np.diff(t) > 0))
            self.assertEqual(res_hits[i].shape, (1, 6) if lost[i] else (0,))
            if not lost[i]:
                self.assertGreaterEqual(t[-1], tmax)
                self.assertEqual(len(t), 1 + round(tmax / dt_save))


@unittest.skipUnless(HAS_CUDA, "CUDA support not available")
class TestGPUTracingBoozerFiniteBeta(unittest.TestCase):
    def setUp(self):
        self.n_metagrid_pts = 15
        self.filename = "examples/inputs/boozmn_aten_rescaled_low_res.nc"
        self.vacuum = False
        self.bri, self.field, self.nfp = get_field(
            self.filename, self.n_metagrid_pts, self.vacuum
        )
        self.stz = sample_test_points(n_test_pts)

        self.VELOCITY = np.sqrt(2 * ENERGY / MASS)
        self.vpar_init = np.random.uniform(-self.VELOCITY, self.VELOCITY, (n_test_pts,))

        self.tol = 1e-8

        self.field = CATAPULTField(
            self.field,
            ns=self.n_metagrid_pts,
            ntheta=self.n_metagrid_pts,
            nzeta=self.n_metagrid_pts,
            nfp=self.nfp,
        )

    def test_interpolant(self):
        is_small = self.field.test_interpolant(self.stz, 1e-8)
        self.assertTrue(is_small)

    def test_interpolant_parity(self):
        self.assertTrue(self.field.test_interpolant_parity())

    def test_derivatives(self):
        is_small = self.field.test_derivatives(
            self.stz, self.vpar_init, self.VELOCITY, 1e-8
        )
        self.assertTrue(is_small)

    def test_precision(self):
        self.assertTrue(
            self.field.test_precision(self.stz, self.vpar_init, self.VELOCITY)
        )

    def test_timestep(self):
        is_small = self.field.test_timestep(
            self.stz, self.vpar_init, self.VELOCITY, None, self.field.psi0, 1e-8
        )
        self.assertTrue(is_small)

    def test_single_precision_tracing(self):
        field = self.field.field
        self.assertEqual(field.field_type, "")
        res = self.n_metagrid_pts
        inside = self.stz[:, 0] < 1.0
        stz = self.stz[inside][:200]
        vpar = self.vpar_init[inside][:200]

        def run(precision, tol):
            cfield = CatapultBoozerField(field, res, res, res, precision=precision)
            self.assertFalse(cfield.vacuum)
            res_tys, _ = trace_particles_boozer_gpu(
                cfield,
                stz,
                vpar,
                tmax=1e-6,
                mass=MASS,
                charge=CHARGE,
                Ekin=ENERGY,
                tol=tol,
                forget_exact_path=True,
            )
            return final_states(res_tys)

        check_single_precision(self, run, 1e-6, [1, 2, 4])


@unittest.skipUnless(HAS_CUDA, "CUDA support not available")
class TestGPUTracingBoozerVacuumSAW(unittest.TestCase):
    def setUp(self):
        self.n_metagrid_pts = 15
        self.filename = "examples/inputs/boozmn_aten_rescaled_low_res.nc"
        self.vacuum = True
        self.bri, self.field, self.nfp = get_field(
            self.filename, self.n_metagrid_pts, self.vacuum
        )
        self.stz = sample_test_points(n_test_pts)

        self.VELOCITY = np.sqrt(2 * ENERGY / MASS)
        self.vpar_init = np.random.uniform(-self.VELOCITY, self.VELOCITY, (n_test_pts,))

        self.time = np.random.uniform(low=0, high=1e-3, size=(n_test_pts,))
        self.tol = 1e-8

        ### set up SAW
        saw_filename = "./examples/tracing_with_AE/ae.npy"
        self.saw = ShearAlfvenWavesSuperposition.from_ae3d(
            eigenvector=AE3DEigenvector.load_from_numpy(
                filename=saw_filename,
            ),
            B0=self.field,
            max_dB_normal_by_B0=5e-3,
            minor_radius_meters=1.7,
        )

        self.field = CATAPULTField(
            self.saw,
            ns=self.n_metagrid_pts,
            ntheta=self.n_metagrid_pts,
            nzeta=self.n_metagrid_pts,
            nfp=self.nfp,
            saw_filename="./examples/tracing_with_AE/ae.npy",
        )

    def test_interpolant(self):
        is_small = self.field.test_interpolant(self.stz, 1e-8)
        self.assertTrue(is_small)

    def test_derivatives(self):
        is_small = self.field.test_derivatives(
            self.stz, self.vpar_init, self.VELOCITY, 1e-8, self.time
        )
        self.assertTrue(is_small)

    def test_precision(self):
        self.assertTrue(
            self.field.test_precision(
                self.stz, self.vpar_init, self.VELOCITY, time=self.time
            )
        )

    def test_saw_range_single_precision(self):
        self.field.test_saw_range_single_precision()

    def test_timestep(self):
        is_small = self.field.test_timestep(
            self.stz, self.vpar_init, self.VELOCITY, self.time, self.field.psi0, 1e-8
        )
        self.assertTrue(is_small)

    def test_perturbed_tracer(self):
        # the magnetic moments given are the ones the kernel uses
        res = self.n_metagrid_pts
        stz = self.stz[:200]
        vpar = self.vpar_init[:200]
        self.saw.B0.set_points(stz)
        mus = (self.VELOCITY**2 - vpar**2) / (2 * self.saw.B0.modB()[:, 0])
        cfield = CatapultPerturbedBoozerField(self.saw, res, res, res)
        res_tys, _ = trace_particles_boozer_perturbed_gpu(
            cfield, stz, vpar, mus, tmax=1e-6, mass=MASS, charge=CHARGE, tol=1e-8
        )
        # a conserved mu: the energy at the end is the energy at the start
        self.saw.B0.set_points(stz)
        final = np.array([traj[-1] for traj in res_tys])
        self.saw.B0.set_points(np.ascontiguousarray(final[:, 1:4]))
        v2 = final[:, 4] ** 2 + 2 * mus * self.saw.B0.modB()[:, 0]
        np.testing.assert_allclose(np.sqrt(v2) / self.VELOCITY, 1.0, atol=2e-2)

        # and in single precision, held to the orbits' own sensitivity
        inside = stz[:, 0] < 1.0
        vpar_in = vpar[inside]
        mus_in = mus[inside]

        def run(precision, tol):
            cfield = CatapultPerturbedBoozerField(
                self.saw, res, res, res, precision=precision
            )
            res_tys, _ = trace_particles_boozer_perturbed_gpu(
                cfield,
                stz[inside],
                vpar_in,
                mus_in,
                tmax=1e-6,
                mass=MASS,
                charge=CHARGE,
                tol=tol,
            )
            return final_states(res_tys)

        check_single_precision(self, run, 1e-6, [1, 2, 4])


@unittest.skipUnless(HAS_CUDA, "CUDA support not available")
class TestGPUTracingBoozerNoKSAW(unittest.TestCase):
    def setUp(self):
        self.n_metagrid_pts = 15
        self.filename = "examples/inputs/boozmn_ariescs_low_res.nc"
        self.vacuum = False
        self.bri, self.field, self.nfp = get_field(
            self.filename, self.n_metagrid_pts, self.vacuum
        )
        self.stz = sample_test_points(n_test_pts)

        self.VELOCITY = np.sqrt(2 * ENERGY / MASS)
        self.vpar_init = np.random.uniform(-self.VELOCITY, self.VELOCITY, (n_test_pts,))

        self.time = np.random.uniform(low=0, high=1e-3, size=(n_test_pts,))
        self.tol = 1e-8

        ### set up SAW
        saw_filename = "./examples/tracing_with_AE/ae.npy"
        self.saw = ShearAlfvenWavesSuperposition.from_ae3d(
            eigenvector=AE3DEigenvector.load_from_numpy(
                filename=saw_filename,
            ),
            B0=self.field,
            max_dB_normal_by_B0=5e-3,
            minor_radius_meters=1.7,
        )

        self.field = CATAPULTField(
            self.saw,
            ns=self.n_metagrid_pts,
            ntheta=self.n_metagrid_pts,
            nzeta=self.n_metagrid_pts,
            nfp=self.nfp,
            saw_filename="./examples/tracing_with_AE/ae.npy",
        )

    def test_interpolant(self):
        is_small = self.field.test_interpolant(self.stz, 1e-8)
        self.assertTrue(is_small)

    def test_derivatives(self):
        is_small = self.field.test_derivatives(
            self.stz, self.vpar_init, self.VELOCITY, 1e-8, self.time
        )
        self.assertTrue(is_small)

    def test_precision(self):
        self.assertTrue(
            self.field.test_precision(
                self.stz, self.vpar_init, self.VELOCITY, time=self.time
            )
        )

    def test_saw_range_single_precision(self):
        self.field.test_saw_range_single_precision()

    def test_timestep(self):
        is_small = self.field.test_timestep(
            self.stz, self.vpar_init, self.VELOCITY, self.time, self.field.psi0, 1e-8
        )
        self.assertTrue(is_small)

    def test_single_precision_tracing(self):
        # the no-K perturbed kernel, reached through a genuine "nok" equilibrium
        res = self.n_metagrid_pts
        bri = BoozerRadialInterpolant(self.filename, 3, no_K=True)
        equilibrium = InterpolatedBoozerField(
            bri, 3, ns_interp=res, ntheta_interp=res, nzeta_interp=res
        )
        self.assertEqual(equilibrium.field_type, "nok")
        saw = ShearAlfvenWavesSuperposition.from_ae3d(
            eigenvector=AE3DEigenvector.load_from_numpy(
                filename="./examples/tracing_with_AE/ae.npy"
            ),
            B0=equilibrium,
            max_dB_normal_by_B0=5e-3,
            minor_radius_meters=1.7,
        )
        inside = self.stz[:, 0] < 1.0
        stz = self.stz[inside][:200]
        vpar = self.vpar_init[inside][:200]
        equilibrium.set_points(stz)
        mus = (self.VELOCITY**2 - vpar**2) / (2 * equilibrium.modB()[:, 0])

        def run(precision, tol):
            cfield = CatapultPerturbedBoozerField(
                saw, res, res, res, precision=precision
            )
            self.assertEqual(cfield.field_type, "nok")
            res_tys, _ = trace_particles_boozer_perturbed_gpu(
                cfield, stz, vpar, mus, tmax=1e-6, mass=MASS, charge=CHARGE, tol=tol
            )
            return final_states(res_tys)

        check_single_precision(self, run, 1e-6, [1, 2, 4])


@unittest.skipUnless(HAS_SIMSOPT and HAS_CUDA, "simsopt or CUDA not available")
class TestGPUTracingCartesian(unittest.TestCase):
    def setUp(self):
        degree = 3  # degree of interpolant
        self.n_metagrid_pts = 16  # resolution of interpolant
        order = 12  # order of coil curves

        filename = "examples/inputs/coils.curves_22_7_21"
        wout_filename = "examples/inputs/wout_aten_rescaled.nc"

        surf = SurfaceRZFourier.from_wout(wout_filename)
        coils = load_coils_from_makegrid_file(filename, order, ppp=20, group_names=None)

        curves = []
        currents = []
        for _i, coil in enumerate(coils):
            curves.append(coil.curve)
            currents.append(coil.current)

        # coils.curves_22_7_21 holds the stellarator-symmetric half of a full-torus
        # 40-coil set, so only stellsym is applied here.
        coils_full = coils_via_symmetries(curves, currents, 1, True)
        bs = BiotSavart(coils_full)

        sc_particle = SurfaceClassifier(surf, h=0.1, p=2)
        rs = np.linalg.norm(surf.gamma()[:, :, 0:2], axis=2)
        zs = surf.gamma()[:, :, 2]

        self.range0 = (np.min(rs), np.max(rs), self.n_metagrid_pts)
        self.range1 = (0, 2 * np.pi / surf.nfp, self.n_metagrid_pts * 2)
        # exploit stellarator symmetry and only consider positive z values:
        self.range2 = (0, np.max(zs), self.n_metagrid_pts // 2)
        bsh = InterpolatedField(
            bs,
            degree,
            self.range0,
            self.range1,
            self.range2,
            True,
            nfp=surf.nfp,
            stellsym=True,
        )

        ### rejection sample points inside the loss surface
        rphiz = np.empty((n_test_pts, 3))
        for i in range(n_test_pts):
            pt = np.random.uniform(low=0, high=1, size=(1, 3))
            pt[0, 0] = pt[0, 0] * (self.range0[1] - self.range0[0]) + self.range0[0]
            pt[0, 1] *= 2 * np.pi
            pt[0, 2] = (pt[0, 2] - 0.5) * 2 * self.range2[1]

            # particle is outside the surface or too close to the surface
            max_iters = 1000
            for _ in range(max_iters):
                if sc_particle.evaluate_rphiz(pt) > 0.2:
                    break
                pt = np.random.uniform(low=0, high=1, size=(1, 3))
                pt[0, 0] = pt[0, 0] * (self.range0[1] - self.range0[0]) + self.range0[0]
                pt[0, 1] *= 2 * np.pi
                pt[0, 2] = (pt[0, 2] - 0.5) * 2 * self.range2[1]
            else:
                raise RuntimeError("Could not sample a valid point inside the surface")
            rphiz[i, :] = pt

        self.stz = rphiz
        self.bsh = bsh
        self.sc_particle = sc_particle

        self.field = CATAPULTField(
            bsh,
            ns=self.n_metagrid_pts,
            ntheta=self.n_metagrid_pts * 2,
            nzeta=self.n_metagrid_pts // 2,
            nfp=surf.nfp,
            sc_classifier=sc_particle,
        )

    def test_interpolant(self):
        is_small = self.field.test_interpolant(self.stz, tol=1e-8)
        self.assertTrue(is_small)

    def test_derivatives(self):
        VELOCITY = np.sqrt(2 * ENERGY / MASS)
        vpar_init = np.random.uniform(-VELOCITY, VELOCITY, (n_test_pts,))
        is_small = self.field.test_derivatives(self.stz, vpar_init, VELOCITY, tol=1e-8)
        self.assertTrue(is_small)

    def test_precision(self):
        VELOCITY = np.sqrt(2 * ENERGY / MASS)
        vpar_init = np.random.uniform(-VELOCITY, VELOCITY, (n_test_pts,))
        self.assertTrue(self.field.test_precision(self.stz, vpar_init, VELOCITY))

    def test_single_precision_tracing(self):
        VELOCITY = np.sqrt(2 * ENERGY / MASS)
        rphiz = self.stz[:200]
        xyz = np.column_stack(
            (
                rphiz[:, 0] * np.cos(rphiz[:, 1]),
                rphiz[:, 0] * np.sin(rphiz[:, 1]),
                rphiz[:, 2],
            )
        )
        vpar = np.random.uniform(-VELOCITY, VELOCITY, (len(xyz),))

        def run(precision, tol):
            cfield = CatapultCartesianField(
                self.bsh, self.sc_particle, precision=precision
            )
            res_tys, _ = trace_particles_cartesian_gpu(
                cfield,
                xyz,
                vpar,
                tmax=1e-6,
                mass=MASS,
                charge=CHARGE,
                Ekin=ENERGY,
                tol=tol,
                forget_exact_path=True,
            )
            return final_states(res_tys, boozer=False)

        check_single_precision(self, run, 1e-6, [1, 2, 3, 4])


@unittest.skipUnless(HAS_CUDA, "CUDA support not available")
class TestDeviceInterpolantTable(unittest.TestCase):
    """A persistent device table traces exactly like a per-call upload."""

    @classmethod
    def setUpClass(cls):
        aten = "examples/inputs/boozmn_aten_rescaled_low_res.nc"
        ae = AE3DEigenvector.load_from_numpy(
            filename="./examples/tracing_with_AE/ae.npy"
        )
        vac_bri, vac, _ = get_field(aten, 15, True)
        beta_bri, beta, _ = get_field(aten, 15, False)
        nok_bri = BoozerRadialInterpolant(
            "examples/inputs/boozmn_ariescs_low_res.nc", 3, no_K=True
        )
        nok = InterpolatedBoozerField(
            nok_bri, 3, ns_interp=15, ntheta_interp=15, nzeta_interp=15
        )
        # the interpolated fields need their radial interpolants alive
        cls.keep = (vac_bri, beta_bri, nok_bri)

        def saw(B0, precision="double"):
            waves = ShearAlfvenWavesSuperposition.from_ae3d(
                eigenvector=ae, B0=B0, max_dB_normal_by_B0=5e-3, minor_radius_meters=1.7
            )
            return CatapultPerturbedBoozerField(waves, 4, 4, 4, precision=precision)

        cls.fields = {
            "vacuum": CatapultBoozerField(vac, 4, 4, 4),
            "vacuum f32": CatapultBoozerField(vac, 4, 4, 4, precision="single"),
            "finite beta": CatapultBoozerField(beta, 4, 4, 4),
            "finite beta f32": CatapultBoozerField(beta, 4, 4, 4, precision="single"),
            "saw vacuum": saw(vac),
            "saw vacuum f32": saw(vac, "single"),
            "saw nok": saw(nok),
            "saw nok f32": saw(nok, "single"),
        }

    @staticmethod
    def upload(cf, quad_pts=None):
        cls = firm3dpp.DeviceInterpolantTable
        if cf.dtype == np.float32:
            cls = firm3dpp.DeviceInterpolantTableF32
        quad_pts = cf.quad_info if quad_pts is None else quad_pts
        return cls(quad_pts, cf.srange, cf.trange, cf.zrange)

    @staticmethod
    def launch(cf, n=32, **overrides):
        """Traces n particles through cf's table with the firm3dpp entry point."""
        rng = np.random.default_rng(0)
        stz = np.column_stack(
            (rng.uniform(0.2, 0.8, n), rng.uniform(0, 2 * np.pi, (2, n)).T)
        )
        vtotal = np.sqrt(2 * ENERGY / MASS)
        kw = {
            "quad_pts": cf.quad_info,
            "srange": cf.srange,
            "trange": cf.trange,
            "zrange": cf.zrange,
            "stz_init": pseudo_cartesian(stz).astype(cf.dtype),
            "m": MASS,
            "q": CHARGE,
            "vtotal": vtotal,
            "vtang": rng.uniform(-vtotal, vtotal, n).astype(cf.dtype),
            "tmax": np.full(n, 1e-7),
            "tol": 1e-8,
            "dt_in": -np.ones(n, cf.dtype),
            "mu_in": -np.ones(n, cf.dtype),
            "psi0": cf.psi0,
            "nparticles": n,
        }
        if isinstance(cf, CatapultPerturbedBoozerField):
            for name in ("omega", "srange", "m", "n", "phihats", "nharmonics"):
                kw["saw_" + name] = getattr(cf, "saw_" + name)
            fn = firm3dpp.boozer_saw_gpu_tracing
            if not cf.vacuum:
                fn = firm3dpp.boozer_saw_nok_gpu_tracing
        else:
            kw["vacuum"] = cf.vacuum
            fn = firm3dpp.boozer_gpu_tracing
        kw.update(overrides)
        return fn(**kw)

    def test_table_launches_match_legacy_bit_for_bit(self):
        for name, cf in self.fields.items():
            with self.subTest(name):
                legacy = np.asarray(self.launch(cf))
                self.assertEqual(legacy.shape, (32 * 7,))
                self.assertTrue(np.all(np.isfinite(legacy)))
                table = self.upload(cf)
                self.assertEqual(table.ncols(), cf.quad_info.shape[1])
                self.assertEqual(table.count(), 64 * 4**3)
                self.assertEqual(table.nbytes(), cf.quad_info.nbytes)
                self.assertEqual(table.dtype(), np.dtype(cf.dtype).name)
                self.assertTrue(table.is_valid())
                # one upload serves every launch
                for _ in range(3):
                    out = self.launch(cf, quad_pts=table)
                    np.testing.assert_array_equal(np.asarray(out), legacy)
                table.release()

    def test_empty_batch_needs_no_particles(self):
        cf = self.fields["vacuum"]
        table = self.upload(cf)
        self.assertEqual(self.launch(cf, n=0, quad_pts=table), [])
        self.assertEqual(self.launch(cf, n=0), [])
        with self.assertRaisesRegex(ValueError, "non-negative"):
            self.launch(cf, n=0, quad_pts=table, nparticles=-1)

    def test_release_is_idempotent_and_fails_closed(self):
        cf = self.fields["saw vacuum"]
        table = self.upload(cf)
        table.release()
        table.release()
        self.assertTrue(table.empty())
        self.assertFalse(table.is_valid())
        self.assertEqual((table.count(), table.ncols(), table.nbytes()), (0, 0, 0))
        with self.assertRaisesRegex(ValueError, "released"):
            self.launch(cf, quad_pts=table)

    def test_launch_rejects_a_table_it_cannot_read(self):
        cf = self.fields["vacuum"]
        table = self.upload(cf)
        # the finite-beta kernel reads 12 columns, the vacuum table holds 6
        with self.assertRaisesRegex(ValueError, "6 columns, but this launch reads 12"):
            self.launch(cf, quad_pts=table, vacuum=False)
        start, end, npoints = cf.srange
        for srange in [(start, 0.5 * end, npoints), (start, end, npoints + 3)]:
            with self.assertRaisesRegex(ValueError, "different x1_range"):
                self.launch(cf, quad_pts=table, srange=srange)
        with self.assertRaisesRegex(ValueError, "3\\*n \\+ 1 points"):
            self.launch(cf, quad_pts=table, trange=(0.0, 1.0, 5))
        # a double table cannot serve a single precision launch
        with self.assertRaises(TypeError):
            self.launch(self.fields["vacuum f32"], quad_pts=table)

    def test_constructor_validates_the_table(self):
        cf = self.fields["vacuum"]
        quad = cf.quad_info
        bad_tables = {
            "C-contiguous": np.asfortranarray(quad),
            "non-empty": np.empty((0, 6, 64)),
            "whole number": quad[:-1],
        }
        for message, bad in bad_tables.items():
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                self.upload(cf, bad)
        with self.assertRaises(TypeError):
            self.upload(cf, quad.astype(np.float32))
        with self.assertRaisesRegex(ValueError, "x1_range must end after it starts"):
            firm3dpp.DeviceInterpolantTable(quad, (1.0, 0.0, 13), cf.trange, cf.zrange)

    @staticmethod
    def cell_table(ncols, cols, dtype=np.float64):
        """A table whose column c is constant within each cell: {c: per-cell}."""
        table = np.zeros((max(np.size(v) for v in cols.values()), ncols, 64), dtype)
        for col, values in cols.items():
            table[:, col, :] = np.reshape(values, (-1, 1))
        return table

    def launch_one(self, cf, table, xyz, **kw):
        """Traces one particle from pseudo-Cartesian xyz through a cell table."""
        dtype = table.dtype
        kw = {
            "quad_pts": table,
            "srange": np.array([0.0, 1.0, 4.0]),
            "trange": np.array([0.0, np.pi, 4.0]),
            "zrange": np.array([0.0, 2 * np.pi, 4.0]),
            "stz_init": np.array(xyz, dtype),
            "vtang": np.zeros(1, dtype),
            "tmax": np.zeros(1),
            "dt_in": np.full(1, 1e-8, dtype),
            "mu_in": -np.ones(1, dtype),
            **kw,
        }
        return np.asarray(self.launch(cf, n=1, **kw))

    def test_unaligned_nonfinite_f32_wrap_and_single_sample_saw(self):
        vtotal = np.sqrt(2 * ENERGY / MASS)
        # a 1-byte-offset C-contiguous host table uploads and traces unchanged
        cf = self.fields["vacuum"]
        raw = np.zeros(cf.quad_info.nbytes + 1, np.uint8)
        unaligned = raw[1:].view(np.float64).reshape(cf.quad_info.shape)
        unaligned[...] = cf.quad_info
        expected = np.asarray(self.launch(cf))
        for quad_pts in (unaligned, self.upload(cf, unaligned)):
            np.testing.assert_array_equal(self.launch(cf, quad_pts=quad_pts), expected)

        # Boozer grid mapping uses hypotf in float32: |x| = 0.5f exactly lands
        # in the second radial cell (|B| = 4), not at 0.49999997f in the first
        f32 = self.fields["vacuum f32"]
        table = self.cell_table(6, {0: [1.0, 4.0], 4: 1.0, 5: 0.5}, np.float32)
        srange = np.array([0.0, 1.0, 7.0])
        out = self.launch_one(f32, table, [0.20705836, 0.45511189, 0], srange=srange)
        np.testing.assert_allclose(out[6], vtotal**2 / 8, rtol=1e-5)

        # a subnormal float32 zeta period overflows the float inverse cell
        # size to inf; the mapping falls back to the exact ratio -> cell 0
        zrange = np.array([0.0, 3.219859401041283e-39, 7.0])
        xyz = [0.25, 0.0, 2.620655628057251e-32]
        out = self.launch_one(f32, table, xyz, zrange=zrange)
        np.testing.assert_allclose(out[6], vtotal**2 / 2, rtol=1e-5)

        # a single-sample SAW profile is a radially constant harmonic
        saw = self.fields["saw vacuum"]
        table = self.cell_table(10, {0: 1.0, 4: 1.0, 8: 0.5})
        out = self.launch_one(
            saw,
            table,
            [0.25, 0.0, 0.0],
            saw_omega=1e5,
            saw_srange=np.array([0.0, 1.0, 1.0]),
            saw_m=np.ones(1, np.int32),
            saw_n=np.ones(1, np.int32),
            saw_phihats=np.array([1e3]),
            saw_nharmonics=1,
            vtang=np.array([0.2 * vtotal]),
            tmax=np.array([1e-7]),
        )
        self.assertTrue(np.all(np.isfinite(out)))
        self.assertGreater(out[0], 0.0)
        self.assertNotEqual(out[1], 0.25)

    def test_legacy_validation_and_constant_state_isolation(self):
        cf = self.fields["vacuum"]
        # short per-particle buffers are rejected on the legacy path
        with self.assertRaisesRegex(ValueError, "dt_in"):
            self.launch(cf, n=2, dt_in=-np.ones(1))

        # SAW: too few, broadcast, fractional or zero radial samples
        saw = self.fields["saw vacuum"]
        bad = [
            ((0.0, 1.0, 4.0), np.ones(2)),
            ((0.0, 1.0, 4.0), np.broadcast_to(np.ones(1), (1, 4))),
            ((0.0, 1.0, 2.5), np.ones(3)),
            ((0.0, 1.0, 0.0), np.ones(1)),
        ]
        for saw_srange, phihats in bad:
            with self.subTest(saw_srange=saw_srange), self.assertRaises(ValueError):
                self.launch(
                    saw,
                    saw_srange=np.array(saw_srange),
                    saw_m=np.ones(1, np.int32),
                    saw_n=np.ones(1, np.int32),
                    saw_phihats=phihats,
                    saw_nharmonics=1,
                )

        # test_timestep_cartesian must not leak rescale_abstol_var_d = false
        before = np.asarray(self.launch(cf))
        firm3dpp.test_timestep_cartesian(
            self.cell_table(7, {2: 1.0, 3: 1.0}),
            np.array([0.5, 1.5, 4.0]),
            np.array([0.0, 2.0 * np.pi, 4.0]),
            np.array([-1.0, 1.0, 4.0]),
            np.array([1.0, 0.0, 0.0]),
            MASS,
            CHARGE,
            np.sqrt(2 * ENERGY / MASS),
            np.array([0.1 * np.sqrt(2 * ENERGY / MASS)]),
            1e-8,
            1,
        )
        np.testing.assert_array_equal(self.launch(cf), before)

    def test_large_batch_tmax_zero_drain_exceeds_persistent_wave(self):
        # far more particles than one persistent wave of warps holds: every
        # row must still be drained, each holding its unchanged initial state
        n = 50000
        cf = self.fields["vacuum"]
        rng = np.random.default_rng(1)
        stz = np.column_stack((rng.uniform(0.1, 0.5, n), np.zeros((n, 2))))
        vtang = rng.uniform(-1e5, 1e5, n)
        out = np.asarray(
            self.launch(cf, n=n, stz_init=stz, vtang=vtang, tmax=np.zeros(n))
        ).reshape(n, 7)
        np.testing.assert_array_equal(out[:, 0], 0.0)
        np.testing.assert_array_equal(out[:, 1:4], stz)
        np.testing.assert_array_equal(out[:, 4], vtang)
        self.assertTrue(np.all(np.isfinite(out)))

    # The 1D flux-function shortcut. Columns 4..9 of a Boozer table hold G,
    # dGds, I, dIds, iota and diotads (vacuum: G, iota in 4, 5); the kernel
    # reads them from the radial profile once G and iota are 1D, falling back
    # to 3D per particle for any particle that extrapolates (L1(w) > 1.7).
    VTOTAL = float(np.sqrt(2 * ENERGY / MASS))
    STZ_INNER = np.array(
        [[0.25, 0.2, 0.1], [0.35, 0.7, 0.3], [0.45, 1.4, 0.5], [0.55, 2.2, 0.4]]
        + [[0.30, 0.9, 0.2], [0.40, 1.8, 0.6], [0.50, 2.6, 0.15], [0.60, 0.4, 0.35]]
    )
    VPAR_INNER = np.linspace(-0.6, 0.6, 8) * VTOTAL

    @staticmethod
    def flux_masks(cf):
        """(every 1D flux column, the columns the 1D kernel requires) of cf."""
        ncols = cf.quad_info.shape[1]
        if ncols == 6:
            return 0x30, 0x30
        return (0x1F0 if ncols == 12 else 0x3F0), (1 << 4) | (1 << 8)

    def trace_at(self, cf, quad_pts, stz, vpar, **kw):
        """Final (t, x, y, zeta, vpar, ...) rows of particles started at stz."""
        n = len(stz)
        kw = {
            "quad_pts": quad_pts,
            "stz_init": pseudo_cartesian(stz).astype(cf.dtype),
            "vtang": np.asarray(vpar, cf.dtype),
            "tmax": np.full(n, 1e-8),
            "tol": 1e-6 if cf.dtype == np.float32 else 1e-8,
            **kw,
        }
        return np.asarray(self.launch(cf, n=n, **kw)).reshape(n, 7)

    def derivs(self, cf, quad_pts, stz, vpar):
        """The guiding-center RHS at stz through the derivative test kernel."""
        n = len(stz)
        kw = {
            "quad_pts": quad_pts,
            "srange": cf.srange,
            "trange": cf.trange,
            "zrange": cf.zrange,
            "loc": np.ascontiguousarray(stz, cf.dtype),
            "vpar": np.asarray(vpar, cf.dtype),
            "v_total": self.VTOTAL,
            "m": MASS,
            "q": CHARGE,
            "psi0": cf.psi0,
            "n_points": n,
        }
        if isinstance(cf, CatapultPerturbedBoozerField):
            for name in ("omega", "srange", "m", "n", "phihats", "nharmonics"):
                kw["saw_" + name] = getattr(cf, "saw_" + name)
            kw["time"] = np.full(n, 2.5e-7, cf.dtype)
            fn = firm3dpp.test_derivatives_saw
            if not cf.vacuum:
                fn = firm3dpp.test_derivatives_saw_nok
        else:
            kw["vacuum"] = cf.vacuum
            fn = firm3dpp.test_derivatives_boozer
        return np.asarray(fn(**kw)).reshape(n, 4)

    def assert_1d_matches_3d(self, cf, *, check_trace=True):
        """Tracing and the RHS agree between the 1D shortcut and forced 3D."""
        raw = cf.quad_info.copy()
        # G in the last knot of the last cell (s near 1, never reached from
        # s <= 0.6) breaks the angular constancy: bit 4 clears and the launch
        # takes the 3D kernel without changing any value the particles read
        forced_3d = raw.copy()
        forced_3d[-1, 4, -1] += 1e-2
        flux, required = self.flux_masks(cf)
        self.assertEqual(self.upload(cf, raw).flux_1d_mask() & flux, flux)
        self.assertEqual(self.upload(cf, forced_3d).flux_1d_mask() & (1 << 4), 0)
        self.assertEqual(flux & required, required)
        rtol = 1e-4 if cf.dtype == np.float32 else 1e-11
        stz, vpar = self.STZ_INNER, self.VPAR_INNER
        if check_trace:
            dt = np.full(len(stz), 1e-8, cf.dtype)
            res_1d, res_3d = (
                self.trace_at(cf, self.upload(cf, q), stz, vpar, dt_in=dt)
                for q in (raw, forced_3d)
            )
            np.testing.assert_allclose(
                res_1d[:, :5], res_3d[:, :5], rtol=rtol, atol=rtol
            )
        np.testing.assert_allclose(
            self.derivs(cf, raw, stz, vpar),
            self.derivs(cf, forced_3d, stz, vpar),
            rtol=rtol,
            atol=rtol,
        )

    def test_flux_1d_shortcut_activates_on_real_equilibria_and_saw(self):
        aten = "examples/inputs/boozmn_aten_rescaled_low_res.nc"
        tests = "tests/test_files/boozmn_"
        cases = [
            (aten, True, True),
            (tests + "n3are_R7.75B5.7.nc", False, True),
            # 1m/1T LP2021 QA is smaller than a 3.5 MeV alpha gyroradius, so
            # trace orbits reach outer cells; check mask + RHS derivs.
            (tests + "LandremanPaul2021_QA_lowres.nc", False, False),
        ]
        for fname, vacuum, check_trace in cases:
            bri, field, _ = get_field(fname, 15, vacuum)
            for precision in ("single", "double"):
                with self.subTest(fname, precision=precision):
                    cf = CatapultBoozerField(field, 4, 4, 4, precision=precision)
                    flux = self.flux_masks(cf)[0]
                    self.assertEqual(cf.gpu_table().flux_1d_mask() & flux, flux)
                    self.assert_1d_matches_3d(cf, check_trace=check_trace)

        # Asymmetric equilibria must still fail closed on CatapultBoozerField.
        _bri_asym, field_asym, _ = get_field(
            tests + "LandremanSenguptaPlunk_section5p3.nc", 4, False
        )
        with self.assertRaises(NotImplementedError):
            CatapultBoozerField(field_asym, 4, 4, 4, precision="double")

        # every SAW column 4..9 is 1D; strong (> 10 kV) waves trace cleanly
        stz, vpar = self.STZ_INNER, self.VPAR_INNER
        for name in ("saw vacuum", "saw vacuum f32", "saw nok", "saw nok f32"):
            with self.subTest(name):
                cf = self.fields[name]
                self.assertEqual(cf.gpu_table().flux_1d_mask() & 0x3F0, 0x3F0)
                self.assertGreater(float(np.max(np.abs(cf.saw_phihats))), 1e4)
                res_tys, _ = trace_particles_boozer_perturbed_gpu(
                    cf,
                    stz,
                    vpar,
                    np.full(len(stz), 1e12),
                    tmax=1e-6,
                    mass=MASS,
                    charge=CHARGE,
                    Ekin=ENERGY,
                    tol=1e-6 if cf.dtype == np.float32 else 1e-8,
                    forget_exact_path=True,
                )
                final = final_states(res_tys, boozer=True)
                self.assertTrue(np.all(np.isfinite(final)))
                self.assertTrue(np.all(final[:, 0] > 0.0))

        # 10 keV electrons, light and negatively charged, take the 1D path too
        e_mass, e_charge = 9.1093837015e-31, -1.602176634e-19
        e_energy = 10e3 * abs(e_charge)
        e_vpar = np.linspace(-0.5, 0.5, 8) * np.sqrt(2.0 * e_energy / e_mass)
        for name in ("vacuum", "vacuum f32"):
            with self.subTest(name, electrons=True):
                cf = self.fields[name]
                self.assertEqual(cf.gpu_table().flux_1d_mask() & 0x30, 0x30)
                res_tys, _ = trace_particles_boozer_gpu(
                    cf,
                    stz,
                    e_vpar,
                    tmax=1e-7,
                    mass=e_mass,
                    charge=e_charge,
                    Ekin=e_energy,
                    tol=1e-6 if cf.dtype == np.float32 else 1e-8,
                    forget_exact_path=True,
                )
                final = final_states(res_tys, boozer=True)
                self.assertTrue(np.all(np.isfinite(final)))
                self.assertTrue(np.all(final[:, 0] > 0.0))

    def test_flux_1d_vs_3d_parity_across_all_boozer_and_saw_rhs(self):
        for name, cf in self.fields.items():
            with self.subTest(name):
                self.assert_1d_matches_3d(cf)

        # G scaled in every angular cell but (j, k) = (0, 0) is no flux
        # function: bit 4 clears while iota keeps bit 5, and particles leaving
        # their starting cell (0, 0) see the scaled G through the 3D kernel
        cf = self.fields["vacuum"]
        raw = cf.quad_info.copy()
        non_1d = raw.copy()
        n_x = [int((r[2] - 1) // 3) for r in (cf.srange, cf.trange, cf.zrange)]
        grid = non_1d.reshape(*n_x, raw.shape[1], 64)
        grid[:, 1:, :, 4, :] *= 1.5
        grid[:, :, 1:, 4, :] *= 1.5
        stz = np.column_stack(([0.3, 0.4, 0.5, 0.6], np.full((4, 2), 0.05)))
        kw = {"tmax": np.full(4, 1e-5), "dt_in": np.full(4, 1e-8)}
        kw["mu_in"] = np.full(4, 1e12)
        tables = [self.upload(cf, q) for q in (raw, non_1d)]
        self.assertEqual(tables[0].flux_1d_mask() & 0x30, 0x30)
        self.assertEqual(tables[1].flux_1d_mask() & 0x30, 0x20)
        res_1d, res_3d = (
            self.trace_at(cf, t, stz, np.full(4, 0.5 * self.VTOTAL), **kw)
            for t in tables
        )
        self.assertGreater(np.max(np.abs(res_3d[:, 1:4] - res_1d[:, 1:4])), 1e-2)

    def test_flux_1d_fallback_is_per_particle_across_mixed_warps(self):
        """In-box particles keep their exact 1D bits next to extrapolating ones."""
        stz = np.array(
            [
                [0.62, 0.85, 0.11],  # in-box particle under test
                [1.07, 0.55, 0.17],  # extrapolates: L1(w) > 1.7
                [1.00, 1.45, 0.23],  # boundary crossing / immediately lost
                [1.09, 2.20, 0.31],  # another extrapolating warp-mate
                [0.48, 0.30, 0.07],
                [0.73, 1.10, 0.27],
                [0.35, 2.60, 0.13],
                [0.91, 0.70, 0.19],
            ]
        )
        vpar = np.array([0.31, -0.52, 0.18, 0.67, -0.24, 0.45, -0.73, 0.09])
        vpar *= self.VTOTAL
        for name, cf in self.fields.items():
            with self.subTest(name):
                raw = cf.quad_info.copy()
                required = self.flux_masks(cf)[1]
                self.assertEqual(cf.gpu_table().flux_1d_mask() & required, required)
                # every 1D candidate perturbed in corner cell 0, which no
                # particle reads: the launch falls back to the full 3D kernel
                forced_3d = raw.copy()
                forced_3d[0, 4 : min(10, raw.shape[1]), 0] += 1.0
                self.assertEqual(self.upload(cf, forced_3d).flux_1d_mask(), 0)

                mixed = self.derivs(cf, raw, stz, vpar)
                # a mixed warp changes no bit of the in-box particle, and the
                # extrapolating one keeps exact 3D parity next to 1D warp-mates
                for i, quad_pts in ((0, raw), (1, raw), (1, forced_3d)):
                    alone = self.derivs(cf, quad_pts, stz[i : i + 1], vpar[i : i + 1])
                    np.testing.assert_array_equal(mixed[i], alone[0])

                kw = {"dt_in": -np.ones(8, cf.dtype)}
                t_mixed = self.trace_at(cf, raw, stz, vpar, **kw)
                t_alone = self.trace_at(
                    cf, raw, stz[:1], vpar[:1], dt_in=kw["dt_in"][:1]
                )
                np.testing.assert_array_equal(t_mixed[0], t_alone[0])


if __name__ == "__main__":
    print("Running GPU tracing tests...")
    unittest.main()
