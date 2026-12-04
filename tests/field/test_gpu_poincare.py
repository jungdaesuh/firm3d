"""GPU Poincare crossing detection: CPU parity and validation.

The GPU kernels record phase-plane, v_parallel-plane and radial-bound crossings
from the DP5 dense output of each accepted step.  These tests compare the
recorded events against the CPU tracers (which use the same dense output on a
different coordinate system), and cover stopping, buffer capacity and the
fail-closed validation paths.
"""

import functools
import unittest

import numpy as np

import firm3d
import firm3dpp
from firm3d.catapult.field import (
    CatapultBoozerField,
    CatapultPerturbedBoozerField,
)
from firm3d.catapult.tracing import _to_boozer
from firm3d.field import boozermagneticfield as bmf
from firm3d.field.collisions import (
    ThermalBackground,
    trace_particles_boozer_perturbed_with_collisions,
    trace_particles_boozer_with_collisions,
)
from firm3d.field.tracing import (
    trace_particles_boozer,
    trace_particles_boozer_perturbed,
)
from firm3d.util import constants as const

HAS_CUDA = hasattr(firm3dpp, "boozer_poincare_gpu_tracing")
FILE = "examples/inputs/boozmn_aten_rescaled_low_res.nc"
AE = "./examples/tracing_with_AE/ae.npy"
RES = 15
TMAX = 4e-5
V0 = np.sqrt(2 * const.FUSION_ALPHA_PARTICLE_ENERGY / const.ALPHA_PARTICLE_MASS)
MASS = const.ALPHA_PARTICLE_MASS
CHARGE = const.ALPHA_PARTICLE_CHARGE
ZERO = ThermalBackground(
    lambda s: 0.0, lambda s: 1e3, 2 * const.PROTON_MASS, const.ELEMENTARY_CHARGE
)
DENSE = ThermalBackground(
    lambda s: 1e22, lambda s: 10e3, const.ELECTRON_MASS, -const.ELEMENTARY_CHARGE
)
STZ = np.array([[0.3, 0.2, 0.0], [0.5, 2.5, 0.0], [0.4, -2.8, 0.0]])
VPAR = np.array([0.6 * V0, -0.6 * V0, 0.3 * V0])


def pseudo_cartesian(stz):
    """(s, theta, zeta) -> the (x1, x2, zeta) the GPU kernel integrates."""
    x = np.array(stz, dtype=np.float64)
    x[:, 0] = stz[:, 0] * np.cos(stz[:, 1])
    x[:, 1] = stz[:, 0] * np.sin(stz[:, 1])
    return x


@functools.cache
def equilibrium(kind):
    vac = kind == "vac"
    bri = bmf.BoozerRadialInterpolant(FILE, 3, enforce_vacuum=vac, no_K=not vac)
    eq = bmf.InterpolatedBoozerField(
        bri, 3, ns_interp=RES, ntheta_interp=RES, nzeta_interp=RES
    )
    return eq, CatapultBoozerField(eq, RES, RES, RES)


@functools.cache
def saw_field(amp):
    eq, _ = equilibrium("vac")
    saw = bmf.ShearAlfvenWavesSuperposition.from_ae3d(
        bmf.AE3DEigenvector.load_from_numpy(filename=AE), eq, amp, 1.7
    )
    return saw, CatapultPerturbedBoozerField(saw, RES, RES, RES)


@functools.cache
def saw_nok_field(amp):
    eq, _ = equilibrium("nok")
    saw = bmf.ShearAlfvenWavesSuperposition.from_ae3d(
        bmf.AE3DEigenvector.load_from_numpy(filename=AE), eq, amp, 1.7
    )
    return saw, CatapultPerturbedBoozerField(saw, RES, RES, RES)


def moments(saw, stz, vpar):
    saw.B0.set_points(stz)
    B = np.abs(np.asarray(saw.B0.modB(), dtype=np.float64).reshape(-1))
    mus = (V0**2 - vpar**2) / (2 * B)
    return mus


def planes(phases=(0.0,), n_zetas=(1.0,), m_thetas=(0.0,), omegas=(0.0,), vpars=()):
    return {
        "phases": list(phases),
        "n_zetas": list(n_zetas),
        "m_thetas": list(m_thetas),
        "omegas": list(omegas),
        "vpars": list(vpars),
    }


def wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def capacity(cpu, minimum=16):
    """Enough hit slots for the CPU count, so parity is never truncated."""
    return max(minimum, max((len(h) for h in cpu), default=0) + 2)


def in_range(hits, tmax=TMAX):
    """Drop CPU hits from a step that overshot tmax; the GPU clamps to it."""
    kept = []
    for h in hits:
        if h.size:
            h = h[h[:, 0] <= tmax * (1.0 + 1e-12)]
        kept.append(h)
    return kept


def _cpp_backgrounds(backgrounds):
    bgs = ZERO if backgrounds is None else backgrounds
    if isinstance(bgs, ThermalBackground):
        return [bgs._to_cpp()]
    return [b._to_cpp() if isinstance(b, ThermalBackground) else b for b in bgs]


def launch_eq(
    cfield,
    stz,
    vpar,
    plane,
    *,
    collision=False,
    backgrounds=None,
    rng_seed=0,
    max_hits=32,
    s_min=0.0,
    s_max=1.0,
    phases_stop=False,
    vpars_stop=False,
    table=False,
    mu=None,
    tmax=TMAX,
):
    n = len(stz)
    kwargs = dict(
        quad_pts=cfield.gpu_table() if table else cfield.quad_info,
        srange=cfield.srange,
        trange=cfield.trange,
        zrange=cfield.zrange,
        stz_init=pseudo_cartesian(stz),
        m=MASS,
        q=CHARGE,
        vtotal=V0,
        vtang=np.asarray(vpar, dtype=np.float64),
        tmax=np.full(n, tmax),
        tol=1e-9,
        dt_in=-np.ones(n),
        psi0=cfield.psi0,
        nparticles=n,
        max_hits=max_hits,
        s_min=s_min,
        s_max=s_max,
        phases_stop=phases_stop,
        vpars_stop=vpars_stop,
        **plane,
    )
    if collision:
        fn = firm3dpp.boozer_collision_poincare_gpu_tracing
        kwargs["backgrounds"] = _cpp_backgrounds(backgrounds)
        kwargs["rng_seed"] = rng_seed
        kwargs["vacuum"] = cfield.vacuum
    else:
        fn = firm3dpp.boozer_poincare_gpu_tracing
        kwargs["mu_in"] = -np.ones(n) if mu is None else np.asarray(mu, dtype=float)
        kwargs["vacuum"] = cfield.vacuum
    return fn(**kwargs)


def launch_saw(
    saw,
    cfield,
    stz,
    vpar,
    plane,
    *,
    collision=False,
    backgrounds=None,
    rng_seed=0,
    max_hits=32,
    s_min=0.0,
    s_max=1.0,
    phases_stop=False,
    vpars_stop=False,
    table=False,
    tmax=TMAX,
):
    n = len(stz)
    name = ("boozer_saw" if cfield.vacuum else "boozer_saw_nok") + (
        "_collision" if collision else ""
    ) + "_poincare_gpu_tracing"
    fn = getattr(firm3dpp, name)
    kwargs = dict(
        quad_pts=cfield.gpu_table() if table else cfield.quad_info,
        srange=cfield.srange,
        trange=cfield.trange,
        zrange=cfield.zrange,
        saw_omega=cfield.saw_omega,
        saw_srange=cfield.saw_srange,
        saw_m=cfield.saw_m,
        saw_n=cfield.saw_n,
        saw_phihats=cfield.saw_phihats,
        saw_nharmonics=cfield.saw_nharmonics,
        stz_init=pseudo_cartesian(stz),
        m=MASS,
        q=CHARGE,
        vtotal=V0,
        vtang=np.asarray(vpar, dtype=np.float64),
        tmax=np.full(n, tmax),
        tol=1e-9,
        dt_in=-np.ones(n),
        mu_in=moments(saw, stz, vpar),
        psi0=cfield.psi0,
        nparticles=n,
        max_hits=max_hits,
        s_min=s_min,
        s_max=s_max,
        phases_stop=phases_stop,
        vpars_stop=vpars_stop,
        **plane,
    )
    if collision:
        kwargs["backgrounds"] = _cpp_backgrounds(backgrounds)
        kwargs["rng_seed"] = rng_seed
    return fn(**kwargs)


def cpu_eq_hits(
    eq, stz, vpar, plane, *, phases_stop=False, vpars_stop=False, tmax=TMAX
):
    _, hits = trace_particles_boozer(
        eq,
        stz,
        vpar,
        tmax=tmax,
        mass=MASS,
        charge=CHARGE,
        phases=plane["phases"],
        n_zetas=plane["n_zetas"],
        m_thetas=plane["m_thetas"],
        omegas=plane["omegas"],
        vpars=plane["vpars"],
        phases_stop=phases_stop,
        vpars_stop=vpars_stop,
        axis=0,
        ODE_solver="boost",
        forget_exact_path=True,
    )
    return in_range([np.asarray(h, dtype=np.float64) for h in hits], tmax)


def cpu_saw_hits(
    saw, stz, vpar, plane, *, phases_stop=False, vpars_stop=False, tmax=TMAX
):
    _, hits = trace_particles_boozer_perturbed(
        saw,
        stz,
        vpar,
        moments(saw, stz, vpar),
        tmax=tmax,
        mass=MASS,
        charge=CHARGE,
        Ekin=const.FUSION_ALPHA_PARTICLE_ENERGY,
        phases=plane["phases"],
        n_zetas=plane["n_zetas"],
        m_thetas=plane["m_thetas"],
        omegas=plane["omegas"],
        vpars=plane["vpars"],
        phases_stop=phases_stop,
        vpars_stop=vpars_stop,
        axis=0,
        ODE_solver="boost",
        forget_exact_path=True,
    )
    return in_range([np.asarray(h, dtype=np.float64) for h in hits], tmax)


def cpu_collision_hits(eq, stz, vpar, plane, *, tmax=TMAX):
    _, hits = trace_particles_boozer_with_collisions(
        eq,
        stz,
        vpar,
        ZERO,
        tmax=tmax,
        mass=MASS,
        charge=CHARGE,
        phases=plane["phases"],
        n_zetas=plane["n_zetas"],
        m_thetas=plane["m_thetas"],
        omegas=plane["omegas"],
        vpars=plane["vpars"],
        axis=0,
    )
    return in_range([np.asarray(h, dtype=np.float64) for h in hits], tmax)


def cpu_saw_collision_hits(saw, stz, vpar, plane, *, tmax=TMAX):
    _, hits = trace_particles_boozer_perturbed_with_collisions(
        saw,
        stz,
        vpar,
        moments(saw, stz, vpar),
        ZERO,
        tmax=tmax,
        mass=MASS,
        charge=CHARGE,
        phases=plane["phases"],
        n_zetas=plane["n_zetas"],
        m_thetas=plane["m_thetas"],
        omegas=plane["omegas"],
        vpars=plane["vpars"],
        axis=0,
    )
    return in_range([np.asarray(h, dtype=np.float64) for h in hits], tmax)


class HitParity:
    """Shared assertions for GPU hits against CPU hit rows."""

    atol_t = 1e-4 * TMAX
    atol_s = 2e-5
    atol_ang = 2e-4
    atol_v = 2e-3 * V0

    def assert_hits(self, gpu, counts, cpu, *, exact_count=True):
        counts = np.asarray(counts)
        self.assertEqual(len(cpu), len(counts))
        for i, expected in enumerate(cpu):
            got = gpu[i, : int(counts[i])]
            if exact_count:
                self.assertEqual(got.shape[0], expected.shape[0])
            self.assertEqual(got.shape[0], int(counts[i]))
            if expected.size == 0:
                continue
            np.testing.assert_array_equal(got[:, 1], expected[:, 1])
            np.testing.assert_allclose(
                got[:, 0], expected[:, 0], rtol=0, atol=self.atol_t
            )
            np.testing.assert_allclose(
                got[:, 2], expected[:, 2], rtol=0, atol=self.atol_s
            )
            np.testing.assert_allclose(
                wrap(got[:, 3] - expected[:, 3]), 0.0, atol=self.atol_ang
            )
            np.testing.assert_allclose(
                wrap(got[:, 4] - expected[:, 4]), 0.0, atol=self.atol_ang
            )
            np.testing.assert_allclose(
                got[:, 5], expected[:, 5], rtol=0, atol=self.atol_v
            )
            self.assertTrue(np.all(got[:, 0] > 0.0), "spurious t = 0 crossing")


@unittest.skipUnless(HAS_CUDA, "CUDA support not available")
class TestEquilibriumCrossings(unittest.TestCase, HitParity):
    def setUp(self):
        firm3d.set_device("cpu")

    def test_phase_plane_parity_vacuum_and_nok(self):
        plane = planes()
        for kind in ("vac", "nok"):
            with self.subTest(kind=kind):
                eq, cfield = equilibrium(kind)
                cpu = cpu_eq_hits(eq, STZ, VPAR, plane)
                max_hits = capacity(cpu)
                gpu, hits, counts = launch_eq(
                    cfield, STZ, VPAR, plane, max_hits=max_hits
                )
                self.assertEqual(gpu.shape, (len(STZ), 7))
                self.assertEqual(hits.shape, (len(STZ), max_hits, 7))
                self.assertGreater(np.sum(counts), 0)
                self.assert_hits(hits, counts, cpu)

    def test_array_and_device_table_overloads_agree(self):
        _, cfield = equilibrium("vac")
        arrays = launch_eq(cfield, STZ, VPAR, planes())
        tables = launch_eq(cfield, STZ, VPAR, planes(), table=True)
        np.testing.assert_array_equal(arrays[0], tables[0])
        np.testing.assert_array_equal(arrays[1], tables[1])
        np.testing.assert_array_equal(arrays[2], tables[2])

    def test_fractional_phase_plane_across_theta_branch_cut(self):
        # m_theta != 0 and a fractional n_zeta exercise both unwrapped angles;
        # the second/third particles cross theta = +-pi during the trace.
        plane = planes(
            phases=(0.25,), n_zetas=(0.75,), m_thetas=(0.5,), omegas=(0.0,)
        )
        for kind in ("vac", "nok"):
            with self.subTest(kind=kind):
                eq, cfield = equilibrium(kind)
                cpu = cpu_eq_hits(eq, STZ, VPAR, plane)
                _, hits, counts = launch_eq(
                    cfield, STZ, VPAR, plane, max_hits=capacity(cpu)
                )
                self.assertGreater(np.sum(counts), 0)
                self.assert_hits(hits, counts, cpu)
                all_thetas = np.concatenate(
                    [hits[i, : int(counts[i]), 3] for i in range(len(STZ))]
                )
                self.assertTrue(
                    np.any(np.abs(all_thetas) > np.pi),
                    "expected at least one particle to cross theta = +-pi",
                )

    def test_mixed_multi_phase_and_nonzero_vpar(self):
        eq, cfield = equilibrium("nok")
        stz = np.array([[0.3, 0.2, 0.0], [0.5, 0.0, 0.0]])
        vpar = np.array([0.6 * V0, 0.0])
        plane = planes(
            phases=(0.0, np.pi),
            n_zetas=(1.0, 1.0),
            m_thetas=(0.0, 0.0),
            omegas=(0.0, 0.0),
            vpars=(0.0, 0.55 * V0),
        )
        cpu = cpu_eq_hits(eq, stz, vpar, plane)
        _, hits, counts = launch_eq(
            cfield, stz, vpar, plane, max_hits=capacity(cpu)
        )
        self.assert_hits(hits, counts, cpu)
        seen = {
            int(idx)
            for i in range(len(stz))
            for idx in hits[i, : int(counts[i]), 1]
        }
        self.assertTrue({0, 1, 2}.issubset(seen), f"missing expected hit ids: {seen}")

    def test_negative_vpar_and_many_crossings_in_one_step(self):
        eq, cfield = equilibrium("vac")
        # Negative vpar target: verify exact sign-preserving root on GPU & CPU.
        stz = STZ[:1]
        vpar = np.array([-0.6 * V0])
        vtarget = -0.55 * V0
        vp_plane = planes(
            phases=(), n_zetas=(), m_thetas=(), omegas=(), vpars=(vtarget,)
        )
        cpu_vp = cpu_eq_hits(eq, stz, vpar, vp_plane, vpars_stop=True)
        _, gpu_vp, cnt_vp = launch_eq(
            cfield, stz, vpar, vp_plane, vpars_stop=True, max_hits=4
        )
        self.assertEqual(int(cnt_vp[0]), 1)
        self.assertEqual(len(cpu_vp[0]), 1)
        np.testing.assert_allclose(gpu_vp[0, 0, 5], vtarget, rtol=0, atol=1e-3 * V0)
        np.testing.assert_allclose(cpu_vp[0][0, 5], vtarget, rtol=0, atol=1e-3 * V0)

        # 12 crossings inside ONE single accepted step (tmax = 1e-9 < initial
        # dt0 ~ 1.7e-9, so both GPU and CPU complete in one accepted interval).
        dt_one = 1e-9
        omega = 2.0 * np.pi * 12.25 / dt_one
        fast_plane = planes(
            phases=(-np.pi,), n_zetas=(0.0,), m_thetas=(0.0,), omegas=(omega,)
        )
        ep_all, hits_all, cnt_all = launch_eq(
            cfield, stz, np.array([0.6 * V0]), fast_plane, max_hits=16, tmax=dt_one
        )
        self.assertEqual(int(cnt_all[0]), 12)
        np.testing.assert_allclose(ep_all[0, 0], dt_one, rtol=1e-12, atol=0)
        expected_ts = (np.pi + 2.0 * np.pi * np.arange(12)) / omega
        np.testing.assert_allclose(hits_all[0, :12, 0], expected_ts, rtol=1e-12, atol=0)

        ep_one, hits_one, cnt_one = launch_eq(
            cfield, stz, np.array([0.6 * V0]), fast_plane,
            phases_stop=True, max_hits=4, tmax=dt_one,
        )
        self.assertEqual(int(cnt_one[0]), 1)
        np.testing.assert_allclose(hits_one[0, 0, 0], np.pi / omega, rtol=1e-12, atol=0)
        # Convert the native Cartesian pair to the radius used in hit rows.
        ep_one = _to_boozer(ep_one)
        # The terminal state is localized at the first crossing within the step.
        np.testing.assert_allclose(ep_one[0, 0], expected_ts[0], rtol=1e-12, atol=0)
        np.testing.assert_allclose(ep_one[0, 0], hits_one[0, 0, 0], rtol=1e-12, atol=0)
        np.testing.assert_allclose(
            ep_one[0, 1], hits_one[0, 0, 2], rtol=1e-12, atol=1e-12
        )

        # Two distinct planes crossed in one step, listed in reverse time order:
        # plane 1 hits at 0.5*pi/omega before plane 0 at 1.5*pi/omega.
        rev_planes = planes(
            phases=(-1.5 * np.pi, -0.5 * np.pi),
            n_zetas=(0.0, 0.0),
            m_thetas=(0.0, 0.0),
            omegas=(omega, omega),
        )
        cpu_rev = cpu_eq_hits(
            eq, stz, np.array([0.6 * V0]), rev_planes, phases_stop=True, tmax=dt_one
        )
        _, gpu_rev, cnt_rev = launch_eq(
            cfield, stz, np.array([0.6 * V0]), rev_planes,
            phases_stop=True, max_hits=4, tmax=dt_one,
        )
        self.assertEqual(len(cpu_rev[0]), 1)
        self.assertEqual(int(cnt_rev[0]), 1)
        self.assertEqual(cpu_rev[0][0, 1], 1.0)
        self.assertEqual(gpu_rev[0, 0, 1], 1.0)
        np.testing.assert_allclose(
            cpu_rev[0][0, 0], 0.5 * np.pi / omega, rtol=1e-10, atol=0
        )
        np.testing.assert_allclose(
            gpu_rev[0, 0, 0], 0.5 * np.pi / omega, rtol=1e-12, atol=0
        )

    def test_trapped_particle_turning_points(self):
        eq, cfield = equilibrium("nok")
        vpar = np.zeros(1)
        candidates = [
            [0.3, 0.0, 0.0],
            [0.5, 0.0, 0.0],
            [0.7, 0.5, 0.0],
            [0.4, np.pi, 0.0],
            [0.6, np.pi, 0.0],
            [0.2, 1.0, 0.0],
        ]
        chosen = None
        for stz in candidates:
            hits = cpu_eq_hits(eq, np.array([stz]), vpar, planes(vpars=(0.0,)))
            if hits[0].size > 0:
                chosen = np.array([stz])
                break
        self.assertIsNotNone(chosen, "no trapped candidate found in the test field")
        plane = planes(phases=(), n_zetas=(), m_thetas=(), omegas=(), vpars=(0.0,))
        cpu = cpu_eq_hits(eq, chosen, vpar, plane)
        _, hits, counts = launch_eq(
            cfield, chosen, vpar, plane, max_hits=capacity(cpu)
        )
        self.assertGreater(np.sum(counts), 0)
        self.assert_hits(hits, counts, cpu)


@unittest.skipUnless(HAS_CUDA, "CUDA support not available")
class TestSawCrossings(unittest.TestCase, HitParity):
    def setUp(self):
        firm3d.set_device("cpu")

    def _wave_plane(self, saw):
        # Reduce the wave's toroidal mode to +-1: the CPU event finder records
        # at most one phase-plane crossing per step, and a larger mode would
        # ask for several in one quarter-revolution step.
        n_zeta = 1.0 if next(iter(saw)).Phin >= 0 else -1.0
        return planes(
            phases=(0.0,), n_zetas=(n_zeta,), m_thetas=(0.0,),
            omegas=(saw.omega,),
        )

    def test_vacuum_and_nok_amplitudes(self):
        for builder, kind in ((saw_field, "vac"), (saw_nok_field, "nok")):
            for amp in (0.0, 5e-3):
                with self.subTest(kind=kind, amp=amp):
                    saw, cfield = builder(amp)
                    plane = self._wave_plane(saw)
                    cpu = cpu_saw_hits(saw, STZ, VPAR, plane)
                    _, hits, counts = launch_saw(
                        saw, cfield, STZ, VPAR, plane, max_hits=capacity(cpu)
                    )
                    self.assertGreater(np.sum(counts), 0)
                    self.assert_hits(hits, counts, cpu)

    def test_device_table_overload(self):
        saw, cfield = saw_field(5e-3)
        plane = self._wave_plane(saw)
        max_hits = capacity(cpu_saw_hits(saw, STZ, VPAR, plane))
        arrays = launch_saw(saw, cfield, STZ, VPAR, plane, max_hits=max_hits)
        tables = launch_saw(
            saw, cfield, STZ, VPAR, plane, max_hits=max_hits, table=True
        )
        for a, b in zip(arrays, tables):
            np.testing.assert_array_equal(a, b)


@unittest.skipUnless(HAS_CUDA, "CUDA support not available")
class TestCollisionalCrossings(unittest.TestCase, HitParity):
    def setUp(self):
        firm3d.set_device("cpu")

    def test_zero_density_equilibrium_parity(self):
        plane = planes()
        for kind in ("vac", "nok"):
            with self.subTest(kind=kind):
                eq, cfield = equilibrium(kind)
                cpu = cpu_collision_hits(eq, STZ, VPAR, plane)
                _, hits, counts = launch_eq(
                    cfield, STZ, VPAR, plane, collision=True,
                    max_hits=capacity(cpu),
                )
                self.assertGreater(np.sum(counts), 0)
                self.assert_hits(hits, counts, cpu)

    def test_zero_density_saw_parity(self):
        for builder, kind in ((saw_field, "vac"), (saw_nok_field, "nok")):
            with self.subTest(kind=kind):
                saw, cfield = builder(5e-3)
                plane = planes(
                    phases=(0.0,),
                    n_zetas=(1.0 if next(iter(saw)).Phin >= 0 else -1.0,),
                    m_thetas=(0.0,),
                    omegas=(saw.omega,),
                )
                cpu = cpu_saw_collision_hits(saw, STZ, VPAR, plane)
                _, hits, counts = launch_saw(
                    saw, cfield, STZ, VPAR, plane, collision=True,
                    max_hits=capacity(cpu),
                )
                self.assertGreater(np.sum(counts), 0)
                self.assert_hits(hits, counts, cpu)

    def test_nonzero_density_is_deterministic_and_changes_mu(self):
        _, cfield = equilibrium("vac")
        plane = planes()
        first = launch_eq(
            cfield, STZ, VPAR, plane, collision=True, backgrounds=DENSE,
            rng_seed=11, max_hits=64, tmax=TMAX,
        )
        again = launch_eq(
            cfield, STZ, VPAR, plane, collision=True, backgrounds=DENSE,
            rng_seed=11, max_hits=64, tmax=TMAX,
        )
        other = launch_eq(
            cfield, STZ, VPAR, plane, collision=True, backgrounds=DENSE,
            rng_seed=12, max_hits=64, tmax=TMAX,
        )
        for a, b in zip(first, again):
            np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(first[0], other[0]))
        hits, counts = first[1], first[2]
        self.assertTrue(np.all(counts >= 0))
        self.assertTrue(np.all(counts <= 64))
        variable_mu = False
        for i, count in enumerate(counts):
            rows = hits[i, : int(count)]
            self.assertTrue(np.all(np.isfinite(rows)))
            self.assertTrue(np.all(rows[:, 0] > 0.0))
            if count > 1 and np.ptp(rows[:, 6]) > 0.0:
                variable_mu = True
        self.assertTrue(variable_mu, "collisions did not change mu between hits")

    def test_collisional_stop_refreshes_endpoint_speed(self):
        eq, cfield_eq = equilibrium("vac")
        saw, cfield_saw = saw_field(5e-3)
        stz, vpar = STZ[:2], VPAR[:2]
        ep_eq, hits_eq, cnt_eq = launch_eq(
            cfield_eq, stz, vpar, planes(), collision=True,
            backgrounds=ZERO, phases_stop=True, max_hits=4,
        )
        np.testing.assert_array_equal(cnt_eq, np.ones(len(stz), dtype=int))
        self.assertEqual(ep_eq.shape, (len(stz), 8))
        self.assertTrue(np.all(np.isfinite(ep_eq[:, 7])))
        np.testing.assert_allclose(ep_eq[:, 7], V0, rtol=1e-4)
        self.assertTrue(np.all(ep_eq[:, 0] >= hits_eq[:, 0, 0]))

        saw_plane = planes(
            phases=(0.0,),
            n_zetas=(1.0 if next(iter(saw)).Phin >= 0 else -1.0,),
            m_thetas=(0.0,),
            omegas=(saw.omega,),
        )
        ep_saw, hits_saw, cnt_saw = launch_saw(
            saw, cfield_saw, stz, vpar, saw_plane, collision=True,
            backgrounds=ZERO, phases_stop=True, max_hits=4,
        )
        np.testing.assert_array_equal(cnt_saw, np.ones(len(stz), dtype=int))
        self.assertEqual(ep_saw.shape, (len(stz), 8))
        self.assertTrue(np.all(np.isfinite(ep_saw[:, 7])))
        self.assertTrue(np.all(ep_saw[:, 7] > 0.0))
        self.assertTrue(np.all(ep_saw[:, 0] >= hits_saw[:, 0, 0]))


class TestCpuCollisionalCrossings(unittest.TestCase):
    """CPU-only coverage for solve_sde crossings and collisions.py validation."""

    def setUp(self):
        firm3d.set_device("cpu")

    def test_equilibrium_and_saw_crossing_columns_and_plane_stop(self):
        eq, _ = equilibrium("vac")
        saw, _ = saw_field(5e-3)
        stz, vpar = STZ[:2], VPAR[:2]

        # Equilibrium (4-state) with phases_stop=True: res_tys[-1] stops at hit.
        tys_eq, hits_eq = trace_particles_boozer_with_collisions(
            eq, stz, vpar, ZERO, tmax=TMAX, mass=MASS, charge=CHARGE,
            phases=[0.0], n_zetas=[1.0], m_thetas=[0.0], omegas=[0.0],
            phases_stop=True, axis=0,
        )
        for ty, h in zip(tys_eq, hits_eq):
            self.assertEqual(h.shape, (1, 7))
            self.assertEqual(h[0, 1], 0.0)
            np.testing.assert_allclose(h[0, 6], V0, rtol=1e-4)
            np.testing.assert_allclose(ty[-1, 0], h[0, 0], rtol=0, atol=1e-12)
            np.testing.assert_allclose(ty[-1, 1:5], h[0, 2:6], rtol=0, atol=1e-10)

        # SAW (5-state): column 6 must be speed v, not time t.
        n_zeta = 1.0 if next(iter(saw)).Phin >= 0 else -1.0
        mus = moments(saw, stz, vpar)
        tys_saw, hits_saw = trace_particles_boozer_perturbed_with_collisions(
            saw, stz, vpar, mus, ZERO, tmax=TMAX, mass=MASS, charge=CHARGE,
            phases=[0.0], n_zetas=[n_zeta], m_thetas=[0.0], omegas=[saw.omega],
            phases_stop=True, axis=0,
        )
        for ty, h in zip(tys_saw, hits_saw):
            self.assertEqual(h.shape, (1, 7))
            self.assertGreater(h[0, 6], 0.5 * V0)
            np.testing.assert_allclose(ty[-1, 0], h[0, 0], rtol=0, atol=1e-12)
            np.testing.assert_allclose(ty[-1, 5], h[0, 6], rtol=1e-10)

    def test_validation_errors(self):
        eq, _ = equilibrium("vac")
        saw, _ = saw_field(5e-3)
        stz, vpar = STZ[:1], VPAR[:1]
        mus = moments(saw, stz, vpar)
        bad_cases = [
            ("mismatched lengths", {"phases": [0.0, 1.0], "n_zetas": [1.0],
                                    "m_thetas": [0.0], "omegas": [0.0], "axis": 0}),
            ("non-finite phase", {"phases": [np.nan], "n_zetas": [1.0],
                                  "m_thetas": [0.0], "omegas": [0.0], "axis": 0}),
            ("non-finite vpar", {"vpars": [np.inf], "axis": 0}),
            ("nonzero m_theta with axis=2", {"phases": [0.0], "n_zetas": [0.0],
                                             "m_thetas": [1.0], "omegas": [0.0],
                                             "axis": 2}),
        ]
        for label, kw in bad_cases:
            with self.subTest(kind="eq", label=label), self.assertRaises(ValueError):
                trace_particles_boozer_with_collisions(
                    eq, stz, vpar, ZERO, tmax=TMAX, **kw
                )
            with self.subTest(kind="saw", label=label), self.assertRaises(ValueError):
                trace_particles_boozer_perturbed_with_collisions(
                    saw, stz, vpar, mus, ZERO, tmax=TMAX, **kw
                )

    def test_negative_vpar_many_crossings_and_mpi_validation(self):
        eq, _ = equilibrium("vac")
        stz = STZ[:1]
        vtarget = -0.55 * V0
        tys_vp, hits_vp = trace_particles_boozer_with_collisions(
            eq, stz, np.array([-0.6 * V0]), ZERO, tmax=TMAX, mass=MASS, charge=CHARGE,
            vpars=[vtarget], vpars_stop=True, axis=0,
        )
        self.assertEqual(hits_vp[0].shape, (1, 7))
        np.testing.assert_allclose(hits_vp[0][0, 5], vtarget, rtol=0, atol=1e-3 * V0)
        np.testing.assert_allclose(tys_vp[0][-1, 4], vtarget, rtol=0, atol=1e-3 * V0)

        # 12 crossings inside ONE single accepted step (dt_one = 1e-9 < dtau*tnorm).
        dt_one = 1e-9
        omega = 2.0 * np.pi * 12.25 / dt_one
        _, hits_many = trace_particles_boozer_with_collisions(
            eq, stz, np.array([0.6 * V0]), ZERO, tmax=dt_one, mass=MASS, charge=CHARGE,
            phases=[-np.pi], n_zetas=[0.0], m_thetas=[0.0], omegas=[omega], axis=0,
        )
        self.assertEqual(hits_many[0].shape[0], 12)
        expected_ts = (np.pi + 2.0 * np.pi * np.arange(12)) / omega
        np.testing.assert_allclose(hits_many[0][:, 0], expected_ts, rtol=1e-10, atol=0)

        _, hits_first = trace_particles_boozer_with_collisions(
            eq, stz, np.array([0.6 * V0]), ZERO, tmax=dt_one, mass=MASS, charge=CHARGE,
            phases=[-np.pi], n_zetas=[0.0], m_thetas=[0.0], omegas=[omega],
            phases_stop=True, axis=0,
        )
        self.assertEqual(hits_first[0].shape[0], 1)
        np.testing.assert_allclose(
            hits_first[0][0, 0], np.pi / omega, rtol=1e-10, atol=0
        )

        # Simulated MPI communicator: rank 0 fails validation, peer sees the error.
        class _FakeComm:
            size = 2

            def __init__(self):
                self.calls = 0

            def allgather(self, val):
                self.calls += 1
                return [val, (None, None)]

        comm = _FakeComm()
        with self.assertRaises(RuntimeError):
            trace_particles_boozer_with_collisions(
                eq, stz, np.array([0.6 * V0]), ZERO, tmax=1e-6, comm=comm,
                phases=[np.nan], n_zetas=[1.0], m_thetas=[0.0], omegas=[0.0], axis=0,
            )
        self.assertGreaterEqual(comm.calls, 1)

        saw, _ = saw_field(5e-3)
        comm_saw = _FakeComm()
        with self.assertRaises(RuntimeError):
            trace_particles_boozer_perturbed_with_collisions(
                saw, stz, np.array([0.6 * V0]),
                moments(saw, stz, np.array([0.6 * V0])),
                ZERO, tmax=1e-6, comm=comm_saw,
                phases=[np.nan], n_zetas=[1.0], m_thetas=[0.0], omegas=[0.0], axis=0,
            )
        self.assertGreaterEqual(comm_saw.calls, 1)


@unittest.skipUnless(HAS_CUDA, "CUDA support not available")
class TestStoppingAndValidation(unittest.TestCase):
    def setUp(self):
        firm3d.set_device("cpu")

    def test_phases_stop_records_first_crossing(self):
        eq, cfield = equilibrium("vac")
        plane = planes()
        stz, vpar = STZ[:2], VPAR[:2]
        _, hits, counts = launch_eq(
            cfield, stz, vpar, plane, phases_stop=True
        )
        np.testing.assert_array_equal(counts, np.ones(len(stz), dtype=int))
        np.testing.assert_array_equal(hits[:, 0, 1], np.zeros(len(stz)))
        cpu = cpu_eq_hits(eq, stz, vpar, plane, phases_stop=True)
        for i, expected in enumerate(cpu):
            self.assertEqual(expected.shape[0], 1)
            np.testing.assert_allclose(hits[i, 0, 0], expected[0, 0], rtol=0,
                                       atol=1e-4 * TMAX)

    def test_vpars_stop_records_first_turning_point(self):
        eq, cfield = equilibrium("nok")
        vpar = np.zeros(1)
        plane = planes(phases=(), n_zetas=(), m_thetas=(), omegas=(), vpars=(0.0,))
        for stz in ([0.3, 0.0, 0.0], [0.5, 0.0, 0.0], [0.4, np.pi, 0.0]):
            stz = np.array([stz])
            cpu = cpu_eq_hits(eq, stz, vpar, plane, vpars_stop=True)
            if cpu[0].size == 0:
                continue
            _, hits, counts = launch_eq(
                cfield, stz, vpar, plane, vpars_stop=True
            )
            self.assertEqual(int(counts[0]), 1)
            self.assertEqual(int(hits[0, 0, 1]), 0)
            np.testing.assert_allclose(hits[0, 0, 0], cpu[0][0, 0], rtol=0,
                                       atol=1e-4 * TMAX)
            return
        self.fail("no trapped candidate found in the test field")

    def test_max_hits_truncates_and_stops(self):
        _, cfield = equilibrium("vac")
        stz, vpar = STZ[:2], VPAR[:2]
        endpoints, hits, counts = launch_eq(
            cfield, stz, vpar, planes(), max_hits=2, tmax=6e-5
        )
        np.testing.assert_array_equal(counts, np.full(len(stz), 2))
        self.assertTrue(np.all(hits[:, :2, 1].max(axis=1) >= 0.0))
        self.assertTrue(np.all(endpoints[:, 0] < 6e-5))

    def test_radial_stop_hits(self):
        _, cfield = equilibrium("vac")
        s0 = 0.3
        stz = np.array([[s0, 0.2, 0.0]])
        # Bounds the first accepted step already violates: this exercises the
        # stop-hit semantics without depending on the radial drift rate.
        for s_min, s_max, expected_idx in (
            (0.0, s0 - 0.05, -1.0),
            (s0 + 0.05, 0.0, -2.0),
        ):
            with self.subTest(expected_idx=expected_idx):
                plane = planes(phases=(), n_zetas=(), m_thetas=(), omegas=())
                _, hits, counts = launch_eq(
                    cfield, stz, np.array([0.6 * V0]), plane,
                    s_min=s_min, s_max=s_max, max_hits=4,
                )
                self.assertEqual(int(counts[0]), 1)
                self.assertEqual(hits[0, 0, 1], expected_idx)
                if expected_idx == -1.0:
                    self.assertGreaterEqual(hits[0, 0, 2], s_max)
                else:
                    self.assertLessEqual(hits[0, 0, 2], s_min)

    def test_tmax_zero_has_no_hits(self):
        _, cfield = equilibrium("vac")
        endpoints, hits, counts = launch_eq(
            cfield, STZ, VPAR, planes(), tmax=0.0
        )
        np.testing.assert_array_equal(counts, np.zeros(len(STZ), dtype=int))
        np.testing.assert_array_equal(hits, 0.0)
        np.testing.assert_array_equal(endpoints[:, 0], 0.0)

    def test_empty_batch_shapes(self):
        _, cfield = equilibrium("vac")
        n = 0
        out = firm3dpp.boozer_poincare_gpu_tracing(
            quad_pts=cfield.quad_info,
            srange=cfield.srange,
            trange=cfield.trange,
            zrange=cfield.zrange,
            stz_init=np.empty((0, 3)),
            m=MASS,
            q=CHARGE,
            vtotal=V0,
            vtang=np.empty(0),
            tmax=np.empty(0),
            tol=1e-9,
            dt_in=np.empty(0),
            mu_in=np.empty(0),
            psi0=cfield.psi0,
            nparticles=n,
            max_hits=5,
            vacuum=True,
            **planes(),
        )
        self.assertEqual(out[0].shape, (0, 7))
        self.assertEqual(out[1].shape, (0, 5, 7))
        self.assertEqual(out[2].shape, (0,))

    def _valid_call(self, cfield, **overrides):
        kwargs = dict(
            quad_pts=cfield.quad_info,
            srange=cfield.srange,
            trange=cfield.trange,
            zrange=cfield.zrange,
            stz_init=pseudo_cartesian(STZ),
            m=MASS,
            q=CHARGE,
            vtotal=V0,
            vtang=VPAR.copy(),
            tmax=np.full(len(STZ), TMAX),
            tol=1e-9,
            dt_in=-np.ones(len(STZ)),
            mu_in=-np.ones(len(STZ)),
            psi0=cfield.psi0,
            nparticles=len(STZ),
            max_hits=8,
            vacuum=True,
            **planes(),
        )
        kwargs.update(overrides)
        return firm3dpp.boozer_poincare_gpu_tracing(**kwargs)

    def test_validation_errors(self):
        _, cfield = equilibrium("vac")
        bad = {
            "mismatched lengths": {
                "phases": [0.0, 1.0],
                "n_zetas": [1.0],
                "m_thetas": [0.0],
                "omegas": [0.0],
            },
            "negative max_hits": {"max_hits": -1},
            "inverted radius": {"s_min": 0.5, "s_max": 0.4},
            "too many phases": {
                "phases": [0.0] * 5,
                "n_zetas": [1.0] * 5,
                "m_thetas": [0.0] * 5,
                "omegas": [0.0] * 5,
            },
            "too many vpars": {"vpars": [0.0, 0.1, 0.2]},
            "non-finite phase": {"phases": [np.nan]},
            "non-finite radius": {"s_max": np.inf},
            "s_max above 1": {"s_max": 1.1},
        }
        for label, overrides in bad.items():
            with self.subTest(label=label), self.assertRaises(ValueError):
                self._valid_call(cfield, **overrides)

    def test_empty_batch_still_validates_config(self):
        _, cfield = equilibrium("vac")
        n = 0
        with self.assertRaises(ValueError):
            firm3dpp.boozer_poincare_gpu_tracing(
                quad_pts=cfield.quad_info,
                srange=cfield.srange,
                trange=cfield.trange,
                zrange=cfield.zrange,
                stz_init=np.empty((0, 3)),
                m=MASS,
                q=CHARGE,
                vtotal=V0,
                vtang=np.empty(0),
                tmax=np.empty(0),
                tol=1e-9,
                dt_in=np.empty(0),
                mu_in=np.empty(0),
                psi0=cfield.psi0,
                nparticles=n,
                max_hits=-1,
                vacuum=True,
                **planes(),
            )

    def test_collisions_py_fails_closed_on_gpu(self):
        eq, _ = equilibrium("vac")
        saw, _ = saw_field(5e-3)
        vpar = np.array([0.5 * V0])
        stz = np.array([[0.3, 0.2, 0.0]])
        firm3d.set_device("gpu", precision="double", resolution=RES)
        self.addCleanup(firm3d.set_device, "cpu")
        with self.assertRaises(NotImplementedError):
            trace_particles_boozer_with_collisions(
                eq, stz, vpar, ZERO, tmax=TMAX,
                phases=[0.0], n_zetas=[1.0], m_thetas=[0.0], omegas=[0.0],
            )
        with self.assertRaises(NotImplementedError):
            trace_particles_boozer_perturbed_with_collisions(
                saw, stz, vpar, moments(saw, stz, vpar), ZERO, tmax=TMAX,
                phases=[0.0], n_zetas=[1.0], m_thetas=[0.0], omegas=[0.0],
            )


if __name__ == "__main__":
    unittest.main()
