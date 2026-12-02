__all__ = [
    "CatapultBoozerField",
    "CatapultPerturbedBoozerField",
    "CatapultCartesianField",
]

import numpy as np

from firm3d.catapult.utils import (
    boozer_interpolant,
    boozer_saw_interpolant,
    cartesian_interpolant,
)
from firm3d.field.boozermagneticfield import (
    InterpolatedBoozerField,
    ShearAlfvenWave,
    ShearAlfvenWavesSuperposition,
)

_PRECISIONS = {"double": np.float64, "single": np.float32}


def _dtype_from_precision(precision):
    """
    Map a precision name, "double" or "single", or a numpy float dtype, onto
    np.float64 or np.float32.
    """
    if isinstance(precision, str) and precision.lower() in _PRECISIONS:
        return np.dtype(_PRECISIONS[precision.lower()])
    dtype = np.dtype(precision)
    if dtype not in (np.float32, np.float64):
        raise ValueError(f"precision must be 'double' or 'single', got {precision!r}")
    return dtype


def _normalize_mode(mode):
    if not isinstance(mode, str):
        raise ValueError(
            f"mode must be 'gc', 'gc_vac', or 'gc_nok', got {mode!r}"
        )
    mode = mode.lower()
    if mode not in ("gc", "gc_vac", "gc_nok"):
        raise ValueError(
            f"mode must be 'gc', 'gc_vac', or 'gc_nok', got {mode!r}"
        )
    return mode


def _check_stellarator_symmetry(field):
    stellsym = (
        field.get_stellsym()
        if hasattr(field, "get_stellsym")
        else getattr(field, "stellsym", True)
    )
    if not stellsym or bool(getattr(field, "asym", False)):
        raise NotImplementedError(
            "GPU Boozer tracing currently requires a stellarator-symmetric field "
            "(stellsym=True, asym=False)."
        )


def _validate_perturbed_waves(waves):
    if len(waves) == 0:
        raise ValueError("GPU SAW tracing requires at least one harmonic.")

    for wave in waves:
        if float(wave.phase) != 0.0:
            raise NotImplementedError(
                "GPU SAW tracing requires phase == 0 for all harmonics."
            )

    omega = float(waves[0].omega)
    for wave in waves[1:]:
        if float(wave.omega) != omega:
            raise NotImplementedError(
                "GPU SAW tracing requires all harmonics to share a single "
                "frequency omega."
            )

    s_basis = np.asarray(waves[0].phihat.get_s_basis(), dtype=np.float64)
    if s_basis.ndim != 1 or len(s_basis) < 2:
        raise NotImplementedError(
            "GPU SAW tracing requires a radial s grid with at least two points."
        )
    if (
        not np.all(np.isfinite(s_basis))
        or float(s_basis[0]) != 0.0
        or float(s_basis[-1]) <= 0.0
    ):
        raise NotImplementedError(
            "GPU SAW tracing requires a finite radial s grid starting at "
            "s = 0 with positive span."
        )
    for wave in waves[1:]:
        other = np.asarray(wave.phihat.get_s_basis(), dtype=np.float64)
        if other.shape != s_basis.shape or not np.allclose(
            other, s_basis, rtol=1e-12, atol=1e-15
        ):
            raise NotImplementedError(
                "GPU SAW tracing requires all harmonics to share the same "
                "radial s basis."
            )
    if not np.allclose(
        np.diff(s_basis), s_basis[1] - s_basis[0], rtol=1e-6, atol=1e-12
    ):
        raise NotImplementedError(
            "GPU SAW tracing requires a uniform radial s grid."
        )


class _CatapultBoozerTable:
    """What the Boozer field objects share: the precision and the equilibrium."""

    def __init__(self, B0, ns, ntheta, nzeta, precision, field_types):
        self.dtype = _dtype_from_precision(precision)
        self.ns, self.ntheta, self.nzeta = ns, ntheta, nzeta
        if B0.field_type not in field_types:
            raise ValueError(
                f"Unsupported field type {B0.field_type!r}, expected one of "
                f"{field_types}"
            )
        _check_stellarator_symmetry(B0)
        if isinstance(B0, InterpolatedBoozerField):
            s_range = B0.s_range
            if float(s_range[0]) != 0.0 or float(s_range[1]) != 1.0:
                raise NotImplementedError("GPU tracing requires s_range=(0, 1, ns).")
        self.field_type = B0.field_type
        self.vacuum = B0.field_type == "vac"
        self.nfp = B0.nfp
        self.psi0 = B0.psi0

    @property
    def precision(self):
        return "single" if self.dtype == np.float32 else "double"


class CatapultBoozerField(_CatapultBoozerTable):
    r"""
    An equilibrium magnetic field in Boozer coordinates tabulated for CATAPULT.

    The GPU kernels read the field from a table of :math:`|B|`, its
    derivatives, :math:`G`, :math:`I` and :math:`\iota` on a grid in
    :math:`(s, \theta, \zeta)`. This class builds that table once, at a chosen
    resolution and precision, so that it can be reused across tracing calls;
    it is the GPU counterpart of :class:`InterpolatedBoozerField`. Pass it as
    the ``field`` argument of :func:`trace_particles_boozer_gpu` or
    :func:`save_trajectories_boozer_gpu`. For a perturbed field use
    :class:`CatapultPerturbedBoozerField`.

    Args:
        field: A :class:`BoozerMagneticField` of type ``"vac"``, ``"nok"``, or
            ``""``.
        ns, ntheta, nzeta: The number of interpolation cells in each
            coordinate.
        precision: ``"double"`` (the default) or ``"single"``: the precision
            the table is stored in and the kernels run in. Single precision
            is faster and halves the memory, and reproduces double
            precision loss fractions; it does not reproduce individual
            orbits, which diverge from their double precision counterparts
            by about as much as they do under a tenfold change of the
            solver tolerance. Use it for statistics over an ensemble, not
            for following a particular particle.
        mode: Optional guiding-center mode, one of ``"gc"``, ``"gc_vac"``, or
            ``"gc_nok"``. It selects the vacuum/no-K equations independently
            of the field type; by default they follow the field type.

    Attributes:
        dtype: The numpy dtype matching ``precision``.
        srange, trange, zrange: ``(start, end, npoints)`` of the grid in each
            coordinate.
        quad_info: The tabulated field, in ``dtype``.
        maxJ: The largest Jacobian seen on the grid, for rejection sampling
            of positions.
        field_type, vacuum, no_K, nfp, psi0: Taken from the field and mode.
    """

    def __init__(self, field, ns, ntheta, nzeta, precision="double", mode=None):
        if isinstance(field, ShearAlfvenWave):
            raise TypeError(
                "CatapultBoozerField tabulates equilibrium fields; use "
                "CatapultPerturbedBoozerField for a ShearAlfvenWavesSuperposition"
            )
        super().__init__(field, ns, ntheta, nzeta, precision, ("vac", "nok", ""))
        self.field = field
        if mode is not None:
            mode = _normalize_mode(mode)
            self.vacuum = mode == "gc_vac"
            self.no_K = mode == "gc_nok"
        else:
            self.vacuum = field.field_type == "vac"
            self.no_K = field.field_type == "nok"
        self.srange, self.trange, self.zrange, self.quad_info, self.maxJ = (
            boozer_interpolant(
                field,
                field.nfp,
                ns,
                ntheta,
                nzeta,
                vacuum=self.vacuum,
                dtype=self.dtype,
                no_K=self.no_K,
            )
        )

    @property
    def mode(self):
        if self.vacuum:
            return "gc_vac"
        if self.no_K:
            return "gc_nok"
        return "gc"


class CatapultPerturbedBoozerField(_CatapultBoozerTable):
    r"""
    A magnetic field in Boozer coordinates with shear Alfven waves, tabulated
    for CATAPULT.

    Builds the table the perturbed GPU kernels read, once, from the equilibrium
    under the waves, and keeps the waves' harmonics alongside it. Pass it as
    the ``perturbed_field`` argument of
    :func:`trace_particles_boozer_perturbed_gpu`.

    Args:
        perturbed_field: A :class:`ShearAlfvenWavesSuperposition` whose
            equilibrium is of type ``"vac"`` or ``"nok"`` (or ``""`` when a
            mode is given explicitly).
        ns, ntheta, nzeta: The number of interpolation cells in each
            coordinate.
        precision: ``"double"`` (the default) or ``"single"``: the precision
            the table is stored in and the kernels run in. Single precision
            is faster and halves the memory, and reproduces double
            precision loss fractions; it does not reproduce individual
            orbits, which diverge from their double precision counterparts
            by about as much as they do under a tenfold change of the
            solver tolerance. Use it for statistics over an ensemble, not
            for following a particular particle.
        mode: Optional guiding-center mode, one of ``"gc"``, ``"gc_vac"``, or
            ``"gc_nok"``. An explicit mode also permits an equilibrium of type
            ``""``; by default the mode follows the equilibrium type.

    Attributes:
        dtype: The numpy dtype matching ``precision``.
        srange, trange, zrange: ``(start, end, npoints)`` of the grid in each
            coordinate.
        quad_info: The tabulated equilibrium, in ``dtype``.
        maxJ: The largest Jacobian seen on the grid, for rejection sampling
            of positions.
        field_type, vacuum, nfp, psi0: Taken from the equilibrium.
        saw_omega, saw_srange, saw_m, saw_n, saw_phihats, saw_nharmonics: The
            waves, as the kernels take them.
    """

    def __init__(
        self, perturbed_field, ns, ntheta, nzeta, precision="double", mode=None
    ):
        if not isinstance(perturbed_field, ShearAlfvenWavesSuperposition):
            raise TypeError(
                "CatapultPerturbedBoozerField needs a ShearAlfvenWavesSuperposition; "
                "use CatapultBoozerField for an equilibrium field"
            )
        if mode is not None:
            mode = _normalize_mode(mode)
            field_types = ("vac", "nok", "")
        else:
            field_types = ("vac", "nok")
        B0 = perturbed_field.B0
        super().__init__(B0, ns, ntheta, nzeta, precision, field_types)
        waves = [perturbed_field.get_wave(i) for i in range(len(perturbed_field))]
        _validate_perturbed_waves(waves)
        self.perturbed_field = perturbed_field
        self.B0 = B0
        if mode is not None:
            self.vacuum = mode == "gc_vac"
        else:
            self.vacuum = B0.field_type == "vac"
        self.srange, self.trange, self.zrange, self.quad_info, self.maxJ = (
            boozer_saw_interpolant(B0, B0.nfp, ns, ntheta, nzeta, dtype=self.dtype)
        )
        self.saw_nharmonics = len(waves)
        self.saw_omega = waves[0].omega
        saw_s = waves[0].phihat.get_s_basis()
        self.saw_srange = (saw_s[0], saw_s[-1], len(saw_s))
        self.saw_m = [wave.Phim for wave in waves]
        self.saw_n = [wave.Phin for wave in waves]
        self.saw_phihats = np.ascontiguousarray(
            np.column_stack(
                [np.array([wave.phihat(s_val) for s_val in saw_s]) for wave in waves]
            ),
            dtype=self.dtype,
        )

    @property
    def mode(self):
        return "gc_vac" if self.vacuum else "gc_nok"


class CatapultCartesianField:
    r"""
    A magnetic field in Cartesian coordinates tabulated for CATAPULT.

    Builds the table the Cartesian GPU kernel reads, once, so that it can be
    reused across tracing calls. Pass it as the ``field`` argument of
    :func:`trace_particles_cartesian_gpu` or
    :func:`save_trajectories_cartesian_gpu`, with ``surface_classifier=None``.

    Args:
        field: A simsopt :class:`InterpolatedField` in cylindrical coordinates,
            with ``r_range``, ``phi_range`` and ``z_range`` attributes.
        surface_classifier: A simsopt :class:`SurfaceClassifier`. Its signed
            distance to the plasma boundary is tabulated alongside the field
            and is what the kernel tests to decide that a particle is lost.
        precision: ``"double"`` (the default) or ``"single"``: the precision
            the table is stored in and the kernel runs in. Single precision
            is faster and halves the memory, and reproduces double
            precision loss fractions; it does not reproduce individual
            orbits, which diverge from their double precision counterparts
            by about as much as they do under a tenfold change of the
            solver tolerance. Use it for statistics over an ensemble, not
            for following a particular particle.
        flux_label: Optional callable mapping an ``(N, 3)`` array of
            cylindrical points ``(r, phi, z)`` to the flux label ``s``. It is
            tabulated as an extra column and is what the collisional kernel
            reads to evaluate the thermal profiles, so
            :func:`trace_particles_cartesian_with_collisions_gpu` requires a
            field built with one, and the collisionless entry points refuse
            one. Collisions are traced in double precision.

    Attributes:
        dtype: The numpy dtype matching ``precision``.
        rrange, phirange, zrange: ``(start, end, npoints)`` of the grid in
            each coordinate.
        quad_info: The tabulated field and distance function, in ``dtype``.
        has_flux_label: Whether the flux label column is present.
    """

    def __init__(self, field, surface_classifier, precision="double", flux_label=None):
        self.dtype = _dtype_from_precision(precision)
        if flux_label is not None and self.dtype != np.float64:
            raise ValueError(
                "a flux label is tabulated for collisional tracing, which runs "
                "in double precision; pass precision='double'"
            )
        self.field = field
        self.surface_classifier = surface_classifier
        self.has_flux_label = flux_label is not None
        self.rrange, self.phirange, self.zrange, self.quad_info = cartesian_interpolant(
            field, surface_classifier, flux_label=flux_label, dtype=self.dtype
        )

    @property
    def precision(self):
        return "single" if self.dtype == np.float32 else "double"
