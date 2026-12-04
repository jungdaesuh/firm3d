__all__ = [
    "CatapultBoozerField",
    "CatapultPerturbedBoozerField",
    "CatapultCartesianField",
]

import threading
from contextlib import contextmanager

import numpy as np

import firm3dpp
from firm3d.catapult.utils import (
    _SAW_INTERP_STATUS_ATTRS,
    _boozer_orbit_status_attrs,
    boozer_1d_radial_cells,
    boozer_interpolant,
    boozer_saw_interpolant,
    cartesian_interpolant,
)
from firm3d.field.boozermagneticfield import (
    BoozerRadialInterpolant,
    InterpolatedBoozerField,
    ShearAlfvenWave,
    ShearAlfvenWavesSuperposition,
    _effective_quantity_token,
)


def _is_immutable_equilibrium(field):
    """Return True if lazy 1D radial profiles on ``field`` cannot mutate later."""
    if isinstance(field, BoozerRadialInterpolant):
        return True
    if isinstance(field, InterpolatedBoozerField):
        return bool(getattr(field, "_immutable_source", False)) or (
            hasattr(field, "has_source_field") and not field.has_source_field()
        )
    return False


def _check_consistent_equilibrium_generation(field, required_status_attrs):
    """Require all quantities needed by a table to use the same generation."""
    if not isinstance(field, InterpolatedBoozerField) or _is_immutable_equilibrium(
        field
    ):
        return
    tokens = {_effective_quantity_token(field, attr) for attr in required_status_attrs}
    if len(tokens) > 1:
        raise ValueError(
            "InterpolatedBoozerField wraps a mutable source whose parameters "
            "changed between quantity materializations; create a new "
            "InterpolatedBoozerField from the updated source."
        )


def _snapshot_optional_radial_profile(build):
    """Snapshot a radial profile when the custom equilibrium implements it."""
    try:
        build()
    except (NotImplementedError, AttributeError):
        return
    except RuntimeError as exc:
        if "not implemented" not in str(exc).lower():
            raise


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


class _CatapultTable:
    """
    What the CATAPULT field kinds share: the host table and its device copy.

    Constructing a field only tabulates the interpolant on the host. The first
    GPU trace uploads the table and later traces reuse it; release_gpu_table()
    frees it explicitly. The cached table is rebuilt if quad_info is replaced
    or if the device allocation is no longer valid (for example after
    cudaDeviceReset). quad_info is an owned, read-only copy, so an alias held by
    the caller cannot mutate the buffer behind the cache's back. Replacement,
    upload, release, and use of the table by a launch are serialised by
    _gpu_lock, and _generation lets an upload detect that it was superseded.
    """

    def __init__(self):
        self._gpu_lock = threading.RLock()
        self._generation = 0
        self._gpu_table = None
        self._gpu_table_key = None
        self._quad_bytes = None
        self._quad_shape = None
        self._quad_dtype = None
        self._quad_order = "C"
        self._custom_quad_info = None
        self._ranges = ()

    def __getstate__(self):
        with self._gpu_lock:
            state = self.__dict__.copy()
        state.pop("_gpu_lock", None)
        state.pop("_gpu_table", None)
        state.pop("_gpu_table_key", None)
        return state

    def __copy__(self):
        with self._gpu_lock:
            state = self.__dict__.copy()
        state.pop("_gpu_lock", None)
        state.pop("_gpu_table", None)
        state.pop("_gpu_table_key", None)
        clone = self.__class__.__new__(self.__class__)
        clone.__dict__.update(state)
        clone._gpu_lock = threading.RLock()
        clone._gpu_table = None
        clone._gpu_table_key = None
        return clone

    def __setstate__(self, state):
        state = dict(state)
        legacy_quad = state.pop("quad_info", None)
        legacy_ranges = None
        if "_ranges" not in state:
            if "srange" in state and "trange" in state and "zrange" in state:
                legacy_ranges = (
                    state.pop("srange"),
                    state.pop("trange"),
                    state.pop("zrange"),
                )
            elif "rrange" in state and "phirange" in state and "zrange" in state:
                legacy_ranges = (
                    state.pop("rrange"),
                    state.pop("phirange"),
                    state.pop("zrange"),
                )

        self.__dict__.update(state)
        self._gpu_lock = threading.RLock()
        self._gpu_table = None
        self._gpu_table_key = None
        if not hasattr(self, "_generation"):
            self._generation = 0
        if not hasattr(self, "_quad_bytes"):
            self._quad_bytes = None
        if not hasattr(self, "_quad_shape"):
            self._quad_shape = None
        if not hasattr(self, "_quad_dtype"):
            self._quad_dtype = None
        if not hasattr(self, "_quad_order"):
            self._quad_order = "C"
        if not hasattr(self, "_custom_quad_info"):
            self._custom_quad_info = None
        if not hasattr(self, "_ranges"):
            self._ranges = ()
        if (
            self._quad_order != "C"
            and self._quad_bytes is not None
            and self._custom_quad_info is None
        ):
            self._custom_quad_info = (
                np.frombuffer(self._quad_bytes, dtype=self._quad_dtype)
                .reshape(self._quad_shape, order=self._quad_order)
                .copy(order=self._quad_order)
            )
            self._quad_bytes = None
            self._quad_shape = None
            self._quad_dtype = None
            self._quad_order = "C"

        if legacy_ranges is not None:
            self._ranges = legacy_ranges
        if legacy_quad is not None:
            # Keep pre-cache HEAD pickled tables verbatim so mutability and
            # shared references in the pickle graph match HEAD.
            self._quad_bytes = None
            self._quad_shape = None
            self._quad_dtype = None
            self._quad_order = "C"
            self._custom_quad_info = legacy_quad
            self._generation += 1

    @staticmethod
    def _normalize_ranges(ranges):
        normalized = []
        for item in ranges:
            if len(item) == 3:
                npts = item[2]
                if isinstance(npts, (int, np.integer)) or (
                    np.isfinite(npts) and float(npts).is_integer()
                ):
                    normalized.append((float(item[0]), float(item[1]), int(npts)))
                else:
                    normalized.append((float(item[0]), float(item[1]), float(npts)))
            else:
                normalized.append(tuple(item))
        return tuple(normalized)

    def _expected_table_unit(self):
        """Return 64 * n_cells for valid 3*n+1 ranges, or 0 if not cacheable."""
        if len(self._ranges) != 3:
            return 0
        ncells = 1
        for item in self._ranges:
            if len(item) != 3:
                return 0
            start, end, npts = item[0], item[1], item[2]
            if not (
                np.isfinite(start)
                and np.isfinite(end)
                and np.isfinite(npts)
                and end > start
                and npts >= 4
                and float(npts).is_integer()
                and (int(npts) - 1) % 3 == 0
            ):
                return 0
            ncells *= (int(npts) - 1) // 3
        return 64 * ncells

    def _expected_ncols(self):
        """Return the expected column count for this field kind, or 0 if unspecified."""
        return 0

    def _store_quad_info_locked(self, value):
        """Store quad_info under _gpu_lock; freeze standard layouts as bytes."""
        resolved_dtype = np.dtype(self.dtype)
        expected = self._expected_table_unit()
        expected_ncols = self._expected_ncols()
        if (
            type(value) is np.ndarray
            and value.dtype.str == resolved_dtype.str
            and value.dtype.metadata is None
        ):
            is_c_contiguous = value.flags.c_contiguous
            if value.size == 0:
                size_ok = True
            elif expected > 0 and expected_ncols > 0:
                size_ok = value.size == expected * expected_ncols
            elif expected > 0:
                size_ok = value.size % expected == 0
            else:
                size_ok = False
        else:
            is_c_contiguous = False
            size_ok = False

        if is_c_contiguous and size_ok:
            self._quad_bytes = value.tobytes(order="C")
            self._quad_shape = value.shape
            self._quad_dtype = value.dtype
            self._quad_order = "C"
            self._custom_quad_info = None
        else:
            # Non-standard layouts (padded, axis-permuted, mismatched-dtype, or
            # ndarray subclasses) keep the exact object verbatim and fall back
            # to the legacy upload path rather than coercing or reordering.
            self._quad_bytes = None
            self._quad_shape = None
            self._quad_dtype = None
            self._quad_order = "C"
            self._custom_quad_info = value

        self._generation += 1
        table = self._gpu_table
        self._gpu_table = None
        self._gpu_table_key = None
        if table is not None:
            table.release()

    def _quad_view(self):
        """Build a fresh read-only view preserving exact layout and memory order."""
        if self._custom_quad_info is not None:
            return self._custom_quad_info
        if self._quad_bytes is None:
            return None
        return np.frombuffer(self._quad_bytes, dtype=self._quad_dtype).reshape(
            self._quad_shape, order=self._quad_order
        )

    @property
    def quad_info(self):
        with self._gpu_lock:
            return self._quad_view()

    @quad_info.setter
    def quad_info(self, value):
        with self._gpu_lock:
            self._store_quad_info_locked(value)

    def _set_table(self, quad_info, ranges):
        """Install a newly tabulated host table and its immutable ranges."""
        immutable_ranges = self._normalize_ranges(ranges)
        with self._gpu_lock:
            self._ranges = immutable_ranges
            self._store_quad_info_locked(quad_info)

    def _gpu_ranges(self):
        """The three (start, end, npoints) ranges the device table covers."""
        return self._ranges

    def _gpu_table_locked(self):
        """The live device table; the caller holds _gpu_lock."""
        if self._custom_quad_info is not None:
            raise ValueError(
                "quad_info has a non-standard padded or non-contiguous layout "
                "that cannot be cached as a DeviceInterpolantTable"
            )
        if self._quad_bytes is None:
            raise ValueError("the field has no interpolant table")
        key = (
            self._generation,
            id(self._quad_bytes),
            self._quad_shape,
            self._quad_dtype.str,
            self._quad_order,
            self._normalize_ranges(self._ranges),
        )
        table = self._gpu_table
        if (
            table is not None
            and not table.empty()
            and table.is_valid()
            and self._gpu_table_key == key
        ):
            return table

        generation = self._generation
        # Upload the exact frozen memory buffer as a 1-D C-contiguous view so
        # Fortran-order replacement views preserve their raw byte order.
        info = np.frombuffer(self._quad_bytes, dtype=self._quad_dtype)
        stale = self._gpu_table
        self._gpu_table = None
        self._gpu_table_key = None
        if stale is not None:
            stale.release()

        table_class = (
            firm3dpp.DeviceInterpolantTable
            if self._quad_dtype == np.float64
            else firm3dpp.DeviceInterpolantTableF32
        )
        fresh = table_class(info, *self._ranges)
        if generation != self._generation:
            # Defensive: an upload must never publish a superseded table.
            fresh.release()
            raise RuntimeError(
                "the interpolant table was replaced while it was being uploaded"
            )
        self._gpu_table = fresh
        self._gpu_table_key = key
        return fresh

    def gpu_table(self):
        """
        The device copy of ``quad_info``, uploaded on first use and reused
        afterwards. Uploads again if the cached handle was released, found
        stale after a device reset, or ``quad_info`` was replaced.
        """
        with self._gpu_lock:
            return self._gpu_table_locked()

    @contextmanager
    def device_table(self):
        """
        Yield the live device table while holding the cache lock.

        The lock is held for the whole launch, so a concurrent replacement or
        release cannot free the allocation under a running kernel.
        """
        with self._gpu_lock:
            yield self._gpu_table_locked()

    @contextmanager
    def _launch_quad_pts(self):
        """
        Yield the cached device table for standard tables, or the raw host
        array for empty/padded/axis-permuted overrides, holding _gpu_lock for
        the whole launch.
        """
        with self._gpu_lock:
            if self._custom_quad_info is not None:
                yield self._custom_quad_info
            elif self._quad_bytes == b"":
                yield self._quad_view()
            else:
                yield self._gpu_table_locked()

    def release_gpu_table(self):
        """Free the cached device table, if any."""
        with self._gpu_lock:
            table = self._gpu_table
            self._gpu_table = None
            self._gpu_table_key = None
            self._generation += 1
            if table is not None:
                table.release()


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


def _snapshot_perturbed_waves(waves, dtype=np.float64):
    """Validate and capture an immutable snapshot of SAW harmonic parameters."""
    if len(waves) == 0:
        raise ValueError("GPU SAW tracing requires at least one harmonic.")

    records = []
    omegas = []
    phases = []
    ms = []
    ns = []
    for wave in waves:
        omega = float(wave.omega)
        if not np.isfinite(omega) or omega == 0.0:
            raise ValueError(
                "GPU SAW tracing requires finite non-zero omega for all harmonics."
            )
        phase = float(wave.phase)
        if not np.isfinite(phase):
            raise ValueError(
                "GPU SAW tracing requires finite phase for all harmonics."
            )
        phim = int(wave.Phim)
        phin = int(wave.Phin)
        s_basis_tuple = tuple(float(s) for s in wave.phihat.get_s_basis())
        phihat_tuple = tuple(float(wave.phihat(s)) for s in s_basis_tuple)
        omegas.append(omega)
        phases.append(phase)
        ms.append(phim)
        ns.append(phin)
        records.append((phim, phin, omega, phase, s_basis_tuple, phihat_tuple))

    dt = np.dtype(dtype).type
    omegas_arr = np.asarray(omegas, dtype=np.float64)
    phases_arr = np.asarray(phases, dtype=np.float64)
    with np.errstate(all="ignore"):
        omegas_t = omegas_arr.astype(dt)
        inv_t = dt(1.0) / omegas_t
    if (
        not np.all(np.isfinite(omegas_t))
        or not np.all(omegas_t != dt(0.0))
        or not np.all(np.isfinite(inv_t))
        or not np.all(inv_t != dt(0.0))
        or not np.all(np.isfinite(phases_arr))
    ):
        prec_name = "single" if np.dtype(dtype) == np.float32 else "double"
        raise ValueError(
            f"GPU SAW tracing in {prec_name} precision requires finite, "
            "non-zero and invertible omega values and finite phases."
        )

    s_basis = np.asarray(records[0][4], dtype=np.float64)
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
    for rec in records[1:]:
        other = np.asarray(rec[4], dtype=np.float64)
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

    saw_phihats = np.ascontiguousarray(
        np.column_stack([np.asarray(rec[5], dtype=np.float64) for rec in records]),
        dtype=dtype,
    )
    return {
        "fingerprint": tuple(records),
        "nharmonics": len(records),
        "omegas": np.ascontiguousarray(omegas_arr, dtype=np.float64),
        "phases": np.ascontiguousarray(phases_arr, dtype=np.float64),
        "srange": (float(s_basis[0]), float(s_basis[-1]), len(s_basis)),
        "m": tuple(ms),
        "n": tuple(ns),
        "phihats": saw_phihats,
    }


def _validate_perturbed_waves(waves, dtype=np.float64):
    _snapshot_perturbed_waves(waves, dtype=dtype)


class _CatapultBoozerTable(_CatapultTable):
    """What the Boozer field objects share: the precision and the equilibrium."""

    def __init__(self, B0, ns, ntheta, nzeta, precision, field_types):
        super().__init__()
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

    def __setstate__(self, state):
        super().__setstate__(state)
        for name in ("_psip_cells", "_I_cells"):
            cells = getattr(self, name, None)
            if isinstance(cells, np.ndarray):
                cells = np.ascontiguousarray(cells, dtype=np.float64)
                cells.flags.writeable = False
                setattr(self, name, cells)

    def _radial_source_field(self):
        """The equilibrium field the 1D radial helpers tabulate."""
        field = getattr(self, "field", None)
        if field is not None:
            return field
        return self.B0

    def psip_cells(self):
        r"""
        The radial :math:`\psi_p` spline cells the WBA kernels read.

        Mutable equilibria, including an :class:`InterpolatedBoozerField`
        wrapping a mutable source such as
        :class:`~firm3d.field.boozermagneticfield.BoozerAnalytic`, eagerly
        snapshot the cells at construction time so WBA diagnostics always match
        the orbit table even if the source is mutated later. Immutable
        equilibria (:class:`BoozerRadialInterpolant` and
        :class:`InterpolatedBoozerField.from_json`) compute the cells lazily on
        the first call outside ``_gpu_lock`` and cache them as a read-only
        ``(ns, 4)`` float64 array, so constructing a field never evaluates
        ``psip()`` and concurrent GPU launches are not blocked during host
        spline evaluation.
        """
        with self._gpu_lock:
            cells = getattr(self, "_psip_cells", None)
        if cells is not None:
            return cells
        built = boozer_1d_radial_cells(
            self._radial_source_field(),
            self.ns,
            "psip",
            srange=(float(self.srange[0]), float(self.srange[1])),
        )
        built.flags.writeable = False
        with self._gpu_lock:
            cells = getattr(self, "_psip_cells", None)
            if cells is None:
                self._psip_cells = built
                cells = built
            return cells

    @property
    def srange(self):
        return self._ranges[0]

    @property
    def trange(self):
        return self._ranges[1]

    @property
    def zrange(self):
        return self._ranges[2]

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
            coordinate. They are read-only: the samples and their coordinates
            are installed together, so assigning one cannot relabel the table.
        quad_info: The tabulated field, in ``dtype``. It is an owned, read-only
            copy: it backs the device table cached by :meth:`gpu_table`, and
            assigning a new array replaces it and drops the cache.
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
        required_status_attrs = (
            *_boozer_orbit_status_attrs(self.vacuum, self.no_K), "status_psip"
        )
        if self.vacuum and self.field_type != "vac":
            required_status_attrs += ("status_I",)
        _check_consistent_equilibrium_generation(field, required_status_attrs)
        srange, trange, zrange, quad_info, maxJ = boozer_interpolant(
            field,
            field.nfp,
            ns,
            ntheta,
            nzeta,
            vacuum=self.vacuum,
            dtype=self.dtype,
            no_K=self.no_K,
        )
        self._set_table(quad_info, (srange, trange, zrange))
        self.maxJ = maxJ
        # Snapshot 1D radial profiles at construction for mutable equilibria
        # (including InterpolatedBoozerField wrapping a mutable source such as
        # BoozerAnalytic) so WBA diagnostics always match the orbit table even
        # if setters mutate the source field later.
        if not _is_immutable_equilibrium(field):
            self._psip_cells = None
            _snapshot_optional_radial_profile(self.psip_cells)
            if self.vacuum and self.field_type != "vac":
                self._I_cells = None
                _snapshot_optional_radial_profile(self.I_cells)
            _check_consistent_equilibrium_generation(field, required_status_attrs)

    def _expected_ncols(self):
        return 6 if self.vacuum else 12

    def I_cells(self):
        r"""
        The radial :math:`I` spline cells when ``quad_pts`` omits :math:`I`.

        Returns ``None`` when ``quad_pts`` already stores :math:`I`
        (``vacuum=False``) or when the equilibrium is a vacuum field
        (``field_type="vac"``, where :math:`I = 0`). Mutable equilibria
        snapshot the cells at construction. Immutable equilibria compute
        them lazily on the first call. In both cases, evaluation occurs
        outside ``_gpu_lock`` and the cached cells are a read-only
        ``(ns, 4)`` float64 array.
        """
        if not self.vacuum or self.field_type == "vac":
            return None
        with self._gpu_lock:
            cells = getattr(self, "_I_cells", None)
        if cells is not None:
            return cells
        built = boozer_1d_radial_cells(
            self.field,
            self.ns,
            "I",
            srange=(float(self.srange[0]), float(self.srange[1])),
        )
        built.flags.writeable = False
        with self._gpu_lock:
            cells = getattr(self, "_I_cells", None)
            if cells is None:
                self._I_cells = built
                cells = built
            return cells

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
    under the waves, and keeps the waves' harmonics alongside it. Pass it as the
    ``perturbed_field`` argument of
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
            coordinate. They are read-only: the samples and their coordinates
            are installed together, so assigning one cannot relabel the table.
        quad_info: The tabulated equilibrium, in ``dtype``. It is an owned,
            read-only copy: it backs the device table cached by
            :meth:`gpu_table`, and assigning a new array replaces it and drops
            the cache.
        maxJ: The largest Jacobian seen on the grid, for rejection sampling
            of positions.
        field_type, vacuum, nfp, psi0: Taken from the equilibrium.
        saw_omega, saw_omegas, saw_phases, saw_srange, saw_m, saw_n, saw_phihats,
        saw_nharmonics: The waves, as the kernels take them. ``saw_omega`` is the
            shared frequency and raises ``ValueError`` for a multi-frequency
            superposition; use ``saw_omegas`` (one frequency per harmonic) and
            ``saw_phases`` instead.
    """

    def __init__(
        self,
        perturbed_field,
        ns,
        ntheta,
        nzeta,
        precision="double",
        mode=None,
        *,
        _wave_snapshot=None,
        _B0=None,
    ):
        if not isinstance(perturbed_field, ShearAlfvenWavesSuperposition) and not (
            _wave_snapshot is not None
            and _B0 is not None
            and isinstance(
                perturbed_field, (ShearAlfvenWave, firm3dpp.ShearAlfvenWave)
            )
        ):
            raise TypeError(
                "CatapultPerturbedBoozerField needs a ShearAlfvenWavesSuperposition; "
                "use CatapultBoozerField for an equilibrium field"
            )
        if mode is not None:
            mode = _normalize_mode(mode)
            field_types = ("vac", "nok", "")
        else:
            field_types = ("vac", "nok")
        B0 = _B0 if _B0 is not None else perturbed_field.B0
        super().__init__(B0, ns, ntheta, nzeta, precision, field_types)
        if _wave_snapshot is None:
            wave_getter = getattr(
                perturbed_field, "peek_wave", perturbed_field.get_wave
            )
            waves = [wave_getter(i) for i in range(len(perturbed_field))]
            _wave_snapshot = _snapshot_perturbed_waves(waves, dtype=self.dtype)
        self.perturbed_field = perturbed_field
        self.B0 = B0
        if mode is not None:
            self.vacuum = mode == "gc_vac"
        else:
            self.vacuum = B0.field_type == "vac"
        required_status_attrs = (*_SAW_INTERP_STATUS_ATTRS, "status_psip")
        _check_consistent_equilibrium_generation(B0, required_status_attrs)
        srange, trange, zrange, quad_info, maxJ = boozer_saw_interpolant(
            B0, B0.nfp, ns, ntheta, nzeta, dtype=self.dtype
        )
        self._set_table(quad_info, (srange, trange, zrange))
        self.maxJ = maxJ
        self._saw_nharmonics = int(_wave_snapshot["nharmonics"])
        self.saw_omegas = _wave_snapshot["omegas"].copy()
        self.saw_omegas.flags.writeable = False
        self.saw_phases = _wave_snapshot["phases"].copy()
        self.saw_phases.flags.writeable = False
        self._saw_srange = tuple(_wave_snapshot["srange"])
        self.saw_m = list(_wave_snapshot["m"])
        self.saw_n = list(_wave_snapshot["n"])
        self.saw_phihats = _wave_snapshot["phihats"].copy()
        self.saw_phihats.flags.writeable = False
        if not _is_immutable_equilibrium(B0):
            self._psip_cells = None
            _snapshot_optional_radial_profile(self.psip_cells)
            _check_consistent_equilibrium_generation(B0, required_status_attrs)

    @property
    def saw_nharmonics(self):
        return self._saw_nharmonics

    @property
    def saw_srange(self):
        return self._saw_srange

    def __setstate__(self, state):
        state = dict(state)
        legacy_omega = state.pop("saw_omega", None)
        legacy_nh = state.pop("saw_nharmonics", None)
        legacy_srange = state.pop("saw_srange", None)
        super().__setstate__(state)
        if "_saw_nharmonics" not in self.__dict__:
            self._saw_nharmonics = int(legacy_nh) if legacy_nh is not None else 0
        if "_saw_srange" not in self.__dict__ and legacy_srange is not None:
            self._saw_srange = tuple(legacy_srange)
        nh = int(self._saw_nharmonics)
        if "saw_omegas" not in self.__dict__:
            if legacy_omega is not None:
                omegas = np.full(nh, float(legacy_omega), dtype=np.float64)
            else:
                omegas = np.empty(0, dtype=np.float64)
            omegas.flags.writeable = False
            self.saw_omegas = omegas
        elif isinstance(self.saw_omegas, np.ndarray):
            self.saw_omegas = np.ascontiguousarray(self.saw_omegas, dtype=np.float64)
            self.saw_omegas.flags.writeable = False
        if "saw_phases" not in self.__dict__:
            phases = np.zeros(nh, dtype=np.float64)
            phases.flags.writeable = False
            self.saw_phases = phases
        elif isinstance(self.saw_phases, np.ndarray):
            self.saw_phases = np.ascontiguousarray(self.saw_phases, dtype=np.float64)
            self.saw_phases.flags.writeable = False
        if isinstance(getattr(self, "saw_phihats", None), np.ndarray):
            self.saw_phihats = self.saw_phihats.copy()
            self.saw_phihats.flags.writeable = False

    def _expected_ncols(self):
        return 10

    @property
    def saw_omega(self):
        """The single shared frequency, or ``ValueError`` if they differ."""
        if len(self.saw_omegas) > 0 and np.all(self.saw_omegas == self.saw_omegas[0]):
            return float(self.saw_omegas[0])
        raise ValueError(
            "Perturbed field has multiple wave frequencies; use saw_omegas."
        )

    @property
    def mode(self):
        return "gc_vac" if self.vacuum else "gc_nok"


class CatapultCartesianField(_CatapultTable):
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
            each coordinate. They are read-only: the samples and their
            coordinates are installed together, so assigning one cannot
            relabel the table.
        quad_info: The tabulated field and distance function, in ``dtype``. It
            is an owned, read-only copy: it backs the device table cached by
            :meth:`gpu_table`, and assigning a new array replaces it and drops
            the cache.
        has_flux_label: Whether the flux label column is present.
    """

    def __init__(self, field, surface_classifier, precision="double", flux_label=None):
        super().__init__()
        self.dtype = _dtype_from_precision(precision)
        if flux_label is not None and self.dtype != np.float64:
            raise ValueError(
                "a flux label is tabulated for collisional tracing, which runs "
                "in double precision; pass precision='double'"
            )
        self.field = field
        self.surface_classifier = surface_classifier
        self.has_flux_label = flux_label is not None
        rrange, phirange, zrange, quad_info = cartesian_interpolant(
            field, surface_classifier, flux_label=flux_label, dtype=self.dtype
        )
        self._set_table(quad_info, (rrange, phirange, zrange))

    def _expected_ncols(self):
        return 8 if self.has_flux_label else 7

    @property
    def rrange(self):
        return self._ranges[0]

    @property
    def phirange(self):
        return self._ranges[1]

    @property
    def zrange(self):
        return self._ranges[2]

    @property
    def precision(self):
        return "single" if self.dtype == np.float32 else "double"
