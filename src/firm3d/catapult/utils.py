__all__ = [
    "boozer_1d_radial_cells",
    "boozer_interpolant",
    "cartesian_interpolant",
    "field_eval_lock",
    "field_warm_lock",
    "warm_mpi_collective_quantities",
]


import threading
import weakref

import numpy as np

from firm3d.field.boozermagneticfield import (
    _capture_source_quantity_token,
    _record_interpolated_quantity_generation,
)

_SAW_INTERP_STATUS_ATTRS = (
    "status_G",
    "status_iota",
    "status_modB",
    "status_modB_derivs",
    "status_dGds",
    "status_I",
    "status_dIds",
    "status_diotads",
)

# Per-equilibrium locks serialize stateful ``field.set_points()`` evaluations
# across concurrent table builds and tracing setup without blocking unrelated
# equilibria. Lock order is field_warm_lock -> field_eval_lock -> _CACHE_LOCK.
_FIELD_LOCKS = weakref.WeakKeyDictionary()
_FIELD_LOCKS_GUARD = threading.Lock()
_FALLBACK_FIELD_LOCK = threading.RLock()
_FIELD_WARM_LOCKS = weakref.WeakKeyDictionary()
_FIELD_WARM_LOCKS_GUARD = threading.Lock()
_FALLBACK_WARM_LOCK = threading.RLock()


def field_eval_lock(field):
    """Return a per-equilibrium RLock for cooperative GPU/setup ``set_points()``."""
    with _FIELD_LOCKS_GUARD:
        try:
            lock = _FIELD_LOCKS.get(field)
            if lock is None:
                lock = threading.RLock()
                _FIELD_LOCKS[field] = lock
            return lock
        except TypeError:
            return _FALLBACK_FIELD_LOCK


def field_warm_lock(field):
    """Return the lock that serializes cold MPI warm-up for this field."""
    with _FIELD_WARM_LOCKS_GUARD:
        try:
            lock = _FIELD_WARM_LOCKS.get(field)
            if lock is None:
                lock = threading.RLock()
                _FIELD_WARM_LOCKS[field] = lock
            return lock
        except TypeError:
            return _FALLBACK_WARM_LOCK


def _has_mpi_comm(field):
    return hasattr(field, "has_mpi_comm") and bool(field.has_mpi_comm())


def _warm_source_mpi_quantities(field, status_attrs):
    source = getattr(field, "_interpolated_source", None)
    if source is None:
        return
    with field_eval_lock(field):
        cold = tuple(attr for attr in status_attrs if not getattr(field, attr, True))
    if cold:
        _warm_table_quantities(source, cold)


def _warm_table_quantities(field, status_attrs):
    if _has_mpi_comm(field):
        warm_mpi_collective_quantities(field, status_attrs)
    else:
        _warm_source_mpi_quantities(field, status_attrs)


def warm_mpi_collective_quantities(field, status_attrs):
    r"""
    Warm cold MPI-collective quantities on ``field`` before taking its lock.

    One thread builds a cold interpolant outside ``field_eval_lock(field)``
    and publishes it under that lock. Callers may then hold the evaluation
    lock across ``field.set_points(...)`` and the warm reads.

    Args:
        field: A ``BoozerMagneticField``; fields without an MPI communicator
            are left untouched.
        status_attrs: Names of the ``status_*`` attributes the caller is about
            to read, e.g. ``("status_modB", "status_G")``.
    """
    if not _has_mpi_comm(field):
        return
    with field_warm_lock(field):
        for attr in status_attrs:
            with field_eval_lock(field):
                already_warm = bool(getattr(field, attr, True))
            if already_warm:
                continue
            # A native callback may read a nested interpolant on only part of
            # the rank group. Complete its collectives before building here.
            _warm_source_mpi_quantities(field, (attr,))
            method = attr[len("status_") :]
            if hasattr(field, "build_detached_interpolant") and hasattr(
                field, "commit_interpolant"
            ):
                token = _capture_source_quantity_token(field, attr)
                built = field.build_detached_interpolant(method)
                if built is not None:
                    with field_eval_lock(field):
                        if not bool(getattr(field, attr, True)):
                            field.commit_interpolant(method, built)
                            _record_interpolated_quantity_generation(field, attr, token)
            else:
                getattr(field, method)()


def boozer_1d_radial_cells(field, ns, quantity="psip", srange=(0.0, 1.0)):
    r"""
    Tabulate a 1D radial Boozer quantity as contiguous spline cells.

    Evaluates ``quantity`` on the ``3*ns + 1`` uniformly spaced radial grid
    points over ``srange`` at ``(s, 0, 0)`` and packs the values into ``ns``
    overlapping cells of four nodes each, the layout the GPU WBA kernels read.

    Args:
        field: A BoozerMagneticField, evaluated at ``(s, 0, 0)``.
        ns: Number of radial cells; must be a positive integer.
        quantity: Name of the quantity to evaluate, ``"psip"`` or ``"I"``.
        srange: Pair ``(s_min, s_max)`` matching the 3D table's radial domain.

    Returns:
        A contiguous ``(ns, 4)`` float64 array of the cell node values.
    """
    if isinstance(ns, bool) or not isinstance(ns, (int, np.integer)):
        raise TypeError(f"ns must be an integer, got {type(ns).__name__}")
    ns = int(ns)
    if ns < 1:
        raise ValueError(f"ns must be at least 1, got {ns}")
    s_min, s_max = float(srange[0]), float(srange[1])
    if not (np.isfinite(s_min) and np.isfinite(s_max) and s_max > s_min):
        raise ValueError(f"srange must be finite with s_max > s_min, got {srange!r}")

    s_grid = np.linspace(s_min, s_max, 3 * ns + 1, dtype=np.float64)
    points = np.zeros((s_grid.size, 3), dtype=np.float64)
    points[:, 0] = s_grid
    _warm_table_quantities(field, (f"status_{quantity}",))
    with field_eval_lock(field):
        field.set_points(points)
        vals = np.asarray(getattr(field, quantity)(), dtype=np.float64).reshape(-1)

    expected = 3 * ns + 1
    if vals.shape != (expected,):
        raise ValueError(
            f"{quantity}() returned {vals.size} values for {expected} radial "
            "grid points"
        )
    if not np.all(np.isfinite(vals)):
        raise ValueError(
            f"{quantity}() returned NaN or infinite values on the radial grid"
        )
    return np.ascontiguousarray(
        np.lib.stride_tricks.sliding_window_view(vals, 4)[::3], dtype=np.float64
    )


def _grid3(x1, x2, x3):
    r"""
    The tensor-product grid of three coordinate vectors.

    Returns an ``(n1*n2*n3, 3)`` array whose row ``i*n2*n3 + j*n3 + k`` is
    ``(x1[i], x2[j], x3[k])``, the ordering the kernels use.
    """
    return np.stack(
        np.broadcast_arrays(
            np.asarray(x1, dtype=np.float64)[:, None, None],
            np.asarray(x2, dtype=np.float64)[None, :, None],
            np.asarray(x3, dtype=np.float64)[None, None, :],
        ),
        axis=-1,
    ).reshape(-1, 3)


def _repack_cells(quad_info, n1, n2, n3, dtype):
    r"""
    Reorder a tensor-product table for the device's per-cell access.

    ``quad_info`` is an ``((3*n1+1)*(3*n2+1)*(3*n3+1), ncols)`` table whose
    first three axes are the spline grid. The result is
    ``(n1*n2*n3, ncols, 64)``: cell-major, then feature, then the 4x4x4 spline
    nodes of that cell in ``16*i + 4*j + k`` order. It is a pure permutation,
    exact in either precision.
    """
    quad_info = np.asarray(quad_info)
    if n1 < 0 or n2 < 0 or n3 < 0:
        raise ValueError(f"cell counts must be non-negative, got ({n1}, {n2}, {n3})")
    n1_pts, n2_pts, n3_pts = 3 * n1 + 1, 3 * n2 + 1, 3 * n3 + 1
    if quad_info.ndim != 2 or quad_info.shape[0] != n1_pts * n2_pts * n3_pts:
        raise ValueError(
            f"quad_info must have shape ({n1_pts * n2_pts * n3_pts}, ncols), "
            f"got {quad_info.shape}"
        )
    ncols = quad_info.shape[1]
    if n1 == 0 or n2 == 0 or n3 == 0:
        return np.empty((0, ncols, 64), dtype=dtype)
    grid = quad_info.reshape(n1_pts, n2_pts, n3_pts, ncols)
    windows = np.lib.stride_tricks.sliding_window_view(grid, (4, 4, 4), axis=(0, 1, 2))
    cells = windows[::3, ::3, ::3].reshape(n1 * n2 * n3, ncols, 64)
    # Round through float64 first, as the original per-cell packing did; a
    # direct longdouble-to-float32 cast can round differently.
    return np.ascontiguousarray(cells, dtype=np.float64).astype(dtype)


def _boozer_orbit_status_attrs(vacuum, no_K):
    attrs = ("status_G", "status_iota", "status_modB", "status_modB_derivs")
    if not vacuum:
        attrs += ("status_I", "status_dGds", "status_dIds")
        if not no_K:
            attrs += ("status_K", "status_K_derivs")
    return attrs


def boozer_interpolant(
    field, nfp, ns, ntheta, nzeta, vacuum=False, dtype=np.float64, no_K=False
):
    r"""
    Set up a Boozer vacuum interpolant for tracing.

    Args:
        field: BoozerMagneticField object
        nfp: Integer, number of field periods in the device
        ns, ntheta, nzeta: Integer, number of cells in s, theta, zeta
            to use for interpolation
        vacuum: Whether to use the vacuum approximation (G=const, I=0, K=0).
        dtype: Numpy dtype of the returned table.
        no_K: Whether to set K and its derivatives to zero instead of evaluating
            them, as required for ``field_type == "nok"`` equilibria.

    Returns:
        srange : (s_start, s_end, number of grid points in s for interpolation)
        trange : same as srange, but for theta
        zrange : same as srange, but for zeta
        cell_quad_pts : The interpolant data, shape
            ``(n_cells, n_features, 64)``: cell-major, then the features
            modB, dmodBds, dmodBdtheta, dmodBdzeta, G, iota (with dGds, I,
            dIds, K, K_derivs added for a finite-beta field), then the 64
            spline nodes of that cell.
        maximum observed J at grid points, useful for rejection sampling
    """
    srange = (0, 1.0, 3 * ns + 1)
    trange = (0, np.pi, 3 * ntheta + 1)
    zrange = (0, 2 * np.pi / nfp, 3 * nzeta + 1)

    s_grid = np.linspace(srange[0], srange[1], srange[2], dtype=np.float64)
    theta_grid = np.linspace(trange[0], trange[1], trange[2], dtype=np.float64)
    zeta_grid = np.linspace(zrange[0], zrange[1], zrange[2], dtype=np.float64)

    quad_pts = _grid3(s_grid, theta_grid, zeta_grid)

    _warm_table_quantities(field, _boozer_orbit_status_attrs(vacuum, no_K))
    with field_eval_lock(field):
        field.set_points(quad_pts)

        # Quantities to interpolate
        G = field.G()
        iota = field.iota()
        modB = field.modB()
        modB_derivs = field.modB_derivs()

        if vacuum:
            # Vacuum approximation: G=const, I=0, K=0. Avoid querying field.I(),
            # which is uninitialized on vacuum fields reloaded from JSON.
            I = np.zeros_like(G)
            quad_info = np.hstack((modB, modB_derivs, G, iota))

        elif no_K:
            # No-K approximation: keep G and I, but do not evaluate K, which may
            # not even be available for a "nok" equilibrium.
            I = field.I()
            dGds = field.dGds()
            dIds = field.dIds()
            K = np.zeros_like(modB)
            K_derivs = np.zeros((modB.shape[0], 2), dtype=modB.dtype)
            quad_info = np.hstack(
                (modB, modB_derivs, G, dGds, I, dIds, iota, K, K_derivs)
            )

        else:
            # Full guiding center equations: include I and K
            I = field.I()
            dGds = field.dGds()
            dIds = field.dIds()
            K = field.K()
            K_derivs = field.K_derivs()
            quad_info = np.hstack(
                (modB, modB_derivs, G, dGds, I, dIds, iota, K, K_derivs)
            )

    if not np.all(np.isfinite(quad_info)):
        raise ValueError(
            "Tabulated GPU Boozer field contains NaN or infinite values; "
            "check the source field for singularities (e.g., s = 0) or invalid bounds."
        )

    # calculate max J for sampling
    J = (G + iota * I) / (modB**2)

    # reorder for device memory acceesses
    # print("reordering interpolant data from device accesses")
    s_ncells = int((srange[2] - 1) / 3)
    t_ncells = int((trange[2] - 1) / 3)
    z_ncells = int((zrange[2] - 1) / 3)

    cell_quad_pts = _repack_cells(quad_info, s_ncells, t_ncells, z_ncells, dtype)
    if not np.all(np.isfinite(cell_quad_pts)):
        raise ValueError(
            "Tabulated GPU Boozer field contains NaN or infinite values in "
            f"{np.dtype(dtype).name}; check field magnitude or precision."
        )
    return srange, trange, zrange, cell_quad_pts, np.max(J)


def boozer_saw_interpolant(field, nfp, ns, ntheta, nzeta, dtype=np.float64):
    r"""
    Set up a Boozer vacuum interpolant for tracing.

    Args:
        field: BoozerMagneticField object
        nfp: Integer, number of field periods in the device
        ns, ntheta, nzeta: Integer, number of cells in s, theta, zeta
            to use for interpolation

    Returns:
        srange : (s_start, s_end, number of grid points in s for interpolation)
        trange : same as srange, but for theta
        zrange : same as srange, but for zeta
        cell_quad_pts : The interpolant data, shape
            ``(n_cells, n_features, 64)``: cell-major, then the features
            modB, dmodBds, dmodBdtheta, dmodBdzeta, G, dGds, I, dIds, iota,
            diotads, then the 64 spline nodes of that cell.
        maximum observed J at grid points, useful for rejection sampling
    """

    srange = (0, 1.0, 3 * ns + 1)
    trange = (0, np.pi, 3 * ntheta + 1)
    zrange = (0, 2 * np.pi / nfp, 3 * nzeta + 1)

    s_grid = np.linspace(srange[0], srange[1], srange[2], dtype=np.float64)
    theta_grid = np.linspace(trange[0], trange[1], trange[2], dtype=np.float64)
    zeta_grid = np.linspace(zrange[0], zrange[1], zrange[2], dtype=np.float64)

    quad_pts = _grid3(s_grid, theta_grid, zeta_grid)

    _warm_table_quantities(field, _SAW_INTERP_STATUS_ATTRS)
    with field_eval_lock(field):
        field.set_points(quad_pts)

        # Quantities to interpolate
        G = field.G()
        iota = field.iota()
        modB = field.modB()
        modB_derivs = field.modB_derivs()
        dGds = field.dGds()
        I = field.I()
        dIds = field.dIds()
        diotads = field.diotads()
    quad_info = np.hstack((modB, modB_derivs, G, dGds, I, dIds, iota, diotads))

    if not np.all(np.isfinite(quad_info)):
        raise ValueError(
            "Tabulated GPU SAW equilibrium field contains NaN or infinite values; "
            "check the source field for singularities or invalid bounds."
        )

    # calculate max J for sampling
    J = (G + iota * I) / (modB**2)

    # reorder for device memory acceesses
    # print("reordering interpolant data from device accesses")
    s_ncells = int((srange[2] - 1) / 3)
    t_ncells = int((trange[2] - 1) / 3)
    z_ncells = int((zrange[2] - 1) / 3)

    cell_quad_pts = _repack_cells(quad_info, s_ncells, t_ncells, z_ncells, dtype)
    if not np.all(np.isfinite(cell_quad_pts)):
        raise ValueError(
            "Tabulated GPU Boozer field contains NaN or infinite values in "
            f"{np.dtype(dtype).name}; check field magnitude or precision."
        )
    return srange, trange, zrange, cell_quad_pts, np.max(J)


def cartesian_interpolant(field, surface_classifier, flux_label=None, dtype=np.float64):
    r"""
    Set up a Cartesian (cylindrical) interpolant for GPU tracing.

    Args:
        field: InterpolatedField object (simsopt) defined in cylindrical
            coordinates with ``r_range``, ``phi_range``, and ``z_range``
            attributes.
        surface_classifier: SurfaceClassifier object used to evaluate the
            signed distance to the plasma boundary at each grid point.
        flux_label: Optional callable mapping an ``(N, 3)`` array of
            cylindrical points ``(r, phi, z)`` to ``N`` values of the flux
            label ``s`` that thermal profiles are parametrized by.  Required
            for collisional tracing; the values are appended as an extra
            interpolant column.  The callable must return finite values on
            the whole grid box, including outside the last closed flux
            surface.

    Returns:
        r_range : (r_start, r_end, number of grid points in r)
        phi_range : (phi_start, phi_end, number of grid points in phi)
        z_range : (z_start, z_end, number of grid points in z)
        cell_quad_pts : Interpolant data reordered for GPU access, shape
            ``(n_cells, n_features, 64)``: cell-major, then the features
            (the magnetic field, the gradient of |B|, the signed distance
            function, and, when ``flux_label`` is given, the flux label),
            then the 64 spline nodes of that cell.
    """

    r_range = (field.r_range[0], field.r_range[1], 3 * field.r_range[2] + 1)
    phi_range = (field.phi_range[0], field.phi_range[1], 3 * field.phi_range[2] + 1)
    z_range = (field.z_range[0], field.z_range[1], 3 * field.z_range[2] + 1)

    r_grid = np.linspace(r_range[0], r_range[1], r_range[2], dtype=np.float64)
    phi_grid = np.linspace(phi_range[0], phi_range[1], phi_range[2], dtype=np.float64)
    z_grid = np.linspace(z_range[0], z_range[1], z_range[2], dtype=np.float64)

    quad_pts = _grid3(r_grid, phi_grid, z_grid)

    field.set_points_cyl(quad_pts)

    # Quantities to interpolate
    B = field.B_cyl()
    GradAbsB = field.GradAbsB_cyl()

    signed_dist_vals = surface_classifier.evaluate_rphiz(quad_pts)

    if flux_label is None:
        quad_info = np.hstack((B, GradAbsB, signed_dist_vals))
    else:
        s_vals = np.asarray(flux_label(quad_pts), dtype=float).reshape(-1)
        if s_vals.shape[0] != quad_pts.shape[0]:
            raise ValueError(
                f"flux_label returned {s_vals.shape[0]} values for "
                f"{quad_pts.shape[0]} grid points"
            )
        if not np.all(np.isfinite(s_vals)):
            raise ValueError(
                "flux_label returned non-finite values on the interpolation "
                "grid; extend it smoothly beyond the last closed flux surface "
                "(values above 1 are clamped by the profile lookup)"
            )
        quad_info = np.hstack((B, GradAbsB, signed_dist_vals, s_vals[:, None]))

    # reorder for device memory accesses
    # print("reordering interpolant data form device accesses")
    r_ncells = int((r_range[2] - 1) / 3)
    phi_ncells = int((phi_range[2] - 1) / 3)
    z_ncells = int((z_range[2] - 1) / 3)

    cell_quad_pts = _repack_cells(quad_info, r_ncells, phi_ncells, z_ncells, dtype)

    return r_range, phi_range, z_range, cell_quad_pts
