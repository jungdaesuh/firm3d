__all__ = ["boozer_interpolant", "cartesian_interpolant"]


import threading
import weakref

import numpy as np

# Per-equilibrium locks serialize stateful ``field.set_points()`` evaluations
# across concurrent table builds and tracing setup without blocking unrelated
# equilibria. Lock order against ``_device_backend._CACHE_LOCK`` is always
# field_eval_lock -> _CACHE_LOCK (never inverted).
_FIELD_LOCKS = weakref.WeakKeyDictionary()
_FIELD_LOCKS_GUARD = threading.Lock()
_FALLBACK_FIELD_LOCK = threading.RLock()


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
