#pragma once

// Single-source interpolation core shared by the CPU interpolant
// (regular_grid_interpolant_3d_impl.h) and the CUDA tracing kernels
// (cuda_kernel.cu).
//
// This header must stay pure C++17: no <cuda_runtime.h>, no pybind11. The
// CUDA/host split is detected only through __CUDACC__, which nvcc defines for
// every translation unit it compiles. It deliberately does not use USE_CUDA:
// CMakeLists.txt defines that macro globally, including for host C++
// translation units, so guarding on it would put __host__/__device__ into
// plain g++ code.
//
// Everything templated on T keeps float instantiations free of double
// arithmetic: literals are written as static_cast<T>(...) / T(...) so that a
// T = float instantiation never promotes to double.

#ifdef __CUDACC__
#define FIRM3D_INTERP_HD __host__ __device__ __forceinline__
#else
#define FIRM3D_INTERP_HD inline
#endif

namespace firm3d {

// Floating-point-to-int conversion with a defined result for every input.
// A bare static_cast<int>(NaN/Inf/out-of-range) is undefined behaviour, so
// clamp in the floating-point domain first. The upper bound leaves 128 units
// of headroom, so float's rounded INT_MAX (2^31) is still outside the cast.
template <typename T>
FIRM3D_INTERP_HD int safe_int_cast(T raw) {
    if (!(raw == raw))  // NaN
        return 0;
    constexpr int int_min = (-2147483647 - 1);
    constexpr int int_max = 2147483647;
    const T lo = static_cast<T>(int_min);
    const T hi_safe = static_cast<T>(int_max - 128);
    if (raw <= lo)
        return int_min;
    if (raw >= hi_safe)
        return static_cast<int>(hi_safe);
    return static_cast<int>(raw);
}

// A 1D uniform grid with n_cells cells of size (max-min)/n_cells.
// inv_h is stored so callers that already have a precomputed 1/h (the CUDA
// kernels read it from constant memory) reproduce their own rounding.
template <typename T>
struct Grid1D {
    T min;
    T max;
    int n_cells;
    T inv_h;

    FIRM3D_INTERP_HD Grid1D(T lo, T hi, int cells)
        : min(lo),
          max(hi),
          n_cells(cells),
          inv_h(static_cast<T>(cells) / (hi - lo)) {}

    FIRM3D_INTERP_HD Grid1D(T lo, T hi, int cells, T inv)
        : min(lo), max(hi), n_cells(cells), inv_h(inv) {}
};

// Cell index and the position inside that cell. u is measured from the first
// knot of the cell in knot spacings, so the four cubic knots sit at
// u = 0, 1, 2, 3. (A degree-3 cell spans three knot spacings.)
template <typename T>
struct AxisSample {
    int cell;
    T u;
};

// Unclamped cell index. Negative or >= n_cells means out of bounds.
template <typename T>
FIRM3D_INTERP_HD int cell_id(const Grid1D<T>& grid, T x) {
    return safe_int_cast<T>((x - grid.min) * grid.inv_h);
}

// Cell index clamped to [0, n_cells-1] plus the local coordinate. This is the
// convention both the CPU interpolant (out_of_bounds_ok) and the CUDA kernels
// use: points outside the grid are evaluated by extrapolating the nearest
// boundary cell.
template <typename T>
FIRM3D_INTERP_HD AxisSample<T> axis_sample(const Grid1D<T>& grid, T x) {
    const T raw = (x - grid.min) * grid.inv_h;
    int cell = safe_int_cast<T>(raw);
    cell = cell < 0 ? 0 : (cell >= grid.n_cells ? grid.n_cells - 1 : cell);
    return AxisSample<T>{cell, (raw - static_cast<T>(cell)) * static_cast<T>(3)};
}

// Cubic Lagrange weights on the unit-spaced knots 0,1,2,3 evaluated at u.
template <typename T>
struct Cubic4 {
    T w[4];
};

template <typename T>
FIRM3D_INTERP_HD Cubic4<T> cubic4(T u) {
    const T sixth = static_cast<T>(1) / static_cast<T>(6);
    const T half = static_cast<T>(1) / static_cast<T>(2);
    const T u1 = u - static_cast<T>(1);
    const T u2 = u - static_cast<T>(2);
    const T u3 = u - static_cast<T>(3);
    Cubic4<T> c;
    c.w[0] = -sixth * u1 * u2 * u3;
    c.w[1] = half * u * u2 * u3;
    c.w[2] = -half * u * u1 * u3;
    c.w[3] = sixth * u * u1 * u2;
    return c;
}

// Layout policies for one cell's 4x4x4 knots.
//   CellAoS:   cell[knot * value_size + component] (CPU local_vals_flat)
//   CellSoA64: cell[component * 64 + knot]         (CUDA quad table)
// Both index() signatures take value_size so interp_cell can be shared.
struct CellAoS {
    FIRM3D_INTERP_HD static int index(int i, int j, int k, int c, int value_size) {
        return (i * 16 + j * 4 + k) * value_size + c;
    }
};

struct CellSoA64 {
    FIRM3D_INTERP_HD static int index(int i, int j, int k, int c, int) {
        return c * 64 + i * 16 + j * 4 + k;
    }
};

// Evaluate one cubic cell:
//   out[c] = sum_{i,j,k} wx[i] * wy[j] * wz[k] * cell[i,j,k,c]
// The nesting (k, then j, then i) matches the original CPU kernel, so the
// CPU results stay within a few ulp of what they were before this header.
template <typename Layout, typename T, int VS>
FIRM3D_INTERP_HD void interp_cell(T* out, const T* cell, const Cubic4<T>& wx,
                           const Cubic4<T>& wy, const Cubic4<T>& wz) {
    T sumi[VS];
    for (int c = 0; c < VS; ++c) sumi[c] = static_cast<T>(0);
    for (int i = 0; i < 4; ++i) {
        T sumj[VS];
        for (int c = 0; c < VS; ++c) sumj[c] = static_cast<T>(0);
        for (int j = 0; j < 4; ++j) {
            T sumk[VS];
            for (int c = 0; c < VS; ++c) sumk[c] = static_cast<T>(0);
            for (int k = 0; k < 4; ++k) {
                const T wk = wz.w[k];
                for (int c = 0; c < VS; ++c)
                    sumk[c] += cell[Layout::index(i, j, k, c, VS)] * wk;
            }
            const T wj = wy.w[j];
            for (int c = 0; c < VS; ++c) sumj[c] += sumk[c] * wj;
        }
        const T wi = wx.w[i];
        for (int c = 0; c < VS; ++c) sumi[c] += sumj[c] * wi;
    }
    for (int c = 0; c < VS; ++c) out[c] = sumi[c];
}

}  // namespace firm3d
