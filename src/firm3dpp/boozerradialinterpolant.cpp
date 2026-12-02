#include "boozerradialinterpolant.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <math.h>
#include <new>
#include <stdexcept>
#include <vector>
#include "xtensor-python/pyarray.hpp"
typedef xt::pyarray<double> Array;
#include <xtensor/xview.hpp>
#include "simdhelpers.h"
#include <cstdio>
#include <iostream>
#include <string>
#include <xsimd/xsimd.hpp>

namespace xs = xsimd;
#define ANGLE_RECOMPUTE 10

namespace {
using AlignedVec = std::vector<double, xs::aligned_allocator<double, XSIMD_DEFAULT_ALIGNMENT>>;

std::size_t checked_aligned_stride(std::size_t num_modes, std::size_t simd_size, std::size_t tile_pts) {
    const std::size_t max_elems = std::numeric_limits<std::size_t>::max() / sizeof(double);
    if (num_modes > max_elems - (simd_size - 1)) {
        throw std::bad_alloc();
    }
    const std::size_t stride = ((num_modes + simd_size - 1) / simd_size) * simd_size;
    if (tile_pts > 0 && stride > max_elems / tile_pts) {
        throw std::bad_alloc();
    }
    return stride;
}

void validate_2d_c_array(
    const Array& arr, std::size_t num_surf, std::size_t num_modes,
    const char* name, bool require_writable = false) {
    if (arr.dimension() != 2 || arr.shape(0) != num_surf || arr.shape(1) != num_modes) {
        throw std::invalid_argument(std::string(name) + " must be a 2D array of shape (num_surf, num_modes)");
    }
    PyArrayObject* pyarr = reinterpret_cast<PyArrayObject*>(arr.ptr());
    if (require_writable && !PyArray_ISWRITEABLE(pyarr)) {
        throw std::invalid_argument(std::string(name) + " must be writable");
    }
    if (num_surf == 0 || num_modes == 0) {
        return;
    }
    if (reinterpret_cast<std::uintptr_t>(PyArray_DATA(pyarr)) % alignof(double) != 0) {
        throw std::invalid_argument(std::string(name) + " data pointer must be double-aligned");
    }
    const npy_intp* bstrides = PyArray_STRIDES(pyarr);
    const npy_intp elem_bytes = static_cast<npy_intp>(sizeof(double));
    if ((num_modes > 1 && bstrides[1] != elem_bytes) ||
        (num_surf > 1 && bstrides[0] != static_cast<npy_intp>(num_modes) * elem_bytes)) {
        throw std::invalid_argument(std::string(name) + " must be C-contiguous with sizeof(double) byte strides");
    }
}

std::pair<std::uintptr_t, std::uintptr_t> array_byte_bounds(const Array& arr) {
    PyArrayObject* p = reinterpret_cast<PyArrayObject*>(arr.ptr());
    const int ndim = PyArray_NDIM(p);
    const npy_intp* dims = PyArray_DIMS(p);
    const npy_intp* strides = PyArray_STRIDES(p);
    std::ptrdiff_t lo = 0;
    std::ptrdiff_t hi = 0;
    for (int d = 0; d < ndim; ++d) {
        if (dims[d] == 0) {
            return {0, 0};
        }
        const std::ptrdiff_t span = (dims[d] - 1) * strides[d];
        if (span < 0) {
            lo += span;
        } else {
            hi += span;
        }
    }
    const std::uintptr_t base = reinterpret_cast<std::uintptr_t>(PyArray_DATA(p));
    const std::uintptr_t item = static_cast<std::uintptr_t>(PyArray_ITEMSIZE(p));
    return {
        static_cast<std::uintptr_t>(base + lo),
        static_cast<std::uintptr_t>(base + hi) + item
    };
}

bool arrays_may_overlap(const Array& a, const Array& b) {
    auto ra = array_byte_bounds(a);
    auto rb = array_byte_bounds(b);
    if (ra.first == ra.second || rb.first == rb.second) {
        return false;
    }
    return ra.first < rb.second && rb.first < ra.second;
}

// Signed-stride view over a 1D float64 NumPy array so positive, zero, and
// negative strides are indexed with defined signed byte arithmetic rather than
// xtensor's unsigned index conversion.
struct Strided1DView {
    const char* base = nullptr;
    std::ptrdiff_t byte_stride = 0;

    double operator[](std::size_t idx) const noexcept {
        return *reinterpret_cast<const double*>(
            base + static_cast<std::ptrdiff_t>(idx) * byte_stride);
    }
};

Strided1DView make_strided_1d_view(const Array& arr, std::size_t min_len, const char* name) {
    if (arr.dimension() != 1 || arr.shape(0) < min_len) {
        throw std::invalid_argument(std::string(name) + " must be a 1D array of sufficient length");
    }
    PyArrayObject* pyarr = reinterpret_cast<PyArrayObject*>(arr.ptr());
    const npy_intp bstride = PyArray_STRIDE(pyarr, 0);
    if (arr.shape(0) > 1 && (bstride % static_cast<npy_intp>(sizeof(double)) != 0)) {
        throw std::invalid_argument(std::string(name) + " byte stride must be a multiple of sizeof(double)");
    }
    const char* data_ptr = reinterpret_cast<const char*>(PyArray_DATA(pyarr));
    if (min_len > 0 && (reinterpret_cast<std::uintptr_t>(data_ptr) % alignof(double) != 0)) {
        throw std::invalid_argument(std::string(name) + " data pointer must be double-aligned");
    }
    return Strided1DView{data_ptr, static_cast<std::ptrdiff_t>(bstride)};
}
}  // namespace

void compute_kmnc_kmns(Array& kmnc, Array& kmns, Array& rmnc, Array& drmncds, Array& zmns, Array& dzmnsds,\
    Array& numns, Array& dnumnsds, Array& bmnc,\
    Array& rmns, Array& drmnsds, Array& zmnc, Array& dzmncds,\
    Array& numnc, Array& dnumncds, Array& bmns,\
    Array& iota, Array& G, Array& I, Array& xm, Array& xn, Array& thetas, Array& zetas) {

    if (rmnc.dimension() != 2 || thetas.dimension() != 1) {
        throw std::invalid_argument("invalid array dimensionality for compute_kmnc_kmns");
    }
    std::size_t num_modes = rmnc.shape(1);
    std::size_t num_surf = rmnc.shape(0);
    std::size_t num_points = thetas.shape(0);
    validate_2d_c_array(kmnc, num_surf, num_modes, "kmnc", /*require_writable=*/true);
    validate_2d_c_array(kmns, num_surf, num_modes, "kmns", /*require_writable=*/true);
    validate_2d_c_array(rmnc, num_surf, num_modes, "rmnc");
    validate_2d_c_array(drmncds, num_surf, num_modes, "drmncds");
    validate_2d_c_array(zmns, num_surf, num_modes, "zmns");
    validate_2d_c_array(dzmnsds, num_surf, num_modes, "dzmnsds");
    validate_2d_c_array(numns, num_surf, num_modes, "numns");
    validate_2d_c_array(dnumnsds, num_surf, num_modes, "dnumnsds");
    validate_2d_c_array(bmnc, num_surf, num_modes, "bmnc");
    validate_2d_c_array(rmns, num_surf, num_modes, "rmns");
    validate_2d_c_array(drmnsds, num_surf, num_modes, "drmnsds");
    validate_2d_c_array(zmnc, num_surf, num_modes, "zmnc");
    validate_2d_c_array(dzmncds, num_surf, num_modes, "dzmncds");
    validate_2d_c_array(numnc, num_surf, num_modes, "numnc");
    validate_2d_c_array(dnumncds, num_surf, num_modes, "dnumncds");
    validate_2d_c_array(bmns, num_surf, num_modes, "bmns");
    const Strided1DView xm_view = make_strided_1d_view(xm, num_modes, "xm");
    const Strided1DView xn_view = make_strided_1d_view(xn, num_modes, "xn");
    const Strided1DView thetas_view = make_strided_1d_view(thetas, num_points, "thetas");
    const Strided1DView zetas_view = make_strided_1d_view(zetas, num_points, "zetas");
    const Strided1DView iota_view = make_strided_1d_view(iota, num_surf, "iota");
    const Strided1DView G_view = make_strided_1d_view(G, num_surf, "G");
    const Strided1DView I_view = make_strided_1d_view(I, num_surf, "I");
    if (num_modes == 0 || num_surf == 0 || num_points == 0) {
        return;
    }

    const Array* all_inputs[] = {
        &rmnc, &drmncds, &zmns, &dzmnsds, &numns, &dnumnsds, &bmnc,
        &rmns, &drmnsds, &zmnc, &dzmncds, &numnc, &dnumncds, &bmns,
        &iota, &G, &I, &xm, &xn, &thetas, &zetas
    };
    if (arrays_may_overlap(kmnc, kmns)) {
        throw std::invalid_argument("kmnc and kmns must not overlap in memory");
    }
    for (const Array* inp : all_inputs) {
        if (arrays_may_overlap(kmnc, *inp) || arrays_may_overlap(kmns, *inp)) {
            throw std::invalid_argument("kmnc/kmns outputs must not overlap input arrays");
        }
    }

    constexpr std::size_t simd_size = xsimd::simd_type<double>::size;
    constexpr std::size_t tile_pts = 32;
    const std::size_t stride = checked_aligned_stride(num_modes, simd_size, tile_pts);
    AlignedVec sin_tile(tile_pts * stride, 0.);
    AlignedVec cos_tile(tile_pts * stride, 0.);
    double zeta_tile[tile_pts] = {};
    AlignedVec xm_local(stride, 0.);
    AlignedVec xn_local(stride, 0.);
    std::vector<std::size_t> zero_mode_indices;
    for (std::size_t im = 0; im < num_modes; ++im) {
        xm_local[im] = xm_view[im];
        xn_local[im] = xn_view[im];
        if (xm_local[im] == 0.0 && xn_local[im] == 0.0) {
            zero_mode_indices.push_back(im);
        }
    }

    double* kmnc_array = kmnc.data();
    double* kmns_array = kmns.data();

    const double* rmnc_array = rmnc.data();
    const double* drmncds_array = drmncds.data();
    const double* zmns_array = zmns.data();
    const double* dzmnsds_array = dzmnsds.data();
    const double* numns_array = numns.data();
    const double* dnumnsds_array = dnumnsds.data();
    const double* bmnc_array = bmnc.data();
    const double* rmns_array = rmns.data();
    const double* drmnsds_array = drmnsds.data();
    const double* zmnc_array = zmnc.data();
    const double* dzmncds_array = dzmncds.data();
    const double* numnc_array = numnc.data();
    const double* dnumncds_array = dnumncds.data();
    const double* bmns_array = bmns.data();

    const double* xm_array = xm_local.data();
    const double* xn_array = xn_local.data();

    const double two_pi2 = 2.0 * M_PI * M_PI;
    const double four_pi2 = 4.0 * M_PI * M_PI;
    const bool use_omp = (num_surf > 1)
        && (static_cast<double>(num_surf)
            * static_cast<double>(num_points)
            * static_cast<double>(num_modes) >= 65536.0);

    #pragma omp parallel if (use_omp)
    {
        for (std::size_t ip0 = 0; ip0 < num_points; ip0 += tile_pts) {
            const std::size_t ntile = std::min(tile_pts, num_points - ip0);

            #pragma omp for schedule(static)
            for (std::size_t t = 0; t < ntile; ++t) {
                const std::size_t ip = ip0 + t;
                const double theta_val = thetas_view[ip];
                const double zeta_val = zetas_view[ip];
                zeta_tile[t] = zeta_val;
                const simd_t theta(theta_val);
                const simd_t zeta(zeta_val);
                double* sin_row = &sin_tile[t * stride];
                double* cos_row = &cos_tile[t * stride];

                std::size_t im = 0;
                for (; im + simd_size <= num_modes; im += simd_size) {
                    xs::batch<double, simd_size> b_sin, b_cos, b_xm, b_xn;
                    b_xm = xs::load_aligned(&xm_array[im]);
                    b_xn = xs::load_aligned(&xn_array[im]);
                    sincos(xs::fms(b_xm, theta, b_xn * zeta), b_sin, b_cos);
                    b_sin.store_aligned(&sin_row[im]);
                    b_cos.store_aligned(&cos_row[im]);
                }
                for (; im < num_modes; ++im) {
                    const double ang = xm_array[im] * theta_val - xn_array[im] * zeta_val;
                    sin_row[im] = std::sin(ang);
                    cos_row[im] = std::cos(ang);
                }
            }

            #pragma omp for schedule(static)
            for (std::size_t isurf = 0; isurf < num_surf; ++isurf) {
                const std::size_t row_off = isurf * num_modes;
                const double iota_s = iota_view[isurf];
                const double g_plus_iota_i = G_view[isurf] + iota_s * I_view[isurf];

                for (std::size_t t = 0; t < ntile; ++t) {
                    const double* sin_row = &sin_tile[t * stride];
                    const double* cos_row = &cos_tile[t * stride];

                    double B = 0.;
                    double R = 0.;
                    double dRdtheta = 0.;
                    double dRdzeta = 0.;
                    double dRds = 0.;
                    double dZdtheta = 0.;
                    double dZdzeta = 0.;
                    double dZds = 0.;
                    double nu = 0.;
                    double dnuds = 0.;
                    double dnudtheta = 0.;
                    double dnudzeta = 0.;
                    #pragma omp simd reduction(+:B, R, dRdtheta, dRdzeta, dRds, dZdtheta, dZdzeta, dZds, nu, dnuds, dnudtheta, dnudzeta)
                    for (std::size_t im = 0; im < num_modes; ++im) {
                        const double sa = sin_row[im];
                        const double ca = cos_row[im];
                        const double xm_v = xm_array[im];
                        const double xn_v = xn_array[im];
                        const double rmc = rmnc_array[row_off + im];
                        const double rms = rmns_array[row_off + im];
                        const double zms = zmns_array[row_off + im];
                        const double zmc = zmnc_array[row_off + im];
                        const double nus = numns_array[row_off + im];
                        const double nuc = numnc_array[row_off + im];

                        B += bmnc_array[row_off + im] * ca + bmns_array[row_off + im] * sa;
                        R += rmc * ca + rms * sa;
                        dRdtheta += -rmc * xm_v * sa + rms * xm_v * ca;
                        dRdzeta += rmc * xn_v * sa - rms * xn_v * ca;
                        dRds += drmncds_array[row_off + im] * ca + drmnsds_array[row_off + im] * sa;
                        dZdtheta += zms * xm_v * ca - zmc * xm_v * sa;
                        dZdzeta += -zms * xn_v * ca + zmc * xn_v * sa;
                        dZds += dzmnsds_array[row_off + im] * sa + dzmncds_array[row_off + im] * ca;
                        nu += nus * sa + nuc * ca;
                        dnuds += dnumnsds_array[row_off + im] * sa + dnumncds_array[row_off + im] * ca;
                        dnudtheta += nus * xm_v * ca - nuc * xm_v * sa;
                        dnudzeta += -nus * xn_v * ca + nuc * xn_v * sa;
                    }
                    const double phi = zeta_tile[t] - nu;
                    const double cphi = std::cos(phi);
                    const double sphi = std::sin(phi);
                    const double dphids = -dnuds;
                    const double dphidtheta = -dnudtheta;
                    const double dphidzeta = 1.0 - dnudzeta;
                    const double dXdtheta = dRdtheta * cphi - R * sphi * dphidtheta;
                    const double dYdtheta = dRdtheta * sphi + R * cphi * dphidtheta;
                    const double dXds = dRds * cphi - R * sphi * dphids;
                    const double dYds = dRds * sphi + R * cphi * dphids;
                    const double dXdzeta = dRdzeta * cphi - R * sphi * dphidzeta;
                    const double dYdzeta = dRdzeta * sphi + R * cphi * dphidzeta;
                    const double gstheta = dXds * dXdtheta + dYds * dYdtheta + dZds * dZdtheta;
                    const double gszeta = dXds * dXdzeta + dYds * dYdzeta + dZds * dZdzeta;
                    const double sqrtg = g_plus_iota_i / (B * B);
                    const double K = (iota_s * gstheta + gszeta) / sqrtg;
                    const simd_t b_K(K);
                    const simd_t b_coe(two_pi2);

                    std::size_t im = 0;
                    for (; im + simd_size <= num_modes; im += simd_size) {
                        xs::batch<double, simd_size> b_sin = xs::load_aligned(&sin_row[im]);
                        xs::batch<double, simd_size> b_cos = xs::load_aligned(&cos_row[im]);
                        xs::batch<double, simd_size> b_kmns = xs::load_unaligned(&kmns_array[row_off + im]);
                        xs::batch<double, simd_size> b_kmnc = xs::load_unaligned(&kmnc_array[row_off + im]);

                        b_kmns = xs::fma(b_K, b_sin / b_coe, b_kmns);
                        b_kmnc = xs::fma(b_K, b_cos / b_coe, b_kmnc);

                        b_kmns.store_unaligned(&kmns_array[row_off + im]);
                        b_kmnc.store_unaligned(&kmnc_array[row_off + im]);
                    }
                    for (; im < num_modes; ++im) {
                        kmns_array[row_off + im] += K * sin_row[im] / two_pi2;
                        kmnc_array[row_off + im] += K * cos_row[im] / two_pi2;
                    }
                    for (std::size_t z_im : zero_mode_indices) {
                        kmnc_array[row_off + z_im] -= K * cos_row[z_im] / four_pi2;
                    }
                }
            }
        }
    }
}

void compute_kmns(Array& kmns, Array& rmnc, Array& drmncds, Array& zmns, Array& dzmnsds,\
    Array& numns, Array& dnumnsds, Array& bmnc, Array& iota, Array& G, Array& I,\
    Array& xm, Array& xn, Array& thetas, Array& zetas) {

    if (rmnc.dimension() != 2 || thetas.dimension() != 1) {
        throw std::invalid_argument("invalid array dimensionality for compute_kmns");
    }
    std::size_t num_modes = rmnc.shape(1);
    std::size_t num_surf = rmnc.shape(0);
    std::size_t num_points = thetas.shape(0);
    validate_2d_c_array(kmns, num_surf, num_modes, "kmns", /*require_writable=*/true);
    validate_2d_c_array(rmnc, num_surf, num_modes, "rmnc");
    validate_2d_c_array(drmncds, num_surf, num_modes, "drmncds");
    validate_2d_c_array(zmns, num_surf, num_modes, "zmns");
    validate_2d_c_array(dzmnsds, num_surf, num_modes, "dzmnsds");
    validate_2d_c_array(numns, num_surf, num_modes, "numns");
    validate_2d_c_array(dnumnsds, num_surf, num_modes, "dnumnsds");
    validate_2d_c_array(bmnc, num_surf, num_modes, "bmnc");
    const Strided1DView xm_view = make_strided_1d_view(xm, num_modes, "xm");
    const Strided1DView xn_view = make_strided_1d_view(xn, num_modes, "xn");
    const Strided1DView thetas_view = make_strided_1d_view(thetas, num_points, "thetas");
    const Strided1DView zetas_view = make_strided_1d_view(zetas, num_points, "zetas");
    const Strided1DView iota_view = make_strided_1d_view(iota, num_surf, "iota");
    const Strided1DView G_view = make_strided_1d_view(G, num_surf, "G");
    const Strided1DView I_view = make_strided_1d_view(I, num_surf, "I");
    if (num_modes == 0 || num_surf == 0 || num_points == 0) {
        return;
    }

    const Array* all_inputs[] = {
        &rmnc, &drmncds, &zmns, &dzmnsds, &numns, &dnumnsds, &bmnc,
        &iota, &G, &I, &xm, &xn, &thetas, &zetas
    };
    for (const Array* inp : all_inputs) {
        if (arrays_may_overlap(kmns, *inp)) {
            throw std::invalid_argument("kmns output must not overlap input arrays");
        }
    }

    constexpr std::size_t simd_size = xsimd::simd_type<double>::size;
    constexpr std::size_t tile_pts = 32;
    const std::size_t stride = checked_aligned_stride(num_modes, simd_size, tile_pts);
    AlignedVec sin_tile(tile_pts * stride, 0.);
    AlignedVec cos_tile(tile_pts * stride, 0.);
    double zeta_tile[tile_pts] = {};
    AlignedVec xm_local(stride, 0.);
    AlignedVec xn_local(stride, 0.);
    for (std::size_t im = 0; im < num_modes; ++im) {
        xm_local[im] = xm_view[im];
        xn_local[im] = xn_view[im];
    }

    double* kmns_array = kmns.data();

    const double* rmnc_array = rmnc.data();
    const double* drmncds_array = drmncds.data();
    const double* zmns_array = zmns.data();
    const double* dzmnsds_array = dzmnsds.data();
    const double* numns_array = numns.data();
    const double* dnumnsds_array = dnumnsds.data();
    const double* bmnc_array = bmnc.data();

    const double* xm_array = xm_local.data();
    const double* xn_array = xn_local.data();

    const double two_pi2 = 2.0 * M_PI * M_PI;
    const bool use_omp = (num_surf > 1)
        && (static_cast<double>(num_surf)
            * static_cast<double>(num_points)
            * static_cast<double>(num_modes) >= 65536.0);

    #pragma omp parallel if (use_omp)
    {
        for (std::size_t ip0 = 0; ip0 < num_points; ip0 += tile_pts) {
            const std::size_t ntile = std::min(tile_pts, num_points - ip0);

            #pragma omp for schedule(static)
            for (std::size_t t = 0; t < ntile; ++t) {
                const std::size_t ip = ip0 + t;
                const double theta_val = thetas_view[ip];
                const double zeta_val = zetas_view[ip];
                zeta_tile[t] = zeta_val;
                const simd_t theta(theta_val);
                const simd_t zeta(zeta_val);
                double* sin_row = &sin_tile[t * stride];
                double* cos_row = &cos_tile[t * stride];

                std::size_t im = 0;
                for (; im + simd_size <= num_modes; im += simd_size) {
                    xs::batch<double, simd_size> b_sin, b_cos, b_xm, b_xn;
                    b_xm = xs::load_aligned(&xm_array[im]);
                    b_xn = xs::load_aligned(&xn_array[im]);
                    sincos(xs::fms(b_xm, theta, b_xn * zeta), b_sin, b_cos);
                    b_sin.store_aligned(&sin_row[im]);
                    b_cos.store_aligned(&cos_row[im]);
                }
                for (; im < num_modes; ++im) {
                    const double ang = xm_array[im] * theta_val - xn_array[im] * zeta_val;
                    sin_row[im] = std::sin(ang);
                    cos_row[im] = std::cos(ang);
                }
            }

            #pragma omp for schedule(static)
            for (std::size_t isurf = 0; isurf < num_surf; ++isurf) {
                const std::size_t row_off = isurf * num_modes;
                const double iota_s = iota_view[isurf];
                const double g_plus_iota_i = G_view[isurf] + iota_s * I_view[isurf];

                for (std::size_t t = 0; t < ntile; ++t) {
                    const double* sin_row = &sin_tile[t * stride];
                    const double* cos_row = &cos_tile[t * stride];

                    double B = 0.;
                    double R = 0.;
                    double dRdtheta = 0.;
                    double dRdzeta = 0.;
                    double dRds = 0.;
                    double dZdtheta = 0.;
                    double dZdzeta = 0.;
                    double dZds = 0.;
                    double nu = 0.;
                    double dnuds = 0.;
                    double dnudtheta = 0.;
                    double dnudzeta = 0.;
                    #pragma omp simd reduction(+:B, R, dRdtheta, dRdzeta, dRds, dZdtheta, dZdzeta, dZds, nu, dnuds, dnudtheta, dnudzeta)
                    for (std::size_t im = 0; im < num_modes; ++im) {
                        const double sa = sin_row[im];
                        const double ca = cos_row[im];
                        const double xm_v = xm_array[im];
                        const double xn_v = xn_array[im];
                        const double rmc = rmnc_array[row_off + im];
                        const double zms = zmns_array[row_off + im];
                        const double nus = numns_array[row_off + im];

                        B += bmnc_array[row_off + im] * ca;
                        R += rmc * ca;
                        dRdtheta += -rmc * xm_v * sa;
                        dRdzeta += rmc * xn_v * sa;
                        dRds += drmncds_array[row_off + im] * ca;
                        dZdtheta += zms * xm_v * ca;
                        dZdzeta += -zms * xn_v * ca;
                        dZds += dzmnsds_array[row_off + im] * sa;
                        nu += nus * sa;
                        dnuds += dnumnsds_array[row_off + im] * sa;
                        dnudtheta += nus * xm_v * ca;
                        dnudzeta += -nus * xn_v * ca;
                    }
                    const double phi = zeta_tile[t] - nu;
                    const double cphi = std::cos(phi);
                    const double sphi = std::sin(phi);
                    const double dphids = -dnuds;
                    const double dphidtheta = -dnudtheta;
                    const double dphidzeta = 1.0 - dnudzeta;
                    const double dXdtheta = dRdtheta * cphi - R * sphi * dphidtheta;
                    const double dYdtheta = dRdtheta * sphi + R * cphi * dphidtheta;
                    const double dXds = dRds * cphi - R * sphi * dphids;
                    const double dYds = dRds * sphi + R * cphi * dphids;
                    const double dXdzeta = dRdzeta * cphi - R * sphi * dphidzeta;
                    const double dYdzeta = dRdzeta * sphi + R * cphi * dphidzeta;
                    const double gstheta = dXds * dXdtheta + dYds * dYdtheta + dZds * dZdtheta;
                    const double gszeta = dXds * dXdzeta + dYds * dYdzeta + dZds * dZdzeta;
                    const double sqrtg = g_plus_iota_i / (B * B);
                    const double K = (iota_s * gstheta + gszeta) / sqrtg;
                    const simd_t b_K(K);
                    const simd_t b_coe(two_pi2);

                    std::size_t im = 0;
                    for (; im + simd_size <= num_modes; im += simd_size) {
                        xs::batch<double, simd_size> b_sin = xs::load_aligned(&sin_row[im]);
                        xs::batch<double, simd_size> b_kmns = xs::load_unaligned(&kmns_array[row_off + im]);
                        b_kmns = xs::fma(b_K, b_sin / b_coe, b_kmns);
                        b_kmns.store_unaligned(&kmns_array[row_off + im]);
                    }
                    for (; im < num_modes; ++im) {
                        kmns_array[row_off + im] += K * sin_row[im] / two_pi2;
                    }
                }
            }
        }
    }
}

Array fourier_transform_odd(Array& K, Array& xm, Array& xn, Array& thetas, Array& zetas) {

    int num_modes = xm.shape(0);
    int num_points = thetas.shape(0);
    Array kmns = xt::zeros<double>({num_modes});

    double norm;
    for (int im=1; im < num_modes; ++im) {
      norm = 0.;
      #pragma omp parallel for
      for (int ip=0; ip < num_points; ++ip) {
        kmns(im) += K(ip)*sin(xm(im)*thetas(ip)-xn(im)*zetas(ip));
        norm += pow(sin(xm(im)*thetas(ip)-xn(im)*zetas(ip)),2.);
      }
      kmns(im) = kmns(im)/norm;
    }
    return kmns;
}

Array fourier_transform_even(Array& K, Array& xm, Array& xn, Array& thetas, Array& zetas) {

    int num_modes = xm.shape(0);
    int num_points = thetas.shape(0);
    Array kmns = xt::zeros<double>({num_modes});

    double norm;
    for (int im=0; im < num_modes; ++im) {
      norm = 0.;
      #pragma omp parallel for
      for (int ip=0; ip < num_points; ++ip) {
        kmns(im) += K(ip)*cos(xm(im)*thetas(ip)-xn(im)*zetas(ip));
        norm += pow(cos(xm(im)*thetas(ip)-xn(im)*zetas(ip)),2.);
      }
      kmns(im) = kmns(im)/norm;
    }
    return kmns;
}

void inverse_fourier_transform_odd(Array& K, Array& kmns, Array& xm, Array& xn,
    Array& thetas, Array& zetas, int ntor, int nfp, bool surf) {
    // K(ip) += kmns(im,ip)*sin(xm(im)*thetas(ip)-xn(im)*zetas(ip));
    std::size_t num_modes = xm.shape(0);
    std::size_t num_points = thetas.shape(0);
    std::size_t dim = kmns.dimension();

    constexpr std::size_t simd_size = xsimd::simd_type<double>::size;

    double* K_array = K.data();

    double* kmns_array = kmns.data();
    double* thetas_array = thetas.data();
    double* zetas_array = zetas.data();

    // std::size_t modes_s = (xm(0) || xn(0)) ? 0 : 1;

    if (num_points > 1) {
        int simd_points = num_points - (num_points % static_cast<int>(simd_size));
        if (surf) {
            #pragma omp parallel for
            for (int ip=0; ip < simd_points; ip += simd_size){
                xs::batch<double, simd_size> b_kmns, b_thetas, b_zetas, b_K;
                b_thetas = xs::load_unaligned(&thetas_array[ip]);
                b_zetas = xs::load_unaligned(&zetas_array[ip]);
                b_K = xs::load_unaligned(&K_array[ip]);

                simd_t sin_nfpzetas, cos_nfpzetas;
                simd_t sinterm, costerm;
                xs::sincos(-nfp*b_zetas, sin_nfpzetas, cos_nfpzetas);

                int m = xm(0);
                int n = xn(0);
                int step_count = 0;
                for (int im=0; im < num_modes; ++im) {
                    b_kmns = xs::batch<double, simd_size>(kmns_array[im]);

                    // recompute the angle from scratch every so often, to
                    // avoid accumulating floating point error
                    if(step_count == 0) {
                        xs::sincos(m*b_thetas-n*b_zetas, sinterm, costerm);
                    }

                    b_K = xs::fma(b_kmns, sinterm, b_K);

                    if(step_count != ANGLE_RECOMPUTE - 1){
                        simd_t sinterm_old = sinterm;
                        simd_t costerm_old = costerm;
                        sinterm = cos_nfpzetas * sinterm_old + costerm_old * sin_nfpzetas;
                        costerm = costerm_old * cos_nfpzetas - sinterm_old * sin_nfpzetas;
                    }

                    n += nfp;
                    ++step_count;
                    if (step_count == ANGLE_RECOMPUTE) {
                        step_count = 0;
                    }
                    if (n > ntor * nfp) {
                        n = - ntor * nfp;
                        ++m;
                        step_count = 0;
                    }
                }
                b_K.store_unaligned(&K_array[ip]);
            }
        } else {
            #pragma omp parallel for
            for (int ip=0; ip < simd_points; ip += simd_size){
                xs::batch<double, simd_size> b_kmns, b_thetas, b_zetas, b_K;
                b_thetas = xs::load_unaligned(&thetas_array[ip]);
                b_zetas = xs::load_unaligned(&zetas_array[ip]);
                b_K = xs::load_unaligned(&K_array[ip]);

                simd_t sin_nfpzetas, cos_nfpzetas;
                simd_t sinterm, costerm;
                xs::sincos(-nfp*b_zetas, sin_nfpzetas, cos_nfpzetas);

                int m = xm(0);
                int n = xn(0);
                int step_count = 0;
                for (int im=0; im < num_modes; ++im) {
                    b_kmns = xs::load_unaligned(&kmns_array[im*num_points+ip]);

                    // recompute the angle from scratch every so often, to
                    // avoid accumulating floating point error
                    if(step_count == 0) {
                        xs::sincos(m*b_thetas-n*b_zetas, sinterm, costerm);
                    }

                    b_K = xs::fma(b_kmns, sinterm, b_K);

                    if(step_count != ANGLE_RECOMPUTE - 1){
                        simd_t sinterm_old = sinterm;
                        simd_t costerm_old = costerm;
                        sinterm = cos_nfpzetas * sinterm_old + costerm_old * sin_nfpzetas;
                        costerm = costerm_old * cos_nfpzetas - sinterm_old * sin_nfpzetas;
                    }

                    n += nfp;
                    ++step_count;
                    if (step_count == ANGLE_RECOMPUTE) {
                        step_count = 0;
                    }
                    if (n > ntor * nfp) {
                        n = - ntor * nfp;
                        ++m;
                        step_count = 0;
                    }
                }
                b_K.store_unaligned(&K_array[ip]);
            }
        }

        for (int ip = simd_points; ip < num_points; ++ip) {
            double theta = thetas_array[ip];
            double zeta = zetas_array[ip];
            double sin_nfpzetas = ::sin(-nfp * zeta);
            double cos_nfpzetas = ::cos(-nfp * zeta);
            double sinterm = 0.;
            double costerm = 0.;
            int m = xm(0);
            int n = xn(0);
            int step_count = 0;
            double k_accum = K_array[ip];
            for (int im=0; im < num_modes; ++im) {
                double kmn = surf ? kmns_array[im] : kmns_array[im*num_points+ip];
                if (step_count == 0) {
                    double angle = m * theta - n * zeta;
                    sinterm = ::sin(angle);
                    costerm = ::cos(angle);
                }
                k_accum += kmn * sinterm;
                if (step_count != ANGLE_RECOMPUTE - 1) {
                    double sinterm_old = sinterm;
                    double costerm_old = costerm;
                    sinterm = cos_nfpzetas * sinterm_old + costerm_old * sin_nfpzetas;
                    costerm = costerm_old * cos_nfpzetas - sinterm_old * sin_nfpzetas;
                }
                n += nfp;
                ++step_count;
                if (step_count == ANGLE_RECOMPUTE) {
                    step_count = 0;
                }
                if (n > ntor * nfp) {
                    n = - ntor * nfp;
                    ++m;
                    step_count = 0;
                }
            }
            K_array[ip] = k_accum;
        }
        // for (std::size_t im=modes_s; im < num_modes; ++im) {
        //     simd_t b_xm(xm(im));
        //     simd_t b_xn(xn(im));
        //     for (std::size_t ip=0; ip < num_points; ip += simd_size) {
        //         xs::batch<double, simd_size> b_kmns, b_thetas, b_zetas, b_K;
        //         b_thetas = xs::load_aligned(&thetas_array[ip]);
        //         b_zetas = xs::load_aligned(&zetas_array[ip]);
        //         b_K = xs::load_aligned(&K_array[ip]);
        //         b_kmns = xs::load_aligned(&kmns_array[im*num_points+ip]);

        //         b_K = xs::fma(b_kmns, sin(xs::fms(b_xm, b_thetas, b_xn*b_zetas)), b_K);
        //         b_K.store_aligned(&K_array[ip]);
        //     }
        // }
    } else {
        double* xm_array = xm.data();
        double* xn_array = xn.data();
        simd_t b_theta(thetas_array[0]);
        simd_t b_zeta(zetas_array[0]);
        simd_t b_K(0.);
        double res = 0;
        // there are some weird bugs associated with adding this
        // won't be able to get correct result if even and odd are
        // called consectively
        // #pragma omp parallel private(b_K) reduction(+:res)
        {
            // #pragma omp for
            for (std::size_t im=0; im < num_modes; im += simd_size) {
                xs::batch<double, simd_size> b_xm, b_xn, b_kmns;
                b_xm = xs::load_aligned(&xm_array[im]);
                b_xn = xs::load_aligned(&xn_array[im]);
                b_kmns = xs::load_aligned(&kmns_array[im]);

                b_K = xs::fma(b_kmns, sin(xs::fms(b_xm, b_theta, b_xn*b_zeta)), b_K);
            }
            res = xs::hadd(b_K);
        }
        K_array[0] += res;
    }
}

void inverse_fourier_transform_even(Array& K, Array& kmns, Array& xm, Array& xn,
    Array& thetas, Array& zetas, int ntor, int nfp, bool surf) {
    // K(ip) += kmns(im,ip)*cos(xm(im)*thetas(ip)-xn(im)*zetas(ip));
    int num_modes = xm.shape(0);
    int num_points = thetas.shape(0);
    int dim = kmns.dimension();

    constexpr std::size_t simd_size = xs::simd_type<double>::size;

    double* K_array = K.data();

    double* kmns_array = kmns.data();
    double* thetas_array = thetas.data();
    double* zetas_array = zetas.data();

    if (num_points > 1){
        int simd_points = num_points - (num_points % static_cast<int>(simd_size));
        if (surf) {
            #pragma omp parallel for
            for (int ip=0; ip < simd_points; ip += simd_size){
                xs::batch<double, simd_size> b_kmns, b_thetas, b_zetas, b_K;
                b_thetas = xs::load_unaligned(&thetas_array[ip]);
                b_zetas = xs::load_unaligned(&zetas_array[ip]);
                b_K = xs::load_unaligned(&K_array[ip]);

                simd_t sin_nfpzetas, cos_nfpzetas;
                simd_t sinterm, costerm;
                xs::sincos(-nfp*b_zetas, sin_nfpzetas, cos_nfpzetas);

                int m = xm(0);
                int n = xn(0);
                int step_count = 0;
                for (int im=0; im < num_modes; ++im) {
                    b_kmns = xs::batch<double, simd_size>(kmns_array[im]);
                    if(step_count == 0) {
                        xs::sincos(m*b_thetas-n*b_zetas, sinterm, costerm);
                    }

                    b_K = xs::fma(b_kmns, costerm, b_K);

                    if(step_count != ANGLE_RECOMPUTE - 1){
                        simd_t sinterm_old = sinterm;
                        simd_t costerm_old = costerm;
                        sinterm = cos_nfpzetas * sinterm_old + costerm_old * sin_nfpzetas;
                        costerm = costerm_old * cos_nfpzetas - sinterm_old * sin_nfpzetas;
                    }

                    n += nfp;
                    ++step_count;
                    if (step_count == ANGLE_RECOMPUTE) {
                        step_count = 0;
                    }
                    if (n > ntor * nfp) {
                        n = - ntor * nfp;
                        ++m;
                        step_count = 0;
                    }
                }
                b_K.store_unaligned(&K_array[ip]);
            }
        } else {
            #pragma omp parallel for
            for (int ip=0; ip < simd_points; ip += simd_size){
                xs::batch<double, simd_size> b_kmns, b_thetas, b_zetas, b_K;
                b_thetas = xs::load_unaligned(&thetas_array[ip]);
                b_zetas = xs::load_unaligned(&zetas_array[ip]);
                b_K = xs::load_unaligned(&K_array[ip]);

                simd_t sin_nfpzetas, cos_nfpzetas;
                simd_t sinterm, costerm;
                xs::sincos(-nfp*b_zetas, sin_nfpzetas, cos_nfpzetas);

                int m = xm(0);
                int n = xn(0);
                int step_count = 0;
                for (int im=0; im < num_modes; ++im) {
                    b_kmns = xs::load_unaligned(&kmns_array[im*num_points+ip]);
                    if(step_count == 0) {
                        xs::sincos(m*b_thetas-n*b_zetas, sinterm, costerm);
                    }

                    b_K = xs::fma(b_kmns, costerm, b_K);

                    if(step_count != ANGLE_RECOMPUTE - 1){
                        simd_t sinterm_old = sinterm;
                        simd_t costerm_old = costerm;
                        sinterm = cos_nfpzetas * sinterm_old + costerm_old * sin_nfpzetas;
                        costerm = costerm_old * cos_nfpzetas - sinterm_old * sin_nfpzetas;
                    }

                    n += nfp;
                    ++step_count;
                    if (step_count == ANGLE_RECOMPUTE) {
                        step_count = 0;
                    }
                    if (n > ntor * nfp) {
                        n = - ntor * nfp;
                        ++m;
                        step_count = 0;
                    }
                }
                b_K.store_unaligned(&K_array[ip]);
            }
        }

        for (int ip = simd_points; ip < num_points; ++ip) {
            double theta = thetas_array[ip];
            double zeta = zetas_array[ip];
            double sin_nfpzetas = ::sin(-nfp * zeta);
            double cos_nfpzetas = ::cos(-nfp * zeta);
            double sinterm = 0.;
            double costerm = 0.;
            int m = xm(0);
            int n = xn(0);
            int step_count = 0;
            double k_accum = K_array[ip];
            for (int im=0; im < num_modes; ++im) {
                double kmn = surf ? kmns_array[im] : kmns_array[im*num_points+ip];
                if (step_count == 0) {
                    double angle = m * theta - n * zeta;
                    sinterm = ::sin(angle);
                    costerm = ::cos(angle);
                }
                k_accum += kmn * costerm;
                if (step_count != ANGLE_RECOMPUTE - 1) {
                    double sinterm_old = sinterm;
                    double costerm_old = costerm;
                    sinterm = cos_nfpzetas * sinterm_old + costerm_old * sin_nfpzetas;
                    costerm = costerm_old * cos_nfpzetas - sinterm_old * sin_nfpzetas;
                }
                n += nfp;
                ++step_count;
                if (step_count == ANGLE_RECOMPUTE) {
                    step_count = 0;
                }
                if (n > ntor * nfp) {
                    n = - ntor * nfp;
                    ++m;
                    step_count = 0;
                }
            }
            K_array[ip] = k_accum;
        }
        // for (std::size_t im=0; im < num_modes; ++im) {
        //     simd_t b_xm(xm(im));
        //     simd_t b_xn(xn(im));
        //     for (std::size_t ip=0; ip < num_points; ip += simd_size) {
        //         xs::batch<double, simd_size> b_kmns, b_thetas, b_zetas, b_K;
        //         b_thetas = xs::load_aligned(&thetas_array[ip]);
        //         b_zetas = xs::load_aligned(&zetas_array[ip]);
        //         b_K = xs::load_aligned(&K_array[ip]);
        //         b_kmns = xs::load_aligned(&kmns_array[im*num_points+ip]);

        //         b_K = xs::fma(b_kmns, cos(xs::fms(b_xm, b_thetas, b_xn*b_zetas)), b_K);
        //         b_K.store_aligned(&K_array[ip]);
        //     }
        // }
    } else {
        double* xm_array = xm.data();
        double* xn_array = xn.data();
        simd_t b_theta(thetas_array[0]);
        simd_t b_zeta(zetas_array[0]);
        simd_t b_K(0.);
        double res = 0;
        // #pragma omp parallel private(b_K) reduction(+:res)
        {
            // #pragma omp for
            for (std::size_t im=0; im < num_modes; im += simd_size) {
                xs::batch<double, simd_size> b_xm, b_xn, b_kmns;
                b_xm = xs::load_aligned(&xm_array[im]);
                b_xn = xs::load_aligned(&xn_array[im]);
                b_kmns = xs::load_aligned(&kmns_array[im]);
                b_K = xs::fma(b_kmns, cos(xs::fms(b_xm, b_theta, b_xn*b_zeta)), b_K);
            }
            res = xs::hadd(b_K);
        }

        K_array[0] += res;
    }
}

int simd_alignment() {
    int alignment = xs::simd_type<double>::size * 8;
    return alignment;
}
