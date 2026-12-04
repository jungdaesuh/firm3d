#include <cuda_runtime.h>
#include <iostream>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include "tracing.h"
#include "interpolant_core.h"
#include <math.h>
#include "xtensor-python/pyarray.hpp"     // Numpy bindings
typedef xt::pyarray<double> PyArray;
#include "xtensor-python/pytensor.hpp"     // Numpy bindings
typedef xt::pytensor<double, 2, xt::layout_type::row_major> PyTensor;
using std::shared_ptr;
using std::vector;
namespace py = pybind11;
#include "collisions.h"
#include <curand_kernel.h>
#include <algorithm>

#define THREADS_PER_BLOCK 32
#define PARTICLES_PER_BLOCK 8
#define FULL_MASK 0xffffffff

// Each warp independently traces PARTICLES_PER_BLOCK = 8 particles using only
// warp-level synchronization (__syncwarp / __ballot_sync). Launching multiple
// independent warps per CTA removes the hardware max-blocks-per-SM cap (which
// limits 1-warp CTAs to 50% occupancy on both Ampere and Blackwell) with zero
// cross-warp barriers.
static_assert(THREADS_PER_BLOCK == 32,
              "Warp helpers assume 32 threads per warp");
static_assert(PARTICLES_PER_BLOCK == 8,
              "Warp lane mappings assume 8 particles per warp");
constexpr int TRACE_WARPS_PER_BLOCK = 2;
constexpr bool TRACE_SHARED_DERIVS = true;

__device__ __forceinline__ int warp_lane(){
    return threadIdx.x & 31;
}

__device__ __forceinline__ void warp_sync(){
    __syncwarp(FULL_MASK);
}

__device__ __forceinline__ int warp_count(bool pred){
    return __popc(__ballot_sync(FULL_MASK, pred));
}

#define gpuErrchk(ans) { gpuAssert((ans), __FILE__, __LINE__); }
inline void gpuAssert(cudaError_t code, const char *file, int line, bool abort=true)
{
   if (code != cudaSuccess)
   {
      fprintf(stderr,"GPUassert: %s %s %d\n", cudaGetErrorString(code), file, line);
      if (abort) exit(code);
   }
}

// enum used for templating
// https://stackoverflow.com/questions/9116267/how-can-i-use-an-enumeration-as-a-template-parameter
// The *Coll ids are the collisional counterparts of GC_CartesianVacuum,
// GC_BoozerVacuum and GC_Boozer: same equations of motion, but the rhs also
// hands the step controller what the collision kick needs (|B| always, and
// the flux label in Cartesian coordinates, where the state does not carry
// it). They are separate ids rather than a runtime flag so the collisionless
// kernels keep their deriv and interpolant counts, and their occupancy.

enum class RHS {GC_CartesianVacuum, GC_BoozerVacuum, GC_Boozer, GC_BoozerVacuumSAW, GC_BoozerNoKSAW};

enum class CoordSys {Cartesian, Boozer};


template<RHS id>
__host__ __device__ constexpr CoordSys map_rhs_to_coord(){
    if constexpr(id == RHS::GC_BoozerVacuum || id == RHS::GC_Boozer || id == RHS::GC_BoozerVacuumSAW || id == RHS::GC_BoozerNoKSAW){
        return CoordSys::Boozer;
    } else if constexpr (id == RHS::GC_CartesianVacuum) {
        return CoordSys::Cartesian;
    }
}

template<RHS id, bool coll>
__host__ __device__ constexpr int map_rhs_to_n_interpolants(){
    if constexpr(id == RHS::GC_CartesianVacuum){
        return 7 + (coll ? 1 : 0); // add a column for the flux label
    } else if constexpr(id == RHS::GC_BoozerVacuum){
        return 6;
    } else if constexpr(id == RHS::GC_Boozer){
        return 12;
    } else if constexpr(id == RHS::GC_BoozerVacuumSAW || id == RHS::GC_BoozerNoKSAW){
        return 10;
    }
}

// each rhs needs a different number of outputs.
// GC rhs need 4 derivative components, Cartesian tracing needs to track the signed distance fn to boundary
// The collisional rhs additionally carry |B| at the evaluation point, and in
// Cartesian coordinates the flux label, which the kick reads from the last
// stage rather than interpolating a second time.
template<RHS id, bool coll>
__host__ __device__ constexpr int map_rhs_to_n_deriv_outputs(){
    if constexpr(id == RHS::GC_BoozerVacuum || id == RHS::GC_Boozer || id == RHS::GC_BoozerVacuumSAW || id == RHS::GC_BoozerNoKSAW){
        return 4 + (coll ? 1 : 0);
    } else if constexpr(id == RHS::GC_CartesianVacuum){
        return 5 + (coll ? 2 : 0);
    }
}


// this is a helper function to convert python arrays to C++ arrays
template <typename T>
__host__ T* create_array(py::array_t<T> x){
    py::buffer_info buf = x.request();
    T* arr = static_cast<T*>(buf.ptr);
    return arr;
}

/* below are declarations of data that are stored in the constant memory cache on the GPU
 * they are referenced like global variables and need to be set here, or copied to before the kernel is launched
 * accesses to constant memory are serialized and broadcasted across a warp
 * used when data doesn't change for the lifetime of the program and all threads use the same value
 */

// position weights for Dormand-Prince 5 timesteps
__constant__ double dp5_wgts[7][7] = {
    {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
    {1.0/5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
    {3.0 / 40.0, 9.0 / 40.0, 0.0, 0.0, 0.0, 0.0},
    {44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0, 0.0, 0.0, 0.0, 0.0},
    {19372.0 / 6561.0, -25360.0 / 2187.0, 64448.0 / 6561.0, -212.0 / 729.0, 0.0, 0.0, 0.0},
    {9017.0 / 3168.0, -355.0 / 33.0, 46732.0 / 5247.0, 49.0 / 176.0,-5103.0 / 18656.0, 0.0, 0.0},
    {35.0 / 384.0, 0.0, 500.0 / 1113.0, 125.0 / 192.0, -2187.0 / 6784.0, 11.0 / 84.0, 0.0}
};
// position weights for Dormand-Prince 5 timesteps
__constant__ double dp5_t_wgts[7] = {
    0.0, 1.0/5.0, 3.0/10.0, 4.0/5.0, 8.0/9.0, 1.0, 1.0
};

// error estimation weights for Dormand-Prince 5 timesteps
__constant__ double bhat_wgts[7] = {
    71.0/57600.0, 0.0, -71.0/16695.0, 71.0/1920.0,
    -17253.0/339200.0, 22.0/525.0, -1.0/40.0
};

// each RHS has an associated 3 dimensional coordinates system (x1, x2, x3)
// grid information for all 3 dimensions of the interpolant start, end, n_pts, 1/grid_size
__constant__ double grid_ranges_d[12];
// Precomputed 1.0 / grid_end[c] (0.0 if grid_end <= 0) for fast periodic wrapping.
__constant__ double inv_grid_end_d[3];

// store the particle's mass, charge, absolute and relative tolerances for timestepping
__constant__ double mass_d, charge_d, atol_d, rtol_d;
__constant__ int n_x2_d, n_x3_d, n_x23_d; // stores the number of interpolant cells in x2 and x3 direction, along with their product
__constant__ int nparticles_d; // number of particles being traced
__constant__ double v_total_d; // initial velocity

__constant__ double psi0_d; // used for Boozer RHS only
__constant__ double inv_psi0_d; // used for Boozer RHS only, precompute 1 / psi0_d
__constant__ double inv_psi0_charge_d; // used for Boozer RHS only, precompute 1 / (charge_d * psi0_d)
__constant__ double saw_srange_d[4]; // used for SAW RHS only

__constant__ bool rescale_abstol_var_d = true;
__constant__ bool is_test_d = false;
// Bitmask of interpolant columns verified on host to be constant across all
// angular cells and angular knots (j, k, jj, kk) for every radial cell i.
// When all 1D flux columns of an RHS have their bits set, interpolate_rhs
// evaluates those columns with exact 1D cubic Lagrange interpolation (4 loads
// at j=0, k=0) via partition of unity (sum wy = sum wz = 1).
__constant__ unsigned int flux_1d_mask_d = 0u;

// the thermal backgrounds the collision kick reads, and the base RNG seed.
// coll_n_backgrounds_d is 0 unless a collisional launch uploaded profiles,
// which disables the kick even in a collisional kernel.
__constant__ ThermalBackgroundView coll_backgrounds_d[COLL_MAX_SPECIES];
__constant__ int coll_n_backgrounds_d = 0;
__constant__ unsigned long long coll_seed_d = 0;

__constant__ int coll_n_pts_d[COLL_MAX_SPECIES];
__constant__ double coll_s_min_d[COLL_MAX_SPECIES];
__constant__ double coll_s_max_d[COLL_MAX_SPECIES];
__constant__ double coll_mass_d[COLL_MAX_SPECIES];
__constant__ double coll_charge_d[COLL_MAX_SPECIES];

// Poincare crossing detection, uploaded per launch.  Up to four
// phase planes n_zeta*zeta + m_theta*theta - omega*t = phase (mod 2pi) and
// two v_parallel planes are tracked simultaneously; the first few crossings a
// particle makes are stored in a fixed-capacity per-particle buffer.
constexpr int POINCARE_MAX_PHASES = 4;
constexpr int POINCARE_MAX_VPARS  = 2;
constexpr int POINCARE_HIT_COLS   = 7; // [t_hit, hit_idx, s, theta, zeta, v_par, mu]

struct PoincareConfig {
    int n_phases;
    double phases[POINCARE_MAX_PHASES];
    double n_zetas[POINCARE_MAX_PHASES];
    double m_thetas[POINCARE_MAX_PHASES];
    double omegas[POINCARE_MAX_PHASES];
    int n_vpars;
    double vpars[POINCARE_MAX_VPARS];
    double s_min;      // <= 0 disables; else s <= s_min stops with hit_idx = -2.0
    double s_max;      // <= 0 disables; else s >= s_max stops with hit_idx = -1.0
    int max_hits;      // >= 0; stops when hit_count >= max_hits (if max_hits > 0)
    bool phases_stop;  // stop on first phase-plane crossing
    bool vpars_stop;   // stop on first vpar-plane crossing
};
__constant__ PoincareConfig poincare_cfg_d;

// Per-warp crossing bookkeeping, only instantiated by the track_hits kernels.
struct PoincareWarpState {
    long long zeta_turns[PARTICLES_PER_BLOCK];
    double theta_unwrapped[PARTICLES_PER_BLOCK];
    int hit_count[PARTICLES_PER_BLOCK];
    int p_idx[PARTICLES_PER_BLOCK];
    bool stopped[PARTICLES_PER_BLOCK];
    double stop_t[PARTICLES_PER_BLOCK];
    double stop_state[4 * PARTICLES_PER_BLOCK];
};
struct EmptyPoincareWarpState {};

// ---------------------------------------------------------------------------
// Weighted Birkhoff averaging.  The scalar per-sample evaluator and the
// reduction kernel only ever run in double precision, so the configuration
// and the buffers use plain double / int types.
// ---------------------------------------------------------------------------
struct WbaConfig {
    double dt_save;
    int max_samples;
    double helicity_M, helicity_N, inv_denom;
    bool record_energy;
};
__constant__ WbaConfig wba_cfg_d;

// Device pointers owned by one WBA launch.  Passed by value to the tracing
// kernel only when track_wba is true; the large peta/energy buffers never
// leave VRAM.
struct WbaPointers {
    const double* psip_cells_d;   // 4 * n_x1 radial Lagrange knots
    const double* I_cells_d;      // 4 * n_x1, or nullptr (vacuum)
    double* peta_buf_d;           // nparticles * max_samples
    double* energy_buf_d;         // nparticles * max_samples, or nullptr
    int* sample_counts_d;         // nparticles
    int* sample_overflow_d;       // nparticles
    int* hit_sample_counts_d;     // nparticles * max_hits, or nullptr
    double* summary_d;            // nparticles * 12
};

// Per-warp WBA bookkeeping, only instantiated by the track_wba kernels.
struct WbaWarpState {
    int sample_count[PARTICLES_PER_BLOCK];
    int overflow[PARTICLES_PER_BLOCK];
    double sum_s[PARTICLES_PER_BLOCK];
    double sum_peta[PARTICLES_PER_BLOCK];
    double sum_E[PARTICLES_PER_BLOCK];
    double peta_0[PARTICLES_PER_BLOCK];
    double E_0[PARTICLES_PER_BLOCK];
    double t_last[PARTICLES_PER_BLOCK];
    double s_last[PARTICLES_PER_BLOCK];
    double th_last[PARTICLES_PER_BLOCK];
    double ze_last[PARTICLES_PER_BLOCK];
    double vp_last[PARTICLES_PER_BLOCK];
    double peta_last[PARTICLES_PER_BLOCK];
    double E_last[PARTICLES_PER_BLOCK];
};
struct EmptyWbaWarpState {};

// global counter for workstealing
__device__ int next_particle_d;

// interpolate performs tricubic interpolation in the r, phi, z coordinates
// which we assume is on a regular grid
// the name of these coordinates only reflects the original cylindircal coordinates
// this function works in general
//
// the n interpolant elements are written to out in order
// interpolant data is stored in data in 64 interpolation pt windows
// with n contiguous entries at each point
//
// shape values are precomputed in build_state and here we are computing the needed inner product
// cell_index_start stores the grid index for interpolation in the r, phi, z coordinates
// r_shape, phi_shape, z_shape store shape function elements
// nphi and nz indicate how many grid pts there are in phi and z directions
//
// CUDA has rhypot(double,double) and rhypotf(float,float) but no float
// overload of rhypot, so dispatch explicitly on T to keep float kernels free
// of accidental FP64 promotion.
template <typename T>
__device__ __forceinline__ T hypot_T(T x, T y){
    if constexpr (sizeof(T) == sizeof(float))
        return hypotf(x, y);
    else
        return hypot(x, y);
}

template <typename T>
__device__ __forceinline__ T fast_rhypot_T(T x, T y){
    const T s2 = x * x + y * y;
    if constexpr (sizeof(T) == sizeof(float)) {
        if (s2 >= 1e-30f && s2 <= 1e30f) return rsqrtf(s2);
        return rhypotf(x, y);
    } else {
        if (s2 >= 1e-280 && s2 <= 1e280) return rsqrt(s2);
        return rhypot(x, y);
    }
}

template <typename T>
__device__ __forceinline__ T rcbrt_T(T x){
    if constexpr (sizeof(T) == sizeof(float))
        return rcbrtf(x);
    else
        return rcbrt(x);
}

template <typename T>
__device__ __forceinline__ T wrap_periodic_T(T x, T period, T inv_period){
    const T q = x * inv_period;
    if constexpr (sizeof(T) == sizeof(float)) {
        if (period >= 1.17549435e-38f && isfinite(period) && fabsf(q) < 2097152.0f) {
            float k = truncf(q);
            float r = fmaf(-k, period, x);
            if (x >= 0.0f) {
                if (r < 0.0f) { k -= 1.0f; r = fmaf(-k, period, x); }
                else if (r >= period) { k += 1.0f; r = fmaf(-k, period, x); }
                if (r >= 0.0f && r < period) return r;
            } else {
                if (r > 0.0f) { k += 1.0f; r = fmaf(-k, period, x); }
                else if (r <= -period) { k -= 1.0f; r = fmaf(-k, period, x); }
                if (r <= 0.0f && r > -period) {
                    r += period * (r < 0.0f);
                    return r;
                }
            }
        }
        float r = fmodf(x, period);
        r += period * (r < 0.0f);
        return r;
    } else {
        if (period >= 2.2250738585072014e-308 && isfinite(period) && fabs(q) < 1125899906842624.0) {
            double k = trunc(q);
            double r = fma(-k, period, x);
            if (x >= 0.0) {
                if (r < 0.0) { k -= 1.0; r = fma(-k, period, x); }
                else if (r >= period) { k += 1.0; r = fma(-k, period, x); }
                if (r >= 0.0 && r < period) return r;
            } else {
                if (r > 0.0) { k += 1.0; r = fma(-k, period, x); }
                else if (r <= -period) { k -= 1.0; r = fma(-k, period, x); }
                if (r <= 0.0 && r > -period) {
                    r += period * (r < 0.0);
                    return r;
                }
            }
        }
        double r = fmod(x, period);
        r += period * (r < 0.0);
        return r;
    }
}

template <typename T>
__device__ __forceinline__ void sincos_T(T angle, T* s, T* c){
    if constexpr (sizeof(T) == sizeof(float))
        sincosf(angle, s, c);
    else
        sincos(angle, s, c);
}

template <typename T, int n>
__device__ __forceinline__ void interpolate_col_3d_body(
    int zz, int lane, int p, bool p_valid,
    T* __restrict__ out,
    const T* __restrict__ lane_ptr,
    T wx, T wy0, T wy1, T wz0, T wz1, T wz2, T wz3,
    T shape_jk1, T shape_jk2,
    const T* __restrict__ shape_fun_vals)
{
    T local_val = static_cast<T>(0);
    if constexpr (sizeof(T) == 4) {
        if (p_valid) {
            // Float: lane l owns the eight contiguous knots 8*l .. 8*l+7 of
            // a cell row, one aligned 32-byte run -> two float4 loads.
            const float4* __restrict__ cur =
                reinterpret_cast<const float4*>(lane_ptr + 64 * zz);
            const float4 a = __ldg(cur);
            const float4 b = __ldg(cur + 1);
            const T s0 = wz0 * a.x + wz1 * a.y + wz2 * a.z + wz3 * a.w;
            const T s1 = wz0 * b.x + wz1 * b.y + wz2 * b.z + wz3 * b.w;
            local_val = wx * (wy0 * s0 + wy1 * s1);
        }
    } else {
        if (p_valid) {
            // Double: strided lane mapping (jj = lane >> 2, kk = lane & 3),
            // sequential ii = 0..3 summation order, read-only __ldg loads.
            const T* __restrict__ cur = lane_ptr + 64 * zz;
            #pragma unroll
            for (int ii = 0; ii < 4; ++ii) {
                const T shape_i = shape_fun_vals[ii * PARTICLES_PER_BLOCK + p];
                local_val += shape_i
                    * (shape_jk1 * __ldg(cur + 16 * ii)
                     + shape_jk2 * __ldg(cur + 16 * ii + 8));
            }
        }
    }

    // Every shuffle stays unconditional across all lanes.
    local_val += __shfl_down_sync(FULL_MASK, local_val, 4);
    local_val += __shfl_down_sync(FULL_MASK, local_val, 2);
    local_val += __shfl_down_sync(FULL_MASK, local_val, 1);
    if (lane == 0 && p_valid) {
        out[PARTICLES_PER_BLOCK * zz + p] = local_val;
    }
}

template <typename T, int n>
__device__ void interpolate(T* __restrict__ out, const T* __restrict__ data, const int* __restrict__ cell_index_start,
    const T* __restrict__ shape_fun_vals, const bool* __restrict__ is_valid){

    const int wlane = warp_lane();
    const int lane = wlane & 7;

    // 8 threads per particle, iterate over particles in the warp
    for(int p = wlane >> 3; p < PARTICLES_PER_BLOCK; p += 4){
        // only issue loads if the particle is still alive; build_state leaves
        // the indices/weights of the unused slots in a partial batch unwritten
        const bool p_valid = is_valid[p];

        T wx = static_cast<T>(0), wy0 = static_cast<T>(0), wy1 = static_cast<T>(0);
        T wz0 = static_cast<T>(0), wz1 = static_cast<T>(0), wz2 = static_cast<T>(0), wz3 = static_cast<T>(0);
        const T* __restrict__ lane_ptr = data;
        T shape_jk1 = static_cast<T>(0), shape_jk2 = static_cast<T>(0);

        if constexpr (sizeof(T) == 4){
            if(p_valid){
                const int ipos = lane >> 1;
                const int jpair = lane & 1;
                const int i = cell_index_start[3*p];
                const int j = cell_index_start[3*p + 1];
                const int k = cell_index_start[3*p + 2];
                wx  = shape_fun_vals[ipos*PARTICLES_PER_BLOCK + p];
                wy0 = shape_fun_vals[(4 + 2*jpair)*PARTICLES_PER_BLOCK + p];
                wy1 = shape_fun_vals[(5 + 2*jpair)*PARTICLES_PER_BLOCK + p];
                wz0 = shape_fun_vals[8*PARTICLES_PER_BLOCK + p];
                wz1 = shape_fun_vals[9*PARTICLES_PER_BLOCK + p];
                wz2 = shape_fun_vals[10*PARTICLES_PER_BLOCK + p];
                wz3 = shape_fun_vals[11*PARTICLES_PER_BLOCK + p];
                const int cell_base = 64*n*(i*n_x2_d * n_x3_d + j*n_x3_d + k);
                lane_ptr = data + cell_base + 8*lane;
            }
        } else {
            const int jj = lane >> 2;
            const int kk = lane & 3;
            if(p_valid){
                const int i = cell_index_start[3*p];
                const int j = cell_index_start[3*p + 1];
                const int k = cell_index_start[3*p + 2];
                const int cell_base = 64*n*(i*n_x2_d * n_x3_d + j*n_x3_d + k);
                lane_ptr = data + cell_base + 4*jj + kk;
                const T wz = shape_fun_vals[(8 + kk)*PARTICLES_PER_BLOCK + p];
                shape_jk1 = wz * shape_fun_vals[(4 + jj)*PARTICLES_PER_BLOCK + p];
                shape_jk2 = wz * shape_fun_vals[(4 + jj + 2)*PARTICLES_PER_BLOCK + p];
            }
        }

        for(int zz=0; zz<n; ++zz){
            interpolate_col_3d_body<T, n>(
                zz, lane, p, p_valid, out, lane_ptr,
                wx, wy0, wy1, wz0, wz1, wz2, wz3,
                shape_jk1, shape_jk2, shape_fun_vals);
        }
    }
}

// Flux-function columns an RHS needs to be 1D before its 1D kernel is
// launched: G (col 4) and iota (col 5 in vacuum, col 8 otherwise). The
// optional flux columns 5..7 and 9 are dispatched per column via flux_1d_mask_d.
template <RHS id>
__host__ __device__ constexpr unsigned int rhs_required_1d_mask(){
    if constexpr (id == RHS::GC_BoozerVacuum) {
        return (1u << 4) | (1u << 5);
    } else if constexpr (id == RHS::GC_Boozer || id == RHS::GC_BoozerVacuumSAW
                         || id == RHS::GC_BoozerNoKSAW) {
        return (1u << 4) | (1u << 8);
    } else {
        return 0u;
    }
}

// interpolate() with the flux-function columns of the Boozer RHS read from
// the 1D radial profile at (j, k) = (0, 0) when use_1d_flux is set.
template <typename T, RHS id, bool coll, bool use_1d_flux = false>
__device__ void interpolate_rhs(T* __restrict__ out, const T* __restrict__ data, const int* __restrict__ cell_index_start,
    const T* __restrict__ shape_fun_vals, const bool* __restrict__ is_valid){

    constexpr int n = map_rhs_to_n_interpolants<id, coll>();
    constexpr unsigned int req_mask = rhs_required_1d_mask<id>();

    if constexpr (!use_1d_flux || req_mask == 0u) {
        interpolate<T, n>(out, data, cell_index_start, shape_fun_vals, is_valid);
        return;
    } else {

    const int wlane = warp_lane();

    // Per-particle fallback: an active particle that extrapolates outside
    // [0, 3]^3 (L1(w) > 1.7) or carries non-finite weights uses the exact 3D
    // interpolation for every flux column, preserving 0*inf/NaN semantics
    // and bounding 1D condition numbers <= 20. Invalid slots remain in box so
    // they never trigger a fallback. One ballot broadcasts all 8 per-particle
    // decisions without coupling any particle's arithmetic to its warp-mates.
    bool p_in_box = true;
    if (wlane < PARTICLES_PER_BLOCK && is_valid[wlane]) {
        T l1[3];
        for (int d = 0; d < 3; ++d) {
            l1[d] = fabs(shape_fun_vals[(4*d + 0) * PARTICLES_PER_BLOCK + wlane])
                  + fabs(shape_fun_vals[(4*d + 1) * PARTICLES_PER_BLOCK + wlane])
                  + fabs(shape_fun_vals[(4*d + 2) * PARTICLES_PER_BLOCK + wlane])
                  + fabs(shape_fun_vals[(4*d + 3) * PARTICLES_PER_BLOCK + wlane]);
        }
        p_in_box = (l1[0] <= static_cast<T>(1.7))
                && (l1[1] <= static_cast<T>(1.7))
                && (l1[2] <= static_cast<T>(1.7));
    }
    const unsigned int in_box_bits = __ballot_sync(FULL_MASK, p_in_box) & 0xFFu;

    const int lane = wlane & 7;
    const unsigned int mask_1d = flux_1d_mask_d;

    // 1. Evaluate true 3D columns. Optional 1D flux columns are evaluated here
    // only for particles that need the fallback, so each particle's bits are
    // independent of its warp-mates. Every guard below is warp-uniform; only
    // the p_valid argument passed to interpolate_col_3d_body varies per particle.
    for (int p = wlane >> 3; p < PARTICLES_PER_BLOCK; p += 4) {
        const bool p_valid = is_valid[p];
        const bool p_fallback = p_valid && (((in_box_bits >> p) & 1u) == 0u);

        T wx = static_cast<T>(0), wy0 = static_cast<T>(0), wy1 = static_cast<T>(0);
        T wz0 = static_cast<T>(0), wz1 = static_cast<T>(0), wz2 = static_cast<T>(0), wz3 = static_cast<T>(0);
        const T* __restrict__ lane_ptr = data;
        T shape_jk1 = static_cast<T>(0), shape_jk2 = static_cast<T>(0);

        if constexpr (sizeof(T) == 4) {
            if (p_valid) {
                const int ipos = lane >> 1;
                const int jpair = lane & 1;
                const int i = cell_index_start[3*p];
                const int j = cell_index_start[3*p + 1];
                const int k = cell_index_start[3*p + 2];
                wx  = shape_fun_vals[ipos*PARTICLES_PER_BLOCK + p];
                wy0 = shape_fun_vals[(4 + 2*jpair)*PARTICLES_PER_BLOCK + p];
                wy1 = shape_fun_vals[(5 + 2*jpair)*PARTICLES_PER_BLOCK + p];
                wz0 = shape_fun_vals[8*PARTICLES_PER_BLOCK + p];
                wz1 = shape_fun_vals[9*PARTICLES_PER_BLOCK + p];
                wz2 = shape_fun_vals[10*PARTICLES_PER_BLOCK + p];
                wz3 = shape_fun_vals[11*PARTICLES_PER_BLOCK + p];
                const int cell_base = 64*n*(i*n_x2_d * n_x3_d + j*n_x3_d + k);
                lane_ptr = data + cell_base + 8*lane;
            }
        } else {
            const int jj = lane >> 2;
            const int kk = lane & 3;
            if (p_valid) {
                const int i = cell_index_start[3*p];
                const int j = cell_index_start[3*p + 1];
                const int k = cell_index_start[3*p + 2];
                const int cell_base = 64*n*(i*n_x2_d * n_x3_d + j*n_x3_d + k);
                lane_ptr = data + cell_base + 4*jj + kk;
                const T wz = shape_fun_vals[(8 + kk)*PARTICLES_PER_BLOCK + p];
                shape_jk1 = wz * shape_fun_vals[(4 + jj)*PARTICLES_PER_BLOCK + p];
                shape_jk2 = wz * shape_fun_vals[(4 + jj + 2)*PARTICLES_PER_BLOCK + p];
            }
        }

        auto col_3d = [&](int zz, bool valid) {
            interpolate_col_3d_body<T, n>(
                zz, lane, p, valid, out, lane_ptr,
                wx, wy0, wy1, wz0, wz1, wz2, wz3,
                shape_jk1, shape_jk2, shape_fun_vals);
        };
        // An optional flux column is 3D for everyone when its mask bit is 0,
        // and for the fallback particles only otherwise.
        auto optional_col = [&](int zz) {
            const bool col_1d = (mask_1d & (1u << zz)) != 0u;
            if (!col_1d || in_box_bits != 0xFFu) {
                col_3d(zz, col_1d ? p_fallback : p_valid);
            }
        };

        // All Boozer RHS variants share 3D cols 0..3 (modB, dmodBds, dmodBdtheta, dmodBdzeta).
        for (int zz = 0; zz < 4; ++zz) {
            col_3d(zz, p_valid);
        }
        // Optional flux cols: 5..7 (dGds, I, dIds) and 9 (diotads); VacuumSAW
        // does not read 5..7.
        if constexpr (id == RHS::GC_Boozer || id == RHS::GC_BoozerNoKSAW) {
            for (int zz = 5; zz < 8; ++zz) {
                optional_col(zz);
            }
        }
        if constexpr (id == RHS::GC_BoozerVacuumSAW || id == RHS::GC_BoozerNoKSAW) {
            optional_col(9);
        }
        // Required flux cols G and iota use 3D only for fallback particles;
        // in-box particles take the 1D path in Section 2.
        if (in_box_bits != 0xFFu) {
            col_3d(4, p_fallback);
            col_3d(id == RHS::GC_BoozerVacuum ? 5 : 8, p_fallback);
        }
        // Finite-beta Boozer also has 3D cols 9..11 (K, dKdtheta, dKdzeta).
        if constexpr (id == RHS::GC_Boozer) {
            for (int zz = 9; zz < 12; ++zz) {
                col_3d(zz, p_valid);
            }
        }
    }

    // 2. Evaluate the verified well-conditioned 1D flux columns across all
    // 8 particles x 4 column slots in parallel (zero shuffles, L1-resident).
    // Only in-box particles participate: out-of-box particles already hold
    // their exact 3D values from Section 1 and must not be overwritten.
    const int p1d = wlane & 7;
    const int slot = wlane >> 3;
    if (is_valid[p1d] && (((in_box_bits >> p1d) & 1u) != 0u)) {
        const int i = cell_index_start[3 * p1d];
        const T wx0 = shape_fun_vals[0 * PARTICLES_PER_BLOCK + p1d];
        const T wx1 = shape_fun_vals[1 * PARTICLES_PER_BLOCK + p1d];
        const T wx2 = shape_fun_vals[2 * PARTICLES_PER_BLOCK + p1d];
        const T wx3 = shape_fun_vals[3 * PARTICLES_PER_BLOCK + p1d];
        const T* __restrict__ cell_i00 = data + 64 * n * (i * n_x2_d * n_x3_d);

        auto eval_1d = [&](int col) {
            const T* __restrict__ cptr = cell_i00 + 64 * col;
            if constexpr (sizeof(T) == 4) {
                out[PARTICLES_PER_BLOCK * col + p1d] =
                    (wx0 * __ldg(cptr + 0) + wx2 * __ldg(cptr + 32))
                  + (wx1 * __ldg(cptr + 16) + wx3 * __ldg(cptr + 48));
            } else {
                T acc = wx0 * __ldg(cptr + 0);
                acc += wx1 * __ldg(cptr + 16);
                acc += wx2 * __ldg(cptr + 32);
                acc += wx3 * __ldg(cptr + 48);
                out[PARTICLES_PER_BLOCK * col + p1d] = acc;
            }
        };
        auto col_is_1d = [&](int col) { return (mask_1d & (1u << col)) != 0u; };

        if constexpr (id == RHS::GC_BoozerVacuum) {
            if (slot < 2) eval_1d(4 + slot);
        } else if constexpr (id == RHS::GC_BoozerVacuumSAW) {
            if (slot == 0) eval_1d(4);
            else if (slot == 1) eval_1d(8);
            else if (slot == 2 && col_is_1d(9)) eval_1d(9);
        } else {
            // GC_Boozer and GC_BoozerNoKSAW: slot s owns col 4 + s, slot 0
            // also iota; NoKSAW's slot 1 also takes diotads.
            const int col = 4 + slot;
            if (slot == 0 || col_is_1d(col)) eval_1d(col);
            if (slot == 0) eval_1d(8);
            else if (id == RHS::GC_BoozerNoKSAW && slot == 1 && col_is_1d(9)) eval_1d(9);
        }
    }
    } // end if constexpr (use_1d_flux)
}


// ---------------------------------------------------------------------------
// Scalar WBA evaluator.  It mirrors build_state + interpolate +
// eval_saw_harmonics exactly, but for one point and in double precision.
// The table layout is (cell, column, 64 knots) with knot index
// 16*ii + 4*jj + kk for radial knot ii and angular knots (jj, kk).
// ---------------------------------------------------------------------------
struct WbaScalarAxis {
    int cell;
    double w[4];
};

__device__ __forceinline__ WbaScalarAxis wba_axis_weights(double value, int coord)
{
    WbaScalarAxis out;
    const double inv_grid_size = grid_ranges_d[coord*4 + 3];
    const double min_bound = grid_ranges_d[coord*4 + 0];
    const double raw_offset = (value - min_bound) * inv_grid_size;
    int index = 3*((int)raw_offset / 3);
    index = min(index, (int)grid_ranges_d[coord*4 + 2] - 4);
    index = max(index, 0);

    const double r = raw_offset - (double)index;
    const double x_minus_1 = r - 1.0;
    const double x_minus_2 = r - 2.0;
    const double x_minus_3 = r - 3.0;
    const double prod23 = x_minus_2 * x_minus_3;
    const double prodx1 = r * x_minus_1;

    out.cell = index / 3;
    out.w[0] = -(1.0/6.0) * x_minus_1 * prod23;
    out.w[1] = 0.5 * r * prod23;
    out.w[2] = -0.5 * prodx1 * x_minus_3;
    out.w[3] = (1.0/6.0) * prodx1 * x_minus_2;
    return out;
}

template <typename T>
__device__ __forceinline__ double wba_sum_3d(const T* __restrict__ data, int ncols,
    int cell_idx, int col, const double wx[4], const double wy[4], const double wz[4])
{
    const size_t base = ((size_t)64 * (size_t)ncols * (size_t)cell_idx)
                      + (size_t)64 * (size_t)col;
    double acc = 0.0;
    #pragma unroll
    for (int ii = 0; ii < 4; ++ii) {
        double row = 0.0;
        #pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
            double ang = 0.0;
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                ang += wz[kk] * (double)__ldg(data + base
                    + (size_t)(16*ii + 4*jj + kk));
            }
            row += wy[jj] * ang;
        }
        acc += wx[ii] * row;
    }
    return acc;
}

// Exact 1D flux-column evaluation from cell (i, 0, 0), matching eval_1d in
// interpolate_rhs (nodes 0, 16, 32, 48 and the same summation order).
template <typename T>
__device__ __forceinline__ double wba_sum_1d(const T* __restrict__ data, int ncols,
    int i, int col, const double wx[4])
{
    const size_t base = (size_t)64 * (size_t)ncols
                      * ((size_t)i * (size_t)n_x2_d * (size_t)n_x3_d)
                      + (size_t)64 * (size_t)col;
    const T* __restrict__ cptr = data + base;
    double acc = wx[0] * (double)__ldg(cptr + 0);
    acc += wx[1] * (double)__ldg(cptr + 16);
    acc += wx[2] * (double)__ldg(cptr + 32);
    acc += wx[3] * (double)__ldg(cptr + 48);
    return acc;
}

// 1D radial cell-major buffer (psip_cells / I_cells).
__device__ __forceinline__ double wba_sum_cells(const double* __restrict__ cells,
    int i, const double wx[4])
{
    const double* __restrict__ cptr = cells + 4 * (size_t)i;
    double acc = wx[0] * __ldg(cptr + 0);
    acc += wx[1] * __ldg(cptr + 1);
    acc += wx[2] * __ldg(cptr + 2);
    acc += wx[3] * __ldg(cptr + 3);
    return acc;
}

// Mirror of the SAW harmonic sum in shearalfvenwave.h: Phi = sum phihat_h
// sin(arg), alpha = sum -Phi_h * alpha_fac, always with the original
// (unfolded) theta/zeta.
template <RHS id>
__device__ __forceinline__ void wba_saw_phi_alpha(double s, double theta, double zeta,
    double t, double G, double I, double iota,
    double& Phi, double& alpha,
    const double* __restrict__ saw_params, const int* __restrict__ saw_m,
    const int* __restrict__ saw_n, const double* __restrict__ saw_phihats,
    int saw_nharmonics)
{
    if (saw_nharmonics <= 0) return;

    const int saw_ns = (int)saw_srange_d[2];
    const int saw_last_index = saw_ns > 0 ? saw_ns - 1 : 0;
    const double saw_ds = (saw_ns >= 2) ? saw_srange_d[3] : 0.0;
    int s_index = 0;
    double s_diff = 0.0;
    if (saw_ns >= 2) {
        if (s >= saw_srange_d[1]) {
            s_index = saw_last_index;
            s_diff = 0.0;
        } else if (s <= saw_srange_d[0]) {
            s_index = 0;
            s_diff = s - saw_srange_d[0];
        } else if (saw_ds != 0.0) {
            double raw_index = (s - saw_srange_d[0]) / saw_ds;
            if (!(raw_index > 0.0)) raw_index = 0.0;
            else if (raw_index > (double)saw_last_index) raw_index = (double)saw_last_index;
            s_index = (int)raw_index;
            s_diff = s - (saw_srange_d[0] + (double)s_index * saw_ds);
        }
    }

    const int off = s_index * saw_nharmonics;
    const int off_next = min(s_index + 1, saw_last_index) * saw_nharmonics;
    const bool flat_slope = (off_next == off || saw_ds == 0.0);
    const int nh = saw_nharmonics;

    for (int h = 0; h < nh; ++h) {
        const double left_phihat = __ldg(saw_phihats + off + h);
        const double right_phihat = __ldg(saw_phihats + off_next + h);
        const double s_slope = flat_slope ? 0.0
            : (right_phihat - left_phihat) / saw_ds;
        const double phihat_s = left_phihat + s_slope * s_diff;

        const double omega_h = __ldg(saw_params + h);
        const double inv_omega_h = __ldg(saw_params + nh + h);
        const double phase_h = __ldg(saw_params + 2*nh + h);
        const int m = __ldg(saw_m + h);
        const int n = __ldg(saw_n + h);
        const double arg = (double)m * theta - (double)n * zeta
                         + omega_h * t + phase_h;
        const double Phi_h = phihat_s * sin(arg);
        const double I_saw = (id == RHS::GC_BoozerVacuumSAW) ? 0.0 : I;
        const double alpha_fac = ((double)m * iota - (double)n) * inv_omega_h
                               / (G + iota * I_saw);
        Phi += Phi_h;
        alpha += -Phi_h * alpha_fac;
    }
}

// Evaluate (p_eta, E) exactly as the CPU WBA helpers do.
template <RHS id, typename... Args>
__device__ __forceinline__ void eval_wba_peta_energy(double x1, double x2,
    double zeta, double t, double vpar, double mu_step,
    const double* __restrict__ quadpts, WbaPointers const& wp,
    double& peta_out, double& E_out, Args... args)
{
    constexpr int ncols = map_rhs_to_n_interpolants<id, false>();

    const double s = hypot(x1, x2);
    const bool sym = x2 < 0.0;
    const double theta_sym = atan2(fabs(x2), x1);
    const double period = grid_ranges_d[9];
    double z = wrap_periodic_T(zeta, period, inv_grid_end_d[2]);
    if (sym) z = period - z;

    const WbaScalarAxis ax = wba_axis_weights(s, 0);
    const WbaScalarAxis ay = wba_axis_weights(theta_sym, 1);
    const WbaScalarAxis az = wba_axis_weights(z, 2);
    const double* wx = ax.w;
    const double* wy = ay.w;
    const double* wz = az.w;

    const int cell_idx = ax.cell * n_x2_d * n_x3_d
                       + ay.cell * n_x3_d + az.cell;
    const unsigned int mask_1d = flux_1d_mask_d;

    const double modB = wba_sum_3d(quadpts, ncols, cell_idx, 0, wx, wy, wz);
    const double G = (mask_1d & (1u << 4))
        ? wba_sum_1d(quadpts, ncols, ax.cell, 4, wx)
        : wba_sum_3d(quadpts, ncols, cell_idx, 4, wx, wy, wz);

    double I = 0.0;
    if constexpr (id == RHS::GC_BoozerVacuum) {
        if (wp.I_cells_d != nullptr) {
            I = wba_sum_cells(wp.I_cells_d, ax.cell, wx);
        }
    } else if constexpr (id == RHS::GC_BoozerVacuumSAW) {
        // Vacuum SAW dynamics and alpha denominator both set I = 0.
        I = 0.0;
    } else {
        I = (mask_1d & (1u << 6))
            ? wba_sum_1d(quadpts, ncols, ax.cell, 6, wx)
            : wba_sum_3d(quadpts, ncols, cell_idx, 6, wx, wy, wz);
    }

    const double psip = wba_sum_cells(wp.psip_cells_d, ax.cell, wx);

    double Phi = 0.0;
    double alpha = 0.0;
    if constexpr (id == RHS::GC_BoozerVacuumSAW || id == RHS::GC_BoozerNoKSAW) {
        const double iota = (mask_1d & (1u << 8))
            ? wba_sum_1d(quadpts, ncols, ax.cell, 8, wx)
            : wba_sum_3d(quadpts, ncols, cell_idx, 8, wx, wy, wz);
        const double theta_orig = atan2(x2, x1);
        wba_saw_phi_alpha<id>(s, theta_orig, zeta, t, G, I, iota,
            Phi, alpha, args...);
    }

    const double psi = psi0_d * s;
    peta_out = -((wba_cfg_d.helicity_M * G + wba_cfg_d.helicity_N * I)
                 * (mass_d * vpar / modB + charge_d * alpha)
                 + charge_d * (wba_cfg_d.helicity_N * psi
                               - wba_cfg_d.helicity_M * psip))
               * wba_cfg_d.inv_denom;
    E_out = 0.5 * mass_d * vpar * vpar + mass_d * mu_step * modB
          + charge_d * Phi;
}


// calc_derivs implementation for guiding center cartesian vacuum tracing
// id selects the collisionless or the collisional instantiation, which differ
// only in the deriv stride and in the two extra columns the kick reads.
template <typename T, RHS id, bool coll>
__device__ void rhs_GC_CartesianVacuum(int deriv_id, T* __restrict__ derivs, const T* __restrict__ x_temp, const T* __restrict__ block_interpolants, const bool* __restrict__ symmetry_exploited, const T* __restrict__ mu){
    constexpr int nout = map_rhs_to_n_deriv_outputs<id, coll>();

    T x = x_temp[1*PARTICLES_PER_BLOCK];
    T y = x_temp[2*PARTICLES_PER_BLOCK];
    T z = x_temp[3*PARTICLES_PER_BLOCK];
    T v_par = x_temp[4*PARTICLES_PER_BLOCK];

    T B_r = block_interpolants[0*PARTICLES_PER_BLOCK];
    T B_phi = block_interpolants[1*PARTICLES_PER_BLOCK];
    T B_z = block_interpolants[2*PARTICLES_PER_BLOCK];
    T GradAbsB_r = block_interpolants[3*PARTICLES_PER_BLOCK];
    T GradAbsB_phi = block_interpolants[4*PARTICLES_PER_BLOCK];
    T GradAbsB_z = block_interpolants[5*PARTICLES_PER_BLOCK];

    T sign = symmetry_exploited[0] ? (T)-1.0 : (T)1.0;
    B_r *= sign;
    GradAbsB_phi *= sign;
    GradAbsB_z *= sign;

    T inv_r = fast_rhypot_T(x, y);
    T cos_phi = x*inv_r;
    T sin_phi = y*inv_r;
    T B_x = cos_phi * B_r - sin_phi * B_phi;
    T B_y = sin_phi * B_r + cos_phi * B_phi;
    T GradAbsB_x = cos_phi * GradAbsB_r - sin_phi * GradAbsB_phi;
    T GradAbsB_y = sin_phi * GradAbsB_r + cos_phi * GradAbsB_phi;

    T AbsB = sqrt(B_x*B_x + B_y*B_y + B_z*B_z);
    T half_v_perp2 = mu[0]*AbsB;
    T fak1 = (v_par/AbsB);
    T fak2 = (T(mass_d)/(T(charge_d)*AbsB*AbsB*AbsB))*(half_v_perp2 + v_par*v_par);

    T BcrossGradAbsB_elt = B_y*GradAbsB_z - B_z*GradAbsB_y;
    derivs[(nout*deriv_id + 0)*PARTICLES_PER_BLOCK] = fak1*B_x + fak2*BcrossGradAbsB_elt;
    BcrossGradAbsB_elt = B_z*GradAbsB_x - B_x*GradAbsB_z;
    derivs[(nout*deriv_id + 1)*PARTICLES_PER_BLOCK] = fak1*B_y + fak2*BcrossGradAbsB_elt;
    BcrossGradAbsB_elt = B_x*GradAbsB_y - B_y*GradAbsB_x;
    derivs[(nout*deriv_id + 2)*PARTICLES_PER_BLOCK] = fak1*B_z + fak2*BcrossGradAbsB_elt;
    derivs[(nout*deriv_id + 3)*PARTICLES_PER_BLOCK] = -mu[0]*(B_x*GradAbsB_x + B_y*GradAbsB_y + B_z*GradAbsB_z)/AbsB;
    derivs[(nout*deriv_id + 4)*PARTICLES_PER_BLOCK] = block_interpolants[6*PARTICLES_PER_BLOCK]; // boundary dist fn

    // if collisions are turned on, write out AbsB and the flux label interpolant
    if constexpr (coll){
        derivs[(nout*deriv_id + 5)*PARTICLES_PER_BLOCK] = AbsB;
        derivs[(nout*deriv_id + 6)*PARTICLES_PER_BLOCK] = block_interpolants[7*PARTICLES_PER_BLOCK]; // flux label
    }

}


// calc_derivs implementation for guiding center boozer vacuum tracing
template <typename T, RHS id, bool coll>
__device__ void rhs_GC_BoozerVacuum(int deriv_id, T* __restrict__ derivs, const T* __restrict__ x_temp, const T* __restrict__ block_interpolants, const bool* __restrict__ symmetry_exploited, const T* __restrict__ mu){
    constexpr int nout = map_rhs_to_n_deriv_outputs<id, coll>();

    T x1 = x_temp[1*PARTICLES_PER_BLOCK];
    T x2 = x_temp[2*PARTICLES_PER_BLOCK];

    T inv_s = fast_rhypot_T(x1, x2);
    T v_par = x_temp[4*PARTICLES_PER_BLOCK];

    T modB = block_interpolants[0*PARTICLES_PER_BLOCK];
    T dmodBds = block_interpolants[1*PARTICLES_PER_BLOCK];
    T dmodBdtheta = block_interpolants[2*PARTICLES_PER_BLOCK];
    T dmodBdzeta = block_interpolants[3*PARTICLES_PER_BLOCK];
    T G = block_interpolants[4*PARTICLES_PER_BLOCK];
    T iota = block_interpolants[5*PARTICLES_PER_BLOCK];
    T mu_val = mu[0];

    T modB_inv_G = modB / G;

    T sign = symmetry_exploited[0] ? (T)-1.0 : (T)1.0;
    dmodBdtheta *= sign;
    dmodBdzeta *= sign;


    T fak1 = T(mass_d)*(v_par*v_par/modB + mu_val) * T(inv_psi0_charge_d);
    T sdot = -dmodBdtheta*fak1;
    T zetadot = v_par*modB_inv_G;
    T tdot = dmodBds*fak1 + iota*zetadot;

    derivs[(nout*deriv_id + 0)*PARTICLES_PER_BLOCK] = sdot*x1*inv_s - x2*tdot;
    derivs[(nout*deriv_id + 1)*PARTICLES_PER_BLOCK] = sdot*x2*inv_s + x1*tdot;
    derivs[(nout*deriv_id + 2)*PARTICLES_PER_BLOCK] = zetadot;
    derivs[(nout*deriv_id + 3)*PARTICLES_PER_BLOCK] = -(iota*dmodBdtheta + dmodBdzeta)*mu_val*modB_inv_G;

    // if collisions are turned on, write out the magnetic field magnitude
    if constexpr (coll){
        derivs[(nout*deriv_id + 4)*PARTICLES_PER_BLOCK] = modB;
    }

}


// calc_derivs implementation for general guiding center Boozer tracing (with K != 0)
// The equations in this function match those for the CPU tracing at
// tracing.cpp::GuidingCenterBoozerRHS
template<typename T, RHS id, bool coll>
__device__ void rhs_GC_Boozer(int deriv_id, T* __restrict__ derivs, const T* __restrict__ x_temp, const T* __restrict__ block_interpolants, const bool* __restrict__ symmetry_exploited, const T* __restrict__ mu){
    constexpr int nout = map_rhs_to_n_deriv_outputs<id, coll>();

    T x1 = x_temp[1*PARTICLES_PER_BLOCK];
    T x2 = x_temp[2*PARTICLES_PER_BLOCK];

    T inv_s = fast_rhypot_T(x1, x2);
    T v_par = x_temp[4*PARTICLES_PER_BLOCK];

    T modB = block_interpolants[0*PARTICLES_PER_BLOCK];
    T dmodBdpsi = block_interpolants[1*PARTICLES_PER_BLOCK] * T(inv_psi0_d);
    T dmodBdtheta = block_interpolants[2*PARTICLES_PER_BLOCK];
    T dmodBdzeta = block_interpolants[3*PARTICLES_PER_BLOCK];
    T G = block_interpolants[4*PARTICLES_PER_BLOCK];
    T dGdpsi = block_interpolants[5*PARTICLES_PER_BLOCK] * T(inv_psi0_d);
    T I = block_interpolants[6*PARTICLES_PER_BLOCK];
    T dIdpsi = block_interpolants[7*PARTICLES_PER_BLOCK] * T(inv_psi0_d);
    T iota = block_interpolants[8*PARTICLES_PER_BLOCK];
    T K = block_interpolants[9*PARTICLES_PER_BLOCK];
    T dKdtheta = block_interpolants[10*PARTICLES_PER_BLOCK];
    T dKdzeta = block_interpolants[11*PARTICLES_PER_BLOCK];

    T mu_val = mu[0];

    T sign = symmetry_exploited[0] ? (T)-1.0 : (T)1.0;
    dmodBdtheta *= sign;
    dmodBdzeta *= sign;
    K *= sign;

    // General guiding center equations (mode='gc')
    // C = - m v|| K,zeta /|B| - q iota + m v|| G' / |B|
    // F = - m v|| K,theta /|B| + q + m v|| I' / |B|
    // D = (F G - C I) / iota

    T mass_vpar_modB = T(mass_d) * v_par / modB;

    T C = mass_vpar_modB * (-dKdzeta  + dGdpsi) - T(charge_d) * iota;
    T F = mass_vpar_modB * (-dKdtheta + dIdpsi) + T(charge_d) ;
    T inv_D_iota = T(1) / (F * G - C * I);

    T fak1 = mass_vpar_modB * v_par + T(mass_d) * mu_val;

    // sdot = (I |B|,zeta - G |B|,theta) m (v||^2/|B| + mu) / (iota D psi0)
    T sdot = (I * dmodBdzeta - G * dmodBdtheta) * fak1 * inv_D_iota * T(inv_psi0_d);

    // tdot = ((G |B|,psi - K |B|,zeta) m (v||^2/|B| + mu) - C v|| |B|) / (iota D)
    T tdot = ((G * dmodBdpsi - K * dmodBdzeta) * fak1 - C * v_par * modB) * inv_D_iota;

    // zetadot = (F v|| |B| - (|B|,psi I - |B|,theta K) m (v||^2/|B| + mu)) / (iota D)
    T zetadot = (F * v_par * modB - (dmodBdpsi * I - dmodBdtheta * K) * fak1) * inv_D_iota;

    // v||dot = (C |B|,theta - F |B|,zeta) mu |B| / (iota D)
    T vpardot = (C * dmodBdtheta - F * dmodBdzeta) * mu_val * modB * inv_D_iota;

    derivs[(nout*deriv_id + 0)*PARTICLES_PER_BLOCK] = sdot*x1*inv_s - x2*tdot;
    derivs[(nout*deriv_id + 1)*PARTICLES_PER_BLOCK] = sdot*x2*inv_s + x1*tdot;
    derivs[(nout*deriv_id + 2)*PARTICLES_PER_BLOCK] = zetadot;
    derivs[(nout*deriv_id + 3)*PARTICLES_PER_BLOCK] = vpardot;

    // if collisions are turned on, write out the magnitude of the magnetic field
    if constexpr (coll){
        derivs[(nout*deriv_id + 4)*PARTICLES_PER_BLOCK] = modB;
    }
};


// calc_derivs implementation for guiding center boozer vacuum tracing with Shear Alfven Waves
template <typename T, RHS id, bool coll>
__device__ void rhs_GC_BoozerVacuumSAW(int deriv_id, T* __restrict__ derivs, const T* __restrict__ x_temp, const T* __restrict__ block_interpolants, const bool* __restrict__ symmetry_exploited, const T* __restrict__ mu,
                                         const T* __restrict__ saw_params, const int* __restrict__ saw_m, const int* __restrict__ saw_n, const T* __restrict__ saw_phihats, int saw_nharmonics, const bool* __restrict__ is_valid){
    constexpr int nout = map_rhs_to_n_deriv_outputs<id, coll>();
    const int wlane = warp_lane();
    const int tid = wlane & 3;       // [0,3]
    const int base_lane = wlane & ~3;
    const int p = wlane >> 2;        // [0,7] (4 threads per particle, 32 threads = 8 particles)

    const bool p_valid = is_valid[p];
    const T time = p_valid ? x_temp[p] : static_cast<T>(0);
    const T x1 = p_valid ? x_temp[1*PARTICLES_PER_BLOCK + p] : static_cast<T>(0);
    const T x2 = p_valid ? x_temp[2*PARTICLES_PER_BLOCK + p] : static_cast<T>(0);
    const T zeta = p_valid ? x_temp[3*PARTICLES_PER_BLOCK + p] : static_cast<T>(0);

    // Compute polar angle and radial interval ONCE on tid==0 and broadcast across
    // the 4-lane particle group to avoid 4x redundant hypot/atan2/FP64 division.
    T theta = static_cast<T>(0);
    int s_index = 0;
    T s_diff = static_cast<T>(0);
    const int saw_ns = (int)saw_srange_d[2];
    const int saw_last_index = saw_ns > 0 ? saw_ns - 1 : 0;
    const double saw_ds_d = (saw_ns >= 2) ? saw_srange_d[3] : 0.0;

    if (tid == 0 && p_valid) {
        const T s = hypot(x1, x2);
        theta = atan2(x2, x1);
        double s_diff_d = 0.0;
        if(saw_ns >= 2){
            const double s_d = (double)s;
            if(s_d >= saw_srange_d[1]){
                s_index = saw_last_index;
                s_diff_d = 0.0;
            } else if(s_d <= saw_srange_d[0]){
                s_index = 0;
                s_diff_d = s_d - saw_srange_d[0];
            } else if(saw_ds_d != 0.0){
                double raw_index = (s_d - saw_srange_d[0]) / saw_ds_d;
                if(!(raw_index > 0.0))
                    raw_index = 0.0;
                else if (raw_index > (double)saw_last_index)
                    raw_index = (double)saw_last_index;
                s_index = (int)raw_index;
                s_diff_d = s_d - (saw_srange_d[0] + (double)s_index*saw_ds_d);
            }
        }
        s_diff = T(s_diff_d);
    }
    theta   = __shfl_sync(FULL_MASK, theta, base_lane);
    s_index = __shfl_sync(FULL_MASK, s_index, base_lane);
    s_diff  = __shfl_sync(FULL_MASK, s_diff, base_lane);

    // Only iota and diotadpsi are needed inside the harmonic loop; load modB,
    // dmodB*, G, v_par, mu after the loop so they do not occupy ~18 registers
    // across sincos(). (Columns 5,6,7 are unused in VacuumSAW.)
    const T iota = p_valid ? block_interpolants[8*PARTICLES_PER_BLOCK + p] : static_cast<T>(0);

    T dphidpsi = static_cast<T>(0);
    T dphidtheta = static_cast<T>(0);
    T dphidzeta = static_cast<T>(0);
        T dalphadpsi_G = static_cast<T>(0);
        T dalphadtheta_G = static_cast<T>(0);
        T alphadot_G = static_cast<T>(0);

    const int phihat_offset_next = min(s_index + 1, saw_last_index) * saw_nharmonics;
    const int phihat_offset = s_index * saw_nharmonics;

    if (p_valid) {
        const T diotadpsi = block_interpolants[9*PARTICLES_PER_BLOCK + p] * T(inv_psi0_d);
        const bool flat_slope = (phihat_offset_next == phihat_offset || saw_ds_d == 0.0);
        const unsigned int nh_u = static_cast<unsigned int>(saw_nharmonics);
        for (unsigned int i = static_cast<unsigned int>(tid); i < nh_u; i += 4u) {
            const T omega_i = __ldg(saw_params + i);
            const T inv_omega_i = __ldg(saw_params + nh_u + i);
            const T phase_i = __ldg(saw_params + 2u * nh_u + i);
            const T left_phihat = __ldg(saw_phihats + phihat_offset + i);
            const T right_phihat = __ldg(saw_phihats + phihat_offset_next + i);
            const double dphihat = (double)right_phihat - (double)left_phihat;
            const T s_slope = flat_slope
                    ? static_cast<T>(0)
                : static_cast<T>(dphihat / saw_ds_d);

            const int m = __ldg(saw_m + i);
            const int n = __ldg(saw_n + i);

            const T iota_mn = iota * T(m) - T(n);
            const T dalpha_fac_dpsi = diotadpsi * T(m);

                T pt_cos, pt_sin;
            sincos_T(T(m) * theta - T(n) * zeta + omega_i * time + phase_i, &pt_sin, &pt_cos);

            const T phihat_i = left_phihat + s_slope * s_diff;
            const T phi_i = phihat_i * pt_sin;
            const T dphidpsi_i = s_slope * pt_sin * T(inv_psi0_d);
            const T dphidtheta_i = phihat_i * pt_cos * T(m);
            const T dphidzeta_i = -phihat_i * pt_cos * T(n);

            const T alphadot_i = -phihat_i * pt_cos * iota_mn;
            const T dalphadpsi_i = (-dphidpsi_i * iota_mn - phi_i * dalpha_fac_dpsi) * inv_omega_i;
            const T dalphadtheta_i = (-dphidtheta_i * iota_mn) * inv_omega_i;

                dphidpsi += dphidpsi_i;
                dphidtheta += dphidtheta_i;
                dphidzeta += dphidzeta_i;
            alphadot_G += alphadot_i;
            dalphadpsi_G += dalphadpsi_i;
            dalphadtheta_G += dalphadtheta_i;
        }
    }

    // Reduce across the 4 lanes working together on the same particle.
    for (int offset = 2; offset > 0; offset >>= 1) {
        dphidpsi += __shfl_down_sync(FULL_MASK, dphidpsi, offset);
        dphidtheta += __shfl_down_sync(FULL_MASK, dphidtheta, offset);
        dphidzeta += __shfl_down_sync(FULL_MASK, dphidzeta, offset);
        alphadot_G += __shfl_down_sync(FULL_MASK, alphadot_G, offset);
        dalphadpsi_G += __shfl_down_sync(FULL_MASK, dalphadpsi_G, offset);
        dalphadtheta_G += __shfl_down_sync(FULL_MASK, dalphadtheta_G, offset);
            }

    if (tid == 0 && p_valid) {
        const T inv_s = fast_rhypot_T(x1, x2);
        const T cos_theta = x1 * inv_s;
        const T sin_theta = x2 * inv_s;
        const T v_par = x_temp[4*PARTICLES_PER_BLOCK + p];
        const T modB = block_interpolants[0*PARTICLES_PER_BLOCK + p];
        const T dmodBdpsi = block_interpolants[1*PARTICLES_PER_BLOCK + p] * T(inv_psi0_d);
        const T sign = symmetry_exploited[p] ? (T)-1.0 : (T)1.0;
        const T dmodBdtheta = block_interpolants[2*PARTICLES_PER_BLOCK + p] * sign;
        const T dmodBdzeta = block_interpolants[3*PARTICLES_PER_BLOCK + p] * sign;
        const T G = block_interpolants[4*PARTICLES_PER_BLOCK + p];
        const T mu_val = mu[p];

        const T vpar_over_modB = v_par / modB;
        const T vpar_modB_over_G = v_par * modB / G;
        const T fak1_over_q = T(mass_d) * (v_par * vpar_over_modB + mu_val) / T(charge_d);
        const T iota_minus_dalphadpsi_G = iota - dalphadpsi_G;

        const T sdot = (-dmodBdtheta * fak1_over_q + dalphadtheta_G * vpar_modB_over_G - dphidtheta) * T(inv_psi0_d);
        const T tdot = (dmodBdpsi * fak1_over_q) + iota_minus_dalphadpsi_G * vpar_modB_over_G + dphidpsi;

        derivs[(nout*deriv_id + 0)*PARTICLES_PER_BLOCK + p] = sdot * cos_theta - (x2 * tdot);
        derivs[(nout*deriv_id + 1)*PARTICLES_PER_BLOCK + p] = sdot * sin_theta + (x1 * tdot);
        derivs[(nout*deriv_id + 2)*PARTICLES_PER_BLOCK + p] = vpar_modB_over_G;
        derivs[(nout*deriv_id + 3)*PARTICLES_PER_BLOCK + p] = -modB / (G * T(mass_d)) * (T(mass_d) * mu_val * (dmodBdzeta + dalphadtheta_G * dmodBdpsi
                    + dmodBdtheta * iota_minus_dalphadpsi_G) + T(charge_d) * (alphadot_G
                    + dalphadtheta_G * dphidpsi + iota_minus_dalphadpsi_G * dphidtheta + dphidzeta))
                    + vpar_over_modB * (dmodBdtheta * dphidpsi - dmodBdpsi * dphidtheta);

        if constexpr (coll) {
            derivs[(nout*deriv_id + 4)*PARTICLES_PER_BLOCK + p] = modB;
        }
    }
};


// calc_derivs implementation for guiding center boozer NoK tracing with Shear Alfven Waves
template <typename T, RHS id, bool coll>
__device__ void rhs_GC_BoozerNoKSAW(int deriv_id, T* __restrict__ derivs, const T* __restrict__ x_temp, const T* __restrict__ block_interpolants, const bool* __restrict__ symmetry_exploited, const T* __restrict__ mu,
                                     const T* __restrict__ saw_params, const int* __restrict__ saw_m, const int* __restrict__ saw_n, const T* __restrict__ saw_phihats, int saw_nharmonics, const bool* __restrict__ is_valid){
    constexpr int nout = map_rhs_to_n_deriv_outputs<id, coll>();
    const int wlane = warp_lane();
    const int tid = wlane & 3;
    const int base_lane = wlane & ~3;
    const int p = wlane >> 2;

    const bool p_valid = is_valid[p];
    const T time = p_valid ? x_temp[p] : static_cast<T>(0);
    const T x1 = p_valid ? x_temp[1*PARTICLES_PER_BLOCK + p] : static_cast<T>(0);
    const T x2 = p_valid ? x_temp[2*PARTICLES_PER_BLOCK + p] : static_cast<T>(0);
    const T zeta = p_valid ? x_temp[3*PARTICLES_PER_BLOCK + p] : static_cast<T>(0);

    T theta = static_cast<T>(0);
    int s_index = 0;
    T s_diff = static_cast<T>(0);
    const int saw_ns = (int)saw_srange_d[2];
    const int saw_last_index = saw_ns > 0 ? saw_ns - 1 : 0;
    const double saw_ds_d = (saw_ns >= 2) ? saw_srange_d[3] : 0.0;

    if (tid == 0 && p_valid) {
        const T s = hypot(x1, x2);
        theta = atan2(x2, x1);
        double s_diff_d = 0.0;
        if(saw_ns >= 2){
            const double s_d = (double)s;
            if(s_d >= saw_srange_d[1]){
                s_index = saw_last_index;
                s_diff_d = 0.0;
            } else if(s_d <= saw_srange_d[0]){
                s_index = 0;
                s_diff_d = s_d - saw_srange_d[0];
            } else if(saw_ds_d != 0.0){
                double raw_index = (s_d - saw_srange_d[0]) / saw_ds_d;
                if(!(raw_index > 0.0))
                    raw_index = 0.0;
                else if (raw_index > (double)saw_last_index)
                    raw_index = (double)saw_last_index;
                s_index = (int)raw_index;
                s_diff_d = s_d - (saw_srange_d[0] + (double)s_index*saw_ds_d);
            }
        }
        s_diff = T(s_diff_d);
    }
    theta   = __shfl_sync(FULL_MASK, theta, base_lane);
    s_index = __shfl_sync(FULL_MASK, s_index, base_lane);
    s_diff  = __shfl_sync(FULL_MASK, s_diff, base_lane);

    // Load only flux scalars needed for the harmonic loop; defer modB, dmodB*,
    // v_par, mu, inv_s, cos/sin_theta until tid==0 after the loop to eliminate
    // register spilling in f64 NoKSAW.
    const T iota = p_valid ? block_interpolants[8*PARTICLES_PER_BLOCK + p] : static_cast<T>(0);

    T dphidpsi = static_cast<T>(0);
    T dphidtheta = static_cast<T>(0);
    T dphidzeta = static_cast<T>(0);
        T alpha = static_cast<T>(0);
        T dalphadpsi = static_cast<T>(0);
        T dalphadtheta = static_cast<T>(0);
        T dalphadzeta = static_cast<T>(0);
        T alphadot = static_cast<T>(0);

    const int phihat_offset_next = min(s_index + 1, saw_last_index) * saw_nharmonics;
    const int phihat_offset = s_index * saw_nharmonics;

    if (p_valid) {
        const T diotadpsi = block_interpolants[9*PARTICLES_PER_BLOCK + p] * T(inv_psi0_d);
        const T G_loop = block_interpolants[4*PARTICLES_PER_BLOCK + p];
        const T I_loop = block_interpolants[6*PARTICLES_PER_BLOCK + p];
        const T dGdpsi_loop = block_interpolants[5*PARTICLES_PER_BLOCK + p] * T(inv_psi0_d);
        const T dIdpsi_loop = block_interpolants[7*PARTICLES_PER_BLOCK + p] * T(inv_psi0_d);
        const T inv_G_iotaI = T(1) / (G_loop + iota * I_loop);
        const T dG_iotaI_dpsi = dGdpsi_loop + diotadpsi * I_loop + iota * dIdpsi_loop;
        const bool flat_slope = (phihat_offset_next == phihat_offset || saw_ds_d == 0.0);
        const unsigned int nh_u = static_cast<unsigned int>(saw_nharmonics);
        for (unsigned int i = static_cast<unsigned int>(tid); i < nh_u; i += 4u) {
            const T omega_i = __ldg(saw_params + i);
            const T inv_omega_i = __ldg(saw_params + nh_u + i);
            const T phase_i = __ldg(saw_params + 2u * nh_u + i);
            const T inv_GiotaI_omega_i = inv_G_iotaI * inv_omega_i;
            const T left_phihat = __ldg(saw_phihats + phihat_offset + i);
            const T right_phihat = __ldg(saw_phihats + phihat_offset_next + i);
            const double dphihat = (double)right_phihat - (double)left_phihat;
            const T s_slope = flat_slope
                ? static_cast<T>(0)
                : static_cast<T>(dphihat / saw_ds_d);

            const int m = __ldg(saw_m + i);
            const int n = __ldg(saw_n + i);

            const T iota_mn = iota * T(m) - T(n);
            const T alpha_fac = iota_mn * inv_GiotaI_omega_i;
            const T dalpha_fac_dpsi = diotadpsi * T(m) * inv_GiotaI_omega_i
                - (alpha_fac * inv_G_iotaI) * dG_iotaI_dpsi;

            T pt_cos, pt_sin;
            sincos_T(T(m) * theta - T(n) * zeta + omega_i * time + phase_i, &pt_sin, &pt_cos);

            const T phihat_i = left_phihat + s_slope * s_diff;
            const T phihat_sin = phihat_i * pt_sin;
            const T phihat_cos = phihat_i * pt_cos;

            const T dphidpsi_i = s_slope * pt_sin * T(inv_psi0_d);
            const T dphidtheta_i = phihat_cos * T(m);
            const T dphidzeta_i = -phihat_cos * T(n);

            dphidpsi += dphidpsi_i;
            dphidtheta += dphidtheta_i;
            dphidzeta += dphidzeta_i;

            alpha += -phihat_sin * alpha_fac;
            alphadot += -phihat_cos * iota_mn;
            dalphadpsi += -dphidpsi_i * alpha_fac - phihat_sin * dalpha_fac_dpsi;
            dalphadtheta += -dphidtheta_i * alpha_fac;
            dalphadzeta += -dphidzeta_i * alpha_fac;
        }
        alphadot *= inv_G_iotaI;
    }

    for (int offset = 2; offset > 0; offset >>= 1) {
        dphidpsi += __shfl_down_sync(FULL_MASK, dphidpsi, offset);
        dphidtheta += __shfl_down_sync(FULL_MASK, dphidtheta, offset);
        dphidzeta += __shfl_down_sync(FULL_MASK, dphidzeta, offset);
        alpha += __shfl_down_sync(FULL_MASK, alpha, offset);
        alphadot += __shfl_down_sync(FULL_MASK, alphadot, offset);
        dalphadpsi += __shfl_down_sync(FULL_MASK, dalphadpsi, offset);
        dalphadtheta += __shfl_down_sync(FULL_MASK, dalphadtheta, offset);
        dalphadzeta += __shfl_down_sync(FULL_MASK, dalphadzeta, offset);
    }

    if (tid == 0 && p_valid) {
        const T inv_s = fast_rhypot_T(x1, x2);
        const T cos_theta = x1 * inv_s;
        const T sin_theta = x2 * inv_s;
        const T v_par = x_temp[4*PARTICLES_PER_BLOCK + p];
        const T modB = block_interpolants[0*PARTICLES_PER_BLOCK + p];
        const T dmodBdpsi = block_interpolants[1*PARTICLES_PER_BLOCK + p] * T(inv_psi0_d);
        const T sign = symmetry_exploited[p] ? (T)-1.0 : (T)1.0;
        const T dmodBdtheta = block_interpolants[2*PARTICLES_PER_BLOCK + p] * sign;
        const T dmodBdzeta = block_interpolants[3*PARTICLES_PER_BLOCK + p] * sign;
        const T G = block_interpolants[4*PARTICLES_PER_BLOCK + p];
        const T dGdpsi = block_interpolants[5*PARTICLES_PER_BLOCK + p] * T(inv_psi0_d);
        const T I = block_interpolants[6*PARTICLES_PER_BLOCK + p];
        const T dIdpsi = block_interpolants[7*PARTICLES_PER_BLOCK + p] * T(inv_psi0_d);
        const T mu_val = mu[p];

        const T vpar_over_modB = v_par / modB;
        const T fak1 = T(mass_d) * (v_par * vpar_over_modB + mu_val);
        const T iota_minus_alpha_dGdpsi = iota - alpha * dGdpsi;
        const T alpha_dIdpsi = alpha * dIdpsi;

        const T denom = T(1) / (T(charge_d) * (G + I * iota_minus_alpha_dGdpsi + alpha * G * dIdpsi)
                + T(mass_d) * vpar_over_modB * (-dGdpsi * I + G * dIdpsi));

        const T sdot = (-G * dphidtheta * T(charge_d) + I * dphidzeta * T(charge_d) + modB * T(charge_d) * v_par * (dalphadtheta * G - dalphadzeta * I) + (-dmodBdtheta * G + dmodBdzeta * I) * fak1) * T(inv_psi0_d) * denom;
        const T tdot = (G * T(charge_d) * dphidpsi + modB * T(charge_d) * v_par * (-dalphadpsi * G + iota_minus_alpha_dGdpsi) - dGdpsi * T(mass_d) * v_par * v_par
                        + dmodBdpsi * G * fak1) * denom;

        derivs[(nout*deriv_id + 0)*PARTICLES_PER_BLOCK + p] = sdot * cos_theta - x2 * tdot;
        derivs[(nout*deriv_id + 1)*PARTICLES_PER_BLOCK + p] = sdot * sin_theta + x1 * tdot;

        const T one_dalphadpsiI_alphadIdpsi = T(1) + dalphadpsi * I + alpha_dIdpsi;
        derivs[(nout*deriv_id + 2)*PARTICLES_PER_BLOCK + p] = (-I * (dmodBdpsi * T(mass_d) * mu_val + dphidpsi * T(charge_d)) + modB * T(charge_d) * v_par * one_dalphadpsiI_alphadIdpsi
                        + T(mass_d) * v_par * vpar_over_modB * (modB * dIdpsi - dmodBdpsi * I)) * denom;
        derivs[(nout*deriv_id + 3)*PARTICLES_PER_BLOCK + p] = (modB * T(charge_d) / T(mass_d) * ( -T(mass_d) * mu_val * (dmodBdzeta * one_dalphadpsiI_alphadIdpsi
                        + dmodBdpsi * (dalphadtheta * G - dalphadzeta * I) + dmodBdtheta * (iota_minus_alpha_dGdpsi - dalphadpsi * G))
                        - T(charge_d) * (alphadot * (G + I * iota_minus_alpha_dGdpsi + G * alpha_dIdpsi)
                        + (dalphadtheta * G - dalphadzeta * I) * dphidpsi
                        + (iota_minus_alpha_dGdpsi - dalphadpsi * G) * dphidtheta
                        + one_dalphadpsiI_alphadIdpsi * dphidzeta))
                        + T(charge_d) * vpar_over_modB * ((dmodBdtheta * G - dmodBdzeta * I) * dphidpsi
                        + dmodBdpsi * (I * dphidzeta - G * dphidtheta))
                        + v_par * (T(mass_d) * mu_val * (dmodBdtheta * dGdpsi - dmodBdzeta * dIdpsi)
                        + T(charge_d) * (alphadot * (dGdpsi * I - G * dIdpsi) + dGdpsi * dphidtheta - dIdpsi * dphidzeta))) * denom;

            if constexpr (coll){
                derivs[(nout*deriv_id + 4)*PARTICLES_PER_BLOCK+p] = modB;
        }
    }
};

// calc_derivs computes the derivatives at points for which the corresponding
// i,j,k indices and shape functions have been precomputed
// the results are stored in the appropriate region of derivs
//
// this function is templated across rhs options
template<typename T, RHS id, bool coll, bool use_1d_flux, typename... Args>
__device__ void calc_derivs(int deriv_id, T* __restrict__ derivs_base, T* __restrict__ block_interpolants, const T* __restrict__ quadpts_arr,
                                const T* __restrict__ x_temp_base, const bool* __restrict__ symmetry_exploited_base,
                                const int* __restrict__ cell_index_start, const T* __restrict__ shape_fun_vals,
                                const T* __restrict__ mu_base, const bool* __restrict__ is_valid,
                                // optional parameters for SAW cases
                                const T* __restrict__ saw_params = nullptr, const int* __restrict__ saw_m = nullptr, const int* __restrict__ saw_n = nullptr,
                                const T* __restrict__ saw_phihats = nullptr, int saw_nharmonics = 0){

    const int lane = warp_lane();
    interpolate_rhs<T, id, coll, use_1d_flux>(block_interpolants, quadpts_arr, cell_index_start, shape_fun_vals, is_valid);
    warp_sync();

    if (lane < PARTICLES_PER_BLOCK && is_valid[lane]) {
        if constexpr (id == RHS::GC_CartesianVacuum){
            rhs_GC_CartesianVacuum<T, id, coll>(deriv_id, derivs_base + lane, x_temp_base + lane, block_interpolants + lane, symmetry_exploited_base + lane, mu_base + lane);
        } else if constexpr(id == RHS::GC_BoozerVacuum){
            rhs_GC_BoozerVacuum<T, id, coll>(deriv_id, derivs_base + lane, x_temp_base + lane, block_interpolants + lane, symmetry_exploited_base + lane, mu_base + lane);
        } else if constexpr(id == RHS::GC_Boozer){
            rhs_GC_Boozer<T, id, coll>(deriv_id, derivs_base + lane, x_temp_base + lane, block_interpolants + lane, symmetry_exploited_base + lane, mu_base + lane);
        }
    }

    // if a SAW is present, there is more to cooperate on
    if constexpr(id == RHS::GC_BoozerVacuumSAW){
        rhs_GC_BoozerVacuumSAW<T, id, coll>(deriv_id, derivs_base, x_temp_base, block_interpolants, symmetry_exploited_base, mu_base,
            saw_params, saw_m, saw_n, saw_phihats, saw_nharmonics, is_valid);
        warp_sync();
    } else if constexpr(id == RHS::GC_BoozerNoKSAW){
        rhs_GC_BoozerNoKSAW<T, id, coll>(deriv_id, derivs_base, x_temp_base, block_interpolants, symmetry_exploited_base, mu_base,
            saw_params, saw_m, saw_n, saw_phihats, saw_nharmonics, is_valid);
        warp_sync();
    }
};




// map to grid takes a particle location and maps it to the interpolation grid
// this is where stellarator symmetry is exploited
// and points outside of the magnetic field are mapped to the nearest cell
//
// this function is templated across rhs implementations but it's possible
// that this should be considered to be the implementation for a coordinate
// system independent of rhs
//
// interp_pt stores where the interpolant should be evaluated (in the grid)
// xyz stores the particle's current location via the x_temp array in shared
//  memory.
// symmetry_exploited is a bool indicating whether stellarator symmetry was exploited
// there's an option for optional parameters

// map_to_grid implementation for Cartesian tracing
template <typename T>
__device__ void map_to_grid_cartesian(T* interp_pt, T* x_temp, bool* symmetry_exploited){
    const int lane = warp_lane();
    T x = x_temp[1*PARTICLES_PER_BLOCK + lane];
    T y = x_temp[2*PARTICLES_PER_BLOCK + lane];
    T z = x_temp[3*PARTICLES_PER_BLOCK + lane];

    // convert to cylindrical coordinates for interpolation
    T r = sqrt(x*x + y*y);
    T phi = atan2(y, x);

    // restrict phi to [0, 2pi / nfp]
    T period = T(grid_ranges_d[5]);
    T inv_period = T(inv_grid_end_d[1]);
    phi = wrap_periodic_T(phi, period, inv_period);

    // exploit stellarator symmetry
    symmetry_exploited[lane] = z < 0;
    if(symmetry_exploited[lane]){
        z = -z;
        phi = T(2*M_PI) - phi;
        phi = wrap_periodic_T(phi, period, inv_period);
    }

    interp_pt[lane] = r;
    interp_pt[PARTICLES_PER_BLOCK + lane] = phi;
    interp_pt[2*PARTICLES_PER_BLOCK + lane] = z;
}

// map_to_grid implementation for Boozer tracing
template <typename T>
__device__ void map_to_grid_boozer(T* interp_pt, T* x_temp, bool* symmetry_exploited){
    const int lane = warp_lane();
    T x1 = x_temp[1*PARTICLES_PER_BLOCK + lane];
    T x2 = x_temp[2*PARTICLES_PER_BLOCK + lane];
    T s = hypot_T(x1, x2);
    interp_pt[lane] = s;
    symmetry_exploited[lane] = x2 < 0;

    T t = atan2(fabs(x2), x1);
    interp_pt[PARTICLES_PER_BLOCK + lane] = t;

    T z = x_temp[3*PARTICLES_PER_BLOCK + lane]; // zeta
    T period = T(grid_ranges_d[9]);
    T inv_period = T(inv_grid_end_d[2]);
    z = wrap_periodic_T(z, period, inv_period);

    // exploit stellarator symmetry
    if(symmetry_exploited[lane]){
        z = period - z;
    }
    interp_pt[2*PARTICLES_PER_BLOCK + lane] = z;
}


template<typename T, CoordSys coord>
__device__ void map_to_grid(T* interp_pt, T* xyz, bool* symmetry_exploited){
    if constexpr (coord == CoordSys::Cartesian){
        map_to_grid_cartesian(interp_pt, xyz, symmetry_exploited);
    } else if constexpr (coord == CoordSys::Boozer){
        map_to_grid_boozer(interp_pt, xyz, symmetry_exploited);
    }
};



// build_state is part of the DP5 implementation
template <typename T, RHS id, bool coll>
__device__ void build_state(int deriv_id, T* __restrict__ x_temp, bool* __restrict__ symmetry_exploited,
                            int* __restrict__ cell_index_start, T* __restrict__ shape_fun_vals,
                            T* __restrict__ interp_pt, const T* __restrict__ state,
                            const T* __restrict__ derivs, const T* __restrict__ t,
                            const T* __restrict__ dt, const bool* __restrict__ is_valid){
    const int lane = warp_lane();

    // store time
    if(lane < PARTICLES_PER_BLOCK && is_valid[lane]){
        x_temp[lane] = t[lane] + T(dp5_t_wgts[deriv_id])*dt[lane];
    }

    // One lane per (particle, state) pair: exactly 32 pairs, so stride by 32
    // (THREADS_PER_BLOCK) rather than PARTICLES_PER_BLOCK (which caused lanes
    // 0..7 to loop 4x and race on x_temp[8..31]).
    for (int idx = lane; idx < 4*PARTICLES_PER_BLOCK; idx += THREADS_PER_BLOCK) {
        int particle_id = idx & (PARTICLES_PER_BLOCK - 1);
        int state_var = idx >> 3;
        if (is_valid[particle_id]) {
        T acc = state[state_var*PARTICLES_PER_BLOCK + particle_id];
            if (deriv_id > 0) {
        constexpr int n_deriv_entries = map_rhs_to_n_deriv_outputs<id, coll>();
                const T dt_p = dt[particle_id];
        for(int j=0; j<deriv_id; ++j){
                    acc += dt_p * T(dp5_wgts[deriv_id][j]) * derivs[(n_deriv_entries*j+state_var)*PARTICLES_PER_BLOCK + particle_id];
                }
            }
            x_temp[(state_var+1)*PARTICLES_PER_BLOCK + particle_id] = acc;
        }
    }
    warp_sync();

    // one thread per particle maps the position to the interpolant grid.
    if(lane < PARTICLES_PER_BLOCK && is_valid[lane]){
        constexpr CoordSys coord = map_rhs_to_coord<id>();
        map_to_grid<T, coord>(interp_pt, x_temp, symmetry_exploited);
    }
    warp_sync();

    // threads map each coordinate for each particle and compute its shape functions.
    int particle_id = lane & (PARTICLES_PER_BLOCK - 1);
    if(lane < 3*PARTICLES_PER_BLOCK && is_valid[particle_id]){ // 3*8 = 24 < 32
        int coord_id = lane >> 3;

        T value = interp_pt[lane];
        int base_idx = (coord_id*4)*PARTICLES_PER_BLOCK + particle_id;

        if constexpr (sizeof(T) == sizeof(double)){
            T inv_grid_size = grid_ranges_d[coord_id*4 + 3];
            T min_bound = grid_ranges_d[coord_id*4 + 0];

            T raw_offset = (value - min_bound) * inv_grid_size;
            int index = 3*((int) raw_offset / 3);
            index = min(index, (int)grid_ranges_d[coord_id*4 + 2]-4);
            index = max(index, 0);

            T value_rel = raw_offset - (T) index;

            T x_minus_1 = value_rel - (T)1.0;
            T x_minus_2 = value_rel - (T)2.0;
            T x_minus_3 = value_rel - (T)3.0;

            constexpr T one_sixth = (T) (1.0/6.0);
            constexpr T one_half = (T) 0.5;

            T prod23 = x_minus_2 * x_minus_3;
            T prodx1 = value_rel * x_minus_1;

            shape_fun_vals[base_idx + 0] = - one_sixth * x_minus_1 * prod23;
            shape_fun_vals[base_idx + 1*PARTICLES_PER_BLOCK] = one_half * value_rel * prod23;
            shape_fun_vals[base_idx + 2*PARTICLES_PER_BLOCK] = -one_half * prodx1 * x_minus_3;
            shape_fun_vals[base_idx + 3*PARTICLES_PER_BLOCK] = one_sixth * prodx1 * x_minus_2;

            cell_index_start[3*particle_id + coord_id] = index/3;
        } else {
            // Grid1D carries the inverse cell size uploaded to constant
            // memory, so axis_sample reproduces the kernel's own cell
            // rounding. grid_ranges_d stores 1 / knot spacing; Grid1D works
            // in cell units. A subnormal float period overflows inv_h to inf;
            // then the cell comes from the exact ratio instead.
            const T lo = T(grid_ranges_d[coord_id*4 + 0]);
            const T hi = T(grid_ranges_d[coord_id*4 + 1]);
            const int n_cells = ((int)grid_ranges_d[coord_id*4 + 2] - 1) / 3;
            const T inv_h = T(grid_ranges_d[coord_id*4 + 3]) / T(3);
            firm3d::AxisSample<T> sample;
            if (isfinite(inv_h)) {
                firm3d::Grid1D<T> grid(lo, hi, n_cells, inv_h);
                sample = firm3d::axis_sample(grid, value);
            } else {
                const T raw = ((value - lo) / (hi - lo)) * T(n_cells);
                int cell = firm3d::safe_int_cast<T>(raw);
                cell = cell < 0 ? 0 : (cell >= n_cells ? n_cells - 1 : cell);
                sample = firm3d::AxisSample<T>{cell, (raw - T(cell)) * T(3)};
            }
            firm3d::Cubic4<T> shape = firm3d::cubic4(sample.u);

            shape_fun_vals[base_idx + 0] = shape.w[0];
            shape_fun_vals[base_idx + 1*PARTICLES_PER_BLOCK] = shape.w[1];
            shape_fun_vals[base_idx + 2*PARTICLES_PER_BLOCK] = shape.w[2];
            shape_fun_vals[base_idx + 3*PARTICLES_PER_BLOCK] = shape.w[3];

            cell_index_start[3*particle_id + coord_id] = sample.cell;
        }
    }
    warp_sync();

};


template<typename T>
__device__ void max_stepsize_cartesian(T* dtmax, T* loc){
    const int lane = warp_lane();
    T x = loc[1*PARTICLES_PER_BLOCK + lane];
    T y = loc[2*PARTICLES_PER_BLOCK + lane];

    T r = sqrt(x*x + y*y);
    dtmax[lane] = r*T(0.5)*T(M_PI) / T(v_total_d);
}


template<typename T>
__device__ void max_stepsize_boozer(T* dtmax, T* interpolants){
    const int lane = warp_lane();
    T modB = interpolants[PARTICLES_PER_BLOCK*0 + lane];
    T G = interpolants[PARTICLES_PER_BLOCK*4 + lane];
    // |G|: its sign is an equilibrium convention, but this bound is a time.
    // A negative dtmax seeds a negative dt in setup_particle, and the step
    // loop then runs backwards and never reaches tmax.
    dtmax[lane] = (fabs(G) / modB)*T(0.5)*T(M_PI) / T(v_total_d);
}

// calculate maximum allowable timestep to allow at most a quarter of a revolution per step
template<typename T, CoordSys coord>
__device__ void calc_max_timestep_size(T* dtmax, T* loc, T* interpolants){
    if constexpr (coord == CoordSys::Cartesian){
        max_stepsize_cartesian(dtmax, loc);
    } else if constexpr (coord == CoordSys::Boozer){
        max_stepsize_boozer(dtmax, interpolants);
    } else{
        printf("max timestep size calculation not implemented for this coordinate system\n");
    }
};



// set up particles for tracing
// use the derivatives function to calculate mu, max step size
// store these values for the remainder of tracing
template<typename T, RHS id, bool coll, typename... Args>
__device__ void setup_particle(T* mu, T* t, T* dt, T* dtmax, T* v_init, T* x_temp, bool* symmetry_exploited, int* cell_index_start,
                            const T* __restrict__ quad_pts, T* shape_fun_vals, T* state, T* derivs,
                            bool* is_valid, Args... args){
    const int lane = warp_lane();

    if(lane < PARTICLES_PER_BLOCK && is_valid[lane]){
        symmetry_exploited[lane] = false;
    }
    constexpr int n = map_rhs_to_n_interpolants<id, coll>();
    __shared__ T block_interpolants[n*PARTICLES_PER_BLOCK];
    __shared__ T interp_pt[3*PARTICLES_PER_BLOCK];
    build_state<T, id, coll>(0, x_temp, symmetry_exploited, cell_index_start,
                        shape_fun_vals, interp_pt, state, derivs, t, dt, is_valid);
    warp_sync();
    interpolate<T, n>(block_interpolants, quad_pts, cell_index_start, shape_fun_vals, is_valid);
    warp_sync();

    if(lane < PARTICLES_PER_BLOCK && is_valid[lane]){
        T v_par = state[3*PARTICLES_PER_BLOCK + lane];
        T v_perp2 = fmax(T(v_total_d)*T(v_total_d) - v_par*v_par, T(0));

        T modB;
        constexpr CoordSys coord = map_rhs_to_coord<id>();
        if constexpr(coord == CoordSys::Boozer){
           modB = block_interpolants[0*PARTICLES_PER_BLOCK + lane];
        } else if constexpr(coord == CoordSys::Cartesian){

            T x = x_temp[1*PARTICLES_PER_BLOCK+lane];
            T y = x_temp[2*PARTICLES_PER_BLOCK+lane];
            T phi = atan2(y, x);

            T B_r = block_interpolants[0*PARTICLES_PER_BLOCK + lane];
            T B_phi = block_interpolants[1*PARTICLES_PER_BLOCK + lane];
            T B_z = block_interpolants[2*PARTICLES_PER_BLOCK + lane];

            T B_x = cos(phi) * B_r - sin(phi) * B_phi;
            T B_y = sin(phi) * B_r + cos(phi) * B_phi;

            modB = sqrt(B_x*B_x + B_y*B_y + B_z*B_z);

        }
        if(mu[lane] == T(-1)){ // dummy value from python when mu needs to be computed
            mu[lane] = v_perp2 / (T(2)*modB);
        }
        if constexpr (coll){
            if (v_init != nullptr) {
                const double vpar_d = static_cast<double>(v_par);
                const double B_d = static_cast<double>(modB);
                const double v2 = vpar_d * vpar_d + 2.0 * static_cast<double>(mu[lane]) * B_d;
                v_init[lane] = (isfinite(B_d) && isfinite(v2) && v2 >= 0.0)
                    ? static_cast<T>(sqrt(v2))
                    : static_cast<T>(NAN);
            }
        }

        calc_max_timestep_size<T, coord>(dtmax, x_temp, block_interpolants);

        if(dt[lane] == T(-1)){ // dummy value from python when dt needs to be computed
            dt[lane] = T(1e-3)*dtmax[lane];
        }
    }
}

// a kernel to calculate dt, dtmax, t, mu in global memory
template<typename T, RHS id, bool coll, typename... Args>
__global__ void setup_kernel(T* init_pos, const T* __restrict__ quadpts_arr, T* mu, T* dt, T* dtmax,
                                T* t, T* v_init, T* derivs, int nparticles, Args... args){

    int idx = threadIdx.x + blockIdx.x*PARTICLES_PER_BLOCK;
    __shared__ T x_temp[5*PARTICLES_PER_BLOCK];
    T* block_derivs = derivs;
    __shared__ bool symmetry_exploited[PARTICLES_PER_BLOCK];
    __shared__ int cell_index_start[3*PARTICLES_PER_BLOCK];
    __shared__ T shape_fun_vals[12*PARTICLES_PER_BLOCK];
    __shared__ T state[4*PARTICLES_PER_BLOCK];

    T* block_dt = dt + blockIdx.x*PARTICLES_PER_BLOCK;
    T* block_t = t + blockIdx.x*PARTICLES_PER_BLOCK;
    T* block_mu = mu + blockIdx.x*PARTICLES_PER_BLOCK;
    T* block_dtmax = dtmax + blockIdx.x*PARTICLES_PER_BLOCK;
    T* block_v_init = (v_init != nullptr) ? (v_init + blockIdx.x*PARTICLES_PER_BLOCK) : nullptr;

    bool is_valid = idx < nparticles && threadIdx.x < PARTICLES_PER_BLOCK;
    __shared__ bool is_valid_arr[PARTICLES_PER_BLOCK];
    if(threadIdx.x < PARTICLES_PER_BLOCK){
        is_valid_arr[threadIdx.x] = is_valid;
    }
    if(is_valid){
        for(int i=0; i<4; ++i){
            state[i*PARTICLES_PER_BLOCK + threadIdx.x] = init_pos[4*idx + i];
        }
    }
    warp_sync();

    setup_particle<T, id, coll>(block_mu, block_t, block_dt, block_dtmax, block_v_init, x_temp, symmetry_exploited, cell_index_start,
                            quadpts_arr, shape_fun_vals, state, block_derivs, is_valid_arr, args...);


}

template<typename T, RHS id, bool coll>
__device__ void check_has_left_cartesian(bool* has_left, const T* __restrict__ state, const T* __restrict__ derivs){
    const int lane = warp_lane();
    constexpr int n_deriv_outputs = map_rhs_to_n_deriv_outputs<id, coll>();
    has_left[lane] = derivs[(6*n_deriv_outputs + 4)*PARTICLES_PER_BLOCK + lane] < 0; // boundary dist fn at new location
}

template<typename T>
__device__ void check_has_left_boozer(bool* has_left, const T* __restrict__ state, const T* __restrict__ derivs){
    const int lane = warp_lane();
    T x1 = state[0*PARTICLES_PER_BLOCK + lane];
    T x2 = state[1*PARTICLES_PER_BLOCK + lane];
    T s = hypot(x1, x2);
    has_left[lane] = s >= static_cast<T>(1);
}


// determine whether a particle has been lost or not
// in cartesian coordinates, we check the signed distance function
// in boozer coordinates we check for s >= 1
template<typename T, RHS id, bool coll>
__device__ void check_has_left(bool* has_left, const T* __restrict__ state, const T* __restrict__ derivs){
    constexpr CoordSys coord = map_rhs_to_coord<id>();
    if constexpr (coord == CoordSys::Cartesian){
        check_has_left_cartesian<T, id, coll>(has_left, state, derivs);
    } else if constexpr (coord == CoordSys::Boozer){
        check_has_left_boozer<T>(has_left, state, derivs);
    } else{
        printf("default check_has_left not implemented\n");
    }
};


// ---------------------------------------------------------------------------
// Poincare crossing detection.
//
// The DP5 dense output of boost::numeric::odeint's runge_kutta_dopri5 is
// reproduced exactly (to machine precision) from the seven stage derivatives
// the kernel already holds, so a root found by bisection lies on the same
// interpolant the CPU collisionless and collisional solvers use.  Angles are
// unwrapped continuously across the +-pi branch cut and across the kernel's
// per-step zeta wrapping, so a phase plane n_zeta*zeta + m_theta*theta -
// omega*t = phase is crossed at the same event as on the CPU even for
// fractional n_zeta / m_theta.
// ---------------------------------------------------------------------------
struct PoincareDense {
    double y0[4], dy[4], dk0[4], dk6[4], pc[4], pl[4];

    __device__ __forceinline__ double eval(int c, double u) const {
        const double u1 = u - 1.0;
        const double u2 = u * u;
        const double A = u2 * (3.0 - 2.0 * u);
        const double B = u2 * u1;
        const double C = u2 * u1 * u1;
        const double D = u * u1 * u1;
        return y0[c] + A * dy[c] + D * dk0[c] + B * dk6[c]
             + C * (pc[c] + u * pl[c]);
    }
};

struct PoincareRadialPolynomial {
    double c0, c1, c2, c3, c4, c5;

    __device__ __forceinline__ PoincareRadialPolynomial(const PoincareDense& dense, int c)
        : c0(dense.y0[c]), c1(dense.dk0[c]),
          c2(3.0 * dense.dy[c] - 2.0 * c1 - dense.dk6[c] + dense.pc[c]),
          c3(-2.0 * dense.dy[c] + c1 + dense.dk6[c] - 2.0 * dense.pc[c] + dense.pl[c]),
          c4(dense.pc[c] - 2.0 * dense.pl[c]), c5(dense.pl[c])
    {}

    __device__ __forceinline__ void linear_and_quad_bound(double m, double h,
        double& value, double& slope, double& quad_rem) const
    {
        value = ((((c5 * m + c4) * m + c3) * m + c2) * m + c1) * m + c0;
        // Taylor coefficients at m, including the factorial divisors.
        slope = (((5.0 * c5 * m + 4.0 * c4) * m + 3.0 * c3) * m + 2.0 * c2) * m + c1;
        const double p2 = ((10.0 * c5 * m + 6.0 * c4) * m + 3.0 * c3) * m + c2;
        const double p3 = (10.0 * c5 * m + 4.0 * c4) * m + c3;
        const double p4 = 5.0 * c5 * m + c4;
        quad_rem = ((((fabs(c5) * h + fabs(p4)) * h + fabs(p3)) * h + fabs(p2)) * h * h);
    }
};

__device__ __forceinline__ double poincare_wall_index(double s, double s_min, double s_max)
{
    if (!(s < s_max)) return -1.0;
    if (s_min > 0.0 && s <= s_min) return -2.0;
    return 0.0;
}

__device__ __forceinline__ double find_poincare_wall(const PoincareDense& dense,
    double s_min, double s_max, double& u_wall)
{
    const double initial_wall = poincare_wall_index(hypot(dense.y0[0], dense.y0[1]), s_min, s_max);
    if (initial_wall != 0.0) {
        u_wall = 0.0;
        return initial_wall;
    }
    auto wall_at = [&](double u) {
        return poincare_wall_index(hypot(dense.eval(0, u), dense.eval(1, u)), s_min, s_max);
    };
    const PoincareRadialPolynomial x(dense, 0), y(dense, 1);
    constexpr int max_depth = 34;
    constexpr int max_iters = 512;
    int depth = 0;
    unsigned long long k = 0;
    for (int iters = 0; iters < max_iters; ++iters) {
        const double width = ldexp(1.0, -depth);
        const double a = static_cast<double>(k) * width;
        const double h = 0.5 * width;
        const double m = a + h;
        double xm, x1, qx, ym, y1, qy;
        x.linear_and_quad_bound(m, h, xm, x1, qx);
        y.linear_and_quad_bound(m, h, ym, y1, qy);
        // Convexity of ||L(t)||_2 on [-h, h] puts the linear maximum at -h or +h;
        // nonlinear curvature enters only at O(h^2), pruning shallow tangencies quickly.
        const double s_left = hypot(xm - x1 * h, ym - y1 * h);
        const double s_right = hypot(xm + x1 * h, ym + y1 * h);
        const double s_lin_max = fmax(s_left, s_right);
        const double q_rad = hypot(qx, qy) * (1.0 + 1e-12) + 4e-16 * (1.0 + s_lin_max);
        const bool safe_max = (s_lin_max + q_rad) < s_max;
        bool safe_min = true;
        if (s_min > 0.0) {
            const double v2 = x1 * x1 + y1 * y1;
            const double t_star = (v2 == 0.0)
                ? 0.0
                : fmax(-h, fmin(h, -(xm * x1 + ym * y1) / v2));
            const double s_lin_min = hypot(xm + x1 * t_star, ym + y1 * t_star);
            safe_min = (s_lin_min - q_rad) > s_min;
        }
        if (!(safe_max && safe_min)) {
            if (depth < max_depth) {
                k <<= 1;
                ++depth;
                continue;
            }
            const double w_a = wall_at(a);
            if (w_a != 0.0) {
                u_wall = a;
                return w_a;
            }
            double lo = a;
            const double probes[2] = {m, a + width};
            for (int j = 0; j < 2; ++j) {
                const double hi_cand = probes[j];
                double wall = wall_at(hi_cand);
                if (wall != 0.0) {
                    double hi = hi_cand;
                    for (int it = 0; it < 20; ++it) {
                        const double mid = 0.5 * (lo + hi);
                        const double mid_wall = wall_at(mid);
                        if (mid_wall != 0.0) {
                            hi = mid;
                            wall = mid_wall;
                        } else {
                            lo = mid;
                        }
                    }
                    u_wall = hi;
                    return wall;
                }
                lo = hi_cand;
            }
        }
        // Climb past completed right children, then visit the next right sibling.
        while (depth > 0 && (k & 1ULL)) {
            k >>= 1;
            --depth;
        }
        if (depth == 0) return 0.0;
        ++k;
    }

    // Near tangencies can exhaust the tree budget. Try a bounded dense scan.
    for (int j = 1; j <= 64; ++j) {
        double hi = j / 64.0;
        double wall = wall_at(hi);
        if (wall == 0.0) continue;
        double lo = (j - 1) / 64.0;
        for (int it = 0; it < 44; ++it) {
            const double mid = 0.5 * (lo + hi);
            const double mid_wall = wall_at(mid);
            if (mid_wall != 0.0) {
                hi = mid;
                wall = mid_wall;
            } else {
                lo = mid;
            }
        }
        u_wall = hi;
        return wall;
    }
    return 0.0;
}

// Reset one particle's WBA state and record the t = 0 sample when it is
// inside the requested radial window.
template<typename T, RHS id, typename... Args>
__device__ void wba_begin_particle(int p, int idx, const T* state, const T* mu,
        double t0, WbaWarpState& wba, WbaPointers const& wp,
        const T* __restrict__ quadpts, Args... args)
{
    wba.sample_count[p] = 0;
    wba.overflow[p] = 0;
    wba.sum_s[p] = 0.0;
    wba.sum_peta[p] = 0.0;
    wba.sum_E[p] = 0.0;
    wba.peta_0[p] = NAN;
    wba.E_0[p] = NAN;
    wba.t_last[p] = NAN;
    wba.s_last[p] = NAN;
    wba.th_last[p] = NAN;
    wba.ze_last[p] = NAN;
    wba.vp_last[p] = NAN;
    wba.peta_last[p] = NAN;
    wba.E_last[p] = NAN;

    if (wp.peta_buf_d == nullptr) return;

    const double x1 = (double)state[0*PARTICLES_PER_BLOCK + p];
    const double x2 = (double)state[1*PARTICLES_PER_BLOCK + p];
    const double zeta0 = (double)state[2*PARTICLES_PER_BLOCK + p];
    const double vp0 = (double)state[3*PARTICLES_PER_BLOCK + p];
    const double mu_step = (double)mu[p];
    const double s0 = hypot(x1, x2);

    double peta0, E0;
    eval_wba_peta_energy<id>(x1, x2, zeta0, t0, vp0, mu_step,
        (const double*)quadpts, wp, peta0, E0, args...);

    const bool in_bounds = (s0 < poincare_cfg_d.s_max)
        && !(poincare_cfg_d.s_min > 0.0 && s0 <= poincare_cfg_d.s_min);
    if (in_bounds) {
        const size_t off = (size_t)idx * (size_t)wba_cfg_d.max_samples;
        wp.peta_buf_d[off] = peta0;
        if (wba_cfg_d.record_energy) {
            wp.energy_buf_d[off] = E0;
        }
        wba.sample_count[p] = 1;
        wba.sum_s[p] = s0;
        wba.sum_peta[p] = peta0;
        wba.sum_E[p] = E0;
        wba.peta_0[p] = peta0;
        wba.E_0[p] = E0;
        wba.t_last[p] = t0;
        wba.s_last[p] = s0;
        wba.th_last[p] = atan2(x2, x1);
        wba.ze_last[p] = zeta0;
        wba.vp_last[p] = vp0;
        wba.peta_last[p] = peta0;
        wba.E_last[p] = E0;
    }
}

// Sample the uniform t = k*dt_save grid inside one accepted step, starting at
// the particle's current sample count. Only drop out-of-bounds samples on a
// terminal radial-wall step so grazing interior orbits never stall k.
template<typename T, RHS id, typename... Args>
__device__ void wba_sample_step(int p, int idx, const PoincareDense& dense,
        double t0, double dt_step, double t_valid_end, bool stop_by_bound,
        const T* mu, WbaWarpState& wba, WbaPointers const& wp,
        const T* __restrict__ quadpts, Args... args)
{
    const double dt_save = wba_cfg_d.dt_save;
    const int max_samples = wba_cfg_d.max_samples;
    int k = wba.sample_count[p];

    while ((double)k * dt_save <= t_valid_end + 1e-15 * dt_save) {
        if (k >= max_samples) {
            wba.overflow[p] = 1;
            break;
        }
        const double t_k = (double)k * dt_save;
        const double u = (dt_step > 0.0)
            ? fmin(fmax((t_k - t0) / dt_step, 0.0), 1.0)
            : 1.0;
        const double x1_k = dense.eval(0, u);
        const double x2_k = dense.eval(1, u);
        const double s_k = hypot(x1_k, x2_k);
        if (stop_by_bound) {
            if (!(s_k < poincare_cfg_d.s_max)) break;
            if (poincare_cfg_d.s_min > 0.0 && s_k <= poincare_cfg_d.s_min) break;
        }

        const double ze_k = dense.eval(2, u);
        const double th_k = atan2(x2_k, x1_k);
        const double vp_k = dense.eval(3, u);
        double peta_k, E_k;
        eval_wba_peta_energy<id>(x1_k, x2_k, ze_k, t_k, vp_k, (double)mu[p],
            (const double*)quadpts, wp, peta_k, E_k, args...);

        const size_t off = (size_t)idx * (size_t)max_samples + (size_t)k;
        wp.peta_buf_d[off] = peta_k;
        if (wba_cfg_d.record_energy) {
            wp.energy_buf_d[off] = E_k;
        }
        wba.sum_s[p] += s_k;
        wba.sum_peta[p] += peta_k;
        wba.sum_E[p] += E_k;
        wba.t_last[p] = t_k;
        wba.s_last[p] = s_k;
        wba.th_last[p] = th_k;
        wba.ze_last[p] = ze_k;
        wba.vp_last[p] = vp_k;
        wba.peta_last[p] = peta_k;
        wba.E_last[p] = E_k;
        wba.sample_count[p] = k + 1;
        ++k;
    }
}

__device__ __forceinline__ void wba_flush_particle(int p, int idx,
        const WbaWarpState& wba, const WbaPointers& wp)
{
    if (wp.sample_counts_d != nullptr) {
        wp.sample_counts_d[idx] = wba.sample_count[p];
    }
    if (wp.sample_overflow_d != nullptr) {
        wp.sample_overflow_d[idx] = wba.overflow[p];
    }
    if (wp.summary_d == nullptr) return;

    const int n = wba.sample_count[p];
    double* row = wp.summary_d + (size_t)idx * 12;
    row[0] = wba.peta_0[p];
    row[1] = wba_cfg_d.record_energy ? wba.E_0[p] : NAN;
    row[2] = wba.t_last[p];
    row[3] = wba.s_last[p];
    row[4] = wba.th_last[p];
    row[5] = wba.ze_last[p];
    row[6] = wba.vp_last[p];
    row[7] = wba.peta_last[p];
    row[8] = wba_cfg_d.record_energy ? wba.E_last[p] : NAN;
    if (n > 0) {
        row[9] = wba.sum_s[p] / (double)n;
        row[10] = wba.sum_peta[p] / (double)n;
        row[11] = wba_cfg_d.record_energy ? wba.sum_E[p] / (double)n : NAN;
    } else {
        row[9] = NAN;
        row[10] = NAN;
        row[11] = NAN;
    }
}

template<typename T, RHS id, bool coll, bool track_wba = false, typename... Args>
__device__ void check_poincare_step(PoincareWarpState& hs, int p,
        const T* __restrict__ state, const T* __restrict__ derivs,
        const T* __restrict__ x_temp, const T* __restrict__ t,
        const T* __restrict__ dt, const T* __restrict__ mu,
        double* __restrict__ hits_d,
        WbaWarpState* wba, WbaPointers const& wba_ptrs,
        const T* __restrict__ quadpts, Args... args){
    constexpr int nout = map_rhs_to_n_deriv_outputs<id, coll>();

    const double t0 = (double)t[p];
    const double dt_step = (double)dt[p];
    const double t1 = t0 + dt_step;
    const double mu_step = (double)mu[p];

    double y0[4], y1[4];
    for (int c = 0; c < 4; ++c) {
        y0[c] = (double)state[c*PARTICLES_PER_BLOCK + p];
        y1[c] = (double)x_temp[(c + 1)*PARTICLES_PER_BLOCK + p];
    }

    // Boost 1.84 runge_kutta_dopri5 dense-output coefficients, X_j(u) = a_j - g_j*u.
    constexpr double a1 = 5.0 * 2558722523.0 / 11282082432.0;
    constexpr double g1 = 5.0 * 31403016.0 / 11282082432.0;
    constexpr double a3 = 100.0 * 882725551.0 / 32700410799.0;
    constexpr double g3 = 100.0 * 15701508.0 / 32700410799.0;
    constexpr double a4 = 25.0 * 443332067.0 / 1880347072.0;
    constexpr double g4 = 25.0 * 31403016.0 / 1880347072.0;
    constexpr double a5 = 32805.0 * 23143187.0 / 199316789632.0;
    constexpr double g5 = 32805.0 * 3489224.0 / 199316789632.0;
    constexpr double a6 = 55.0 * 29972135.0 / 822651844.0;
    constexpr double g6 = 55.0 * 7076736.0 / 822651844.0;
    constexpr double a7 = 10.0 * 7414447.0 / 29380423.0;
    constexpr double g7 = 10.0 * 829305.0 / 29380423.0;

    // Stage derivatives used by Boost: k0, k2, k3, k4, k5, k6.
    const int stage_of[6] = {0, 2, 3, 4, 5, 6};
    PoincareDense dense;
    for (int c = 0; c < 4; ++c) {
        double k[6];
        for (int s = 0; s < 6; ++s) {
            k[s] = (double)derivs[(nout*stage_of[s] + c)*PARTICLES_PER_BLOCK + p];
        }
        dense.y0[c] = y0[c];
        dense.dy[c] = y1[c] - y0[c];
        dense.dk0[c] = dt_step * k[0];
        dense.dk6[c] = dt_step * k[5];
        dense.pc[c] = dt_step * (-a1*k[0] + a3*k[1] - a4*k[2] + a5*k[3] - a6*k[4] + a7*k[5]);
        dense.pl[c] = dt_step * ( g1*k[0] - g3*k[1] + g4*k[2] - g5*k[3] + g6*k[4] - g7*k[5]);
    }

    double u_wall = 1.0;
    const double wall_bound_idx = find_poincare_wall(
        dense, poincare_cfg_d.s_min, poincare_cfg_d.s_max, u_wall);
    const bool has_wall = wall_bound_idx != 0.0;

    // Continuous unwrapped theta: split the step at u = 0.5 so no branch cut
    // jump can hide a phase-plane crossing.
    const double x1_m = dense.eval(0, 0.5);
    const double x2_m = dense.eval(1, 0.5);
    const double theta0 = hs.theta_unwrapped[p];
    const double dth_1 = atan2(y0[0]*x2_m - y0[1]*x1_m, y0[0]*x1_m + y0[1]*x2_m);
    const double dth_2 = atan2(x1_m*y1[1] - x2_m*y1[0], x1_m*y1[0] + x2_m*y1[1]);
    const double theta_mid = theta0 + dth_1;
    const double theta1 = theta_mid + dth_2;

    // Continuous unwrapped zeta: count the turns removed by adjust_time's wrap.
    const double two_pi = 2.0 * M_PI;
    const double zeta_off = two_pi * (double)hs.zeta_turns[p];
    const double zeta0 = y0[2] + zeta_off;
    const double zeta1 = y1[2] + zeta_off;

    auto theta_at = [&](double u, double x1_u, double x2_u) -> double {
        if (u <= 0.5) {
            return theta0 + atan2(y0[0]*x2_u - y0[1]*x1_u, y0[0]*x1_u + y0[1]*x2_u);
        }
        return theta_mid + atan2(x1_m*x2_u - x2_m*x1_u, x1_m*x1_u + x2_m*x2_u);
    };
    auto zeta_at = [&](double u) -> double { return dense.eval(2, u) + zeta_off; };

    // Streaming k-way chronological merge over the <= 4 phase planes and <= 2
    // v_parallel planes: handles arbitrarily many crossings in a single step
    // with zero fixed candidate-array cap and stops immediately on max_hits or
    // stop flags without bisecting later crossings.
    const int n_ph = poincare_cfg_d.n_phases;
    const int n_vp = poincare_cfg_d.n_vpars;
    const double inv_2pi = 1.0 / two_pi;

    bool vpar_has[POINCARE_MAX_VPARS] = {};
    double vpar_u[POINCARE_MAX_VPARS] = {};
    if (poincare_cfg_d.max_hits > 0 || poincare_cfg_d.vpars_stop) {
        for (int j = 0; j < n_vp; ++j) {
            const double vtarget = poincare_cfg_d.vpars[j];
            const double dv0 = y0[3] - vtarget;
            const double dv1 = y1[3] - vtarget;
            if (!((dv0 > 0.0 && dv1 <= 0.0) || (dv0 < 0.0 && dv1 >= 0.0))) continue;
            double u_root;
            if (dv1 == 0.0) {
                u_root = 1.0;
            } else {
                double lo = 0.0, hi = 1.0;
                for (int it = 0; it < 52; ++it) {
                    const double mid = 0.5 * (lo + hi);
                    const double fm = dense.eval(3, mid) - vtarget;
                    if ((fm > 0.0) == (dv0 > 0.0)) lo = mid; else hi = mid;
                }
                u_root = 0.5 * (lo + hi);
            }
            if (u_root > 0.0) {
                vpar_has[j] = true;
                vpar_u[j] = u_root;
            }
        }
    }

    bool ph_has[POINCARE_MAX_PHASES] = {};
    double ph_u[POINCARE_MAX_PHASES] = {};
    double ph_p0[POINCARE_MAX_PHASES] = {};
    double ph_p1[POINCARE_MAX_PHASES] = {};
    long long ph_k[POINCARE_MAX_PHASES] = {};
    long long ph_kend[POINCARE_MAX_PHASES] = {};
    int ph_step[POINCARE_MAX_PHASES] = {};

    auto advance_phase_stream = [&](int i) {
        ph_has[i] = false;
        const double target = poincare_cfg_d.phases[i];
        const double nz = poincare_cfg_d.n_zetas[i];
        const double mt = poincare_cfg_d.m_thetas[i];
        const double om = poincare_cfg_d.omegas[i];
        const double p0 = ph_p0[i];
        const double p1 = ph_p1[i];
        const int step_k = ph_step[i];
        while ((step_k > 0) ? (ph_k[i] <= ph_kend[i]) : (ph_k[i] >= ph_kend[i])) {
            const long long k = ph_k[i];
            ph_k[i] += step_k;
            const double phase_shift = target + two_pi * (double)k;
            const double f0 = p0 - phase_shift;
            const double f1 = p1 - phase_shift;
            if (f0 == 0.0) continue;
            if (f1 != 0.0 && ((f0 > 0.0) == (f1 > 0.0))) continue;
            double u_root;
            if (f1 == 0.0) {
                u_root = 1.0;
            } else {
                double lo = 0.0, hi = 1.0;
                for (int it = 0; it < 52; ++it) {
                    const double mid = 0.5 * (lo + hi);
                    const double x1_u = dense.eval(0, mid);
                    const double x2_u = dense.eval(1, mid);
                    const double th = (mt != 0.0) ? theta_at(mid, x1_u, x2_u) : 0.0;
                    const double fm = nz*zeta_at(mid) + mt*th - om*(t0 + mid*dt_step) - phase_shift;
                    if ((fm > 0.0) == (f0 > 0.0)) lo = mid; else hi = mid;
                }
                u_root = 0.5 * (lo + hi);
            }
            if (u_root > 0.0) {
                ph_has[i] = true;
                ph_u[i] = u_root;
                return;
            }
        }
    };

    if (poincare_cfg_d.max_hits > 0 || poincare_cfg_d.phases_stop) {
        for (int i = 0; i < n_ph; ++i) {
            const double target = poincare_cfg_d.phases[i];
            const double nz = poincare_cfg_d.n_zetas[i];
            const double mt = poincare_cfg_d.m_thetas[i];
            const double om = poincare_cfg_d.omegas[i];
            const double p0 = nz*zeta0 + mt*theta0 - om*t0;
            const double p1 = nz*zeta1 + mt*theta1 - om*t1;
            if (p1 == p0) continue;
            const double q0 = (p0 - target) * inv_2pi;
            const double q1 = (p1 - target) * inv_2pi;
            // Leave room for the neighboring integer indices and stream increment.
            if (!isfinite(q0) || !isfinite(q1) || fabs(q0) >= 4.5e15 || fabs(q1) >= 4.5e15) {
                continue;
            }
            ph_p0[i] = p0;
            ph_p1[i] = p1;
            if (p1 > p0) {
                ph_k[i] = (long long)floor(q0);
                ph_kend[i] = (long long)floor(q1) + 1;
                ph_step[i] = 1;
            } else {
                ph_k[i] = (long long)ceil(q0);
                ph_kend[i] = (long long)ceil(q1) - 1;
                ph_step[i] = -1;
            }
            advance_phase_stream(i);
        }
    }

    int cnt = hs.hit_count[p];
    const int cnt_before = cnt;
    bool poincare_stop = false;
    bool stop_by_bound = false;
    double t_stop_hit = t1;
    double u_stop = 1.0;
    const size_t base = (size_t)hs.p_idx[p] * (size_t)poincare_cfg_d.max_hits;

    while (true) {
        int best_kind = -1;
        int best_i = -1;
        double best_u = 2.0;
        double best_idx = 0.0;
        for (int i = 0; i < n_ph; ++i) {
            if (ph_has[i] && (ph_u[i] < best_u
                || (ph_u[i] == best_u && (double)i < best_idx))) {
                best_kind = 0;
                best_i = i;
                best_u = ph_u[i];
                best_idx = (double)i;
            }
        }
        for (int j = 0; j < n_vp; ++j) {
            const double idx_j = (double)(n_ph + j);
            if (vpar_has[j] && (vpar_u[j] < best_u
                || (vpar_u[j] == best_u && idx_j < best_idx))) {
                best_kind = 1;
                best_i = j;
                best_u = vpar_u[j];
                best_idx = idx_j;
            }
        }

        // Wall loss wins ties with a phase/vpar crossing at the same fraction,
        // but a genuine stop hit strictly before u_wall still wins.
        if (has_wall && (best_kind < 0 || u_wall <= best_u)) {
            const double t_hit_wall = (u_wall == 0.0) ? t0 : t0 + u_wall * dt_step;
            if (cnt < poincare_cfg_d.max_hits) {
                const double x1_w = (u_wall == 0.0) ? y0[0] : dense.eval(0, u_wall);
                const double x2_w = (u_wall == 0.0) ? y0[1] : dense.eval(1, u_wall);
                double* row = hits_d + (base + (size_t)cnt) * POINCARE_HIT_COLS;
                row[0] = t_hit_wall;
                row[1] = wall_bound_idx;
                row[2] = hypot(x1_w, x2_w);
                row[3] = theta_at(u_wall, x1_w, x2_w);
                row[4] = (u_wall == 0.0) ? zeta0 : zeta_at(u_wall);
                row[5] = (u_wall == 0.0) ? y0[3] : dense.eval(3, u_wall);
                row[6] = mu_step;
                ++cnt;
            }
            poincare_stop = true;
            stop_by_bound = true;
            t_stop_hit = t_hit_wall;
            u_stop = u_wall;
            break;
        }
        if (best_kind < 0) break;

        const double u = best_u;
        const double x1_h = dense.eval(0, u);
        const double x2_h = dense.eval(1, u);
        const double s_h = hypot(x1_h, x2_h);
        const double th_h = theta_at(u, x1_h, x2_h);
        const double ze_h = zeta_at(u);
        const double vp_h = dense.eval(3, u);
        const double t_h = t0 + u * dt_step;
        if (cnt < poincare_cfg_d.max_hits) {
            double* row = hits_d + (base + (size_t)cnt) * POINCARE_HIT_COLS;
            row[0] = t_h;
            row[1] = best_idx;
            row[2] = s_h;
            row[3] = th_h;
            row[4] = ze_h;
            row[5] = vp_h;
            row[6] = mu_step;
            ++cnt;
        }
        const bool is_phase = (best_kind == 0);
        const bool is_vpar = (best_kind == 1);
        if ((is_phase && poincare_cfg_d.phases_stop)
            || (is_vpar && poincare_cfg_d.vpars_stop)
            || (poincare_cfg_d.max_hits > 0 && cnt >= poincare_cfg_d.max_hits)) {
            poincare_stop = true;
            t_stop_hit = t_h;
            u_stop = u;
            break;
        }
        if (is_vpar) {
            vpar_has[best_i] = false;
        } else {
            advance_phase_stream(best_i);
        }
    }

    const double s1 = hypot(y1[0], y1[1]);

    if constexpr (track_wba) {
        const double t_valid_end = poincare_stop ? t_stop_hit : t1;
        wba_sample_step<T, id>(p, hs.p_idx[p], dense, t0, dt_step, t_valid_end,
            stop_by_bound, mu, *wba, wba_ptrs, quadpts, args...);

        if (wba_ptrs.hit_sample_counts_d != nullptr && poincare_cfg_d.max_hits > 0) {
            for (int h = cnt_before; h < cnt; ++h) {
                const double t_h = hits_d[(base + (size_t)h) * POINCARE_HIT_COLS + 0];
                const double raw_count =
                    floor(t_h / wba_cfg_d.dt_save + 1e-12) + 1.0;
                int sample_h = (raw_count >= (double)wba->sample_count[p])
                    ? wba->sample_count[p] : (int)raw_count;
                if (sample_h < 0) sample_h = 0;
                wba_ptrs.hit_sample_counts_d[
                    (size_t)hs.p_idx[p] * (size_t)poincare_cfg_d.max_hits
                    + (size_t)h] = sample_h;
            }
        }
    }

    hs.hit_count[p] = cnt;
    hs.stopped[p] = poincare_stop;
    if (poincare_stop) {
        hs.stop_t[p] = t_stop_hit;
        for (int c = 0; c < 4; ++c) {
            double value = (u_stop == 0.0) ? y0[c] : dense.eval(c, u_stop);
            if (c == 2 && u_stop != 0.0) {
                value = wrap_periodic_T(value, two_pi, inv_2pi);
            }
            hs.stop_state[c * PARTICLES_PER_BLOCK + p] = value;
        }
        return;
    }
    if (s1 > 0.0) {
        const double th1_p = atan2(y1[1], y1[0]);
        hs.theta_unwrapped[p] = th1_p
            + two_pi * round((theta1 - th1_p) * inv_2pi);
    } else {
        hs.theta_unwrapped[p] = theta1;
    }
    const double z_wrapped = wrap_periodic_T(y1[2], two_pi, inv_2pi);
    hs.zeta_turns[p] += llround((y1[2] - z_wrapped) * inv_2pi);
}

// ---------------------------------------------------------------------------
// Collision kick, applied to (v, xi) after an accepted orbit step.
//
// It runs in the one thread per particle that adjust_time gives state_id 0,
// on the state the step just wrote: v_par from state, |B| and, in Cartesian
// coordinates, the flux label from the last DP5 stage, which is evaluated at
// the step endpoint.
//
// The kick is always computed in double, whatever precision the orbit is
// traced in: the coefficients span many orders of magnitude in v and the
// CPU tracer evaluates them in double as well.
// ---------------------------------------------------------------------------
template<typename T, RHS id>
__device__ void collision_kick(T* state, T* mu, const T* __restrict__ derivs,
                               double dt_taken, double s_flux,
                               curandStatePhilox4_32_10_t* rng,
                               T* v_out)
{
    const int p = warp_lane();
    constexpr int nout = map_rhs_to_n_deriv_outputs<id, true>();
    constexpr int modB_slot = map_rhs_to_n_deriv_outputs<id, false>(); // first element added for collisions

    double v_par = (double)state[3*PARTICLES_PER_BLOCK + p];
    double B     = (double)derivs[(nout*6 + modB_slot)*PARTICLES_PER_BLOCK + p];

    // The wave changes the energy, so refresh the speed before either early
    // return: a zero-density or undefined-log run must still report it.
    double v2 = v_par * v_par + 2.0 * (double)mu[p] * B;
    if (!isfinite(B) || !isfinite(v2) || v2 <= 0.0) {
        v_out[p] = (isfinite(B) && isfinite(v2) && v2 == 0.0)
            ? static_cast<T>(0)
            : static_cast<T>(NAN);
        return;
    }
    double v = sqrt(v2);
    v_out[p] = (T)v;
    if (coll_n_backgrounds_d <= 0) return;

    double xi = v_par / v;

    CollisionCoefficients c;
    if (compute_collision_coefficients_core(v, s_flux, mass_d, charge_d,
                                            coll_backgrounds_d, coll_n_backgrounds_d, &c)
        != COLL_OK) {
        // ln_Lambda <= 0: the model is undefined here.
        return;
    }

    // Sub-cycle exactly as solve_sde does: one sub-step at a time, re-sized
    // from the refreshed coefficients, so sub-steps shrink as the particle
    // slows into faster collision rates.
    double t_left = dt_taken;
    while (t_left > 0.0) {
        double h_sub  = t_left / collision_substeps(v, c, t_left);
        double sqrt_h = sqrt(h_sub);
        double2 normal_pair = curand_normal2_double(rng);
        double dW_v  = normal_pair.x * sqrt_h;
        double dW_xi = normal_pair.y * sqrt_h;
        milstein_collision_step(v, xi, c, h_sub, dW_v, dW_xi);
        t_left -= h_sub;
        if (t_left <= 0.0) break;
        if (compute_collision_coefficients_core(v, s_flux, mass_d, charge_d,
                                                coll_backgrounds_d, coll_n_backgrounds_d, &c)
            != COLL_OK) break;
    }

    state[3*PARTICLES_PER_BLOCK + p] = (T)(v * xi);
    mu[p] = (T)(v * v * (1.0 - xi*xi) / (2.0 * B));
    v_out[p] = (T)v;
}

// this function estimates error, accepts/rejects the proposed step
// and adjust the step size
template<typename T, RHS id, bool coll, bool track_hits = false, bool track_wba = false, typename... Args>
__device__ void adjust_time(T* __restrict__ t, T* __restrict__ dt, const double* __restrict__ tmax, T* __restrict__ state, T* __restrict__ derivs, const T* __restrict__ x_temp,
                            bool* __restrict__ has_left, const T* __restrict__ dtmax, const bool* __restrict__ is_valid,
                            const T* __restrict__ quadpts_arr, WbaWarpState* wba,
                            WbaPointers const& wba_ptrs,
                            T* mu = nullptr, curandStatePhilox4_32_10_t* rng = nullptr, T* v_out = nullptr,
                            PoincareWarpState* hs = nullptr, double* hits_d = nullptr,
                            Args... args){
    // identify a particle and state index
    const int lane = warp_lane();
    const int p = lane & (PARTICLES_PER_BLOCK - 1);   // particle
    const int state_id = lane >> 3;                    // state variable

    // Compare in double: casting tmax=0.01 to float rounds it down and can
    // stop a float kernel one accepted step early.
    const bool active = is_valid[p] && !(has_left[p] || (double)t[p] >= tmax[p]);
    const T dt_p = dt[p];

    // Compute  error
    // https://live.boost.org/doc/libs/1_82_0/libs/numeric/odeint/doc/html/boost_numeric_odeint/odeint_in_detail/steppers.html
    // resolve typo in boost docs: https://numerical.recipes/book.html
    T error_elt = static_cast<T>(0);
    if(active){
        const T state_i = state[state_id*PARTICLES_PER_BLOCK + p];
        constexpr int n_deriv_entries = map_rhs_to_n_deriv_outputs<id, coll>();
        const T deriv_i = derivs[(n_deriv_entries*0 + state_id)*PARTICLES_PER_BLOCK + p];
        error_elt = T(bhat_wgts[0])*deriv_i;
        for(int j=2; j<7; ++j){
            error_elt += T(bhat_wgts[j])*derivs[(n_deriv_entries*j + state_id)*PARTICLES_PER_BLOCK + p];
        }
        error_elt *= dt_p;
        // Scale the absolute tolerance in double before narrowing: a tiny
        // atol such as 1e-46 must not flush to zero on its way to T.
        const double atol_scaled = (rescale_abstol_var_d) && (state_id == 3)
            ? atol_d * v_total_d : atol_d;
        const T atol_i = T(atol_scaled);
        error_elt = fabs(error_elt) / (atol_i + T(rtol_d)*(fabs(state_i) + dt_p*fabs(deriv_i)));
    }

    // reduction to find the maximum error across all state variables for this particle
    error_elt = max(error_elt, __shfl_down_sync(FULL_MASK, error_elt, 16));
    error_elt = max(error_elt, __shfl_down_sync(FULL_MASK, error_elt, 8));

    // thread i holds max value for particle i
    const T max_err = __shfl_sync(FULL_MASK, error_elt, p); // each thread reads from thread p
    const bool accept = active && (max_err <= T(1));

    // Crossing detection runs before the accepted state overwrites y0 and k0:
    // lane 0 must read the exact pre-step state, the post-step x_temp and all
    // seven stage derivatives.  warp_sync() publishes them to lanes 1..3.
    if constexpr (track_hits && map_rhs_to_coord<id>() == CoordSys::Boozer) {
        if (accept && state_id == 0) {
            check_poincare_step<T, id, coll, track_wba>(*hs, p, state, derivs,
                x_temp, t, dt, mu, hits_d, wba, wba_ptrs, quadpts_arr, args...);
        }
        warp_sync();
    }

    if(accept){
        const bool stopped = track_hits && hs->stopped[p];
        const int state_offset = state_id * PARTICLES_PER_BLOCK + p;
        state[state_offset] = stopped ? static_cast<T>(hs->stop_state[state_offset])
                                     : x_temp[state_offset + PARTICLES_PER_BLOCK];

        // if accepting a state in Boozer coordinates, wrap zeta to [0, 2pi] to avoid numerical issues with large values of zeta
        if constexpr (map_rhs_to_coord<id>() == CoordSys::Boozer){
            if (state_id == 2 && !stopped) { // zeta
                constexpr T two_pi = static_cast<T>(2.0 * M_PI);
                constexpr T inv_two_pi = static_cast<T>(1.0 / (2.0 * M_PI));
                state[state_id*PARTICLES_PER_BLOCK + p] =
                    wrap_periodic_T(state[state_id*PARTICLES_PER_BLOCK + p], two_pi, inv_two_pi);
            }
        }

        constexpr int n_deriv_outputs = map_rhs_to_n_deriv_outputs<id, coll>();
        // copy derivatives to the first slot for the next step
        derivs[(n_deriv_outputs*0 + state_id)*PARTICLES_PER_BLOCK + p] = derivs[(n_deriv_outputs*6 + state_id)*PARTICLES_PER_BLOCK + p];
    }
    if(active && state_id == 0){ // now one thread per particle
        // 0.9 * max_err^(-1/3) or ^(-1/5); the saturating branches hit the
        // [0.2, 5] * dt clamp below exactly (4.5^3 = 91.125, 0.18^5).
        T dt_new = dt_p*T(0.9);
        if(max_err > T(1)){
            if (max_err >= T(91.125)) {
                dt_new = T(0.2) * dt_p;
            } else {
                dt_new *= rcbrt_T(max_err);
            }
        } else if (max_err < T(0.5)) {
            if (max_err <= T(0.0001889568)) {
                dt_new = T(5) * dt_p;
            } else {
                dt_new *= pow(max_err, T(-1) / T(5));
            }
        }
        dt_new = max(dt_new, T(0.2) * dt_p);
        dt_new = min(dt_new, T(5) * dt_p);

        if(accept){
            if(T(0.5) < max_err){
                dt_new = dt_p;
            }
            const T t_next = t[p] + dt_p;
            if (t_next <= t[p]) has_left[p] = true;
            t[p] = track_hits && hs->stopped[p] ? static_cast<T>(hs->stop_t[p]) : t_next;
        }
        dt_new = min(dt_new, dtmax[p]);
        // Collisional and Poincare kernels land exactly on tmax, as solve_sde
        // does, so the kick window and the crossing interval never extend past
        // it. The collisionless kernels keep master's overshoot of up to one
        // step, which their callers allow for.
        if constexpr (coll || track_hits){
            if(t[p] < tmax[p]){
                dt_new = min(dt_new, T(tmax[p] - t[p]));
            }
        }
        if (!(dt_p > T(0)) || !isfinite(dt_new) || dt_new <= T(0)
            || (!accept && dt_new >= dt_p)) has_left[p] = true;
        dt[p] = dt_new;
    }
    warp_sync();
    if(accept && state_id == 0 && !has_left[p]){
        if constexpr (coll){
            bool do_kick = true;
            if constexpr (track_hits) {
                do_kick = !hs->stopped[p];
            }
            if (do_kick) {
                // the flux label: the Boozer state carries it, the Cartesian
                // path reads the column the rhs tabulated for it
                double s_flux;
                if constexpr (map_rhs_to_coord<id>() == CoordSys::Boozer){
                    double x1 = (double)state[0*PARTICLES_PER_BLOCK + p];
                    double x2 = (double)state[1*PARTICLES_PER_BLOCK + p];
                    s_flux = sqrt(x1*x1 + x2*x2);
                } else {
                    constexpr int nout = map_rhs_to_n_deriv_outputs<id, coll>();
                    s_flux = (double)derivs[(nout*6 + 6)*PARTICLES_PER_BLOCK + p];
                }
                collision_kick<T, id>(state, mu, derivs, (double)dt_p, s_flux, rng, v_out);
            } else {
                // A stopped particle takes no kick. Evaluate |B| at the
                // localized stop state so v_out matches (v_par, mu, |B|) there.
                const double v_par = (double)state[3*PARTICLES_PER_BLOCK + p];
                double B;
                if constexpr (map_rhs_to_coord<id>() == CoordSys::Boozer) {
                    constexpr int ncols = map_rhs_to_n_interpolants<id, coll>();
                    const double x1 = (double)state[0*PARTICLES_PER_BLOCK + p];
                    const double x2 = (double)state[1*PARTICLES_PER_BLOCK + p];
                    const double zeta = (double)state[2*PARTICLES_PER_BLOCK + p];
                    const double s = hypot(x1, x2);
                    const bool sym = x2 < 0.0;
                    const double theta_sym = atan2(fabs(x2), x1);
                    const double period = grid_ranges_d[9];
                    double z = wrap_periodic_T(zeta, period, inv_grid_end_d[2]);
                    if (sym) z = period - z;
                    const WbaScalarAxis ax = wba_axis_weights(s, 0);
                    const WbaScalarAxis ay = wba_axis_weights(theta_sym, 1);
                    const WbaScalarAxis az = wba_axis_weights(z, 2);
                    const int cell_idx = ax.cell * n_x2_d * n_x3_d
                                       + ay.cell * n_x3_d + az.cell;
                    B = wba_sum_3d(quadpts_arr, ncols, cell_idx, 0,
                        ax.w, ay.w, az.w);
                } else {
                    constexpr int nout = map_rhs_to_n_deriv_outputs<id, true>();
                    constexpr int modB_slot = map_rhs_to_n_deriv_outputs<id, false>();
                    B = (double)derivs[(nout*6 + modB_slot)*PARTICLES_PER_BLOCK + p];
                }
                const double v2 = v_par*v_par + 2.0*(double)mu[p]*B;
                v_out[p] = (isfinite(B) && isfinite(v2) && v2 >= 0.0)
                    ? (T)sqrt(v2) : (T)NAN;
            }
        }
        if constexpr (track_hits) {
            // Custom s_max / s_min / max_hits / phases_stop / vpars_stop
            // govern stopping; check_has_left_boozer would use s >= 1 only.
            has_left[p] = hs->stopped[p];
        } else {
            check_has_left<T, id, coll>(has_left, state, derivs);
        }
    }
}

// helper function for a single DP5 evaluation (runtime deriv_id avoids 7x
// code/shared-memory duplication across stages 0..6). A single shared scratch
// buffer serves interp_pt (first 3*8 entries) during build_state and
// block_interpolants (n_interp*8 entries) during calc_derivs across warp_sync.
template<typename T, RHS id, bool coll, bool use_1d_flux, typename... Args>
__device__ void dp5_one_step(int deriv_id, T* x_temp, T* derivs, T* scratch,
                            const T* __restrict__ quadpts_arr, int* cell_index_start,
                            T* shape_fun_vals, const T* __restrict__ t, const T* __restrict__ dt,
                            bool* symmetry_exploited, const T* __restrict__ state, const T* __restrict__ mu,
                            const bool* __restrict__ is_valid, Args... args){
    build_state<T, id, coll>(deriv_id, x_temp, symmetry_exploited, cell_index_start, shape_fun_vals, scratch, state, derivs, t, dt, is_valid);
    warp_sync();
    calc_derivs<T, id, coll, use_1d_flux>(deriv_id, derivs, scratch, quadpts_arr, x_temp, symmetry_exploited, cell_index_start,
         shape_fun_vals, mu, is_valid, args...);
    warp_sync();
}


// Single per-warp shared-memory struct so each warp holds ONE shared base
// offset instead of 17 separate 64-bit pointers, reusing a single plain
// scratch array across disjoint build_state (interp_pt) and calc_derivs
// (block_interpolants) phases.
template<typename T, RHS id, bool coll>
struct WarpShared {
    static constexpr int nout = map_rhs_to_n_deriv_outputs<id, coll>();
    static constexpr int n_interp = map_rhs_to_n_interpolants<id, coll>();
    static_assert(n_interp >= 3, "scratch must hold at least 3 coordinates per particle");
    static constexpr int coll_slots = coll ? PARTICLES_PER_BLOCK : 1;
    static constexpr int shared_deriv_slots = TRACE_SHARED_DERIVS ? (7 * nout * PARTICLES_PER_BLOCK) : 1;

    double block_tmax[PARTICLES_PER_BLOCK];
    T x_temp[5 * PARTICLES_PER_BLOCK];
    T shape_fun_vals[12 * PARTICLES_PER_BLOCK];
    T state[4 * PARTICLES_PER_BLOCK];
    T block_dt[PARTICLES_PER_BLOCK];
    T block_mu[PARTICLES_PER_BLOCK];
    T block_t[PARTICLES_PER_BLOCK];
    T block_dtmax[PARTICLES_PER_BLOCK];
    T scratch[n_interp * PARTICLES_PER_BLOCK];
    T derivs[shared_deriv_slots];
    curandStatePhilox4_32_10_t rng_state[coll_slots];
    T v_tot[coll_slots];
    int cell_index_start[3 * PARTICLES_PER_BLOCK];
    bool symmetry_exploited[PARTICLES_PER_BLOCK];
    bool has_left[PARTICLES_PER_BLOCK];
    bool is_valid[PARTICLES_PER_BLOCK];
    bool needs_stage0[PARTICLES_PER_BLOCK];
};

/*
 * Multi-warp independent persistent-thread DP5 tracer.
 * Each warp in the CTA owns PARTICLES_PER_BLOCK=8 particles and its own
 * WarpShared slice, synchronizing exclusively via __syncwarp() /
 * __ballot_sync() with zero cross-warp barriers.
 */
template<typename T, RHS id, bool coll, bool use_1d_flux, bool track_hits = false, bool track_wba = false, typename... Args>
__global__ void  particle_trace_kernel(T* out, T* init_pos, const T* __restrict__ quadpts_arr, T* derivs, T* mu,
                                            double* tmax,T* t, T* dt, T* dtmax, const T* __restrict__ v_init,
                                            double* hits_d, int* hit_counts_d, WbaPointers wba_ptrs, Args... args){
    constexpr int W = TRACE_WARPS_PER_BLOCK;
    constexpr int nout = map_rhs_to_n_deriv_outputs<id, coll>();
    constexpr int ncols = coll ? 8 : 7;

    const int warp_id = (W == 1) ? 0 : (threadIdx.x >> 5);
    const int lane = warp_lane();
    const int global_warp_id = blockIdx.x * W + warp_id;
    int idx = lane + global_warp_id * PARTICLES_PER_BLOCK;

    __shared__ WarpShared<T, id, coll> s_warp[W];
    WarpShared<T, id, coll>& ws = s_warp[warp_id];
    using HitWarpT = std::conditional_t<track_hits, PoincareWarpState, EmptyPoincareWarpState>;
    __shared__ HitWarpT s_hit[W];
    HitWarpT& hs = s_hit[warp_id];
    PoincareWarpState* hs_ptr = nullptr;
    if constexpr (track_hits) {
        hs_ptr = &hs;
    }
    using WbaWarpT = std::conditional_t<track_wba, WbaWarpState, EmptyWbaWarpState>;
    __shared__ WbaWarpT s_wba[W];
    WbaWarpState* wba_ptr = nullptr;
    if constexpr (track_wba) {
        wba_ptr = &s_wba[warp_id];
    }
    T* block_derivs = TRACE_SHARED_DERIVS
        ? ws.derivs
        : (derivs + global_warp_id * PARTICLES_PER_BLOCK * 7 * nout);

    bool is_valid = idx < nparticles_d && lane < PARTICLES_PER_BLOCK;
    if(lane < PARTICLES_PER_BLOCK){
        ws.is_valid[lane] = is_valid;
    }
    if(is_valid){
        ws.has_left[lane] = false;
        for(int i=0; i<4; ++i){
            ws.state[i*PARTICLES_PER_BLOCK + lane] = init_pos[4*idx + i];
        }
        ws.block_dt[lane] = dt[idx];
        ws.block_mu[lane] = mu[idx];
        ws.block_t[lane] = t[idx];
        ws.block_tmax[lane] = tmax[idx];
        ws.block_dtmax[lane] = dtmax[idx];
        if constexpr (track_hits) {
            hs.zeta_turns[lane] = 0;
            hs.theta_unwrapped[lane] = atan2((double)ws.state[1*PARTICLES_PER_BLOCK + lane],
                                             (double)ws.state[0*PARTICLES_PER_BLOCK + lane]);
            hs.hit_count[lane] = 0;
            hs.p_idx[lane] = idx;
            hs.stopped[lane] = false;
        }
        if constexpr (coll){
            curand_init(coll_seed_d, (unsigned long long)idx, 0ULL, &ws.rng_state[lane]);
            ws.v_tot[lane] = (v_init != nullptr) ? v_init[idx] : T(v_total_d);
        }
        if constexpr (coll || track_hits){
            // setup_kernel sized this step from the orbit alone, so the first
            // one can already reach past tmax; adjust_time only bounds the
            // steps after it. Clamp it here so the kick / crossing window never
            // covers an interval the caller did not ask for.
            if(ws.block_t[lane] < ws.block_tmax[lane]){
                ws.block_dt[lane] = min(ws.block_dt[lane],
                    T(ws.block_tmax[lane] - ws.block_t[lane]));
            }
        }
        if constexpr (track_wba) {
            wba_begin_particle<T, id>(lane, idx, ws.state, ws.block_mu,
                0.0, *wba_ptr, wba_ptrs, quadpts_arr, args...);
        }

        // Drain immediately-finished particles (e.g. tmax <= 0) and claim
        // remaining work so batches larger than the initial wave write every row.
        while(ws.is_valid[lane] && ws.block_t[lane] >= ws.block_tmax[lane]){
            out[ncols*idx] = ws.block_t[lane];
            for(int i=0; i<4; ++i){
                out[ncols*idx + i + 1] = ws.state[i*PARTICLES_PER_BLOCK + lane];
            }
            out[ncols*idx + 5] = ws.block_dt[lane];
            out[ncols*idx + 6] = ws.block_mu[lane];
            if constexpr (coll){
                out[ncols*idx + 7] = ws.v_tot[lane];
            }
            if constexpr (track_hits) {
                hit_counts_d[idx] = hs.hit_count[lane];
            }
            if constexpr (track_wba) {
                wba_flush_particle(lane, idx, *wba_ptr, wba_ptrs);
            }
            idx = atomicAdd(&next_particle_d, 1);
            if(idx < nparticles_d){
                for(int i=0; i<4; ++i){
                    ws.state[i*PARTICLES_PER_BLOCK + lane] = init_pos[4*idx + i];
                }
                ws.block_dt[lane] = dt[idx];
                ws.block_mu[lane] = mu[idx];
                ws.block_t[lane] = t[idx];
                ws.block_dtmax[lane] = dtmax[idx];
                ws.block_tmax[lane] = tmax[idx];
                ws.has_left[lane] = false;
                ws.symmetry_exploited[lane] = false;
                if constexpr (track_hits) {
                    hs.zeta_turns[lane] = 0;
                    hs.theta_unwrapped[lane] = atan2(
                        (double)ws.state[1*PARTICLES_PER_BLOCK + lane],
                        (double)ws.state[0*PARTICLES_PER_BLOCK + lane]);
                    hs.hit_count[lane] = 0;
                    hs.p_idx[lane] = idx;
                    hs.stopped[lane] = false;
                }
                if constexpr (coll){
                    curand_init(coll_seed_d, (unsigned long long)idx, 0ULL, &ws.rng_state[lane]);
                    ws.v_tot[lane] = (v_init != nullptr) ? v_init[idx] : T(v_total_d);
                }
                if constexpr (coll || track_hits){
                    if(ws.block_t[lane] < ws.block_tmax[lane]){
                        ws.block_dt[lane] = min(ws.block_dt[lane],
                            T(ws.block_tmax[lane] - ws.block_t[lane]));
                    }
                }
                if constexpr (track_wba) {
                    wba_begin_particle<T, id>(lane, idx, ws.state, ws.block_mu,
                        0.0, *wba_ptr, wba_ptrs, quadpts_arr, args...);
                }
            } else {
                ws.is_valid[lane] = false;
            }
        }
    }
    warp_sync();

    const int p_lane = lane & (PARTICLES_PER_BLOCK - 1);
    while(warp_count(ws.is_valid[p_lane] &&
                     !(ws.block_t[p_lane] >= ws.block_tmax[p_lane] || ws.has_left[p_lane])) > 0){

        // A collisional kernel cannot take the FSAL shortcut: the kick changes
        // vpar and mu after the last stage's derivative has been copied into
        // the first slot, so that derivative no longer describes the state the
        // next step starts from. Those kernels re-evaluate stage 0 every step.
        if(lane < PARTICLES_PER_BLOCK){
            ws.needs_stage0[lane] = ws.is_valid[lane]
                && (coll || ws.block_t[lane] == T(0));
        }
        warp_sync();

        if(warp_count(ws.needs_stage0[p_lane]) > 0){
            dp5_one_step<T, id, coll, use_1d_flux>(0, ws.x_temp, block_derivs,
                                    ws.scratch,
                                    quadpts_arr, ws.cell_index_start, ws.shape_fun_vals,
                                    ws.block_t, ws.block_dt, ws.symmetry_exploited, ws.state, ws.block_mu, ws.needs_stage0, args...);
        }
        #pragma unroll 1
        for(int stage = 1; stage <= 6; ++stage){
            dp5_one_step<T, id, coll, use_1d_flux>(stage, ws.x_temp, block_derivs,
                                    ws.scratch,
                                    quadpts_arr, ws.cell_index_start, ws.shape_fun_vals,
                                    ws.block_t, ws.block_dt, ws.symmetry_exploited, ws.state, ws.block_mu, ws.is_valid, args...);
        }
        if constexpr (coll){
            adjust_time<T, id, coll, track_hits, track_wba>(ws.block_t, ws.block_dt, ws.block_tmax, ws.state, block_derivs, ws.x_temp, ws.has_left, ws.block_dtmax, ws.is_valid,
                               quadpts_arr, wba_ptr, wba_ptrs,
                               ws.block_mu, &ws.rng_state[p_lane], ws.v_tot, hs_ptr, hits_d, args...);
        } else if constexpr (track_hits){
            adjust_time<T, id, coll, track_hits, track_wba>(ws.block_t, ws.block_dt, ws.block_tmax, ws.state, block_derivs, ws.x_temp, ws.has_left, ws.block_dtmax, ws.is_valid,
                               quadpts_arr, wba_ptr, wba_ptrs,
                               ws.block_mu, nullptr, nullptr, hs_ptr, hits_d, args...);
        } else {
            adjust_time<T, id, coll, track_hits, track_wba>(ws.block_t, ws.block_dt, ws.block_tmax, ws.state, block_derivs, ws.x_temp, ws.has_left, ws.block_dtmax, ws.is_valid,
                               quadpts_arr, wba_ptr, wba_ptrs,
                               nullptr, nullptr, nullptr, nullptr, nullptr, args...);
        }

        if(lane < PARTICLES_PER_BLOCK){
            while(ws.is_valid[lane] &&
                (ws.block_t[lane] >= ws.block_tmax[lane] || ws.has_left[lane])){
                out[ncols*idx] = ws.block_t[lane];
                for(int i=0; i<4; ++i){
                    out[ncols*idx + i + 1] = ws.state[i*PARTICLES_PER_BLOCK + lane];
                }
                out[ncols*idx + 5] = ws.block_dt[lane];
                out[ncols*idx + 6] = ws.block_mu[lane];
                if constexpr (coll){
                    out[ncols*idx + 7] = ws.v_tot[lane];
                }
                if constexpr (track_hits) {
                    hit_counts_d[idx] = hs.hit_count[lane];
                }
                if constexpr (track_wba) {
                    wba_flush_particle(lane, idx, *wba_ptr, wba_ptrs);
                }

                idx = atomicAdd(&next_particle_d, 1);
                if(idx < nparticles_d){
            for(int i=0; i<4; ++i){
                        ws.state[i*PARTICLES_PER_BLOCK + lane] = init_pos[4*idx + i];
            }
                    ws.block_dt[lane] = dt[idx];
                    ws.block_mu[lane] = mu[idx];
                    ws.block_t[lane] = t[idx];
                    ws.block_dtmax[lane] = dtmax[idx];
                    ws.block_tmax[lane] = tmax[idx];
                    ws.has_left[lane] = false;
                    ws.symmetry_exploited[lane] = false;
                    if constexpr (track_hits) {
                        hs.zeta_turns[lane] = 0;
                        hs.theta_unwrapped[lane] = atan2(
                            (double)ws.state[1*PARTICLES_PER_BLOCK + lane],
                            (double)ws.state[0*PARTICLES_PER_BLOCK + lane]);
                        hs.hit_count[lane] = 0;
                        hs.p_idx[lane] = idx;
                        hs.stopped[lane] = false;
                    }

                    if constexpr (coll){
                        curand_init(coll_seed_d, (unsigned long long)idx, 0ULL, &ws.rng_state[lane]);
                        ws.v_tot[lane] = (v_init != nullptr) ? v_init[idx] : T(v_total_d);
                    }
                    if constexpr (coll || track_hits){
                        if(ws.block_t[lane] < ws.block_tmax[lane]){
                            ws.block_dt[lane] = min(ws.block_dt[lane],
                                T(ws.block_tmax[lane] - ws.block_t[lane]));
                        }
                    }
                    if constexpr (track_wba) {
                        wba_begin_particle<T, id>(lane, idx, ws.state, ws.block_mu,
                            0.0, *wba_ptr, wba_ptrs, quadpts_arr, args...);
                    }
                } else {
                    ws.is_valid[lane] = false;
                }
            }
        }
        warp_sync();
    }
    return;
}


// ---------------------------------------------------------------------------
// Reduce the device-resident peta prefix and compute the exact return_DA
// metric.  One block per (eval point, particle); grid.y strides over particles
// so arbitrarily large batches never exceed the CUDA grid-dimension limits.
// ---------------------------------------------------------------------------
__global__ void compute_wba_da_kernel(
        const double* __restrict__ peta_buf_d,
        const double* __restrict__ energy_buf_d,
        const int* __restrict__ sample_counts_d,
        const double* __restrict__ summary_d,
        const double* __restrict__ hits_d,
        const int* __restrict__ hit_counts_d,
        const int* __restrict__ hit_sample_counts_d,
        const int* __restrict__ eval_indices_d,
        int nparticles, int n_evals, int max_samples, int max_hits,
        int eval_mode, int hits_per_map, double seg_tmax,
        double* __restrict__ da_values_d,
        double* __restrict__ da_times_d,
        double* __restrict__ eval_petas_d,
        double* __restrict__ eval_energies_d)
{
    const int e = blockIdx.x;
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const double dt_save = wba_cfg_d.dt_save;
    const bool record_energy = wba_cfg_d.record_energy;

    __shared__ double sh_gT[256];
    __shared__ double sh_gpT[256];
    __shared__ double sh_gt[256];
    __shared__ double sh_gpt[256];
    __shared__ double sh_maxabs[256];

    for (int p = blockIdx.y; p < nparticles; p += gridDim.y) {
        int N = 0;
        double eval_time = NAN;
        double eval_peta = NAN;
        double eval_energy = NAN;

        if (eval_mode == 0) {
            const int req = __ldg(eval_indices_d + e);
            const int sc = sample_counts_d[p];
            const double* srow = summary_d + (size_t)p * 12;
            if (req == -1) {
                N = (sc > 10) ? sc : 0;
                eval_time = srow[2];
                eval_peta = srow[7];
                eval_energy = srow[8];
            } else if (req >= 0 && req < sc) {
                N = req;
                eval_time = (double)req * dt_save;
                eval_peta = peta_buf_d[(size_t)p * (size_t)max_samples + (size_t)req];
                eval_energy = (record_energy && energy_buf_d != nullptr)
                    ? energy_buf_d[(size_t)p * (size_t)max_samples + (size_t)req]
                    : NAN;
            }
        } else {
            const int step = __ldg(eval_indices_d + e);
            if (step >= 0 && max_hits > 0 && hits_d != nullptr
                && hit_sample_counts_d != nullptr) {
                const long long target_hit_ll =
                    (long long)hits_per_map * ((long long)step + 1LL) - 1LL;
                if (target_hit_ll >= 0
                    && target_hit_ll < (long long)hit_counts_d[p]
                    && target_hit_ll < (long long)max_hits) {
                    const int target_hit = (int)target_hit_ll;
                    bool valid = true;
                    for (int h = 0; h <= target_hit; ++h) {
                        const double* row = hits_d
                            + ((size_t)p * (size_t)max_hits + (size_t)h)
                              * POINCARE_HIT_COLS;
                        if (row[1] != 0.0) {
                            valid = false;
                            break;
                        }
                        const double prev_t = (h == 0) ? 0.0
                            : hits_d[((size_t)p * (size_t)max_hits
                                      + (size_t)(h - 1)) * POINCARE_HIT_COLS];
                        if (!(row[0] - prev_t <= seg_tmax)) {
                            valid = false;
                            break;
                        }
                    }
                    if (valid) {
                        N = hit_sample_counts_d[
                            (size_t)p * (size_t)max_hits + (size_t)target_hit];
                        if (N < 0) N = 0;
                        if (N > max_samples) N = max_samples;
                        const double* row = hits_d
                            + ((size_t)p * (size_t)max_hits + (size_t)target_hit)
                              * POINCARE_HIT_COLS;
                        eval_time = row[0];
                        if (N > 0) {
                            const size_t idx =
                                (size_t)p * (size_t)max_samples + (size_t)(N - 1);
                            eval_peta = peta_buf_d[idx];
                            eval_energy = (record_energy && energy_buf_d != nullptr)
                                ? energy_buf_d[idx] : NAN;
                        }
                    }
                }
            }
        }

        if (N < 0) N = 0;
        if (N > max_samples) N = max_samples;

        double DA = NAN;
        if (N >= 4) {
            const size_t T_idx = static_cast<size_t>(N);
            const size_t t_idx = T_idx / 2u;
            const size_t nthreads_u = static_cast<size_t>(nthreads);
            const size_t tid_u = static_cast<size_t>(tid);
            const size_t pbase = (size_t)p * (size_t)max_samples;

            double sum_gT = 0.0;
            double sum_gpT = 0.0;
            double sum_gt = 0.0;
            double sum_gpt = 0.0;
            double max_abs = 0.0;

            for (size_t k = 1u + tid_u; k + 1u < T_idx; k += nthreads_u) {
                const double s = (double)k / (double)(T_idx - 1u);
                const double g = exp(-1.0 / (s * (1.0 - s)));
                const double mom = peta_buf_d[pbase + k];
                sum_gT += g;
                sum_gpT += g * mom;
            }
            if (t_idx >= 3u) {
                for (size_t k = 1u + tid_u; k + 1u < t_idx; k += nthreads_u) {
                    const double s = (double)k / (double)(t_idx - 1u);
                    const double g = exp(-1.0 / (s * (1.0 - s)));
                    const double mom = peta_buf_d[pbase + k];
                    sum_gt += g;
                    sum_gpt += g * mom;
                }
            }
            for (size_t k = tid_u; k < T_idx; k += nthreads_u) {
                const double mom = peta_buf_d[pbase + k];
                if (isfinite(mom)) {
                    max_abs = fmax(max_abs, fabs(mom));
                }
            }

            sh_gT[tid] = sum_gT;
            sh_gpT[tid] = sum_gpT;
            sh_gt[tid] = sum_gt;
            sh_gpt[tid] = sum_gpt;
            sh_maxabs[tid] = max_abs;
            __syncthreads();
            for (int stride = nthreads / 2; stride > 0; stride >>= 1) {
                if (tid < stride) {
                    sh_gT[tid] += sh_gT[tid + stride];
                    sh_gpT[tid] += sh_gpT[tid + stride];
                    sh_gt[tid] += sh_gt[tid + stride];
                    sh_gpt[tid] += sh_gpt[tid + stride];
                    sh_maxabs[tid] = fmax(sh_maxabs[tid], sh_maxabs[tid + stride]);
                }
                __syncthreads();
            }

            if (tid == 0) {
                const double g_t_int = dt_save * sh_gt[0];
                const double g_T_int = dt_save * sh_gT[0];
                if ((fabs(g_t_int) <= 1e-8 && fabs(g_T_int) <= 1e-8)
                    || !(g_t_int > 0.0) || !(g_T_int > 0.0)) {
                    DA = NAN;
                } else {
                    const double t_wavg = sh_gpt[0] / sh_gt[0];
                    const double T_wavg = sh_gpT[0] / sh_gT[0];
                    const double diff = fabs(t_wavg - T_wavg);
                    const double denom = 0.5 * (fabs(t_wavg) + fabs(T_wavg));
                    if (diff == 0.0) {
                        DA = 16.0;
                    } else {
                        const double da_abs = (denom > 0.0)
                            ? -log10(diff / denom) : -INFINITY;
                        const double da_rel = (sh_maxabs[0] > 0.0)
                            ? -log10(diff / sh_maxabs[0]) : -INFINITY;
                        DA = fmax(da_rel, da_abs);
                    }
                }
                const size_t out_idx = (size_t)p * (size_t)n_evals + (size_t)e;
                da_values_d[out_idx] = DA;
                da_times_d[out_idx] = eval_time;
                eval_petas_d[out_idx] = eval_peta;
                eval_energies_d[out_idx] = eval_energy;
            }
        } else if (tid == 0) {
            const size_t out_idx = (size_t)p * (size_t)n_evals + (size_t)e;
            da_values_d[out_idx] = NAN;
            da_times_d[out_idx] = eval_time;
            eval_petas_d[out_idx] = eval_peta;
            eval_energies_d[out_idx] = eval_energy;
        }
        __syncthreads();
    }
}

static void cuda_throw(cudaError_t code, const char* op)
{
    if (code != cudaSuccess) {
        cudaGetLastError();
        throw std::runtime_error(std::string(op) + " failed: " + cudaGetErrorString(code));
    }
}

// A device buffer owned by one launch, freed on every exit path.
template <typename T>
class LaunchDeviceBuffer {
public:
    LaunchDeviceBuffer() = default;
    LaunchDeviceBuffer(const LaunchDeviceBuffer&) = delete;
    LaunchDeviceBuffer& operator=(const LaunchDeviceBuffer&) = delete;
    LaunchDeviceBuffer(LaunchDeviceBuffer&& other) noexcept : ptr_(other.release()) {}
    LaunchDeviceBuffer& operator=(LaunchDeviceBuffer&& other) noexcept
    {
        if (this != &other) {
            if (ptr_ != nullptr) cudaFree(ptr_);
            ptr_ = other.release();
        }
        return *this;
    }
    ~LaunchDeviceBuffer() { if (ptr_ != nullptr) cudaFree(ptr_); }

    void allocate(size_t count, const char* op)
    {
        if (count == 0) return;
        if (count > std::numeric_limits<size_t>::max() / sizeof(T)) {
            throw std::invalid_argument(std::string(op) + ": allocation size overflows size_t");
        }
        cuda_throw(cudaMalloc(reinterpret_cast<void**>(&ptr_), count * sizeof(T)), op);
    }
    void upload(const T* src, size_t count, const char* op)
    {
        allocate(count, op);
        if (count != 0) cuda_throw(cudaMemcpy(ptr_, src, count * sizeof(T), cudaMemcpyHostToDevice), op);
    }
    T* get() const { return ptr_; }
    T* release() noexcept { return std::exchange(ptr_, nullptr); }

private:
    T* ptr_ = nullptr;
};

// ---------------------------------------------------------------------------
// Copy the background profiles to the GPU so the collision kick can read
// them, and record the RNG seed. This is the GPU counterpart of
// make_thermal_views (collisions.h), which does the same job for the CPU.
// The destructor switches the kick back off, so a later collisionless launch
// does not see stale pointers in constant memory, and frees the profiles.
// ---------------------------------------------------------------------------
class CollisionBackgroundsGuard {
public:
    CollisionBackgroundsGuard(const vector<ThermalBackground>& backgrounds, unsigned long long rng_seed, bool upload_device = true)
    {
        if (backgrounds.size() > static_cast<size_t>(COLL_MAX_SPECIES)) {
            throw std::invalid_argument("too many collision background species; at most "
                + std::to_string(COLL_MAX_SPECIES) + " are supported");
        }
        const int n = static_cast<int>(backgrounds.size());
        // validate and pack on the host before touching the GPU
        vector<double> all_backgrounds;
        size_t offset[COLL_MAX_SPECIES];
        for (int i = 0; i < n; ++i) {
            const ThermalBackground& bg = backgrounds[i];
            if (bg.s_grid.size() < 2 || bg.n_grid.size() != bg.s_grid.size()
                || bg.T_grid.size() != bg.s_grid.size()) {
                throw std::invalid_argument("each collision background needs matching s_grid, n_grid and "
                    "T_grid arrays with at least 2 samples");
            }
            if (bg.s_grid.size() > static_cast<size_t>((std::numeric_limits<int>::max() - 3) / 2)) {
                throw std::invalid_argument("collision background grid exceeds 32-bit indexing");
            }
            if (!std::isfinite(bg.mass) || !std::isfinite(bg.charge)) {
                throw std::invalid_argument("collision background mass and charge must be finite");
            }
            offset[i] = all_backgrounds.size();
            for (size_t j = 0; j < bg.s_grid.size(); ++j){
                if (!std::isfinite(bg.s_grid[j]) || !std::isfinite(bg.n_grid[j]) || !std::isfinite(bg.T_grid[j])) {
                    throw std::invalid_argument("collision background grids must hold finite values");
                }
                all_backgrounds.push_back(bg.n_grid[j]);
                all_backgrounds.push_back(bg.T_grid[j]);
            }
            if (!(bg.s_grid.back() > bg.s_grid.front())) {
                throw std::invalid_argument("collision background s_grid must span a positive range");
            }
        }
        if (!upload_device) {
            return;
        }
        cuda_throw(cudaMemcpyToSymbol(coll_seed_d, &rng_seed, sizeof(unsigned long long)), "cudaMemcpyToSymbol(coll_seed_d)");
        if (n == 0) {
            int zero = 0;
            cuda_throw(cudaMemcpyToSymbol(coll_n_backgrounds_d, &zero, sizeof(int)), "cudaMemcpyToSymbol(coll_n_backgrounds_d)");
            return;
        }
        nT_d_.upload(all_backgrounds.data(), all_backgrounds.size(), "uploading the collision backgrounds");

        ThermalBackgroundView views[COLL_MAX_SPECIES];
        for (int i = 0; i < n; ++i) {
            const ThermalBackground& bg = backgrounds[i];
            views[i].nT_grid  = nT_d_.get() + offset[i];
            views[i].n_points = static_cast<int>(bg.s_grid.size());
            views[i].s_min    = bg.s_grid.front();
            views[i].s_max    = bg.s_grid.back();
            views[i].mass     = bg.mass;
            views[i].charge   = bg.charge;
        }
        cuda_throw(cudaMemcpyToSymbol(coll_backgrounds_d, views, static_cast<size_t>(n) * sizeof(ThermalBackgroundView)),
            "cudaMemcpyToSymbol(coll_backgrounds_d)");
        cuda_throw(cudaMemcpyToSymbol(coll_n_backgrounds_d, &n, sizeof(int)), "cudaMemcpyToSymbol(coll_n_backgrounds_d)");
        active_ = true;
    }
    ~CollisionBackgroundsGuard()
    {
        if (active_) {
            int zero = 0;
            cudaMemcpyToSymbol(coll_n_backgrounds_d, &zero, sizeof(int));
            cudaGetLastError();
        }
    }

private:
    LaunchDeviceBuffer<double> nT_d_;
    bool active_ = false;
};

// Reads one (start, end, npoints) triple of any shape containing exactly three
// elements, respecting NumPy strides (including reversed or reshaped views).
static void read_range_triple(py::array_t<double> const& range, double stored[3], const char* name)
{
    if (range.request().size != 3) {
        throw std::invalid_argument(std::string(name) + " must contain exactly three (start, end, npoints) values");
    }
    auto contig = py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(range);
    if (!contig) {
        throw std::invalid_argument(std::string(name) + " must be convertible to float64");
    }
    const auto* bytes = static_cast<const unsigned char*>(contig.request().ptr);
    for (int i = 0; i < 3; ++i) {
        double val;
        std::memcpy(&val, bytes + static_cast<size_t>(i) * sizeof(double), sizeof(double));
        if (!std::isfinite(val)) {
            throw std::invalid_argument(std::string(name) + " must be finite");
        }
        stored[i] = val;
    }
}

// Reads one (start, end, npoints) grid range, checks that it is finite and
// describes whole interpolation cells, and returns the number of cells.
static int read_grid_range(py::array_t<double> const& range, double stored[3], const char* name)
{
    read_range_triple(range, stored, name);
    if (!(stored[1] > stored[0])) {
        throw std::invalid_argument(std::string(name) + " must end after it starts");
    }
    const double npoints = stored[2];
    if (!(npoints >= 4.0) || std::floor(npoints) != npoints || npoints > 1e9
        || (static_cast<int>(npoints) - 1) % 3 != 0) {
        throw std::invalid_argument(std::string(name) + " must hold 3*n + 1 points with n >= 1");
    }
    return (static_cast<int>(npoints) - 1) / 3;
}

static size_t checked_mul_size(size_t a, size_t b)
{
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) {
        throw std::invalid_argument("the interpolant grid is too large for 32-bit indexing");
    }
    return a * b;
}

// Validate the crossing planes and upload them to constant memory when
// launching. Runs for empty batches too (with upload_device == false): a bad
// config must fail before any early return without mutating constant memory.
static void validate_and_upload_poincare_config(
    const vector<double>& phases, const vector<double>& n_zetas,
    const vector<double>& m_thetas, const vector<double>& omegas,
    const vector<double>& vpars, int max_hits, double s_min, double s_max,
    bool phases_stop, bool vpars_stop, int nparticles, bool upload_device = true)
{
    const size_t n_phases = phases.size();
    if (n_zetas.size() != n_phases || m_thetas.size() != n_phases
        || omegas.size() != n_phases) {
        throw std::invalid_argument(
            "phases, n_zetas, m_thetas and omegas must have matching lengths");
    }
    if (n_phases > static_cast<size_t>(POINCARE_MAX_PHASES)) {
        throw std::invalid_argument("at most " + std::to_string(POINCARE_MAX_PHASES)
            + " phase planes are supported");
    }
    if (vpars.size() > static_cast<size_t>(POINCARE_MAX_VPARS)) {
        throw std::invalid_argument("at most " + std::to_string(POINCARE_MAX_VPARS)
            + " vpar planes are supported");
    }
    auto require_finite = [](const vector<double>& values, const char* name) {
        for (double v : values) {
            if (!std::isfinite(v)) {
                throw std::invalid_argument(std::string(name) + " must hold finite values");
            }
        }
    };
    require_finite(phases, "phases");
    require_finite(n_zetas, "n_zetas");
    require_finite(m_thetas, "m_thetas");
    require_finite(omegas, "omegas");
    require_finite(vpars, "vpars");
    if (!std::isfinite(s_min) || !std::isfinite(s_max)) {
        throw std::invalid_argument("s_min and s_max must be finite");
    }
    if (s_max > 1.0) {
        throw std::invalid_argument("s_max must not exceed 1.0");
    }
    if (max_hits < 0) {
        throw std::invalid_argument("max_hits must be non-negative");
    }
    // s_max <= 0 defaults to the interpolant domain boundary 1.0 so particles
    // never silently extrapolate outside s = 1.
    const double effective_s_max = (s_max > 0.0) ? s_max : 1.0;
    if (s_min > 0.0 && s_min >= effective_s_max) {
        throw std::invalid_argument(
            "s_min must be smaller than s_max when both bounds are enabled");
    }
    if (nparticles < 0) {
        throw std::invalid_argument("nparticles must be non-negative");
    }
    checked_mul_size(checked_mul_size(static_cast<size_t>(nparticles),
        static_cast<size_t>(max_hits)), static_cast<size_t>(POINCARE_HIT_COLS));
    if (!upload_device) {
        return;
    }

    PoincareConfig cfg{};
    constexpr double two_pi = 2.0 * M_PI;
    cfg.n_phases = static_cast<int>(n_phases);
    for (size_t i = 0; i < n_phases; ++i) {
        double ph = std::fmod(phases[i], two_pi);
        if (ph < 0.0) ph += two_pi;
        if (ph >= two_pi) ph = 0.0;
        cfg.phases[i] = ph;
        cfg.n_zetas[i] = n_zetas[i];
        cfg.m_thetas[i] = m_thetas[i];
        cfg.omegas[i] = omegas[i];
    }
    cfg.n_vpars = static_cast<int>(vpars.size());
    for (size_t i = 0; i < vpars.size(); ++i) {
        cfg.vpars[i] = vpars[i];
    }
    cfg.s_min = s_min;
    cfg.s_max = effective_s_max;
    cfg.max_hits = max_hits;
    cfg.phases_stop = phases_stop;
    cfg.vpars_stop = vpars_stop;
    cuda_throw(cudaMemcpyToSymbol(poincare_cfg_d, &cfg, sizeof(PoincareConfig)),
        "cudaMemcpyToSymbol(poincare_cfg_d)");
}

// Requires a C-contiguous buffer of at least `count` elements.
template <typename A>
static void require_buffer(A const& array, size_t count, const char* name, const char* what)
{
    py::buffer_info info = array.request();
    if (info.size < 0 || static_cast<size_t>(info.size) < count) {
        throw std::invalid_argument(std::string(name) + what);
    }
    ssize_t c_stride = static_cast<ssize_t>(info.itemsize);
    for (ssize_t dim = info.ndim - 1; dim >= 0; --dim) {
        if (info.shape[dim] > 1 && info.strides[dim] != c_stride) {
            throw std::invalid_argument(std::string(name) + " must be C-contiguous");
        }
        c_stride *= info.shape[dim];
    }
}

// Validate the per-particle buffers every launch reads before any host read
// or CUDA allocation. The bindings accept typed arrays without conversion, so
// a direct firm3dpp call can otherwise hand a short or strided buffer to the
// kernel.
template <typename T>
static void validate_particle_buffers(py::array_t<T> const& init, py::array_t<T> const& vtang,
    py::array_t<double> const& tmax, py::array_t<T> const& dt_in, py::array_t<T> const& mu_in,
    int nparticles, const char* init_name)
{
    const size_t n = static_cast<size_t>(nparticles);
    const char* per_particle = " must have at least one entry per particle";
    require_buffer(init, 3u * n, init_name, " must hold at least 3*nparticles elements");
    require_buffer(vtang, n, "vtang", per_particle);
    require_buffer(tmax, n, "tmax", per_particle);
    require_buffer(dt_in, n, "dt_in", per_particle);
    require_buffer(mu_in, n, "mu_in", per_particle);
}

// Validate the shear Alfvén wave buffers before any cudaMalloc, and return the
// number of radial samples plus the validated contiguous range values.
template <typename T>
static int validate_saw_buffers(py::array_t<double> const& saw_srange, py::array_t<int> const& saw_m,
    py::array_t<int> const& saw_n, py::array_t<T> const& saw_phihats, int saw_nharmonics, double range[3])
{
    if (saw_nharmonics < 0 || saw_nharmonics > std::numeric_limits<int>::max() - 3) {
        throw std::invalid_argument("saw_nharmonics must be in [0, INT_MAX - 3]");
    }
    read_range_triple(saw_srange, range, "saw_srange");
    int ns = 0;
    if (saw_nharmonics > 0) {
        if (!(range[1] > range[0])) {
            throw std::invalid_argument("saw_srange must end after it starts");
        }
        // a single sample is a radially constant profile with zero slope
        if (!(range[2] >= 1.0) || std::floor(range[2]) != range[2] || range[2] > 1e9) {
            throw std::invalid_argument("saw_srange must hold a whole number >= 1 of points when harmonics are present");
        }
        ns = static_cast<int>(range[2]);
    } else {
        range[0] = 0.0;
        range[1] = 0.0;
        range[2] = 0.0;
    }
    const size_t nh = static_cast<size_t>(saw_nharmonics);
    const char* per_harmonic = " must hold at least saw_nharmonics entries";
    require_buffer(saw_m, nh, "saw_m", per_harmonic);
    require_buffer(saw_n, nh, "saw_n", per_harmonic);
    if (nh > 0 && static_cast<size_t>(ns) > static_cast<size_t>(std::numeric_limits<int>::max()) / nh) {
        throw std::invalid_argument("saw_phihats dimensions exceed 32-bit kernel indexing");
    }
    require_buffer(saw_phihats, nh * static_cast<size_t>(ns), "saw_phihats",
        " must hold at least saw_nharmonics * saw_srange points");
    return ns;
}

// Device copies of the per-harmonic SAW tables, uploaded by one launch.
// params packs three contiguous arrays of length saw_nharmonics:
// [omegas, inv_omegas, phases], saving one kernel pointer argument and
// avoiding an in-loop division per harmonic.
template <typename T>
struct SawDeviceTables {
    LaunchDeviceBuffer<int> m, n;
    LaunchDeviceBuffer<T> phihats, params;
};

// Validate every SAW buffer and unpack the per-harmonic frequencies,
// reciprocals and phases into kernel precision. Frequencies must stay finite,
// non-zero and invertible after the cast to T; phases must stay finite and
// are reduced modulo 2*pi in double precision before casting to T so large
// phases keep sincos precision in float32. upload_device == false still
// validates everything, which is what an empty batch needs.
template <typename T>
static SawDeviceTables<T> prepare_saw_tables(py::array_t<double> const& saw_omega,
    std::optional<py::array_t<double>> const& saw_phases,
    py::array_t<double> const& saw_srange, py::array_t<int> const& saw_m,
    py::array_t<int> const& saw_n, py::array_t<T> const& saw_phihats,
    int saw_nharmonics, bool upload_device)
{
    double saw_srange_ext[4] = {0.0, 0.0, 0.0, 0.0};
    const int saw_ns = validate_saw_buffers(saw_srange, saw_m, saw_n, saw_phihats,
        saw_nharmonics, saw_srange_ext);
    if (saw_nharmonics > std::numeric_limits<int>::max() / 3) {
        throw std::invalid_argument("saw_nharmonics exceeds 32-bit SAW parameter indexing");
    }
    const size_t nh = static_cast<size_t>(saw_nharmonics);

    auto convert_omega = [](double w) -> std::pair<T, T> {
        if (!std::isfinite(w) || w == 0.0) {
            throw std::invalid_argument(
                "saw_omega must hold finite non-zero values");
        }
        const T wt = static_cast<T>(w);
        if (!std::isfinite(wt) || wt == T(0)) {
            throw std::invalid_argument(
                "saw_omega values must stay finite and invertible in kernel precision");
        }
        const T inv_wt = T(1) / wt;
        if (!std::isfinite(inv_wt) || inv_wt == T(0)) {
            throw std::invalid_argument(
                "saw_omega values must stay finite and invertible in kernel precision");
        }
        return {wt, inv_wt};
    };
    auto convert_phase = [](double phase) -> T {
        if (!std::isfinite(phase)) {
            throw std::invalid_argument("saw_phases must hold finite values");
        }
        const double reduced = (std::abs(phase) <= M_PI)
            ? phase
            : std::atan2(std::sin(phase), std::cos(phase));
        return static_cast<T>(reduced);
    };

    std::vector<T> host_params(3u * nh, T(0));
    {
        py::buffer_info info = saw_omega.request();
        if (info.ndim > 1) {
            throw std::invalid_argument("saw_omega must be a scalar or 1-D array");
        }
        if (info.ndim == 0) {
            if (info.size != 1) {
                throw std::invalid_argument("saw_omega scalar must hold one value");
            }
            double w = 0.0;
            std::memcpy(&w, info.ptr, sizeof(double));
            if (nh > 0) {
                const auto [wt, inv_wt] = convert_omega(w);
                std::fill_n(host_params.data(), nh, wt);
                std::fill_n(host_params.data() + nh, nh, inv_wt);
            }
        } else {
            require_buffer(saw_omega, nh, "saw_omega",
                " must hold at least saw_nharmonics entries");
            const unsigned char* bytes = static_cast<const unsigned char*>(info.ptr);
            for (size_t i = 0; i < nh; ++i) {
                double w = 0.0;
                std::memcpy(&w, bytes + i * sizeof(double), sizeof(double));
                const auto [wt, inv_wt] = convert_omega(w);
                host_params[i] = wt;
                host_params[nh + i] = inv_wt;
            }
        }
    }

    if (saw_phases.has_value()) {
        py::buffer_info info = saw_phases->request();
        if (info.ndim > 1) {
            throw std::invalid_argument("saw_phases must be a scalar or 1-D array");
        }
        if (info.ndim == 0) {
            if (info.size != 1) {
                throw std::invalid_argument("saw_phases scalar must hold one value");
            }
            double phase = 0.0;
            std::memcpy(&phase, info.ptr, sizeof(double));
            if (nh > 0) {
                const T pt = convert_phase(phase);
                std::fill_n(host_params.data() + 2u * nh, nh, pt);
            }
        } else {
            require_buffer(*saw_phases, nh, "saw_phases",
                " must hold at least saw_nharmonics entries");
            const unsigned char* bytes =
                static_cast<const unsigned char*>(info.ptr);
            for (size_t i = 0; i < nh; ++i) {
                double phase = 0.0;
                std::memcpy(&phase, bytes + i * sizeof(double), sizeof(double));
                host_params[2u * nh + i] = convert_phase(phase);
            }
        }
    }

    SawDeviceTables<T> tables;
    if (upload_device) {
        tables.m.upload(create_array(saw_m), nh, "uploading saw_m_d");
        tables.n.upload(create_array(saw_n), nh, "uploading saw_n_d");
        tables.phihats.upload(create_array(saw_phihats),
            nh * static_cast<size_t>(saw_ns), "uploading saw_phihats_d");
        tables.params.upload(host_params.data(), 3u * nh, "uploading saw_params_d");
        saw_srange_ext[3] = (saw_ns >= 2)
            ? (saw_srange_ext[1] - saw_srange_ext[0]) / (saw_srange_ext[2] - 1)
            : 0.0;
        cuda_throw(cudaMemcpyToSymbol(saw_srange_d, saw_srange_ext, 4*sizeof(double)),
            "cudaMemcpyToSymbol(saw_srange_d)");
    }
    return tables;
}

// Resolves a CUDA driver API entry point through the runtime, so the module
// does not link against libcuda directly. Returns nullptr if unavailable.
static void* driver_symbol(const char* name) noexcept
{
    void* sym = nullptr;
    cudaDriverEntryPointQueryResult status = cudaDriverEntryPointSymbolNotFound;
#if CUDART_VERSION >= 12050
    cudaError_t err = cudaGetDriverEntryPointByVersion(name, &sym, 11030, cudaEnableDefault, &status);
#else
    cudaError_t err = cudaGetDriverEntryPoint(name, &sym, cudaEnableDefault, &status);
#endif
    if (err != cudaSuccess || status != cudaDriverEntryPointSuccess || sym == nullptr) {
        cudaGetLastError();
        return nullptr;
    }
    return sym;
}

static bool query_cuda_pointer_attr(const void* ptr, unsigned int attr, void* out) noexcept
{
    using Fn = int (*)(void*, unsigned int, unsigned long long);
    static const Fn fn = reinterpret_cast<Fn>(driver_symbol("cuPointerGetAttribute"));
    return fn != nullptr && ptr != nullptr && out != nullptr
        && fn(out, attr, static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(ptr))) == 0;
}

// CU_POINTER_ATTRIBUTE_BUFFER_ID is unique per allocation for the process
// lifetime, so it tells a live table from a pointer that cudaDeviceReset
// freed and a later cudaMalloc happened to hand out again.
constexpr unsigned int kCuPointerAttributeBufferId = 7u;

// Only columns 4..9 can be 1D flux functions (G, dGds, I, dIds, iota, diotads)
// across the Boozer/SAW RHS variants. Bit col is set iff, for every radial cell
// i, the column's 4 radial nodes are finite and every angular cell (j, k) and
// angular knot (jj, kk) holds exactly the same 4 values as cell (i, 0, 0).
// The host table may be unaligned, so values are read with memcpy. Returns 0
// unless raw_elems covers the cell-major (n_cells, ncols, 64) table.
template <typename T>
static unsigned int compute_flux_1d_mask(const void* raw_data, size_t raw_elems,
    int n_x1, int n_x2, int n_x3, int ncols) noexcept
{
    if (raw_data == nullptr || n_x1 <= 0 || n_x2 <= 0 || n_x3 <= 0 || ncols <= 4) {
        return 0u;
    }
    const size_t n_ang = static_cast<size_t>(n_x2) * static_cast<size_t>(n_x3);
    const size_t cell_stride = 64u * static_cast<size_t>(ncols);
    if (n_ang > static_cast<size_t>(std::numeric_limits<int>::max()) / static_cast<size_t>(n_x1)
        || n_ang * n_x1 > static_cast<size_t>(std::numeric_limits<int>::max()) / cell_stride
        || raw_elems < n_ang * n_x1 * cell_stride) {
        return 0u;
    }
    const unsigned char* bytes = static_cast<const unsigned char*>(raw_data);
    auto load = [bytes](size_t elem) {
        T val;
        std::memcpy(&val, bytes + elem * sizeof(T), sizeof(T));
        return val;
    };
    const double max_safe = 0.25 * static_cast<double>(std::numeric_limits<T>::max());
    unsigned int mask = 0u;
    for (int col = 4; col < std::min(ncols, 10); ++col) {
        bool is_1d = true;
        for (int i = 0; i < n_x1 && is_1d; ++i) {
            const size_t cell_i00 = static_cast<size_t>(i) * n_ang * cell_stride + 64u * col;
            T refs[4];
            for (int ii = 0; ii < 4; ++ii) {
                refs[ii] = load(cell_i00 + 16u * ii);
                const double rv = static_cast<double>(refs[ii]);
                is_1d = is_1d && std::isfinite(rv) && std::fabs(rv) <= max_safe;
            }
            for (size_t jk = 0; jk < n_ang && is_1d; ++jk) {
                for (size_t q = 0; q < 64u && is_1d; ++q) {
                    is_1d = load(cell_i00 + jk * cell_stride + q) == refs[q / 16u];
                }
            }
        }
        if (is_1d) {
            mask |= (1u << col);
        }
    }
    return mask;
}

struct QuadTableLayout {
    int n_x1 = 0, n_x2 = 0, n_x3 = 0, ncols = 0;
    size_t count = 0;
    size_t total = 0;
    double x1_range[3] = {0.0, 0.0, 0.0};
    double x2_range[3] = {0.0, 0.0, 0.0};
    double x3_range[3] = {0.0, 0.0, 0.0};
    const void* ptr = nullptr;
};

template <typename T>
static QuadTableLayout parse_quad_table_layout(py::array_t<T> const& quad_pts,
    py::array_t<double> const& x1_range, py::array_t<double> const& x2_range,
    py::array_t<double> const& x3_range)
{
    py::buffer_info info = quad_pts.request();
    if (info.ndim < 1 || info.size <= 0) {
        throw std::invalid_argument("the interpolant table must be a non-empty array");
    }
    ssize_t stride = static_cast<ssize_t>(sizeof(T));
    for (ssize_t dim = info.ndim - 1; dim >= 0; --dim) {
        if (info.strides[dim] != stride) {
            throw std::invalid_argument("the interpolant table must be C-contiguous");
        }
        stride *= info.shape[dim];
    }
    QuadTableLayout layout;
    layout.n_x1 = read_grid_range(x1_range, layout.x1_range, "x1_range");
    layout.n_x2 = read_grid_range(x2_range, layout.x2_range, "x2_range");
    layout.n_x3 = read_grid_range(x3_range, layout.x3_range, "x3_range");
    const size_t expected = checked_mul_size(checked_mul_size(checked_mul_size(64u,
        static_cast<size_t>(layout.n_x1)), static_cast<size_t>(layout.n_x2)), static_cast<size_t>(layout.n_x3));

    // any C-contiguous shape holding a whole number of 64*n_cells-row columns
    const size_t total = static_cast<size_t>(info.size);
    if (total % expected != 0) {
        throw std::invalid_argument("the interpolant table must hold a whole number of (n_cells, ncols, 64) tables");
    }
    const size_t ncols = total / expected;
    if (ncols == 0 || ncols > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("the interpolant table has too many columns");
    }
    layout.ncols = static_cast<int>(ncols);
    layout.count = expected;
    layout.total = total;
    layout.ptr = info.ptr;
    // interpolate() forms 64*ncols*cell offsets in a signed 32-bit int.
    if (layout.count > static_cast<size_t>(std::numeric_limits<int>::max()) / ncols) {
        throw std::invalid_argument("the interpolant grid is too large for the kernel's 32-bit indexing: "
            "n_cells * 64 * ncols must not exceed INT_MAX");
    }
    if (layout.count > SIZE_MAX / (ncols * sizeof(T))) {
        throw std::invalid_argument("the interpolant table is too large to upload");
    }
    return layout;
}

template <typename T>
static bool raw_launch_needed(py::array_t<T> const& quad_pts, py::array_t<double> const& x1_range,
    py::array_t<double> const& x2_range, py::array_t<double> const& x3_range, int ncols, int nparticles)
{
    if (nparticles < 0) {
        throw std::invalid_argument("nparticles must be non-negative");
    }
    if (nparticles > std::numeric_limits<int>::max() / 8) {
        throw std::invalid_argument("nparticles exceeds 32-bit kernel indexing");
    }
    const QuadTableLayout layout = parse_quad_table_layout<T>(quad_pts, x1_range, x2_range, x3_range);
    if (layout.ncols != ncols) {
        throw std::invalid_argument("the device interpolant table has " + std::to_string(layout.ncols)
            + " columns, but this launch reads " + std::to_string(ncols));
    }
    return nparticles > 0;
}

template <typename T>
DeviceInterpolantTable<T>::DeviceInterpolantTable(py::array_t<T> quad_pts, py::array_t<double> x1_range,
    py::array_t<double> x2_range, py::array_t<double> x3_range)
{
    const QuadTableLayout layout = parse_quad_table_layout<T>(quad_pts, x1_range, x2_range, x3_range);
    State s;
    s.n_x1 = layout.n_x1;
    s.n_x2 = layout.n_x2;
    s.n_x3 = layout.n_x3;
    s.ncols = layout.ncols;
    s.count = layout.count;
    std::memcpy(s.x1_range, layout.x1_range, sizeof(s.x1_range));
    std::memcpy(s.x2_range, layout.x2_range, sizeof(s.x2_range));
    std::memcpy(s.x3_range, layout.x3_range, sizeof(s.x3_range));

    cuda_throw(cudaGetDevice(&s.device_id), "cudaGetDevice before uploading the interpolant table");
    const size_t nbytes = s.count * static_cast<size_t>(s.ncols) * sizeof(T);
    LaunchDeviceBuffer<T> dev_buf;
    dev_buf.allocate(s.count * static_cast<size_t>(s.ncols), "cudaMalloc for the interpolant table");
    cuda_throw(cudaMemcpy(dev_buf.get(), layout.ptr, nbytes, cudaMemcpyHostToDevice),
        "uploading the interpolant table failed");
    if (!query_cuda_pointer_attr(dev_buf.get(), kCuPointerAttributeBufferId, &s.buffer_id)) {
        throw std::runtime_error("failed to query CUDA buffer identity for the interpolant table");
    }
    s.d_quad_pts = dev_buf.release();
    s.has_buffer_id = true;
    s.flux_1d_mask = compute_flux_1d_mask<T>(layout.ptr, layout.total, s.n_x1, s.n_x2, s.n_x3, s.ncols);
    s_ = s;
}

template <typename T>
DeviceInterpolantTable<T>::DeviceInterpolantTable(DeviceInterpolantTable&& other) noexcept
    : s_(std::exchange(other.s_, State{})) {}

template <typename T>
DeviceInterpolantTable<T>& DeviceInterpolantTable<T>::operator=(DeviceInterpolantTable&& other) noexcept
{
    if (this != &other) {
        release();
        s_ = std::exchange(other.s_, State{});
    }
    return *this;
}

template <typename T>
bool DeviceInterpolantTable<T>::is_valid_on_owning_device() const noexcept
{
    if (s_.d_quad_pts == nullptr || s_.device_id < 0 || !s_.has_buffer_id) return false;
    cudaPointerAttributes attributes{};
    if (cudaPointerGetAttributes(&attributes, s_.d_quad_pts) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    unsigned long long current_id = 0;
    return attributes.type == cudaMemoryTypeDevice && attributes.device == s_.device_id
        && query_cuda_pointer_attr(s_.d_quad_pts, kCuPointerAttributeBufferId, &current_id)
        && current_id == s_.buffer_id;
}

template <typename T>
bool DeviceInterpolantTable<T>::is_valid() const
{
    if (s_.d_quad_pts == nullptr || s_.device_id < 0) return false;
    int current_device = -1;
    if (cudaGetDevice(&current_device) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    if (current_device != s_.device_id || !is_valid_on_owning_device()) return false;
    // the allocation must also belong to the context this thread launches in
    using CtxFn = int (*)(void**);
    static const CtxFn get_current = reinterpret_cast<CtxFn>(driver_symbol("cuCtxGetCurrent"));
    constexpr unsigned int kCuPointerAttributeContext = 1u;
    void* current_ctx = nullptr;
    void* ptr_ctx = nullptr;
    return get_current != nullptr && get_current(&current_ctx) == 0 && current_ctx != nullptr
        && query_cuda_pointer_attr(s_.d_quad_pts, kCuPointerAttributeContext, &ptr_ctx)
        && ptr_ctx != nullptr && current_ctx == ptr_ctx;
}

template <typename T>
void DeviceInterpolantTable<T>::release() noexcept
{
    // Under 64-bit CUDA UVA, cudaPointerGetAttributes, cuPointerGetAttribute,
    // and cudaFree operate on the owning allocation without calling
    // cudaSetDevice, preserving any active secondary CUDA context.
    if (s_.d_quad_pts != nullptr && (!is_valid_on_owning_device() || cudaFree(s_.d_quad_pts) != cudaSuccess)) {
        cudaGetLastError();
    }
    s_ = State{};
}

template <typename T>
void DeviceInterpolantTable<T>::release_checked()
{
    cudaError_t free_status = cudaSuccess;
    if (s_.d_quad_pts != nullptr) {
        if (is_valid_on_owning_device()) {
            free_status = cudaFree(s_.d_quad_pts);
        } else {
            cudaGetLastError();
        }
    }
    s_ = State{};
    if (free_status != cudaSuccess) {
        throw std::runtime_error(std::string("cudaFree for the interpolant table failed: ")
            + cudaGetErrorString(free_status));
    }
}

template <typename T>
void DeviceInterpolantTable<T>::check_compatible(py::array_t<double> x1_range, py::array_t<double> x2_range,
    py::array_t<double> x3_range, int ncols, bool check_device) const
{
    if (s_.d_quad_pts == nullptr) {
        throw std::invalid_argument("the device interpolant table is empty or has been released");
    }
    if (check_device && !is_valid()) {
        throw std::runtime_error("the device interpolant table is no longer valid on this CUDA "
            "device (the context was reset or the active device changed); "
            "release it and upload the table again");
    }
    const py::array_t<double>* ranges[3] = {&x1_range, &x2_range, &x3_range};
    const double* stored[3] = {s_.x1_range, s_.x2_range, s_.x3_range};
    const int ncells[3] = {s_.n_x1, s_.n_x2, s_.n_x3};
    const char* names[3] = {"x1_range", "x2_range", "x3_range"};
    for (int i = 0; i < 3; ++i) {
        double range[3];
        if (read_grid_range(*ranges[i], range, names[i]) != ncells[i] || range[0] != stored[i][0]
            || range[1] != stored[i][1] || range[2] != stored[i][2]) {
            throw std::invalid_argument(
                std::string("the device interpolant table was uploaded for a different ") + names[i]);
        }
    }
    if (s_.ncols != ncols) {
        throw std::invalid_argument("the device interpolant table has " + std::to_string(s_.ncols)
            + " columns, but this launch reads " + std::to_string(ncols));
    }
}

template class DeviceInterpolantTable<double>;
template class DeviceInterpolantTable<float>;

// Common prologue of every table launch: rejects a negative or oversized
// batch and a table this launch cannot read, and returns false for an empty
// batch, which needs no GPU work at all.
template <typename T>
static bool launch_needed(DeviceInterpolantTable<T> const& table, py::array_t<double> const& x1_range,
    py::array_t<double> const& x2_range, py::array_t<double> const& x3_range, int ncols, int nparticles)
{
    if (nparticles < 0) {
        throw std::invalid_argument("nparticles must be non-negative");
    }
    if (nparticles > std::numeric_limits<int>::max() / 8) {
        throw std::invalid_argument("nparticles exceeds 32-bit kernel indexing");
    }
    table.check_compatible(x1_range, x2_range, x3_range, ncols);
    return nparticles > 0;
}

// The collisional launches derive mu in the kernel, signalled by -1.
static py::array_t<double> kernel_derived_mu(int nparticles)
{
    py::array_t<double> mu_in(nparticles);
    std::fill_n(mu_in.mutable_data(), nparticles, -1.0);
    return mu_in;
}

static void upload_psi0(double psi0, double q, bool with_charge)
{
    double inv_psi0 = 1.0 / psi0;
    double inv_psi0_charge = 1.0 / (psi0*q);
    cuda_throw(cudaMemcpyToSymbol(psi0_d, &psi0, sizeof(double)), "cudaMemcpyToSymbol(psi0_d)");
    cuda_throw(cudaMemcpyToSymbol(inv_psi0_d, &inv_psi0, sizeof(double)), "cudaMemcpyToSymbol(inv_psi0_d)");
    if (with_charge) {
        cuda_throw(cudaMemcpyToSymbol(inv_psi0_charge_d, &inv_psi0_charge, sizeof(double)),
            "cudaMemcpyToSymbol(inv_psi0_charge_d)");
    }
}

// Uploads the 12 grid constants and the reciprocal grid ends that
// wrap_periodic_T uses for its trunc-based fast path (0 disables it).
static void upload_grid_ranges(const double grid_ranges[12])
{
    double inv_grid_end[3];
    for (int i = 0; i < 3; ++i) {
        const double end = grid_ranges[4*i + 1];
        inv_grid_end[i] = end > 0.0 ? 1.0 / end : 0.0;
    }
    cuda_throw(cudaMemcpyToSymbol(grid_ranges_d, grid_ranges, 12*sizeof(double)), "cudaMemcpyToSymbol(grid_ranges_d)");
    cuda_throw(cudaMemcpyToSymbol(inv_grid_end_d, inv_grid_end, 3*sizeof(double)), "cudaMemcpyToSymbol(inv_grid_end_d)");
}

// The one host launcher behind every tracing entry point. The caller has
// checked the table with launch_needed and validated the particle buffers.
// track_hits instantiates the kernel's Poincare path and allocates the
// fixed-capacity per-particle hit buffer; it is compiled out otherwise, so
// existing kernels keep their registers and shared memory. When track_hits
// is true, device outputs are copied straight into the caller-provided NumPy
// buffers to avoid double host allocation.
template<typename T, RHS id, bool coll, bool track_hits = false, bool track_wba = false, typename... Args>
static vector<T> gpu_trace_impl(DeviceInterpolantTable<T> const& table,
    py::array_t<T> loc_init, double m, double q, double vtotal, py::array_t<T> vtang, py::array_t<double> tmax, double tol, py::array_t<T> dt_in, py::array_t<T> mu_in,
    int nparticles, int max_hits, T* rows_dst, double* hits_dst, int* hit_counts_dst,
    WbaPointers wba_ptrs, Args... args){

    //  read data in from python
    T* loc_init_arr = create_array(loc_init);
    T* vtang_arr = create_array(vtang);
    const T* quadpts_d = table.data();
    const double* x1_range_arr = table.x1_range();
    const double* x2_range_arr = table.x2_range();
    const double* x3_range_arr = table.x3_range();
    T* dt_in_arr = create_array(dt_in);
    T* mu_in_arr = create_array(mu_in);
    double* tmax_arr = create_array(tmax);

    // allocate and copy to device memory
    double x1_range_ext[4];
    double x2_range_ext[4];
    double x3_range_ext[4];

    for(int i=0; i<3; ++i){
        x1_range_ext[i] = x1_range_arr[i];
        x2_range_ext[i] = x2_range_arr[i];
        x3_range_ext[i] = x3_range_arr[i];
    }
    // precompute inverse grid sizes
    x1_range_ext[3] = (x1_range_ext[2] - 1) / (x1_range_ext[1] - x1_range_ext[0]) ;
    x2_range_ext[3] = (x2_range_ext[2] - 1) /(x2_range_ext[1] - x2_range_ext[0]) ;
    x3_range_ext[3] = (x3_range_ext[2] - 1)/ (x3_range_ext[1] - x3_range_ext[0]) ;

    int n_x1 = (x1_range_ext[2]-1)/3;
    int n_x2 = (x2_range_ext[2]-1)/3;
    int n_x3 = (x3_range_ext[2]-1)/3;
    int n_x23 = 64*n_x1*n_x2*n_x3;

    // combine ranges into one array
    double grid_ranges[12];
    for(int i=0; i<4; ++i){
        grid_ranges[i] = x1_range_ext[i];
        grid_ranges[4 + i] = x2_range_ext[i];
        grid_ranges[8 + i] = x3_range_ext[i];
    }

    upload_grid_ranges(grid_ranges);
    cuda_throw(cudaMemcpyToSymbol(mass_d, &m, sizeof(double)), "cudaMemcpyToSymbol(mass_d)");
    // production launches always rescale the v_par tolerance, whatever a
    // test helper left in constant memory
    const bool rescale_abstol = true;
    cuda_throw(cudaMemcpyToSymbol(rescale_abstol_var_d, &rescale_abstol, sizeof(bool)), "cudaMemcpyToSymbol(rescale_abstol_var_d)");
    cuda_throw(cudaMemcpyToSymbol(charge_d, &q, sizeof(double)), "cudaMemcpyToSymbol(charge_d)");
    cuda_throw(cudaMemcpyToSymbol(atol_d, &tol, sizeof(double)), "cudaMemcpyToSymbol(atol_d)");
    cuda_throw(cudaMemcpyToSymbol(rtol_d, &tol, sizeof(double)), "cudaMemcpyToSymbol(rtol_d)");
    cuda_throw(cudaMemcpyToSymbol(v_total_d, &vtotal, sizeof(double)), "cudaMemcpyToSymbol(v_total_d)");
    cuda_throw(cudaMemcpyToSymbol(n_x2_d, &n_x2, sizeof(int)), "cudaMemcpyToSymbol(n_x2_d)");
    cuda_throw(cudaMemcpyToSymbol(n_x3_d, &n_x3, sizeof(int)), "cudaMemcpyToSymbol(n_x3_d)");
    cuda_throw(cudaMemcpyToSymbol(n_x23_d, &n_x23, sizeof(int)), "cudaMemcpyToSymbol(n_x23_d)");
    cuda_throw(cudaMemcpyToSymbol(nparticles_d, &nparticles, sizeof(int)), "cudaMemcpyToSymbol(nparticles_d)");
    const unsigned int flux_1d_mask = table.flux_1d_mask();
    cuda_throw(cudaMemcpyToSymbol(flux_1d_mask_d, &flux_1d_mask, sizeof(unsigned int)),
        "cudaMemcpyToSymbol(flux_1d_mask_d)");

    // load initial conditions, on the heap: a batch can be millions of particles
    const size_t npart_sz = static_cast<size_t>(nparticles);
    vector<T> init_pos(4u * npart_sz);
    const auto* loc_bytes = reinterpret_cast<const unsigned char*>(loc_init_arr);
    const auto* vtang_bytes = reinterpret_cast<const unsigned char*>(vtang_arr);
    for(size_t i=0; i<npart_sz; ++i){
        std::memcpy(&init_pos[4u*i], loc_bytes + 3u * i * sizeof(T), 3u * sizeof(T));
        std::memcpy(&init_pos[4u*i + 3u], vtang_bytes + i * sizeof(T), sizeof(T));
    }

    LaunchDeviceBuffer<T> init_pos_d, dt_d, mu_d, t_d, dtmax_d, v_init_d, out_d, derivs_d;
    LaunchDeviceBuffer<double> tmax_d;
    init_pos_d.upload(init_pos.data(), 4u * npart_sz, "uploading init_pos_d");
    dt_d.upload(dt_in_arr, npart_sz, "uploading dt_d");
    mu_d.upload(mu_in_arr, npart_sz, "uploading mu_d");
    tmax_d.upload(tmax_arr, npart_sz, "uploading tmax_d");
    t_d.allocate(npart_sz, "cudaMalloc(t_d)");
    cuda_throw(cudaMemset(t_d.get(), 0, npart_sz * sizeof(T)), "cudaMemset(t_d)");
    dtmax_d.allocate(npart_sz, "cudaMalloc(dtmax_d)");
    if constexpr (coll) {
        v_init_d.allocate(npart_sz, "cudaMalloc(v_init_d)");
    }

    // a collisional launch appends the total speed, which the kick changes
    constexpr size_t ncols = coll ? 8u : 7u;
    out_d.allocate(ncols * npart_sz, "cudaMalloc(out_d)");

    // The hit buffer is zeroed on the device; it is only allocated for a
    // non-empty batch and a positive capacity, so cudaMalloc(0) never runs.
    LaunchDeviceBuffer<double> hits_d;
    LaunchDeviceBuffer<int> hit_counts_d;
    if constexpr (track_hits) {
        if (npart_sz > 0 && max_hits > 0) {
            const size_t hits_count = checked_mul_size(checked_mul_size(
                npart_sz, static_cast<size_t>(max_hits)),
                static_cast<size_t>(POINCARE_HIT_COLS));
            hits_d.allocate(hits_count, "cudaMalloc(hits_d)");
            cuda_throw(cudaMemset(hits_d.get(), 0, hits_count * sizeof(double)), "cudaMemset(hits_d)");
        }
        hit_counts_d.allocate(npart_sz, "cudaMalloc(hit_counts_d)");
    }

    // launch params
    int nthreads = THREADS_PER_BLOCK;
    int setup_nblks = nparticles / PARTICLES_PER_BLOCK + 1;
    // each warp of a tracing CTA owns PARTICLES_PER_BLOCK particles
    constexpr int trace_threads = TRACE_WARPS_PER_BLOCK * THREADS_PER_BLOCK;
    constexpr int trace_particles_per_block = TRACE_WARPS_PER_BLOCK * PARTICLES_PER_BLOCK;

    // the 1D flux shortcut runs when every flux column the RHS requires is 1D
    constexpr unsigned int req_1d_mask = rhs_required_1d_mask<id>();
    auto trace_kernel = particle_trace_kernel<T, id, coll, req_1d_mask != 0u, track_hits, track_wba, Args...>;
    if ((flux_1d_mask & req_1d_mask) != req_1d_mask) {
        trace_kernel = particle_trace_kernel<T, id, coll, false, track_hits, track_wba, Args...>;
    }

    // compute maximum number of blocks for a single wave for persistent
    // threads, querying the instantiation that is launched (SAW Args included)
    int dev = 0, numSMs = 0, blocks_per_sm = 0;
    cuda_throw(cudaGetDevice(&dev), "cudaGetDevice");
    cuda_throw(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev),
        "cudaDeviceGetAttribute(MultiProcessorCount)");
    cuda_throw(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm,
        trace_kernel, trace_threads, 0), "cudaOccupancyMaxActiveBlocksPerMultiprocessor");
    if (numSMs <= 0 || blocks_per_sm <= 0) {
        throw std::runtime_error("failed to determine GPU launch grid dimensions");
    }
    if (blocks_per_sm > std::numeric_limits<int>::max() / (numSMs * trace_particles_per_block)) {
        throw std::runtime_error("GPU launch grid dimensions overflow 32-bit int");
    }
    int nblks = blocks_per_sm * numSMs;

    // The DP5 stage derivatives live in WarpShared unless TRACE_SHARED_DERIVS
    // is off; setup_kernel only builds stage 0, which never reads them.
    if constexpr (!TRACE_SHARED_DERIVS) {
    const size_t derivs_count = checked_mul_size(checked_mul_size(
            static_cast<size_t>(7 * map_rhs_to_n_deriv_outputs<id, coll>()),
            static_cast<size_t>(nblks) * TRACE_WARPS_PER_BLOCK), static_cast<size_t>(PARTICLES_PER_BLOCK));
    if (derivs_count > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("nparticles exceeds 32-bit kernel derivative buffer indexing");
        }
        derivs_d.allocate(derivs_count, "cudaMalloc(derivs_d)");
    }

    setup_kernel<T, id, coll><<<setup_nblks, nthreads>>>(init_pos_d.get(), quadpts_d, mu_d.get(), dt_d.get(), dtmax_d.get(),
                                            t_d.get(), v_init_d.get(), derivs_d.get(), nparticles, args...);
    cuda_throw(cudaPeekAtLastError(), "setup_kernel launch");

    // initialize global counter
    int n_total_threads = nblks*trace_particles_per_block;
    cuda_throw(cudaMemcpyToSymbol(next_particle_d, &n_total_threads, sizeof(int)), "cudaMemcpyToSymbol(next_particle_d)");
    trace_kernel<<<nblks, trace_threads>>>(out_d.get(), init_pos_d.get(), quadpts_d, derivs_d.get(),
        mu_d.get(), tmax_d.get(), t_d.get(), dt_d.get(), dtmax_d.get(), v_init_d.get(),
        hits_d.get(), hit_counts_d.get(), wba_ptrs, args...);
    cuda_throw(cudaPeekAtLastError(), "particle_trace_kernel launch");

    vector<T> rows_vec;
    if constexpr (track_hits) {
        if (npart_sz > 0) {
            cuda_throw(cudaMemcpy(rows_dst, out_d.get(), ncols * npart_sz * sizeof(T), cudaMemcpyDeviceToHost),
                "cudaMemcpy(out_d)");
            if (max_hits > 0) {
                const size_t hits_count = checked_mul_size(checked_mul_size(
                    npart_sz, static_cast<size_t>(max_hits)),
                    static_cast<size_t>(POINCARE_HIT_COLS));
                cuda_throw(cudaMemcpy(hits_dst, hits_d.get(), hits_count * sizeof(double), cudaMemcpyDeviceToHost),
                    "cudaMemcpy(hits_d)");
            }
            cuda_throw(cudaMemcpy(hit_counts_dst, hit_counts_d.get(), npart_sz * sizeof(int), cudaMemcpyDeviceToHost),
                "cudaMemcpy(hit_counts_d)");
        }
    } else {
        rows_vec.resize(ncols * npart_sz);
        if (!rows_vec.empty()) {
            cuda_throw(cudaMemcpy(rows_vec.data(), out_d.get(), ncols * npart_sz * sizeof(T), cudaMemcpyDeviceToHost),
                "cudaMemcpy(out_d)");
        }
    }
    return rows_vec;
}

template<typename T, RHS id, bool coll, typename... Args>
static vector<T> gpu_tracing(DeviceInterpolantTable<T> const& table,
    py::array_t<T> loc_init, double m, double q, double vtotal, py::array_t<T> vtang, py::array_t<double> tmax, double tol, py::array_t<T> dt_in, py::array_t<T> mu_in,
    int nparticles, Args... args){
    return gpu_trace_impl<T, id, coll, false>(table, loc_init, m, q, vtotal,
        vtang, tmax, tol, dt_in, mu_in, nparticles, 0, nullptr, nullptr, nullptr,
        WbaPointers{}, args...);
}

// Each legacy entry point below uploads its quad_pts into a DeviceInterpolantTable
// for the length of the call, which validates the layout exactly as a
// persistent table does, and then runs the table entry point.
template<typename T>
vector<T> cartesian_gpu_tracing_with_table(DeviceInterpolantTable<T> const& table, py::array_t<double> rrange,
        py::array_t<double> phirange, py::array_t<double> zrange, py::array_t<T> xyz_init, double m, double q, double vtotal, py::array_t<T> vtang,
        py::array_t<double> tmax, double tol, py::array_t<T> dt_in, py::array_t<T> mu_in, int nparticles){
    if (!launch_needed(table, rrange, phirange, zrange, map_rhs_to_n_interpolants<RHS::GC_CartesianVacuum, false>(), nparticles)) {
        return {};
    }
    validate_particle_buffers(xyz_init, vtang, tmax, dt_in, mu_in, nparticles, "xyz_init");
    return gpu_tracing<T, RHS::GC_CartesianVacuum, false>(table, xyz_init, m, q, vtotal, vtang, tmax, tol, dt_in, mu_in, nparticles);
}

template<typename T>
vector<T> cartesian_gpu_tracing(py::array_t<T> quad_pts, py::array_t<double> rrange,
        py::array_t<double> phirange, py::array_t<double> zrange, py::array_t<T> xyz_init, double m, double q, double vtotal, py::array_t<T> vtang,
        py::array_t<double> tmax, double tol, py::array_t<T> dt_in, py::array_t<T> mu_in, int nparticles){
    return cartesian_gpu_tracing_with_table<T>(DeviceInterpolantTable<T>(quad_pts, rrange, phirange, zrange),
        rrange, phirange, zrange, xyz_init, m, q, vtotal, vtang, tmax, tol, dt_in, mu_in, nparticles);
}

template vector<double> cartesian_gpu_tracing_with_table<double>(DeviceInterpolantTable<double> const& table, py::array_t<double> rrange,
        py::array_t<double> phirange, py::array_t<double> zrange, py::array_t<double> xyz_init, double m, double q, double vtotal, py::array_t<double> vtang,
        py::array_t<double> tmax, double tol, py::array_t<double> dt_in, py::array_t<double> mu_in, int nparticles);
template vector<float> cartesian_gpu_tracing_with_table<float>(DeviceInterpolantTable<float> const& table, py::array_t<double> rrange,
        py::array_t<double> phirange, py::array_t<double> zrange, py::array_t<float> xyz_init, double m, double q, double vtotal, py::array_t<float> vtang,
        py::array_t<double> tmax, double tol, py::array_t<float> dt_in, py::array_t<float> mu_in, int nparticles);

template vector<double> cartesian_gpu_tracing<double>(py::array_t<double> quad_pts, py::array_t<double> rrange,
        py::array_t<double> phirange, py::array_t<double> zrange, py::array_t<double> xyz_init, double m, double q, double vtotal, py::array_t<double> vtang,
        py::array_t<double> tmax, double tol, py::array_t<double> dt_in, py::array_t<double> mu_in, int nparticles);

template vector<float> cartesian_gpu_tracing<float>(py::array_t<float> quad_pts, py::array_t<double> rrange,
        py::array_t<double> phirange, py::array_t<double> zrange, py::array_t<float> xyz_init, double m, double q, double vtotal, py::array_t<float> vtang,
        py::array_t<double> tmax, double tol, py::array_t<float> dt_in, py::array_t<float> mu_in, int nparticles);

template<typename T>
vector<T> boozer_gpu_tracing_with_table(DeviceInterpolantTable<T> const& table, py::array_t<double> srange,
        py::array_t<double> trange, py::array_t<double> zrange, py::array_t<T> stz_init, double m, double q, double vtotal, py::array_t<T> vtang,
        py::array_t<double> tmax, double tol, py::array_t<T> dt_in, py::array_t<T> mu_in, double psi0, int nparticles, bool vacuum){
    if (!launch_needed(table, srange, trange, zrange, vacuum ? map_rhs_to_n_interpolants<RHS::GC_BoozerVacuum, false>()
                                                             : map_rhs_to_n_interpolants<RHS::GC_Boozer, false>(), nparticles)) {
        return {};
    }
    validate_particle_buffers(stz_init, vtang, tmax, dt_in, mu_in, nparticles, "stz_init");
    upload_psi0(psi0, q, true);
    if (vacuum) {
        return gpu_tracing<T, RHS::GC_BoozerVacuum, false>(table, stz_init, m, q, vtotal, vtang, tmax, tol, dt_in, mu_in, nparticles);
    }
    return gpu_tracing<T, RHS::GC_Boozer, false>(table, stz_init, m, q, vtotal, vtang, tmax, tol, dt_in, mu_in, nparticles);
}

template<typename T>
vector<T> boozer_gpu_tracing(py::array_t<T> quad_pts, py::array_t<double> srange,
        py::array_t<double> trange, py::array_t<double> zrange, py::array_t<T> stz_init, double m, double q, double vtotal, py::array_t<T> vtang,
        py::array_t<double> tmax, double tol, py::array_t<T> dt_in, py::array_t<T> mu_in, double psi0, int nparticles, bool vacuum){
    return boozer_gpu_tracing_with_table<T>(DeviceInterpolantTable<T>(quad_pts, srange, trange, zrange),
        srange, trange, zrange, stz_init, m, q, vtotal, vtang, tmax, tol, dt_in, mu_in, psi0, nparticles, vacuum);
}

template vector<double> boozer_gpu_tracing_with_table<double>(DeviceInterpolantTable<double> const& table, py::array_t<double> srange,
        py::array_t<double> trange, py::array_t<double> zrange, py::array_t<double> stz_init, double m, double q, double vtotal, py::array_t<double> vtang,
        py::array_t<double> tmax, double tol, py::array_t<double> dt_in, py::array_t<double> mu_in, double psi0, int nparticles, bool vacuum);
template vector<float> boozer_gpu_tracing_with_table<float>(DeviceInterpolantTable<float> const& table, py::array_t<double> srange,
        py::array_t<double> trange, py::array_t<double> zrange, py::array_t<float> stz_init, double m, double q, double vtotal, py::array_t<float> vtang,
        py::array_t<double> tmax, double tol, py::array_t<float> dt_in, py::array_t<float> mu_in, double psi0, int nparticles, bool vacuum);

template vector<double> boozer_gpu_tracing<double>(py::array_t<double> quad_pts, py::array_t<double> srange,
        py::array_t<double> trange, py::array_t<double> zrange, py::array_t<double> stz_init, double m, double q, double vtotal, py::array_t<double> vtang,
        py::array_t<double> tmax, double tol, py::array_t<double> dt_in, py::array_t<double> mu_in, double psi0, int nparticles, bool vacuum);

template vector<float> boozer_gpu_tracing<float>(py::array_t<float> quad_pts, py::array_t<double> srange,
        py::array_t<double> trange, py::array_t<double> zrange, py::array_t<float> stz_init, double m, double q, double vtotal, py::array_t<float> vtang,
        py::array_t<double> tmax, double tol, py::array_t<float> dt_in, py::array_t<float> mu_in, double psi0, int nparticles, bool vacuum);

// Collisional Cartesian tracing. Identical to cartesian_gpu_tracing apart
// from uploading the background profiles and a seed, and reading the
// 8-column quad-point layout whose last column is the flux label the
// profiles are parametrized by. mu is always the kernel's to derive, since
// collisions change it and a run cannot be continued from an earlier one.
vector<double> cartesian_collision_gpu_tracing_with_table(DeviceInterpolantTable<double> const& table,
        py::array_t<double> rrange, py::array_t<double> phirange, py::array_t<double> zrange,
        py::array_t<double> xyz_init, double m, double q, double vtotal, py::array_t<double> vtang,
        py::array_t<double> tmax, double tol, py::array_t<double> dt_in, int nparticles,
        const vector<ThermalBackground>& backgrounds, unsigned long long rng_seed){
    if (!launch_needed(table, rrange, phirange, zrange, map_rhs_to_n_interpolants<RHS::GC_CartesianVacuum, true>(), nparticles)) {
        return {};
    }
    py::array_t<double> mu_in = kernel_derived_mu(nparticles);
    validate_particle_buffers(xyz_init, vtang, tmax, dt_in, mu_in, nparticles, "xyz_init");
    CollisionBackgroundsGuard bg_guard(backgrounds, rng_seed);
    return gpu_tracing<double, RHS::GC_CartesianVacuum, true>(
        table, xyz_init, m, q, vtotal, vtang, tmax, tol, dt_in, mu_in, nparticles);
}

vector<double> cartesian_collision_gpu_tracing(py::array_t<double> quad_pts, py::array_t<double> rrange,
        py::array_t<double> phirange, py::array_t<double> zrange, py::array_t<double> xyz_init, double m, double q, double vtotal, py::array_t<double> vtang,
        py::array_t<double> tmax, double tol, py::array_t<double> dt_in, int nparticles,
        const vector<ThermalBackground>& backgrounds, unsigned long long rng_seed){
    return cartesian_collision_gpu_tracing_with_table(DeviceInterpolantTable<double>(quad_pts, rrange, phirange, zrange),
        rrange, phirange, zrange, xyz_init, m, q, vtotal, vtang, tmax, tol, dt_in, nparticles, backgrounds, rng_seed);
}

// Collisional Boozer tracing. Identical to boozer_gpu_tracing apart from
// uploading the background profiles and a seed; the kick itself lives in the
// shared step logic. Initial conditions arrive in the pseudo-Cartesian
// coordinates the kernel integrates in, as they do for boozer_gpu_tracing.
vector<double> boozer_collision_gpu_tracing_with_table(DeviceInterpolantTable<double> const& table,
        py::array_t<double> srange, py::array_t<double> trange, py::array_t<double> zrange,
        py::array_t<double> stz_init, double m, double q, double vtotal, py::array_t<double> vtang,
        py::array_t<double> tmax, double tol, py::array_t<double> dt_in, double psi0, int nparticles,
        const vector<ThermalBackground>& backgrounds, bool vacuum, unsigned long long rng_seed){
    if (!launch_needed(table, srange, trange, zrange, vacuum ? map_rhs_to_n_interpolants<RHS::GC_BoozerVacuum, true>()
                                                             : map_rhs_to_n_interpolants<RHS::GC_Boozer, true>(), nparticles)) {
        return {};
    }
    py::array_t<double> mu_in = kernel_derived_mu(nparticles);
    validate_particle_buffers(stz_init, vtang, tmax, dt_in, mu_in, nparticles, "stz_init");
    upload_psi0(psi0, q, true);
    CollisionBackgroundsGuard bg_guard(backgrounds, rng_seed);
    if (vacuum) {
        return gpu_tracing<double, RHS::GC_BoozerVacuum, true>(
            table, stz_init, m, q, vtotal, vtang, tmax, tol, dt_in, mu_in, nparticles);
    }
    return gpu_tracing<double, RHS::GC_Boozer, true>(
        table, stz_init, m, q, vtotal, vtang, tmax, tol, dt_in, mu_in, nparticles);
}

vector<double> boozer_collision_gpu_tracing(py::array_t<double> quad_pts, py::array_t<double> srange,
        py::array_t<double> trange, py::array_t<double> zrange, py::array_t<double> stz_init, double m, double q, double vtotal, py::array_t<double> vtang,
        py::array_t<double> tmax, double tol, py::array_t<double> dt_in, double psi0, int nparticles,
        const vector<ThermalBackground>& backgrounds, bool vacuum, unsigned long long rng_seed){
    return boozer_collision_gpu_tracing_with_table(DeviceInterpolantTable<double>(quad_pts, srange, trange, zrange),
        srange, trange, zrange, stz_init, m, q, vtotal, vtang, tmax, tol, dt_in, psi0, nparticles, backgrounds, vacuum, rng_seed);
}

// The shear Alfvén wave launches, vacuum (GC_BoozerVacuumSAW) or not
// (GC_BoozerNoKSAW), with the collision kick optionally enabled.
template<typename T, RHS id, bool coll = false>
static vector<T> saw_gpu_tracing(DeviceInterpolantTable<T> const& table, py::array_t<double> srange, py::array_t<double> trange, py::array_t<double> zrange,
        py::array_t<double> saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<T> saw_phihats, int saw_nharmonics,
        py::array_t<T> stz_init, double m, double q, double vtotal, py::array_t<T> vtang, py::array_t<double> tmax, double tol, py::array_t<T> dt_in, py::array_t<T> mu_in, double psi0, int nparticles,
        std::optional<py::array_t<double>> saw_phases = std::nullopt,
        const vector<ThermalBackground>* backgrounds = nullptr, unsigned long long rng_seed = 0){
    const bool launch = launch_needed(table, srange, trange, zrange, map_rhs_to_n_interpolants<id, coll>(), nparticles);
    SawDeviceTables<T> saw = prepare_saw_tables<T>(saw_omega, saw_phases, saw_srange,
        saw_m, saw_n, saw_phihats, saw_nharmonics, launch);
    if constexpr (coll) {
        if (backgrounds == nullptr) {
            throw std::invalid_argument("collisional SAW tracing requires collision backgrounds");
        }
        CollisionBackgroundsGuard bg_guard(*backgrounds, rng_seed, launch);
        validate_particle_buffers(stz_init, vtang, tmax, dt_in, mu_in, nparticles, "stz_init");
        if (!launch) {
            return {};
        }
        upload_psi0(psi0, q, true);
        return gpu_tracing<T, id, true>(table, stz_init, m, q, vtotal, vtang, tmax, tol, dt_in, mu_in, nparticles,
            saw.params.get(), saw.m.get(), saw.n.get(), saw.phihats.get(), saw_nharmonics);
    } else {
        validate_particle_buffers(stz_init, vtang, tmax, dt_in, mu_in, nparticles, "stz_init");
        if (!launch) {
            return {};
        }
        upload_psi0(psi0, q, false);
        return gpu_tracing<T, id, false>(table, stz_init, m, q, vtotal, vtang, tmax, tol, dt_in, mu_in, nparticles,
            saw.params.get(), saw.m.get(), saw.n.get(), saw.phihats.get(), saw_nharmonics);
    }
}

template<typename T>
vector<T> boozer_saw_gpu_tracing_with_table(DeviceInterpolantTable<T> const& table, py::array_t<double> srange, py::array_t<double> trange, py::array_t<double> zrange,
        py::array_t<double> saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<T> saw_phihats, int saw_nharmonics,
        py::array_t<T> stz_init, double m, double q, double vtotal, py::array_t<T> vtang, py::array_t<double> tmax, double tol, py::array_t<T> dt_in, py::array_t<T> mu_in, double psi0, int nparticles, std::optional<py::array_t<double>> saw_phases){
    return saw_gpu_tracing<T, RHS::GC_BoozerVacuumSAW>(table, srange, trange, zrange, saw_omega,
        saw_srange, saw_m, saw_n, saw_phihats, saw_nharmonics, stz_init, m, q, vtotal, vtang,
        tmax, tol, dt_in, mu_in, psi0, nparticles, saw_phases);
}

template<typename T>
vector<T> boozer_saw_gpu_tracing(py::array_t<T> quad_pts, py::array_t<double> srange, py::array_t<double> trange, py::array_t<double> zrange,
        py::array_t<double> saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<T> saw_phihats, int saw_nharmonics,
        py::array_t<T> stz_init, double m, double q, double vtotal, py::array_t<T> vtang, py::array_t<double> tmax, double tol, py::array_t<T> dt_in, py::array_t<T> mu_in, double psi0, int nparticles, std::optional<py::array_t<double>> saw_phases){
    prepare_saw_tables<T>(saw_omega, saw_phases, saw_srange, saw_m, saw_n, saw_phihats, saw_nharmonics, false);
    if (!raw_launch_needed<T>(quad_pts, srange, trange, zrange,
            map_rhs_to_n_interpolants<RHS::GC_BoozerVacuumSAW, false>(), nparticles)) {
        validate_particle_buffers(stz_init, vtang, tmax, dt_in, mu_in, nparticles, "stz_init");
        return {};
    }
    validate_particle_buffers(stz_init, vtang, tmax, dt_in, mu_in, nparticles, "stz_init");
    return saw_gpu_tracing<T, RHS::GC_BoozerVacuumSAW>(DeviceInterpolantTable<T>(quad_pts, srange, trange, zrange),
        srange, trange, zrange, saw_omega, saw_srange, saw_m, saw_n, saw_phihats, saw_nharmonics, stz_init, m, q, vtotal, vtang,
        tmax, tol, dt_in, mu_in, psi0, nparticles, saw_phases);
}

template vector<double> boozer_saw_gpu_tracing_with_table<double>(DeviceInterpolantTable<double> const& table, py::array_t<double> srange, py::array_t<double> trange, py::array_t<double> zrange,
        py::array_t<double> saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<double> saw_phihats, int saw_nharmonics,
        py::array_t<double> stz_init, double m, double q, double vtotal, py::array_t<double> vtang, py::array_t<double> tmax, double tol, py::array_t<double> dt_in, py::array_t<double> mu_in, double psi0, int nparticles, std::optional<py::array_t<double>> saw_phases);
template vector<float> boozer_saw_gpu_tracing_with_table<float>(DeviceInterpolantTable<float> const& table, py::array_t<double> srange, py::array_t<double> trange, py::array_t<double> zrange,
        py::array_t<double> saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<float> saw_phihats, int saw_nharmonics,
        py::array_t<float> stz_init, double m, double q, double vtotal, py::array_t<float> vtang, py::array_t<double> tmax, double tol, py::array_t<float> dt_in, py::array_t<float> mu_in, double psi0, int nparticles, std::optional<py::array_t<double>> saw_phases);

template vector<double> boozer_saw_gpu_tracing<double>(py::array_t<double> quad_pts, py::array_t<double> srange, py::array_t<double> trange, py::array_t<double> zrange,
        py::array_t<double> saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<double> saw_phihats, int saw_nharmonics,
        py::array_t<double> stz_init, double m, double q, double vtotal, py::array_t<double> vtang, py::array_t<double> tmax, double tol, py::array_t<double> dt_in, py::array_t<double> mu_in, double psi0, int nparticles, std::optional<py::array_t<double>> saw_phases);

template vector<float> boozer_saw_gpu_tracing<float>(py::array_t<float> quad_pts, py::array_t<double> srange, py::array_t<double> trange, py::array_t<double> zrange,
        py::array_t<double> saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<float> saw_phihats, int saw_nharmonics,
        py::array_t<float> stz_init, double m, double q, double vtotal, py::array_t<float> vtang, py::array_t<double> tmax, double tol, py::array_t<float> dt_in, py::array_t<float> mu_in, double psi0, int nparticles, std::optional<py::array_t<double>> saw_phases);

template<typename T>
vector<T> boozer_saw_nok_gpu_tracing_with_table(DeviceInterpolantTable<T> const& table, py::array_t<double> srange, py::array_t<double> trange, py::array_t<double> zrange,
        py::array_t<double> saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<T> saw_phihats, int saw_nharmonics,
        py::array_t<T> stz_init, double m, double q, double vtotal, py::array_t<T> vtang, py::array_t<double> tmax, double tol, py::array_t<T> dt_in, py::array_t<T> mu_in, double psi0, int nparticles, std::optional<py::array_t<double>> saw_phases){
    return saw_gpu_tracing<T, RHS::GC_BoozerNoKSAW>(table, srange, trange, zrange, saw_omega,
        saw_srange, saw_m, saw_n, saw_phihats, saw_nharmonics, stz_init, m, q, vtotal, vtang,
        tmax, tol, dt_in, mu_in, psi0, nparticles, saw_phases);
}

template<typename T>
vector<T> boozer_saw_nok_gpu_tracing(py::array_t<T> quad_pts, py::array_t<double> srange, py::array_t<double> trange, py::array_t<double> zrange,
        py::array_t<double> saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<T> saw_phihats, int saw_nharmonics,
        py::array_t<T> stz_init, double m, double q, double vtotal, py::array_t<T> vtang, py::array_t<double> tmax, double tol, py::array_t<T> dt_in, py::array_t<T> mu_in, double psi0, int nparticles, std::optional<py::array_t<double>> saw_phases){
    prepare_saw_tables<T>(saw_omega, saw_phases, saw_srange, saw_m, saw_n, saw_phihats, saw_nharmonics, false);
    if (!raw_launch_needed<T>(quad_pts, srange, trange, zrange,
            map_rhs_to_n_interpolants<RHS::GC_BoozerNoKSAW, false>(), nparticles)) {
        validate_particle_buffers(stz_init, vtang, tmax, dt_in, mu_in, nparticles, "stz_init");
        return {};
    }
    validate_particle_buffers(stz_init, vtang, tmax, dt_in, mu_in, nparticles, "stz_init");
    return saw_gpu_tracing<T, RHS::GC_BoozerNoKSAW>(DeviceInterpolantTable<T>(quad_pts, srange, trange, zrange),
        srange, trange, zrange, saw_omega, saw_srange, saw_m, saw_n, saw_phihats, saw_nharmonics, stz_init, m, q, vtotal, vtang,
        tmax, tol, dt_in, mu_in, psi0, nparticles, saw_phases);
}

template vector<double> boozer_saw_nok_gpu_tracing_with_table<double>(DeviceInterpolantTable<double> const& table, py::array_t<double> srange, py::array_t<double> trange, py::array_t<double> zrange,
        py::array_t<double> saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<double> saw_phihats, int saw_nharmonics,
        py::array_t<double> stz_init, double m, double q, double vtotal, py::array_t<double> vtang, py::array_t<double> tmax, double tol, py::array_t<double> dt_in, py::array_t<double> mu_in, double psi0, int nparticles, std::optional<py::array_t<double>> saw_phases);
template vector<float> boozer_saw_nok_gpu_tracing_with_table<float>(DeviceInterpolantTable<float> const& table, py::array_t<double> srange, py::array_t<double> trange, py::array_t<double> zrange,
        py::array_t<double> saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<float> saw_phihats, int saw_nharmonics,
        py::array_t<float> stz_init, double m, double q, double vtotal, py::array_t<float> vtang, py::array_t<double> tmax, double tol, py::array_t<float> dt_in, py::array_t<float> mu_in, double psi0, int nparticles, std::optional<py::array_t<double>> saw_phases);

template vector<double> boozer_saw_nok_gpu_tracing<double>(py::array_t<double> quad_pts, py::array_t<double> srange, py::array_t<double> trange, py::array_t<double> zrange,
        py::array_t<double> saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<double> saw_phihats, int saw_nharmonics,
        py::array_t<double> stz_init, double m, double q, double vtotal, py::array_t<double> vtang, py::array_t<double> tmax, double tol, py::array_t<double> dt_in, py::array_t<double> mu_in, double psi0, int nparticles, std::optional<py::array_t<double>> saw_phases);

template vector<float> boozer_saw_nok_gpu_tracing<float>(py::array_t<float> quad_pts, py::array_t<double> srange, py::array_t<double> trange, py::array_t<double> zrange,
        py::array_t<double> saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<float> saw_phihats, int saw_nharmonics,
        py::array_t<float> stz_init, double m, double q, double vtotal, py::array_t<float> vtang, py::array_t<double> tmax, double tol, py::array_t<float> dt_in, py::array_t<float> mu_in, double psi0, int nparticles, std::optional<py::array_t<double>> saw_phases);

// Collisional SAW tracing: the wave changes the energy, so mu is an input and
// the kick refreshes the reported speed. Each pair of entry points (table and
// array, the latter constructing a table for the call) comes from one macro.
#define SAW_COLLISION_ENTRY_POINTS(name, rhs) \
vector<double> name##_with_table(DeviceInterpolantTable<double> const& table, \
        py::array_t<double> srange, py::array_t<double> trange, py::array_t<double> zrange, \
        py::array_t<double> saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, \
        py::array_t<int> saw_n, py::array_t<double> saw_phihats, int saw_nharmonics, \
        py::array_t<double> stz_init, double m, double q, double vtotal, \
        py::array_t<double> vtang, py::array_t<double> tmax, double tol, \
        py::array_t<double> dt_in, py::array_t<double> mu_in, double psi0, int nparticles, \
        const vector<ThermalBackground>& backgrounds, unsigned long long rng_seed, \
        std::optional<py::array_t<double>> saw_phases){ \
    return saw_gpu_tracing<double, RHS::rhs, true>(table, srange, trange, zrange, \
        saw_omega, saw_srange, saw_m, saw_n, saw_phihats, saw_nharmonics, stz_init, \
        m, q, vtotal, vtang, tmax, tol, dt_in, mu_in, psi0, nparticles, \
        saw_phases, &backgrounds, rng_seed); \
} \
vector<double> name(py::array_t<double> quad_pts, py::array_t<double> srange, \
        py::array_t<double> trange, py::array_t<double> zrange, py::array_t<double> saw_omega, \
        py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, \
        py::array_t<double> saw_phihats, int saw_nharmonics, py::array_t<double> stz_init, \
        double m, double q, double vtotal, py::array_t<double> vtang, py::array_t<double> tmax, \
        double tol, py::array_t<double> dt_in, py::array_t<double> mu_in, double psi0, int nparticles, \
        const vector<ThermalBackground>& backgrounds, unsigned long long rng_seed, \
        std::optional<py::array_t<double>> saw_phases){ \
    prepare_saw_tables<double>(saw_omega, saw_phases, saw_srange, saw_m, saw_n, saw_phihats, saw_nharmonics, false); \
    if (!raw_launch_needed<double>(quad_pts, srange, trange, zrange, \
            map_rhs_to_n_interpolants<RHS::rhs, true>(), nparticles)) { \
        CollisionBackgroundsGuard bg_guard(backgrounds, rng_seed, false); \
        validate_particle_buffers(stz_init, vtang, tmax, dt_in, mu_in, nparticles, "stz_init"); \
        return {}; \
    } \
    validate_particle_buffers(stz_init, vtang, tmax, dt_in, mu_in, nparticles, "stz_init"); \
    return name##_with_table(DeviceInterpolantTable<double>(quad_pts, srange, trange, zrange), \
        srange, trange, zrange, saw_omega, saw_srange, saw_m, saw_n, saw_phihats, \
        saw_nharmonics, stz_init, m, q, vtotal, vtang, tmax, tol, dt_in, mu_in, psi0, \
        nparticles, backgrounds, rng_seed, saw_phases); \
}
SAW_COLLISION_ENTRY_POINTS(boozer_saw_collision_gpu_tracing, GC_BoozerVacuumSAW)
SAW_COLLISION_ENTRY_POINTS(boozer_saw_nok_collision_gpu_tracing, GC_BoozerNoKSAW)
#undef SAW_COLLISION_ENTRY_POINTS

// ---------------------------------------------------------------------------
// Poincare crossing entry points.  Every launch returns
// (endpoints, hits, hit_counts): endpoints keeps the usual 7/8 columns, hits
// is (nparticles, max_hits, 7) in [t_hit, hit_idx, s, theta, zeta, v_par, mu]
// order (zeroed on the device), and hit_counts holds the rows written.
// ---------------------------------------------------------------------------
static PoincareArrays empty_poincare_arrays(int nparticles, int ncols, int max_hits)
{
    py::array_t<double> endpoints({(py::ssize_t)nparticles, (py::ssize_t)ncols});
    py::array_t<double> hits({(py::ssize_t)nparticles, (py::ssize_t)max_hits,
                              (py::ssize_t)POINCARE_HIT_COLS});
    py::array_t<int> hit_counts(nparticles);
    return PoincareArrays(endpoints, hits, hit_counts);
}

// Shared tail of the six Poincare entry points: validate everything the
// empty batch must still reject, then launch the track_hits instantiation
// copying straight into the returned NumPy arrays.
template<RHS id, bool coll, typename... Args>
static PoincareArrays poincare_gpu_tracing(DeviceInterpolantTable<double> const& table,
        py::array_t<double> srange, py::array_t<double> trange, py::array_t<double> zrange,
        py::array_t<double> stz_init, double m, double q, double vtotal,
        py::array_t<double> vtang, py::array_t<double> tmax, double tol,
        py::array_t<double> dt_in, py::array_t<double> mu_in, int nparticles,
        const vector<double>& phases, const vector<double>& n_zetas,
        const vector<double>& m_thetas, const vector<double>& omegas,
        const vector<double>& vpars, int max_hits, double s_min, double s_max,
        bool phases_stop, bool vpars_stop, bool launch, Args... args)
{
    validate_and_upload_poincare_config(phases, n_zetas, m_thetas, omegas, vpars,
        max_hits, s_min, s_max, phases_stop, vpars_stop, nparticles, launch);
    validate_particle_buffers(stz_init, vtang, tmax, dt_in, mu_in, nparticles, "stz_init");
    const int ncols = coll ? 8 : 7;
    if (!launch) {
        return empty_poincare_arrays(nparticles, ncols, max_hits);
    }
    py::array_t<double> endpoints({(py::ssize_t)nparticles, (py::ssize_t)ncols});
    py::array_t<double> hits({(py::ssize_t)nparticles, (py::ssize_t)max_hits,
                              (py::ssize_t)POINCARE_HIT_COLS});
    py::array_t<int> hit_counts(nparticles);
    gpu_trace_impl<double, id, coll, true>(table, stz_init, m, q, vtotal, vtang,
        tmax, tol, dt_in, mu_in, nparticles, max_hits,
        endpoints.mutable_data(), hits.mutable_data(), hit_counts.mutable_data(),
        WbaPointers{}, args...);
    return PoincareArrays(endpoints, hits, hit_counts);
}

PoincareArrays boozer_poincare_gpu_tracing_with_table(
        DeviceInterpolantTable<double> const& table, py::array_t<double> srange,
        py::array_t<double> trange, py::array_t<double> zrange,
        py::array_t<double> stz_init, double m, double q, double vtotal,
        py::array_t<double> vtang, py::array_t<double> tmax, double tol,
        py::array_t<double> dt_in, py::array_t<double> mu_in, double psi0,
        int nparticles, const vector<double>& phases, const vector<double>& n_zetas,
        const vector<double>& m_thetas, const vector<double>& omegas,
        const vector<double>& vpars, int max_hits, double s_min, double s_max,
        bool phases_stop, bool vpars_stop, bool vacuum)
{
    const bool launch = launch_needed(table, srange, trange, zrange,
        vacuum ? map_rhs_to_n_interpolants<RHS::GC_BoozerVacuum, false>()
               : map_rhs_to_n_interpolants<RHS::GC_Boozer, false>(), nparticles);
    if (launch) {
        upload_psi0(psi0, q, true);
    }
    if (vacuum) {
        return poincare_gpu_tracing<RHS::GC_BoozerVacuum, false>(table, srange, trange,
            zrange, stz_init, m, q, vtotal, vtang, tmax, tol, dt_in, mu_in, nparticles,
            phases, n_zetas, m_thetas, omegas, vpars, max_hits, s_min, s_max,
            phases_stop, vpars_stop, launch);
    }
    return poincare_gpu_tracing<RHS::GC_Boozer, false>(table, srange, trange, zrange,
        stz_init, m, q, vtotal, vtang, tmax, tol, dt_in, mu_in, nparticles,
        phases, n_zetas, m_thetas, omegas, vpars, max_hits, s_min, s_max,
        phases_stop, vpars_stop, launch);
}

PoincareArrays boozer_poincare_gpu_tracing(
        py::array_t<double> quad_pts, py::array_t<double> srange,
        py::array_t<double> trange, py::array_t<double> zrange,
        py::array_t<double> stz_init, double m, double q, double vtotal,
        py::array_t<double> vtang, py::array_t<double> tmax, double tol,
        py::array_t<double> dt_in, py::array_t<double> mu_in, double psi0,
        int nparticles, const vector<double>& phases, const vector<double>& n_zetas,
        const vector<double>& m_thetas, const vector<double>& omegas,
        const vector<double>& vpars, int max_hits, double s_min, double s_max,
        bool phases_stop, bool vpars_stop, bool vacuum)
{
    return boozer_poincare_gpu_tracing_with_table(
        DeviceInterpolantTable<double>(quad_pts, srange, trange, zrange),
        srange, trange, zrange, stz_init, m, q, vtotal, vtang, tmax, tol, dt_in,
        mu_in, psi0, nparticles, phases, n_zetas, m_thetas, omegas, vpars, max_hits,
        s_min, s_max, phases_stop, vpars_stop, vacuum);
}

// Collisional equilibrium: mu is always the kernel's to derive, exactly as in
// boozer_collision_gpu_tracing, and the backgrounds are validated even for an
// empty batch before it returns the empty result.
PoincareArrays boozer_collision_poincare_gpu_tracing_with_table(
        DeviceInterpolantTable<double> const& table, py::array_t<double> srange,
        py::array_t<double> trange, py::array_t<double> zrange,
        py::array_t<double> stz_init, double m, double q, double vtotal,
        py::array_t<double> vtang, py::array_t<double> tmax, double tol,
        py::array_t<double> dt_in, double psi0, int nparticles,
        const vector<ThermalBackground>& backgrounds, const vector<double>& phases,
        const vector<double>& n_zetas, const vector<double>& m_thetas,
        const vector<double>& omegas, const vector<double>& vpars, int max_hits,
        double s_min, double s_max, bool phases_stop, bool vpars_stop,
        bool vacuum, unsigned long long rng_seed)
{
    const bool launch = launch_needed(table, srange, trange, zrange,
        vacuum ? map_rhs_to_n_interpolants<RHS::GC_BoozerVacuum, true>()
               : map_rhs_to_n_interpolants<RHS::GC_Boozer, true>(), nparticles);
    py::array_t<double> mu_in = kernel_derived_mu(nparticles);
    CollisionBackgroundsGuard bg_guard(backgrounds, rng_seed, launch);
    if (launch) {
        upload_psi0(psi0, q, true);
    }
    if (vacuum) {
        return poincare_gpu_tracing<RHS::GC_BoozerVacuum, true>(table, srange, trange,
            zrange, stz_init, m, q, vtotal, vtang, tmax, tol, dt_in, mu_in, nparticles,
            phases, n_zetas, m_thetas, omegas, vpars, max_hits, s_min, s_max,
            phases_stop, vpars_stop, launch);
    }
    return poincare_gpu_tracing<RHS::GC_Boozer, true>(table, srange, trange, zrange,
        stz_init, m, q, vtotal, vtang, tmax, tol, dt_in, mu_in, nparticles,
        phases, n_zetas, m_thetas, omegas, vpars, max_hits, s_min, s_max,
        phases_stop, vpars_stop, launch);
}

PoincareArrays boozer_collision_poincare_gpu_tracing(
        py::array_t<double> quad_pts, py::array_t<double> srange,
        py::array_t<double> trange, py::array_t<double> zrange,
        py::array_t<double> stz_init, double m, double q, double vtotal,
        py::array_t<double> vtang, py::array_t<double> tmax, double tol,
        py::array_t<double> dt_in, double psi0, int nparticles,
        const vector<ThermalBackground>& backgrounds, const vector<double>& phases,
        const vector<double>& n_zetas, const vector<double>& m_thetas,
        const vector<double>& omegas, const vector<double>& vpars, int max_hits,
        double s_min, double s_max, bool phases_stop, bool vpars_stop,
        bool vacuum, unsigned long long rng_seed)
{
    return boozer_collision_poincare_gpu_tracing_with_table(
        DeviceInterpolantTable<double>(quad_pts, srange, trange, zrange),
        srange, trange, zrange, stz_init, m, q, vtotal, vtang, tmax, tol, dt_in,
        psi0, nparticles, backgrounds, phases, n_zetas, m_thetas, omegas, vpars,
        max_hits, s_min, s_max, phases_stop, vpars_stop, vacuum, rng_seed);
}

// SAW Poincare launches mirror saw_gpu_tracing: validate the wave buffers
// (even for an empty batch), upload them only when launching, and hand the
// optional backgrounds to the kick.
template<RHS id, bool coll>
static PoincareArrays saw_poincare_gpu_tracing(DeviceInterpolantTable<double> const& table,
        py::array_t<double> srange, py::array_t<double> trange, py::array_t<double> zrange,
        py::array_t<double> saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m,
        py::array_t<int> saw_n, py::array_t<double> saw_phihats, int saw_nharmonics,
        py::array_t<double> stz_init, double m, double q, double vtotal,
        py::array_t<double> vtang, py::array_t<double> tmax, double tol,
        py::array_t<double> dt_in, py::array_t<double> mu_in, double psi0,
        int nparticles, const vector<double>& phases, const vector<double>& n_zetas,
        const vector<double>& m_thetas, const vector<double>& omegas,
        const vector<double>& vpars, int max_hits, double s_min, double s_max,
        bool phases_stop, bool vpars_stop,
        const vector<ThermalBackground>* backgrounds, unsigned long long rng_seed,
        std::optional<py::array_t<double>> saw_phases = std::nullopt)
{
    const bool launch = launch_needed(table, srange, trange, zrange,
        map_rhs_to_n_interpolants<id, coll>(), nparticles);
    SawDeviceTables<double> saw = prepare_saw_tables<double>(saw_omega, saw_phases,
        saw_srange, saw_m, saw_n, saw_phihats, saw_nharmonics, launch);
    if (launch) {
        upload_psi0(psi0, q, coll);
    }
    if constexpr (coll) {
        if (backgrounds == nullptr) {
            throw std::invalid_argument("collisional SAW tracing requires collision backgrounds");
        }
        CollisionBackgroundsGuard bg_guard(*backgrounds, rng_seed, launch);
        return poincare_gpu_tracing<id, true>(table, srange, trange, zrange, stz_init,
            m, q, vtotal, vtang, tmax, tol, dt_in, mu_in, nparticles, phases, n_zetas,
            m_thetas, omegas, vpars, max_hits, s_min, s_max, phases_stop, vpars_stop,
            launch, saw.params.get(), saw.m.get(), saw.n.get(),
            saw.phihats.get(), saw_nharmonics);
    } else {
        return poincare_gpu_tracing<id, false>(table, srange, trange, zrange, stz_init,
            m, q, vtotal, vtang, tmax, tol, dt_in, mu_in, nparticles, phases, n_zetas,
            m_thetas, omegas, vpars, max_hits, s_min, s_max, phases_stop, vpars_stop,
            launch, saw.params.get(), saw.m.get(), saw.n.get(),
            saw.phihats.get(), saw_nharmonics);
    }
}

#define SAW_POINCARE_PREFIX_ARGS \
        py::array_t<double> srange, py::array_t<double> trange, py::array_t<double> zrange, \
        py::array_t<double> saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, \
        py::array_t<int> saw_n, py::array_t<double> saw_phihats, int saw_nharmonics, \
        py::array_t<double> stz_init, double m, double q, double vtotal, \
        py::array_t<double> vtang, py::array_t<double> tmax, double tol, \
        py::array_t<double> dt_in, py::array_t<double> mu_in, double psi0, int nparticles
#define POINCARE_TAIL_ARGS \
        const vector<double>& phases, const vector<double>& n_zetas, \
        const vector<double>& m_thetas, const vector<double>& omegas, \
        const vector<double>& vpars, int max_hits, double s_min, double s_max, \
        bool phases_stop, bool vpars_stop

#define SAW_POINCARE_ENTRY_POINTS(name, rhs) \
PoincareArrays name##_with_table(DeviceInterpolantTable<double> const& table, \
        SAW_POINCARE_PREFIX_ARGS, POINCARE_TAIL_ARGS, \
        std::optional<py::array_t<double>> saw_phases){ \
    return saw_poincare_gpu_tracing<RHS::rhs, false>(table, srange, trange, zrange, \
        saw_omega, saw_srange, saw_m, saw_n, saw_phihats, saw_nharmonics, stz_init, \
        m, q, vtotal, vtang, tmax, tol, dt_in, mu_in, psi0, nparticles, phases, \
        n_zetas, m_thetas, omegas, vpars, max_hits, s_min, s_max, phases_stop, \
        vpars_stop, nullptr, 0, saw_phases); \
} \
PoincareArrays name(py::array_t<double> quad_pts, SAW_POINCARE_PREFIX_ARGS, \
        POINCARE_TAIL_ARGS, std::optional<py::array_t<double>> saw_phases){ \
    prepare_saw_tables<double>(saw_omega, saw_phases, saw_srange, saw_m, saw_n, saw_phihats, saw_nharmonics, false); \
    if (!raw_launch_needed<double>(quad_pts, srange, trange, zrange, \
            map_rhs_to_n_interpolants<RHS::rhs, false>(), nparticles)) { \
        validate_and_upload_poincare_config(phases, n_zetas, m_thetas, omegas, vpars, \
            max_hits, s_min, s_max, phases_stop, vpars_stop, nparticles, false); \
        validate_particle_buffers(stz_init, vtang, tmax, dt_in, mu_in, nparticles, "stz_init"); \
        return empty_poincare_arrays(nparticles, 7, max_hits); \
    } \
    validate_particle_buffers(stz_init, vtang, tmax, dt_in, mu_in, nparticles, "stz_init"); \
    return name##_with_table(DeviceInterpolantTable<double>(quad_pts, srange, trange, zrange), \
        srange, trange, zrange, saw_omega, saw_srange, saw_m, saw_n, saw_phihats, \
        saw_nharmonics, stz_init, m, q, vtotal, vtang, tmax, tol, dt_in, mu_in, psi0, \
        nparticles, phases, n_zetas, m_thetas, omegas, vpars, max_hits, s_min, s_max, \
        phases_stop, vpars_stop, saw_phases); \
}
#define SAW_COLLISION_POINCARE_ENTRY_POINTS(name, rhs) \
PoincareArrays name##_with_table(DeviceInterpolantTable<double> const& table, \
        SAW_POINCARE_PREFIX_ARGS, const vector<ThermalBackground>& backgrounds, \
        POINCARE_TAIL_ARGS, unsigned long long rng_seed, \
        std::optional<py::array_t<double>> saw_phases){ \
    return saw_poincare_gpu_tracing<RHS::rhs, true>(table, srange, trange, zrange, \
        saw_omega, saw_srange, saw_m, saw_n, saw_phihats, saw_nharmonics, stz_init, \
        m, q, vtotal, vtang, tmax, tol, dt_in, mu_in, psi0, nparticles, phases, \
        n_zetas, m_thetas, omegas, vpars, max_hits, s_min, s_max, phases_stop, \
        vpars_stop, &backgrounds, rng_seed, saw_phases); \
} \
PoincareArrays name(py::array_t<double> quad_pts, SAW_POINCARE_PREFIX_ARGS, \
        const vector<ThermalBackground>& backgrounds, POINCARE_TAIL_ARGS, \
        unsigned long long rng_seed, \
        std::optional<py::array_t<double>> saw_phases){ \
    prepare_saw_tables<double>(saw_omega, saw_phases, saw_srange, saw_m, saw_n, saw_phihats, saw_nharmonics, false); \
    if (!raw_launch_needed<double>(quad_pts, srange, trange, zrange, \
            map_rhs_to_n_interpolants<RHS::rhs, true>(), nparticles)) { \
        CollisionBackgroundsGuard bg_guard(backgrounds, rng_seed, false); \
        validate_and_upload_poincare_config(phases, n_zetas, m_thetas, omegas, vpars, \
            max_hits, s_min, s_max, phases_stop, vpars_stop, nparticles, false); \
        validate_particle_buffers(stz_init, vtang, tmax, dt_in, mu_in, nparticles, "stz_init"); \
        return empty_poincare_arrays(nparticles, 8, max_hits); \
    } \
    validate_particle_buffers(stz_init, vtang, tmax, dt_in, mu_in, nparticles, "stz_init"); \
    return name##_with_table(DeviceInterpolantTable<double>(quad_pts, srange, trange, zrange), \
        srange, trange, zrange, saw_omega, saw_srange, saw_m, saw_n, saw_phihats, \
        saw_nharmonics, stz_init, m, q, vtotal, vtang, tmax, tol, dt_in, mu_in, psi0, \
        nparticles, backgrounds, phases, n_zetas, m_thetas, omegas, vpars, max_hits, \
        s_min, s_max, phases_stop, vpars_stop, rng_seed, saw_phases); \
}
SAW_POINCARE_ENTRY_POINTS(boozer_saw_poincare_gpu_tracing, GC_BoozerVacuumSAW)
SAW_POINCARE_ENTRY_POINTS(boozer_saw_nok_poincare_gpu_tracing, GC_BoozerNoKSAW)
SAW_COLLISION_POINCARE_ENTRY_POINTS(boozer_saw_collision_poincare_gpu_tracing, GC_BoozerVacuumSAW)
SAW_COLLISION_POINCARE_ENTRY_POINTS(boozer_saw_nok_collision_poincare_gpu_tracing, GC_BoozerNoKSAW)
#undef SAW_POINCARE_ENTRY_POINTS
#undef SAW_COLLISION_POINCARE_ENTRY_POINTS
#undef POINCARE_TAIL_ARGS
#undef SAW_POINCARE_PREFIX_ARGS

// ---------------------------------------------------------------------------
// Device memory query and Weighted Birkhoff averaging entry points.
// ---------------------------------------------------------------------------
std::pair<size_t, size_t> cuda_mem_get_info()
{
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    cuda_throw(cudaMemGetInfo(&free_bytes, &total_bytes), "cudaMemGetInfo");
    return {free_bytes, total_bytes};
}

static WbaArrays empty_wba_arrays(int nparticles, int n_evals, int max_hits)
{
    py::array_t<double> endpoints({(py::ssize_t)nparticles, (py::ssize_t)7});
    py::array_t<double> hits({(py::ssize_t)nparticles, (py::ssize_t)max_hits,
                              (py::ssize_t)POINCARE_HIT_COLS});
    py::array_t<int> hit_counts(nparticles);
    py::array_t<int> sample_counts(nparticles);
    py::array_t<int> sample_overflow(nparticles);
    py::array_t<double> da_values({(py::ssize_t)nparticles, (py::ssize_t)n_evals});
    py::array_t<double> da_times({(py::ssize_t)nparticles, (py::ssize_t)n_evals});
    py::array_t<double> eval_petas({(py::ssize_t)nparticles, (py::ssize_t)n_evals});
    py::array_t<double> eval_energies({(py::ssize_t)nparticles, (py::ssize_t)n_evals});
    py::array_t<double> summary({(py::ssize_t)nparticles, (py::ssize_t)12});
    return WbaArrays(endpoints, hits, hit_counts, sample_counts, sample_overflow,
        da_values, da_times, eval_petas, eval_energies, summary);
}

struct WbaValidated {
    int n_x1 = 0;
    int n_evals = 0;
    int max_hits = 0;
    int max_samples = 0;
    int hits_per_map = 0;
    double inv_denom = 0.0;
};

static void validate_wba_cell_buffer(py::array_t<double> const& cells, int n_x1,
    const char* name)
{
    const size_t count = 4u * static_cast<size_t>(n_x1);
    require_buffer(cells, count, name, " must hold exactly 4*n_x1 finite values");
    py::buffer_info info = cells.request();
    if (info.itemsize != static_cast<ssize_t>(sizeof(double))) {
        throw std::invalid_argument(std::string(name) + " must hold float64 values");
    }
    if (static_cast<size_t>(info.size) != count) {
        throw std::invalid_argument(
            std::string(name) + " must hold exactly 4*n_x1 finite values");
    }
    const unsigned char* bytes = static_cast<const unsigned char*>(info.ptr);
    for (size_t i = 0; i < count; ++i) {
        double val;
        std::memcpy(&val, bytes + i * sizeof(double), sizeof(double));
        if (!std::isfinite(val)) {
            throw std::invalid_argument(std::string(name) + " must hold finite values");
        }
    }
}

static bool wba_launch_needed(DeviceInterpolantTable<double> const& table,
    py::array_t<double> const& x1_range, py::array_t<double> const& x2_range,
    py::array_t<double> const& x3_range, int ncols, int nparticles)
{
    if (nparticles < 0) {
        throw std::invalid_argument("nparticles must be non-negative");
    }
    if (nparticles > std::numeric_limits<int>::max() / 8) {
        throw std::invalid_argument("nparticles exceeds 32-bit kernel indexing");
    }
    // Skip CUDA driver pointer/context queries on empty batches so zero-particle
    // cached-table calls remain strictly host-only (zero CUDA API calls).
    table.check_compatible(x1_range, x2_range, x3_range, ncols, nparticles > 0);
    return nparticles > 0;
}

static void validate_wba_finite_values(py::array_t<double> const& values,
    size_t count, const char* name, bool require_nonnegative = false)
{
    py::buffer_info info = values.request();
    if (info.itemsize != static_cast<ssize_t>(sizeof(double))) {
        throw std::invalid_argument(std::string(name) + " must hold float64 values");
    }
    if (info.size < 0 || static_cast<size_t>(info.size) < count) {
        throw std::invalid_argument(std::string(name) + " has too few entries");
    }
    const unsigned char* bytes = static_cast<const unsigned char*>(info.ptr);
    for (size_t i = 0; i < count; ++i) {
        double val;
        std::memcpy(&val, bytes + i * sizeof(double), sizeof(double));
        if (!std::isfinite(val)) {
            throw std::invalid_argument(std::string(name) + " must hold finite values");
        }
        if (require_nonnegative && val < 0.0) {
            throw std::invalid_argument(std::string(name)
                + " must hold non-negative values");
        }
    }
}

static bool wba_raw_launch_needed(py::array_t<double> const& quad_pts,
    py::array_t<double> const& srange, py::array_t<double> const& trange,
    py::array_t<double> const& zrange, int ncols, int nparticles)
{
    const bool launch = raw_launch_needed(quad_pts, srange, trange, zrange, ncols, nparticles);
    validate_wba_finite_values(quad_pts, static_cast<size_t>(quad_pts.size()), "quad_pts");
    return launch;
}

static WbaValidated validate_wba_inputs(
    py::array_t<double> const& srange, py::array_t<double> const& psip_cells,
    std::optional<py::array_t<double>> const& I_cells,
    double dt_save, int64_t max_samples,
    int64_t helicity_M, int64_t helicity_N, int64_t helicity_Mp, int64_t helicity_Np,
    int eval_mode, const vector<int>& eval_indices, int64_t hits_per_map,
    int64_t max_hits, double seg_tmax, int nparticles,
    double m, double q, double vtotal, double tol, double psi0,
    py::array_t<double> const& stz_init, py::array_t<double> const& vtang,
    py::array_t<double> const& tmax, py::array_t<double> const& dt_in,
    py::array_t<double> const& mu_in)
{
    if (nparticles < 0) {
        throw std::invalid_argument("nparticles must be non-negative");
    }
    if (nparticles > std::numeric_limits<int>::max() / 8) {
        throw std::invalid_argument("nparticles exceeds 32-bit kernel indexing");
    }
    if (max_samples < 1 || max_samples > std::numeric_limits<int>::max()) {
        throw std::invalid_argument("max_samples must be in [1, INT_MAX]");
    }
    if (!std::isfinite(dt_save) || !(dt_save > 0.0)) {
        throw std::invalid_argument("dt_save must be finite and positive");
    }
    constexpr int64_t helicity_limit = int64_t{1} << 53;
    // Signed comparisons also cover INT64_MIN, whose magnitude is unrepresentable.
    for (int64_t h : {helicity_M, helicity_N, helicity_Mp, helicity_Np}) {
        if (h < -helicity_limit || h > helicity_limit) {
            throw std::invalid_argument("the helicities must be in [-2**53, 2**53]");
        }
    }
    const __int128 det = static_cast<__int128>(helicity_Np) * helicity_M
                       - static_cast<__int128>(helicity_N) * helicity_Mp;
    if (det == 0) {
        throw std::invalid_argument("the helicities must give a non-zero Jacobian determinant");
    }
    const double inv_denom = 1.0 / static_cast<double>(det);
    if (!std::isfinite(inv_denom)) {
        throw std::invalid_argument("the inverse helicity Jacobian determinant must be finite");
    }
    if (eval_mode != 0 && eval_mode != 1) {
        throw std::invalid_argument("eval_mode must be 0 or 1");
    }
    if (max_hits < 0 || max_hits > std::numeric_limits<int>::max()) {
        throw std::invalid_argument("max_hits must be in [0, INT_MAX]");
    }
    if (hits_per_map < 1 || hits_per_map > std::numeric_limits<int>::max()) {
        throw std::invalid_argument("hits_per_map must be in [1, INT_MAX]");
    }
    if (!std::isfinite(seg_tmax) || seg_tmax < 0.0
        || (eval_mode == 1 && seg_tmax == 0.0)) {
        throw std::invalid_argument("seg_tmax must be finite and non-negative, and positive when eval_mode == 1");
    }
    if (eval_indices.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("eval_indices has too many entries");
    }
    for (int index : eval_indices) {
        // -1 is the documented mode-0 final-sample sentinel; every other
        // negative index (and any negative map step in mode 1) is invalid.
        if (index < 0 && !(eval_mode == 0 && index == -1)) {
            throw std::invalid_argument("eval_indices must be non-negative");
        }
    }
    if (!std::isfinite(m) || !(m > 0.0)) {
        throw std::invalid_argument("m must be finite and positive");
    }
    if (!std::isfinite(q) || q == 0.0) {
        throw std::invalid_argument("q must be finite and non-zero");
    }
    if (!std::isfinite(vtotal) || !(vtotal > 0.0)) {
        throw std::invalid_argument("vtotal must be finite and positive");
    }
    if (!std::isfinite(tol) || !(tol > 0.0)) {
        throw std::invalid_argument("tol must be finite and positive");
    }
    if (!std::isfinite(psi0) || psi0 == 0.0) {
        throw std::invalid_argument("psi0 must be finite and non-zero");
    }
    if (!std::isfinite(1.0 / (psi0 * q))) {
        throw std::invalid_argument("1 / (psi0 * q) must be finite");
    }

    WbaValidated out;
    double srange_ext[3];
    out.n_x1 = read_grid_range(srange, srange_ext, "srange");
    out.n_evals = static_cast<int>(eval_indices.size());
    out.max_hits = static_cast<int>(max_hits);
    out.max_samples = static_cast<int>(max_samples);
    out.hits_per_map = (eval_mode == 1) ? static_cast<int>(hits_per_map) : 0;
    out.inv_denom = inv_denom;

    validate_wba_cell_buffer(psip_cells, out.n_x1, "psip_cells");
    if (I_cells.has_value()) {
        validate_wba_cell_buffer(*I_cells, out.n_x1, "I_cells");
    }

    validate_particle_buffers(stz_init, vtang, tmax, dt_in, mu_in, nparticles,
        "stz_init");
    const size_t n = static_cast<size_t>(nparticles);
    validate_wba_finite_values(stz_init, 3u * n, "stz_init");
    validate_wba_finite_values(vtang, n, "vtang");
    validate_wba_finite_values(tmax, n, "tmax", true);
    const auto* dt_bytes = reinterpret_cast<const unsigned char*>(dt_in.data());
    const size_t dt_count = static_cast<size_t>(dt_in.size());
    for (size_t i = 0; i < dt_count; ++i) {
        double val;
        std::memcpy(&val, dt_bytes + i * sizeof(double), sizeof(double));
        if (!std::isfinite(val) || !(val == -1.0 || val > 0.0)) {
            throw std::invalid_argument("dt_in entries must be positive or -1.0");
        }
    }
    validate_wba_finite_values(mu_in, n, "mu_in");

    const size_t n_samples = checked_mul_size(n, static_cast<size_t>(max_samples));
    const size_t n_evals = static_cast<size_t>(out.n_evals);
    const size_t n_eval_count = checked_mul_size(n, n_evals);
    const size_t n_hits = (max_hits > 0)
        ? checked_mul_size(n, static_cast<size_t>(max_hits)) : 0u;
    const size_t n_summary = checked_mul_size(n, static_cast<size_t>(12));

    checked_mul_size(n_samples, sizeof(double));
    checked_mul_size(n_eval_count, sizeof(double));
    checked_mul_size(n_hits, sizeof(int));
    checked_mul_size(checked_mul_size(n_hits, static_cast<size_t>(POINCARE_HIT_COLS)),
        sizeof(double));
    checked_mul_size(n_summary, sizeof(double));
    checked_mul_size(n_evals, sizeof(int));
    return out;
}

static void upload_wba_config(double dt_save, int max_samples,
    double helicity_M, double helicity_N, double inv_denom, bool record_energy)
{
    WbaConfig cfg{};
    cfg.dt_save = dt_save;
    cfg.max_samples = max_samples;
    cfg.helicity_M = helicity_M;
    cfg.helicity_N = helicity_N;
    cfg.inv_denom = inv_denom;
    cfg.record_energy = record_energy;
    cuda_throw(cudaMemcpyToSymbol(wba_cfg_d, &cfg, sizeof(WbaConfig)),
        "cudaMemcpyToSymbol(wba_cfg_d)");
}

// Assumes every argument has already been validated on the host.
template<RHS id>
static WbaArrays wba_gpu_tracing_launch(
    DeviceInterpolantTable<double> const& table,
    py::array_t<double> psip_cells,
    std::optional<py::array_t<double>> const& I_cells,
    py::array_t<double> stz_init, double m, double q, double vtotal,
    py::array_t<double> vtang, py::array_t<double> tmax, double tol,
    py::array_t<double> dt_in, py::array_t<double> mu_in, double psi0, int nparticles,
    const vector<double>& phases, const vector<double>& n_zetas,
    const vector<double>& m_thetas, const vector<double>& omegas,
    const vector<double>& vpars, int max_hits, double s_min, double s_max,
    bool phases_stop, bool vpars_stop,
    double dt_save, int max_samples,
    int64_t helicity_M, int64_t helicity_N,
    int eval_mode, const vector<int>& eval_indices, int hits_per_map,
    double seg_tmax, bool record_energy,
    WbaValidated const& validated,
    const double* saw_params_d, const int* saw_m_d, const int* saw_n_d,
    const double* saw_phihats_d, int saw_nharmonics)
{
    const int n_evals = validated.n_evals;
    const int n_x1 = validated.n_x1;
    const size_t n = static_cast<size_t>(nparticles);
    const size_t n_eval_count = checked_mul_size(n, static_cast<size_t>(n_evals));

    // Validation already ran with upload_device == false; publish the exact
    // crossing configuration the tracing kernel must see.
    validate_and_upload_poincare_config(phases, n_zetas, m_thetas, omegas,
        vpars, max_hits, s_min, s_max, phases_stop, vpars_stop, nparticles, true);

    py::array_t<double> endpoints({(py::ssize_t)nparticles, (py::ssize_t)7});
    py::array_t<double> hits({(py::ssize_t)nparticles, (py::ssize_t)max_hits,
                              (py::ssize_t)POINCARE_HIT_COLS});
    py::array_t<int> hit_counts(nparticles);
    py::array_t<int> sample_counts(nparticles);
    py::array_t<int> sample_overflow(nparticles);
    py::array_t<double> da_values({(py::ssize_t)nparticles, (py::ssize_t)n_evals});
    py::array_t<double> da_times({(py::ssize_t)nparticles, (py::ssize_t)n_evals});
    py::array_t<double> eval_petas({(py::ssize_t)nparticles, (py::ssize_t)n_evals});
    py::array_t<double> eval_energies({(py::ssize_t)nparticles, (py::ssize_t)n_evals});
    py::array_t<double> summary({(py::ssize_t)nparticles, (py::ssize_t)12});

    upload_wba_config(dt_save, max_samples, static_cast<double>(helicity_M),
        static_cast<double>(helicity_N), validated.inv_denom, record_energy);
    if constexpr (id == RHS::GC_BoozerVacuumSAW || id == RHS::GC_BoozerNoKSAW) {
        upload_psi0(psi0, q, false);
    } else {
        upload_psi0(psi0, q, true);
    }

    LaunchDeviceBuffer<double> psip_d;
    psip_d.upload(static_cast<const double*>(psip_cells.request().ptr),
        4u * static_cast<size_t>(n_x1), "uploading psip_cells_d");
    LaunchDeviceBuffer<double> I_d;
    if constexpr (id == RHS::GC_BoozerVacuum) {
        if (I_cells.has_value()) {
            I_d.upload(static_cast<const double*>(I_cells->request().ptr),
                4u * static_cast<size_t>(n_x1), "uploading I_cells_d");
        }
    }

    const size_t n_samples = checked_mul_size(n, static_cast<size_t>(max_samples));
    LaunchDeviceBuffer<double> peta_d;
    peta_d.allocate(n_samples, "cudaMalloc(peta_buf_d)");
    LaunchDeviceBuffer<double> energy_d;
    if (record_energy) {
        energy_d.allocate(n_samples, "cudaMalloc(energy_buf_d)");
    }

    LaunchDeviceBuffer<int> sample_counts_d;
    sample_counts_d.allocate(n, "cudaMalloc(sample_counts_d)");
    cuda_throw(cudaMemset(sample_counts_d.get(), 0, n * sizeof(int)),
        "cudaMemset(sample_counts_d)");
    LaunchDeviceBuffer<int> sample_overflow_d;
    sample_overflow_d.allocate(n, "cudaMalloc(sample_overflow_d)");
    cuda_throw(cudaMemset(sample_overflow_d.get(), 0, n * sizeof(int)),
        "cudaMemset(sample_overflow_d)");

    LaunchDeviceBuffer<int> hit_sample_counts_d;
    if (max_hits > 0) {
        const size_t n_hits = checked_mul_size(n, static_cast<size_t>(max_hits));
        hit_sample_counts_d.allocate(n_hits, "cudaMalloc(hit_sample_counts_d)");
        cuda_throw(cudaMemset(hit_sample_counts_d.get(), 0, n_hits * sizeof(int)),
            "cudaMemset(hit_sample_counts_d)");
    }

    LaunchDeviceBuffer<double> summary_d;
    summary_d.allocate(checked_mul_size(n, static_cast<size_t>(12)),
        "cudaMalloc(summary_d)");

    LaunchDeviceBuffer<int> eval_indices_d;
    if (n_evals > 0) {
        eval_indices_d.upload(eval_indices.data(), static_cast<size_t>(n_evals),
            "uploading eval_indices_d");
    }

    WbaPointers wp{};
    wp.psip_cells_d = psip_d.get();
    wp.I_cells_d = (id == RHS::GC_BoozerVacuum && I_d.get() != nullptr)
        ? I_d.get() : nullptr;
    wp.peta_buf_d = peta_d.get();
    wp.energy_buf_d = record_energy ? energy_d.get() : nullptr;
    wp.sample_counts_d = sample_counts_d.get();
    wp.sample_overflow_d = sample_overflow_d.get();
    wp.hit_sample_counts_d = (max_hits > 0) ? hit_sample_counts_d.get() : nullptr;
    wp.summary_d = summary_d.get();

    if constexpr (id == RHS::GC_BoozerVacuumSAW || id == RHS::GC_BoozerNoKSAW) {
        gpu_trace_impl<double, id, false, true, true>(table, stz_init, m, q,
            vtotal, vtang, tmax, tol, dt_in, mu_in, nparticles, max_hits,
            endpoints.mutable_data(), hits.mutable_data(), hit_counts.mutable_data(),
            wp, saw_params_d, saw_m_d, saw_n_d, saw_phihats_d, saw_nharmonics);
    } else {
        gpu_trace_impl<double, id, false, true, true>(table, stz_init, m, q,
            vtotal, vtang, tmax, tol, dt_in, mu_in, nparticles, max_hits,
            endpoints.mutable_data(), hits.mutable_data(), hit_counts.mutable_data(),
            wp);
    }

    if (n_evals > 0) {
        LaunchDeviceBuffer<double> hits_dev;
        LaunchDeviceBuffer<int> hit_counts_dev;
        const double* hits_device = nullptr;
        const int* hit_counts_device = nullptr;
        if (eval_mode == 1) {
            hit_counts_dev.upload(
                static_cast<const int*>(hit_counts.request().ptr), n,
                "uploading hit_counts_d");
            hit_counts_device = hit_counts_dev.get();
            if (max_hits > 0) {
                const size_t hits_count = checked_mul_size(
                    checked_mul_size(n, static_cast<size_t>(max_hits)),
                    static_cast<size_t>(POINCARE_HIT_COLS));
                hits_dev.upload(
                    static_cast<const double*>(hits.request().ptr), hits_count,
                    "uploading hits_d");
                hits_device = hits_dev.get();
            }
        }

        LaunchDeviceBuffer<double> da_values_d, da_times_d;
        LaunchDeviceBuffer<double> eval_petas_d, eval_energies_d;
        da_values_d.allocate(n_eval_count, "cudaMalloc(da_values_d)");
        da_times_d.allocate(n_eval_count, "cudaMalloc(da_times_d)");
        eval_petas_d.allocate(n_eval_count, "cudaMalloc(eval_petas_d)");
        eval_energies_d.allocate(n_eval_count, "cudaMalloc(eval_energies_d)");

        const unsigned int grid_y = static_cast<unsigned int>(
            std::min(nparticles, 65535));
        dim3 grid(static_cast<unsigned int>(n_evals), grid_y);
        compute_wba_da_kernel<<<grid, 256>>>(
            peta_d.get(), record_energy ? energy_d.get() : nullptr,
            sample_counts_d.get(), summary_d.get(), hits_device, hit_counts_device,
            wp.hit_sample_counts_d, eval_indices_d.get(), nparticles, n_evals,
            max_samples, max_hits, eval_mode, hits_per_map, seg_tmax,
            da_values_d.get(), da_times_d.get(), eval_petas_d.get(),
            eval_energies_d.get());
        cuda_throw(cudaPeekAtLastError(), "compute_wba_da_kernel launch");

        const size_t bytes = n_eval_count * sizeof(double);
        cuda_throw(cudaMemcpy(da_values.mutable_data(), da_values_d.get(), bytes,
            cudaMemcpyDeviceToHost), "cudaMemcpy(da_values)");
        cuda_throw(cudaMemcpy(da_times.mutable_data(), da_times_d.get(), bytes,
            cudaMemcpyDeviceToHost), "cudaMemcpy(da_times)");
        cuda_throw(cudaMemcpy(eval_petas.mutable_data(), eval_petas_d.get(), bytes,
            cudaMemcpyDeviceToHost), "cudaMemcpy(eval_petas)");
        cuda_throw(cudaMemcpy(eval_energies.mutable_data(), eval_energies_d.get(),
            bytes, cudaMemcpyDeviceToHost), "cudaMemcpy(eval_energies)");
    }

    if (n > 0) {
        cuda_throw(cudaMemcpy(sample_counts.mutable_data(), sample_counts_d.get(),
            n * sizeof(int), cudaMemcpyDeviceToHost), "cudaMemcpy(sample_counts)");
        cuda_throw(cudaMemcpy(sample_overflow.mutable_data(),
            sample_overflow_d.get(), n * sizeof(int), cudaMemcpyDeviceToHost),
            "cudaMemcpy(sample_overflow)");
        cuda_throw(cudaMemcpy(summary.mutable_data(), summary_d.get(),
            n * 12u * sizeof(double), cudaMemcpyDeviceToHost),
            "cudaMemcpy(summary)");
    }

    return WbaArrays(endpoints, hits, hit_counts, sample_counts, sample_overflow,
        da_values, da_times, eval_petas, eval_energies, summary);
}

WbaArrays boozer_wba_gpu_tracing_with_table(
        DeviceInterpolantTable<double> const& table,
        py::array_t<double> srange, py::array_t<double> trange, py::array_t<double> zrange,
        py::array_t<double> psip_cells, std::optional<py::array_t<double>> I_cells,
        py::array_t<double> stz_init, double m, double q, double vtotal,
        py::array_t<double> vtang, py::array_t<double> tmax, double tol,
        py::array_t<double> dt_in, py::array_t<double> mu_in, double psi0, int nparticles,
        const vector<double>& phases, const vector<double>& n_zetas,
        const vector<double>& m_thetas, const vector<double>& omegas,
        const vector<double>& vpars, int64_t max_hits, double s_min, double s_max,
        bool phases_stop, bool vpars_stop, bool vacuum,
        double dt_save, int64_t max_samples,
        int64_t helicity_M, int64_t helicity_N, int64_t helicity_Mp, int64_t helicity_Np,
        int eval_mode, const vector<int>& eval_indices, int64_t hits_per_map,
        double seg_tmax, bool record_energy)
{
    const WbaValidated validated = validate_wba_inputs(srange, psip_cells, I_cells,
        dt_save, max_samples, helicity_M, helicity_N, helicity_Mp, helicity_Np,
        eval_mode, eval_indices, hits_per_map, max_hits, seg_tmax, nparticles,
        m, q, vtotal, tol, psi0, stz_init, vtang, tmax, dt_in, mu_in);
    validate_and_upload_poincare_config(phases, n_zetas, m_thetas, omegas, vpars,
        validated.max_hits, s_min, s_max, phases_stop, vpars_stop, nparticles, false);
    const bool launch = wba_launch_needed(table, srange, trange, zrange,
        vacuum ? map_rhs_to_n_interpolants<RHS::GC_BoozerVacuum, false>()
               : map_rhs_to_n_interpolants<RHS::GC_Boozer, false>(), nparticles);
    if (!launch) {
        return empty_wba_arrays(nparticles, validated.n_evals, validated.max_hits);
    }
    if (vacuum) {
        return wba_gpu_tracing_launch<RHS::GC_BoozerVacuum>(table,
            psip_cells, I_cells, stz_init, m, q, vtotal, vtang, tmax, tol,
            dt_in, mu_in, psi0, nparticles, phases, n_zetas, m_thetas, omegas,
            vpars, validated.max_hits, s_min, s_max, phases_stop, vpars_stop,
            dt_save, validated.max_samples, helicity_M, helicity_N,
            eval_mode, eval_indices, validated.hits_per_map, seg_tmax,
            record_energy, validated, nullptr, nullptr, nullptr, nullptr, 0);
    }
    return wba_gpu_tracing_launch<RHS::GC_Boozer>(table,
        psip_cells, std::nullopt, stz_init, m, q, vtotal, vtang, tmax, tol,
        dt_in, mu_in, psi0, nparticles, phases, n_zetas, m_thetas, omegas,
        vpars, validated.max_hits, s_min, s_max, phases_stop, vpars_stop,
        dt_save, validated.max_samples, helicity_M, helicity_N,
        eval_mode, eval_indices, validated.hits_per_map, seg_tmax,
        record_energy, validated, nullptr, nullptr, nullptr, nullptr, 0);
}

WbaArrays boozer_wba_gpu_tracing(
        py::array_t<double> quad_pts,
        py::array_t<double> srange, py::array_t<double> trange, py::array_t<double> zrange,
        py::array_t<double> psip_cells, std::optional<py::array_t<double>> I_cells,
        py::array_t<double> stz_init, double m, double q, double vtotal,
        py::array_t<double> vtang, py::array_t<double> tmax, double tol,
        py::array_t<double> dt_in, py::array_t<double> mu_in, double psi0, int nparticles,
        const vector<double>& phases, const vector<double>& n_zetas,
        const vector<double>& m_thetas, const vector<double>& omegas,
        const vector<double>& vpars, int64_t max_hits, double s_min, double s_max,
        bool phases_stop, bool vpars_stop, bool vacuum,
        double dt_save, int64_t max_samples,
        int64_t helicity_M, int64_t helicity_N, int64_t helicity_Mp, int64_t helicity_Np,
        int eval_mode, const vector<int>& eval_indices, int64_t hits_per_map,
        double seg_tmax, bool record_energy)
{
    const WbaValidated validated = validate_wba_inputs(srange, psip_cells, I_cells,
        dt_save, max_samples, helicity_M, helicity_N, helicity_Mp, helicity_Np,
        eval_mode, eval_indices, hits_per_map, max_hits, seg_tmax, nparticles,
        m, q, vtotal, tol, psi0, stz_init, vtang, tmax, dt_in, mu_in);
    validate_and_upload_poincare_config(phases, n_zetas, m_thetas, omegas, vpars,
        validated.max_hits, s_min, s_max, phases_stop, vpars_stop, nparticles, false);
    const bool launch = wba_raw_launch_needed(quad_pts, srange, trange, zrange,
        vacuum ? map_rhs_to_n_interpolants<RHS::GC_BoozerVacuum, false>()
               : map_rhs_to_n_interpolants<RHS::GC_Boozer, false>(), nparticles);
    if (!launch) {
        return empty_wba_arrays(nparticles, validated.n_evals, validated.max_hits);
    }
    return boozer_wba_gpu_tracing_with_table(
        DeviceInterpolantTable<double>(quad_pts, srange, trange, zrange),
        srange, trange, zrange, psip_cells, I_cells, stz_init, m, q, vtotal,
        vtang, tmax, tol, dt_in, mu_in, psi0, nparticles, phases, n_zetas,
        m_thetas, omegas, vpars, max_hits, s_min, s_max, phases_stop,
        vpars_stop, vacuum, dt_save, max_samples, helicity_M, helicity_N,
        helicity_Mp, helicity_Np, eval_mode, eval_indices, hits_per_map,
        seg_tmax, record_energy);
}

// Shared implementation of the SAW table entry points (id selects vacuum or
// NoK).  Validation runs before the saw buffers are uploaded.
template<RHS id>
static WbaArrays saw_wba_gpu_tracing_with_table(
        DeviceInterpolantTable<double> const& table,
        py::array_t<double> srange, py::array_t<double> trange, py::array_t<double> zrange,
        py::array_t<double> psip_cells,
        py::array_t<double> saw_omega, py::array_t<double> saw_srange,
        py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<double> saw_phihats,
        int saw_nharmonics,
        py::array_t<double> stz_init, double m, double q, double vtotal,
        py::array_t<double> vtang, py::array_t<double> tmax, double tol,
        py::array_t<double> dt_in, py::array_t<double> mu_in, double psi0, int nparticles,
        const vector<double>& phases, const vector<double>& n_zetas,
        const vector<double>& m_thetas, const vector<double>& omegas,
        const vector<double>& vpars, int64_t max_hits, double s_min, double s_max,
        bool phases_stop, bool vpars_stop,
        double dt_save, int64_t max_samples,
        int64_t helicity_M, int64_t helicity_N, int64_t helicity_Mp, int64_t helicity_Np,
        int eval_mode, const vector<int>& eval_indices, int64_t hits_per_map,
        double seg_tmax, bool record_energy,
        std::optional<py::array_t<double>> saw_phases)
{
    const WbaValidated validated = validate_wba_inputs(srange, psip_cells,
        std::nullopt, dt_save, max_samples, helicity_M, helicity_N, helicity_Mp,
        helicity_Np, eval_mode, eval_indices, hits_per_map, max_hits, seg_tmax,
        nparticles, m, q, vtotal, tol, psi0, stz_init, vtang, tmax, dt_in, mu_in);
    validate_and_upload_poincare_config(phases, n_zetas, m_thetas, omegas, vpars,
        validated.max_hits, s_min, s_max, phases_stop, vpars_stop, nparticles, false);
    const bool launch = wba_launch_needed(table, srange, trange, zrange,
        map_rhs_to_n_interpolants<id, false>(), nparticles);
    SawDeviceTables<double> saw = prepare_saw_tables<double>(saw_omega, saw_phases,
        saw_srange, saw_m, saw_n, saw_phihats, saw_nharmonics, launch);
    if (!launch) {
        return empty_wba_arrays(nparticles, validated.n_evals, validated.max_hits);
    }
    return wba_gpu_tracing_launch<id>(table, psip_cells,
        std::nullopt, stz_init, m, q, vtotal, vtang, tmax, tol, dt_in, mu_in,
        psi0, nparticles, phases, n_zetas, m_thetas, omegas, vpars,
        validated.max_hits, s_min, s_max, phases_stop, vpars_stop, dt_save,
        validated.max_samples, helicity_M, helicity_N,
        eval_mode, eval_indices, validated.hits_per_map, seg_tmax, record_energy,
        validated, saw.params.get(), saw.m.get(), saw.n.get(), saw.phihats.get(),
        saw_nharmonics);
}

template<RHS id>
static WbaArrays saw_wba_gpu_tracing(
        py::array_t<double> quad_pts,
        py::array_t<double> srange, py::array_t<double> trange, py::array_t<double> zrange,
        py::array_t<double> psip_cells,
        py::array_t<double> saw_omega, py::array_t<double> saw_srange,
        py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<double> saw_phihats,
        int saw_nharmonics,
        py::array_t<double> stz_init, double m, double q, double vtotal,
        py::array_t<double> vtang, py::array_t<double> tmax, double tol,
        py::array_t<double> dt_in, py::array_t<double> mu_in, double psi0, int nparticles,
        const vector<double>& phases, const vector<double>& n_zetas,
        const vector<double>& m_thetas, const vector<double>& omegas,
        const vector<double>& vpars, int64_t max_hits, double s_min, double s_max,
        bool phases_stop, bool vpars_stop,
        double dt_save, int64_t max_samples,
        int64_t helicity_M, int64_t helicity_N, int64_t helicity_Mp, int64_t helicity_Np,
        int eval_mode, const vector<int>& eval_indices, int64_t hits_per_map,
        double seg_tmax, bool record_energy,
        std::optional<py::array_t<double>> saw_phases)
{
    const WbaValidated validated = validate_wba_inputs(srange, psip_cells,
        std::nullopt, dt_save, max_samples, helicity_M, helicity_N, helicity_Mp,
        helicity_Np, eval_mode, eval_indices, hits_per_map, max_hits, seg_tmax,
        nparticles, m, q, vtotal, tol, psi0, stz_init, vtang, tmax, dt_in, mu_in);
    validate_and_upload_poincare_config(phases, n_zetas, m_thetas, omegas, vpars,
        validated.max_hits, s_min, s_max, phases_stop, vpars_stop, nparticles, false);
    prepare_saw_tables<double>(saw_omega, saw_phases, saw_srange, saw_m, saw_n,
        saw_phihats, saw_nharmonics, false);
    const bool launch = wba_raw_launch_needed(quad_pts, srange, trange, zrange,
        map_rhs_to_n_interpolants<id, false>(), nparticles);
    if (!launch) {
        return empty_wba_arrays(nparticles, validated.n_evals, validated.max_hits);
    }
    return saw_wba_gpu_tracing_with_table<id>(
        DeviceInterpolantTable<double>(quad_pts, srange, trange, zrange),
        srange, trange, zrange, psip_cells, saw_omega, saw_srange, saw_m, saw_n,
        saw_phihats, saw_nharmonics, stz_init, m, q, vtotal, vtang, tmax, tol,
        dt_in, mu_in, psi0, nparticles, phases, n_zetas, m_thetas, omegas,
        vpars, max_hits, s_min, s_max, phases_stop, vpars_stop, dt_save,
        max_samples, helicity_M, helicity_N, helicity_Mp, helicity_Np, eval_mode,
        eval_indices, hits_per_map, seg_tmax, record_energy, saw_phases);
}

WbaArrays boozer_saw_wba_gpu_tracing_with_table(
        DeviceInterpolantTable<double> const& table,
        py::array_t<double> srange, py::array_t<double> trange, py::array_t<double> zrange,
        py::array_t<double> psip_cells,
        py::array_t<double> saw_omega, py::array_t<double> saw_srange,
        py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<double> saw_phihats,
        int saw_nharmonics,
        py::array_t<double> stz_init, double m, double q, double vtotal,
        py::array_t<double> vtang, py::array_t<double> tmax, double tol,
        py::array_t<double> dt_in, py::array_t<double> mu_in, double psi0, int nparticles,
        const vector<double>& phases, const vector<double>& n_zetas,
        const vector<double>& m_thetas, const vector<double>& omegas,
        const vector<double>& vpars, int64_t max_hits, double s_min, double s_max,
        bool phases_stop, bool vpars_stop,
        double dt_save, int64_t max_samples,
        int64_t helicity_M, int64_t helicity_N, int64_t helicity_Mp, int64_t helicity_Np,
        int eval_mode, const vector<int>& eval_indices, int64_t hits_per_map,
        double seg_tmax, bool record_energy,
        std::optional<py::array_t<double>> saw_phases)
{
    return saw_wba_gpu_tracing_with_table<RHS::GC_BoozerVacuumSAW>(table,
        srange, trange, zrange, psip_cells, saw_omega, saw_srange, saw_m, saw_n,
        saw_phihats, saw_nharmonics, stz_init, m, q, vtotal, vtang, tmax, tol,
        dt_in, mu_in, psi0, nparticles, phases, n_zetas, m_thetas, omegas,
        vpars, max_hits, s_min, s_max, phases_stop, vpars_stop, dt_save,
        max_samples, helicity_M, helicity_N, helicity_Mp, helicity_Np, eval_mode,
        eval_indices, hits_per_map, seg_tmax, record_energy, saw_phases);
}

WbaArrays boozer_saw_wba_gpu_tracing(
        py::array_t<double> quad_pts,
        py::array_t<double> srange, py::array_t<double> trange, py::array_t<double> zrange,
        py::array_t<double> psip_cells,
        py::array_t<double> saw_omega, py::array_t<double> saw_srange,
        py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<double> saw_phihats,
        int saw_nharmonics,
        py::array_t<double> stz_init, double m, double q, double vtotal,
        py::array_t<double> vtang, py::array_t<double> tmax, double tol,
        py::array_t<double> dt_in, py::array_t<double> mu_in, double psi0, int nparticles,
        const vector<double>& phases, const vector<double>& n_zetas,
        const vector<double>& m_thetas, const vector<double>& omegas,
        const vector<double>& vpars, int64_t max_hits, double s_min, double s_max,
        bool phases_stop, bool vpars_stop,
        double dt_save, int64_t max_samples,
        int64_t helicity_M, int64_t helicity_N, int64_t helicity_Mp, int64_t helicity_Np,
        int eval_mode, const vector<int>& eval_indices, int64_t hits_per_map,
        double seg_tmax, bool record_energy,
        std::optional<py::array_t<double>> saw_phases)
{
    return saw_wba_gpu_tracing<RHS::GC_BoozerVacuumSAW>(quad_pts, srange, trange,
        zrange, psip_cells, saw_omega, saw_srange, saw_m, saw_n, saw_phihats,
        saw_nharmonics, stz_init, m, q, vtotal, vtang, tmax, tol, dt_in, mu_in,
        psi0, nparticles, phases, n_zetas, m_thetas, omegas, vpars, max_hits,
        s_min, s_max, phases_stop, vpars_stop, dt_save, max_samples, helicity_M,
        helicity_N, helicity_Mp, helicity_Np, eval_mode, eval_indices, hits_per_map,
        seg_tmax, record_energy, saw_phases);
}

WbaArrays boozer_saw_nok_wba_gpu_tracing_with_table(
        DeviceInterpolantTable<double> const& table,
        py::array_t<double> srange, py::array_t<double> trange, py::array_t<double> zrange,
        py::array_t<double> psip_cells,
        py::array_t<double> saw_omega, py::array_t<double> saw_srange,
        py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<double> saw_phihats,
        int saw_nharmonics,
        py::array_t<double> stz_init, double m, double q, double vtotal,
        py::array_t<double> vtang, py::array_t<double> tmax, double tol,
        py::array_t<double> dt_in, py::array_t<double> mu_in, double psi0, int nparticles,
        const vector<double>& phases, const vector<double>& n_zetas,
        const vector<double>& m_thetas, const vector<double>& omegas,
        const vector<double>& vpars, int64_t max_hits, double s_min, double s_max,
        bool phases_stop, bool vpars_stop,
        double dt_save, int64_t max_samples,
        int64_t helicity_M, int64_t helicity_N, int64_t helicity_Mp, int64_t helicity_Np,
        int eval_mode, const vector<int>& eval_indices, int64_t hits_per_map,
        double seg_tmax, bool record_energy,
        std::optional<py::array_t<double>> saw_phases)
{
    return saw_wba_gpu_tracing_with_table<RHS::GC_BoozerNoKSAW>(table,
        srange, trange, zrange, psip_cells, saw_omega, saw_srange, saw_m, saw_n,
        saw_phihats, saw_nharmonics, stz_init, m, q, vtotal, vtang, tmax, tol,
        dt_in, mu_in, psi0, nparticles, phases, n_zetas, m_thetas, omegas,
        vpars, max_hits, s_min, s_max, phases_stop, vpars_stop, dt_save,
        max_samples, helicity_M, helicity_N, helicity_Mp, helicity_Np, eval_mode,
        eval_indices, hits_per_map, seg_tmax, record_energy, saw_phases);
}

WbaArrays boozer_saw_nok_wba_gpu_tracing(
        py::array_t<double> quad_pts,
        py::array_t<double> srange, py::array_t<double> trange, py::array_t<double> zrange,
        py::array_t<double> psip_cells,
        py::array_t<double> saw_omega, py::array_t<double> saw_srange,
        py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<double> saw_phihats,
        int saw_nharmonics,
        py::array_t<double> stz_init, double m, double q, double vtotal,
        py::array_t<double> vtang, py::array_t<double> tmax, double tol,
        py::array_t<double> dt_in, py::array_t<double> mu_in, double psi0, int nparticles,
        const vector<double>& phases, const vector<double>& n_zetas,
        const vector<double>& m_thetas, const vector<double>& omegas,
        const vector<double>& vpars, int64_t max_hits, double s_min, double s_max,
        bool phases_stop, bool vpars_stop,
        double dt_save, int64_t max_samples,
        int64_t helicity_M, int64_t helicity_N, int64_t helicity_Mp, int64_t helicity_Np,
        int eval_mode, const vector<int>& eval_indices, int64_t hits_per_map,
        double seg_tmax, bool record_energy,
        std::optional<py::array_t<double>> saw_phases)
{
    return saw_wba_gpu_tracing<RHS::GC_BoozerNoKSAW>(quad_pts, srange, trange,
        zrange, psip_cells, saw_omega, saw_srange, saw_m, saw_n, saw_phihats,
        saw_nharmonics, stz_init, m, q, vtotal, vtang, tmax, tol, dt_in, mu_in,
        psi0, nparticles, phases, n_zetas, m_thetas, omegas, vpars, max_hits,
        s_min, s_max, phases_stop, vpars_stop, dt_save, max_samples, helicity_M,
        helicity_N, helicity_Mp, helicity_Np, eval_mode, eval_indices, hits_per_map,
        seg_tmax, record_energy, saw_phases);
}

/*
 * This function accounts for exploiting stellarator symmetry
 * It is only used in the interpolant test.
 */
template<typename T>
__device__ void account_for_symmetry_cartesian(T* interpolants, bool* symmetry_exploited){
    if(symmetry_exploited[threadIdx.x]){
        interpolants[0] *= T(-1.0);
        interpolants[4] *= T(-1.0);
        interpolants[5] *= T(-1.0);
    }
}

template<typename T, RHS id>
__device__ void account_for_symmetry_boozer(T* interpolants, bool* symmetry_exploited){
    // modB, dmodBds, dmodBdtheta, dmodBdzeta, G, iota
    if(symmetry_exploited[threadIdx.x]){
        interpolants[2] *= T(-1.0);
        interpolants[3] *= T(-1.0);
    }
}
template<typename T, CoordSys coord>
__device__ void account_for_symmetry(T* interpolants, bool* symmetry_exploited){
    if constexpr(coord == CoordSys::Cartesian ){
        account_for_symmetry_cartesian(interpolants, symmetry_exploited);
    } else if constexpr(coord == CoordSys::Boozer){
        account_for_symmetry_boozer(interpolants, symmetry_exploited);
    } else{
        printf("default account_for_symmetry not implemented\n");
    }
};



// RHS-aware symmetry correction used by the interpolation test helper
template<typename T, RHS id, int n>
__device__ void account_for_symmetry_rhs(T* interpolants, bool* symmetry_exploited){
    if(!symmetry_exploited[threadIdx.x]) return;
    if constexpr (id == RHS::GC_CartesianVacuum){
        interpolants[0] *= T(-1.0);
        interpolants[4] *= T(-1.0);
        interpolants[5] *= T(-1.0);
    } else if constexpr (id == RHS::GC_BoozerVacuum || id == RHS::GC_BoozerVacuumSAW){
        // Only theta/zeta derivatives flip sign
        interpolants[2] *= T(-1.0);
        interpolants[3] *= T(-1.0);
    } else if constexpr (id == RHS::GC_Boozer){
        // 12-field ordering: flip dB/dtheta, dB/dzeta, and K
        interpolants[2] *= T(-1.0);  // d|B|/dtheta
        interpolants[3] *= T(-1.0);  // d|B|/dzeta
        if constexpr (n >= 12) {
            interpolants[9] *= T(-1.0); // K
        }
    }
}


template <typename T, RHS id, int n>
__global__ void test_gpu_interpolation_kernel(T* quad_pts, T* loc, T* out, T* derivs, T* dt, T* t, int n_points){
    const size_t block_offset = static_cast<size_t>(blockIdx.x) * PARTICLES_PER_BLOCK;
    const size_t idx = block_offset + threadIdx.x;

    __shared__ T x_temp[5 * PARTICLES_PER_BLOCK];
    __shared__ bool symmetry_exploited[PARTICLES_PER_BLOCK];
    __shared__ int cell_index_start[3*PARTICLES_PER_BLOCK];
    __shared__ T shape_fun_vals[12*PARTICLES_PER_BLOCK];
    __shared__ T state[4 * PARTICLES_PER_BLOCK];
    T* block_derivs = derivs + 7u * map_rhs_to_n_deriv_outputs<id, false>() * block_offset;
    T* block_dt = dt + block_offset;
    T* block_t = t + block_offset;

    __shared__ T block_interpolants[n*PARTICLES_PER_BLOCK];
    __shared__ T interp_pt[3*PARTICLES_PER_BLOCK];

    bool is_valid = idx < static_cast<size_t>(n_points) && threadIdx.x < PARTICLES_PER_BLOCK;

    __shared__ bool is_valid_arr[PARTICLES_PER_BLOCK];
    if(threadIdx.x < PARTICLES_PER_BLOCK){
        is_valid_arr[threadIdx.x] = is_valid;
    }
    if(is_valid){
        const T* loc_arr = loc + 3u * idx;
        block_dt[threadIdx.x] = T(1e-3); // needed for build_state
        symmetry_exploited[threadIdx.x] = false;
        for(int i=0; i<3; ++i){
            state[i*PARTICLES_PER_BLOCK + threadIdx.x] = loc_arr[i];
        }
        state[3*PARTICLES_PER_BLOCK + threadIdx.x] = T(0); // dummy vpar value
        block_t[threadIdx.x] = T(0); // dummy time value


        for(int i=0; i<n; ++i){
            block_interpolants[i*PARTICLES_PER_BLOCK + threadIdx.x] = T(0);
        }
    }

    warp_sync();
    build_state<T, id, false>(0, x_temp, symmetry_exploited, cell_index_start, shape_fun_vals, interp_pt, state, block_derivs, block_t, block_dt, is_valid_arr);

    warp_sync();
    interpolate<T, n>(block_interpolants, quad_pts, cell_index_start, shape_fun_vals, is_valid_arr);
    warp_sync();

    if(is_valid){
        T* out_arr = out + idx * n;
        for(int i=0; i<n; ++i){
            out_arr[i] = block_interpolants[i*PARTICLES_PER_BLOCK + threadIdx.x];

        }
        // Apply symmetry fixes with RHS/layout awareness
        account_for_symmetry_rhs<T, id, n>(out_arr, symmetry_exploited);
    }
}


template<typename T>
py::array_t<T> test_gpu_interpolation(py::array_t<T> quad_pts, py::array_t<double> x1_range, py::array_t<double> x2_range, py::array_t<double> x3_range, py::array_t<T> loc, std::string rhs, int n_points){
    // Select the RHS/layout before touching any buffer or CUDA state.
    int n = 0;
    if (rhs == "cartesian_vacuum") {
        n = 7;
    } else if (rhs == "boozer_vacuum") {
        n = 6;
    } else if (rhs == "boozer_saw_vacuum" || rhs == "boozer_saw_nok") {
        n = 10;
    } else if (rhs == "boozer") {
        n = 12;
    } else {
        throw std::invalid_argument(
            "unknown rhs selector for test_gpu_interpolation: " + rhs);
    }
    if (n_points < 0) {
        throw std::invalid_argument("n_points must be non-negative");
    }
    if (n_points > std::numeric_limits<int>::max() / 8) {
        throw std::invalid_argument("n_points exceeds 32-bit kernel indexing");
    }

    double x1_range_ext[4] = {0.0, 0.0, 0.0, 0.0};
    double x2_range_ext[4] = {0.0, 0.0, 0.0, 0.0};
    double x3_range_ext[4] = {0.0, 0.0, 0.0, 0.0};
    const int n_x1 = read_grid_range(x1_range, x1_range_ext, "x1_range");
    const int n_x2 = read_grid_range(x2_range, x2_range_ext, "x2_range");
    const int n_x3 = read_grid_range(x3_range, x3_range_ext, "x3_range");
    x1_range_ext[3] = (x1_range_ext[2] - 1) / (x1_range_ext[1] - x1_range_ext[0]);
    x2_range_ext[3] = (x2_range_ext[2] - 1) / (x2_range_ext[1] - x2_range_ext[0]);
    x3_range_ext[3] = (x3_range_ext[2] - 1) / (x3_range_ext[1] - x3_range_ext[0]);
    const size_t n_x23_size = checked_mul_size(checked_mul_size(checked_mul_size(64u,
        static_cast<size_t>(n_x1)), static_cast<size_t>(n_x2)),
        static_cast<size_t>(n_x3));
    const size_t expected = checked_mul_size(n_x23_size, static_cast<size_t>(n));
    // interpolate() forms 64*n*cell offsets in a signed 32-bit int.
    if (expected > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument(
            "the interpolant grid is too large for 32-bit indexing");
    }
    const int n_x23 = static_cast<int>(n_x23_size);
    const size_t npoints = static_cast<size_t>(n_points);
    const size_t loc_count = checked_mul_size(3u, npoints);
    const size_t out_count = checked_mul_size(static_cast<size_t>(n), npoints);
    const int nblks = (n_points + PARTICLES_PER_BLOCK - 1) / PARTICLES_PER_BLOCK;
    const size_t padded_points = checked_mul_size(static_cast<size_t>(nblks), PARTICLES_PER_BLOCK);
    const size_t nout = (rhs == "cartesian_vacuum")
        ? map_rhs_to_n_deriv_outputs<RHS::GC_CartesianVacuum, false>()
        : map_rhs_to_n_deriv_outputs<RHS::GC_Boozer, false>();
    const size_t derivs_count = checked_mul_size(checked_mul_size(7u, nout), padded_points);
    const size_t loc_bytes = checked_mul_size(loc_count, sizeof(T));
    const size_t out_bytes = checked_mul_size(out_count, sizeof(T));

    auto quad_buf =
        py::array_t<T, py::array::c_style | py::array::forcecast>(quad_pts);
    if (static_cast<size_t>(quad_buf.size()) < expected) {
        throw std::invalid_argument(
            "quad_pts must hold at least 64*n_x1*n_x2*n_x3*n interpolant values");
    }
    auto loc_src =
        py::array_t<T, py::array::c_style | py::array::forcecast>(loc);
    if (static_cast<size_t>(loc_src.size()) < loc_count) {
        throw std::invalid_argument("loc must hold at least 3*n_points coordinates");
    }

    // Never mutate the caller's NumPy buffer: transform an owned copy.
    std::vector<T> loc_buf(loc_count);
    if (!loc_buf.empty()) {
        std::memcpy(loc_buf.data(), loc_src.data(), loc_bytes);
    }
    for (size_t i = 0; i < npoints; ++i) {
        const T x1 = loc_buf[3*i] * cos(loc_buf[3*i + 1]);
        const T x2 = loc_buf[3*i] * sin(loc_buf[3*i + 1]);
        loc_buf[3*i] = x1;
        loc_buf[3*i + 1] = x2;
    }

    if (n_points == 0) {
        return py::array_t<T>(py::array::ShapeContainer({(py::ssize_t)0, (py::ssize_t)n}));
    }

    double grid_ranges[12];
    for (int i = 0; i < 4; ++i) {
        grid_ranges[i] = x1_range_ext[i];
        grid_ranges[4 + i] = x2_range_ext[i];
        grid_ranges[8 + i] = x3_range_ext[i];
    }
    upload_grid_ranges(grid_ranges);
    cuda_throw(cudaMemcpyToSymbol(n_x2_d, &n_x2, sizeof(int)),
        "cudaMemcpyToSymbol(n_x2_d)");
    cuda_throw(cudaMemcpyToSymbol(n_x3_d, &n_x3, sizeof(int)),
        "cudaMemcpyToSymbol(n_x3_d)");
    cuda_throw(cudaMemcpyToSymbol(n_x23_d, &n_x23, sizeof(int)),
        "cudaMemcpyToSymbol(n_x23_d)");

    LaunchDeviceBuffer<T> quadpts_d;
    quadpts_d.upload(quad_buf.data(), expected,
        "uploading test quad_pts");
    LaunchDeviceBuffer<T> loc_d;
    loc_d.upload(loc_buf.data(), loc_buf.size(), "uploading test loc");
    LaunchDeviceBuffer<T> derivs_d;
    derivs_d.allocate(derivs_count, "cudaMalloc(test derivs)");
    LaunchDeviceBuffer<T> dt_d;
    dt_d.allocate(padded_points, "cudaMalloc(test dt)");
    LaunchDeviceBuffer<T> t_d;
    t_d.allocate(padded_points, "cudaMalloc(test t)");
    LaunchDeviceBuffer<T> out_d;
    out_d.allocate(out_count, "cudaMalloc(test out)");

    const int nthreads = THREADS_PER_BLOCK;
    if (rhs == "cartesian_vacuum") {
        test_gpu_interpolation_kernel<T, RHS::GC_CartesianVacuum, 7><<<nblks, nthreads>>>(
            quadpts_d.get(), loc_d.get(), out_d.get(), derivs_d.get(),
            dt_d.get(), t_d.get(), n_points);
    } else if (rhs == "boozer_vacuum") {
        test_gpu_interpolation_kernel<T, RHS::GC_BoozerVacuum, 6><<<nblks, nthreads>>>(
            quadpts_d.get(), loc_d.get(), out_d.get(), derivs_d.get(),
            dt_d.get(), t_d.get(), n_points);
    } else if (rhs == "boozer_saw_vacuum" || rhs == "boozer_saw_nok") {
        test_gpu_interpolation_kernel<T, RHS::GC_BoozerVacuumSAW, 10><<<nblks, nthreads>>>(
            quadpts_d.get(), loc_d.get(), out_d.get(), derivs_d.get(),
            dt_d.get(), t_d.get(), n_points);
    } else {
        test_gpu_interpolation_kernel<T, RHS::GC_Boozer, 12><<<nblks, nthreads>>>(
            quadpts_d.get(), loc_d.get(), out_d.get(), derivs_d.get(),
            dt_d.get(), t_d.get(), n_points);
    }
    cuda_throw(cudaPeekAtLastError(), "test_gpu_interpolation_kernel launch");

    std::vector<T> out(out_count);
    cuda_throw(cudaMemcpy(out.data(), out_d.get(), out_bytes,
        cudaMemcpyDeviceToHost), "cudaMemcpy(test out)");
    return py::array_t<T>(out.size(), out.data());
}

// compile for desired types
template py::array_t<double> test_gpu_interpolation<double>(py::array_t<double> quad_pts, py::array_t<double> x1_range, py::array_t<double> x2_range, py::array_t<double> x3_range, py::array_t<double> loc, std::string rhs, int n_points);
template py::array_t<float> test_gpu_interpolation<float>(py::array_t<float> quad_pts, py::array_t<double> x1_range, py::array_t<double> x2_range, py::array_t<double> x3_range, py::array_t<float> loc, std::string rhs, int n_points);

template<typename T, RHS id, bool use_1d_flux = false, typename... Args>
__global__ void test_gpu_derivs_kernel(T* quad_pts, T* init_pos, T* time, T* out, T* derivs, T* mu, T* dt, T* dtmax, int n_points, Args... args){
    int idx = threadIdx.x + blockIdx.x*PARTICLES_PER_BLOCK;
    T* loc_arr = init_pos + 4*idx;
    T* out_arr  =  out + 4*idx;

    __shared__ T x_temp[5 * PARTICLES_PER_BLOCK];
    T* block_derivs = derivs + 7*map_rhs_to_n_deriv_outputs<id, false>()*blockIdx.x*PARTICLES_PER_BLOCK;
    __shared__ bool symmetry_exploited[PARTICLES_PER_BLOCK];
    __shared__ int cell_index_start[3*PARTICLES_PER_BLOCK];
    __shared__ T shape_fun_vals[12*PARTICLES_PER_BLOCK];
    T* block_mu = mu + blockIdx.x*PARTICLES_PER_BLOCK;
    T* block_dt = dt + blockIdx.x*PARTICLES_PER_BLOCK;
    T* block_t = time + blockIdx.x*PARTICLES_PER_BLOCK;
    T* block_dtmax = dtmax + blockIdx.x*PARTICLES_PER_BLOCK;
    __shared__ T state[4 * PARTICLES_PER_BLOCK];
    __shared__ T block_interpolants[map_rhs_to_n_interpolants<id, false>() * PARTICLES_PER_BLOCK];
    __shared__ T interp_pt[3 * PARTICLES_PER_BLOCK];

    bool is_valid = idx < n_points && threadIdx.x < PARTICLES_PER_BLOCK;
    __shared__ bool is_valid_arr[PARTICLES_PER_BLOCK];
    if(threadIdx.x < PARTICLES_PER_BLOCK){
        is_valid_arr[threadIdx.x] = is_valid;
    }
    if(is_valid){
        for(int i=0; i<4; ++i){
            state[i*PARTICLES_PER_BLOCK + threadIdx.x] = loc_arr[i];
        }
    }
    warp_sync();

    build_state<T, id, false>(0, x_temp, symmetry_exploited, cell_index_start,
            shape_fun_vals, interp_pt, state, block_derivs, block_t, block_dt, is_valid_arr);
    warp_sync();
    calc_derivs<T, id, false, use_1d_flux>(0, block_derivs, block_interpolants, quad_pts, x_temp, symmetry_exploited,
         cell_index_start, shape_fun_vals, block_mu, is_valid_arr, args...);
    warp_sync();

    if(is_valid){
        // copy back
        for(int i=0; i<4; ++i){
            out_arr[i] = block_derivs[i*PARTICLES_PER_BLOCK + threadIdx.x];
        }

    }
}

template<typename T, RHS id, typename... Args>
py::array_t<T> test_gpu_derivatives(py::array_t<T> quad_pts, py::array_t<double> x1_range, py::array_t<double> x2_range, py::array_t<double> x3_range,
                                 py::array_t<T> loc, py::array_t<T> vpar, py::array_t<T> time, double v_total, double m, double q, int n_points, Args... args){
    if (n_points < 0) {
        throw std::invalid_argument("n_points must be non-negative");
    }
    double x1_range_ext[4];
    double x2_range_ext[4];
    double x3_range_ext[4];
    const int n_x1 = read_grid_range(x1_range, x1_range_ext, "x1_range");
    const int n_x2 = read_grid_range(x2_range, x2_range_ext, "x2_range");
    const int n_x3 = read_grid_range(x3_range, x3_range_ext, "x3_range");
    const size_t n_cells = checked_mul_size(checked_mul_size(static_cast<size_t>(n_x1), static_cast<size_t>(n_x2)), static_cast<size_t>(n_x3));
    const size_t n_x23_sz = checked_mul_size(static_cast<size_t>(64), n_cells);
    constexpr int n_interps = map_rhs_to_n_interpolants<id, false>();
    const size_t quad_count = checked_mul_size(n_x23_sz, static_cast<size_t>(n_interps));
    if (quad_count > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument(
            "the interpolant grid is too large for 32-bit indexing: "
            "n_cells * 64 * ncols must not exceed INT_MAX");
    }
    const int n_x23 = static_cast<int>(n_x23_sz);
    require_buffer(quad_pts, quad_count, "quad_pts", " must cover the interpolant grid");

    const size_t np = static_cast<size_t>(n_points);
    constexpr size_t derivs_stride = static_cast<size_t>(7 * map_rhs_to_n_deriv_outputs<id, false>());
    const size_t nblks_sz = (np + static_cast<size_t>(PARTICLES_PER_BLOCK - 1)) / static_cast<size_t>(PARTICLES_PER_BLOCK);
    const size_t derivs_count = checked_mul_size(
        checked_mul_size(derivs_stride, nblks_sz),
        static_cast<size_t>(PARTICLES_PER_BLOCK));
    if (checked_mul_size(static_cast<size_t>(4), np) > static_cast<size_t>(std::numeric_limits<int>::max())
        || derivs_count > static_cast<size_t>(std::numeric_limits<int>::max())
        || nblks_sz > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("n_points exceeds 32-bit kernel indexing");
    }
    require_buffer(loc, checked_mul_size(static_cast<size_t>(3), np), "loc", " must hold at least 3*n_points elements");
    require_buffer(vpar, np, "vpar", " must hold at least n_points elements");
    require_buffer(time, np, "time", " must hold at least n_points elements");

    if (n_points == 0) {
        return py::array_t<T>(0);
    }

    const unsigned char* loc_bytes = static_cast<const unsigned char*>(loc.request().ptr);
    const unsigned char* vpar_bytes = static_cast<const unsigned char*>(vpar.request().ptr);
    const unsigned char* time_bytes = static_cast<const unsigned char*>(time.request().ptr);
    std::vector<T> init_pos(checked_mul_size(static_cast<size_t>(4), np));
    std::vector<T> time_host(np);
    // load initial conditions
    for (size_t i = 0; i < np; ++i) {
        T s_val, theta_val, zeta_val, vpar_val, time_val;
        std::memcpy(&s_val, loc_bytes + (3u * i + 0u) * sizeof(T), sizeof(T));
        std::memcpy(&theta_val, loc_bytes + (3u * i + 1u) * sizeof(T), sizeof(T));
        std::memcpy(&zeta_val, loc_bytes + (3u * i + 2u) * sizeof(T), sizeof(T));
        std::memcpy(&vpar_val, vpar_bytes + i * sizeof(T), sizeof(T));
        std::memcpy(&time_val, time_bytes + i * sizeof(T), sizeof(T));
        init_pos[4u * i + 0u] = s_val * cos(theta_val);
        init_pos[4u * i + 1u] = s_val * sin(theta_val);
        init_pos[4u * i + 2u] = zeta_val;
        init_pos[4u * i + 3u] = vpar_val;
        time_host[i] = time_val;
    }

    int nthreads = THREADS_PER_BLOCK;
    int nblks = static_cast<int>(nblks_sz);
    LaunchDeviceBuffer<T> quadpts_d;
    quadpts_d.upload(create_array<T>(quad_pts), static_cast<size_t>(quad_pts.size()), "uploading quadpts_d");
    LaunchDeviceBuffer<T> init_pos_d;
    init_pos_d.upload(init_pos.data(), init_pos.size(), "uploading init_pos_d");
    LaunchDeviceBuffer<T> time_d;
    time_d.upload(time_host.data(), np, "uploading time_d");
    LaunchDeviceBuffer<T> derivs_d;
    derivs_d.allocate(derivs_count, "allocating derivs_d");
    std::vector<T> dt_init(np, T(-1.0));
    LaunchDeviceBuffer<T> dt_d;
    dt_d.upload(dt_init.data(), np, "uploading dt_d");
    LaunchDeviceBuffer<T> dtmax_d;
    dtmax_d.allocate(np, "allocating dtmax_d");
    std::vector<T> mu_init(np, T(-1.0));
    LaunchDeviceBuffer<T> mu_d;
    mu_d.upload(mu_init.data(), np, "uploading mu_d");
    LaunchDeviceBuffer<T> out_d;
    out_d.allocate(init_pos.size(), "allocating out_d");

    // precompute inverse grid sizes
    x1_range_ext[3] = (x1_range_ext[2] - 1) / (x1_range_ext[1] - x1_range_ext[0]);
    x2_range_ext[3] = (x2_range_ext[2] - 1) / (x2_range_ext[1] - x2_range_ext[0]);
    x3_range_ext[3] = (x3_range_ext[2] - 1) / (x3_range_ext[1] - x3_range_ext[0]);

    double grid_ranges[12];
    for(int i=0; i<4; ++i){
        grid_ranges[i] = x1_range_ext[i];
        grid_ranges[4 + i] = x2_range_ext[i];
        grid_ranges[8 + i] = x3_range_ext[i];
    }

    upload_grid_ranges(grid_ranges);
    cuda_throw(cudaMemcpyToSymbol(mass_d, &m, sizeof(double)), "cudaMemcpyToSymbol(mass_d)");
    cuda_throw(cudaMemcpyToSymbol(charge_d, &q, sizeof(double)), "cudaMemcpyToSymbol(charge_d)");
    cuda_throw(cudaMemcpyToSymbol(v_total_d, &v_total, sizeof(double)), "cudaMemcpyToSymbol(v_total_d)");

    cuda_throw(cudaMemcpyToSymbol(n_x2_d, &n_x2, sizeof(int)), "cudaMemcpyToSymbol(n_x2_d)");
    cuda_throw(cudaMemcpyToSymbol(n_x3_d, &n_x3, sizeof(int)), "cudaMemcpyToSymbol(n_x3_d)");
    cuda_throw(cudaMemcpyToSymbol(n_x23_d, &n_x23, sizeof(int)), "cudaMemcpyToSymbol(n_x23_d)");

    bool is_test = true;
    cuda_throw(cudaMemcpyToSymbol(is_test_d, &is_test, sizeof(bool)), "cudaMemcpyToSymbol(is_test_d)");

    // select the 1D flux shortcut exactly as gpu_tracing does
    const unsigned int flux_1d_mask = compute_flux_1d_mask<T>(create_array<T>(quad_pts), static_cast<size_t>(quad_pts.size()),
        n_x1, n_x2, n_x3, n_interps);
    cuda_throw(cudaMemcpyToSymbol(flux_1d_mask_d, &flux_1d_mask, sizeof(unsigned int)), "cudaMemcpyToSymbol(flux_1d_mask_d)");
    constexpr unsigned int req_1d_mask = rhs_required_1d_mask<id>();
    auto derivs_kernel = test_gpu_derivs_kernel<T, id, req_1d_mask != 0u, Args...>;
    if ((flux_1d_mask & req_1d_mask) != req_1d_mask) {
        derivs_kernel = test_gpu_derivs_kernel<T, id, false, Args...>;
    }

    setup_kernel<T, id, false><<<nblks, nthreads>>>(init_pos_d.get(), quadpts_d.get(), mu_d.get(), dt_d.get(), dtmax_d.get(),
                                                time_d.get(), static_cast<T*>(nullptr), derivs_d.get(), n_points, args...);
    cuda_throw(cudaPeekAtLastError(), "launching setup_kernel");
    derivs_kernel<<<nblks, nthreads>>>(quadpts_d.get(), init_pos_d.get(), time_d.get(), out_d.get(), derivs_d.get(), mu_d.get(),
                                       dt_d.get(), dtmax_d.get(), n_points, args...);
    cuda_throw(cudaPeekAtLastError(), "launching test_gpu_derivs_kernel");
    cuda_throw(cudaDeviceSynchronize(), "synchronizing test_gpu_derivs_kernel");

    auto result = py::array_t<T>(static_cast<py::ssize_t>(init_pos.size()));
    cuda_throw(cudaMemcpy(result.mutable_data(), out_d.get(), init_pos.size() * sizeof(T), cudaMemcpyDeviceToHost),
        "copying test_gpu_derivatives output");

    return result;
}


template<typename T>
py::array_t<T> test_derivatives_cartesian(py::array_t<T> quad_pts, py::array_t<double> x1_range, py::array_t<double> x2_range, py::array_t<double> x3_range, py::array_t<T> loc, py::array_t<T> vpar, double v_total, double m, double q, int n_points){
    py::array_t<T> time = py::array_t<T>(n_points); // dummy time
    std::fill(time.mutable_data(), time.mutable_data() + n_points, 0.0);
    return test_gpu_derivatives<T, RHS::GC_CartesianVacuum>(quad_pts, x1_range, x2_range, x3_range, loc, vpar, time, v_total, m, q, n_points);
}

template py::array_t<double> test_derivatives_cartesian(py::array_t<double> quad_pts, py::array_t<double> x1_range, py::array_t<double> x2_range, py::array_t<double> x3_range, py::array_t<double> loc, py::array_t<double> vpar, double v_total, double m, double q, int n_points);
template py::array_t<float> test_derivatives_cartesian(py::array_t<float> quad_pts, py::array_t<double> x1_range, py::array_t<double> x2_range, py::array_t<double> x3_range, py::array_t<float> loc, py::array_t<float> vpar, double v_total, double m, double q, int n_points);


template<typename T>
py::array_t<T> test_derivatives_boozer(py::array_t<T> quad_pts, py::array_t<double> x1_range, py::array_t<double> x2_range, py::array_t<double> x3_range, py::array_t<T> loc, py::array_t<T> vpar, double v_total, double m, double q, double psi0, int n_points, bool vacuum){
    gpuErrchk(cudaMemcpyToSymbol(psi0_d, &psi0, sizeof(double)));
    double inv_psi0_charge = 1.0 / (psi0*q);
    gpuErrchk(cudaMemcpyToSymbol(inv_psi0_charge_d, &inv_psi0_charge, sizeof(double)));
    double inv_psi0 = 1.0 / psi0;
    gpuErrchk(cudaMemcpyToSymbol(inv_psi0_d, &inv_psi0, sizeof(double)));

    py::array_t<T> time = py::array_t<T>(n_points); // dummy time
    std::fill(time.mutable_data(), time.mutable_data() + n_points, T(0.0));

    if (vacuum) {
        return test_gpu_derivatives<T, RHS::GC_BoozerVacuum>(quad_pts, x1_range, x2_range, x3_range, loc, vpar, time, v_total, m, q, n_points);
    } else {
        return test_gpu_derivatives<T, RHS::GC_Boozer>(quad_pts, x1_range, x2_range, x3_range, loc, vpar, time, v_total, m, q, n_points);
    }
}

template py::array_t<double> test_derivatives_boozer<double>(py::array_t<double> quad_pts, py::array_t<double> x1_range, py::array_t<double> x2_range, py::array_t<double> x3_range, py::array_t<double> loc, py::array_t<double> vpar, double v_total, double m, double q, double psi0, int n_points, bool vacuum);
template py::array_t<float> test_derivatives_boozer<float>(py::array_t<float> quad_pts, py::array_t<double> x1_range, py::array_t<double> x2_range, py::array_t<double> x3_range, py::array_t<float> loc, py::array_t<float> vpar, double v_total, double m, double q, double psi0, int n_points, bool vacuum);

template<typename T, RHS id>
static void validate_test_derivs_inputs(py::array_t<T> const& quad_pts,
        py::array_t<double> const& x1_range, py::array_t<double> const& x2_range,
        py::array_t<double> const& x3_range, py::array_t<T> const& loc,
        py::array_t<T> const& vpar, py::array_t<T> const& time, int n_points)
{
    if (n_points < 0) {
        throw std::invalid_argument("n_points must be non-negative");
    }
    double x1_range_ext[4];
    double x2_range_ext[4];
    double x3_range_ext[4];
    const int n_x1 = read_grid_range(x1_range, x1_range_ext, "x1_range");
    const int n_x2 = read_grid_range(x2_range, x2_range_ext, "x2_range");
    const int n_x3 = read_grid_range(x3_range, x3_range_ext, "x3_range");
    const size_t n_cells = checked_mul_size(checked_mul_size(static_cast<size_t>(n_x1), static_cast<size_t>(n_x2)), static_cast<size_t>(n_x3));
    const size_t n_x23_sz = checked_mul_size(static_cast<size_t>(64), n_cells);
    constexpr int n_interps = map_rhs_to_n_interpolants<id, false>();
    const size_t quad_count = checked_mul_size(n_x23_sz, static_cast<size_t>(n_interps));
    if (quad_count > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument(
            "the interpolant grid is too large for 32-bit indexing: "
            "n_cells * 64 * ncols must not exceed INT_MAX");
    }
    require_buffer(quad_pts, quad_count, "quad_pts", " must cover the interpolant grid");

    const size_t np = static_cast<size_t>(n_points);
    constexpr size_t derivs_stride = static_cast<size_t>(7 * map_rhs_to_n_deriv_outputs<id, false>());
    const size_t nblks_sz = (np + static_cast<size_t>(PARTICLES_PER_BLOCK - 1)) / static_cast<size_t>(PARTICLES_PER_BLOCK);
    const size_t derivs_count = checked_mul_size(
        checked_mul_size(derivs_stride, nblks_sz),
        static_cast<size_t>(PARTICLES_PER_BLOCK));
    if (checked_mul_size(static_cast<size_t>(4), np) > static_cast<size_t>(std::numeric_limits<int>::max())
        || derivs_count > static_cast<size_t>(std::numeric_limits<int>::max())
        || nblks_sz > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("n_points exceeds 32-bit kernel indexing");
    }
    require_buffer(loc, checked_mul_size(static_cast<size_t>(3), np), "loc", " must hold at least 3*n_points elements");
    require_buffer(vpar, np, "vpar", " must hold at least n_points elements");
    require_buffer(time, np, "time", " must hold at least n_points elements");
}

template<typename T>
py::array_t<T> test_derivatives_saw(py::array_t<T> quad_pts, py::array_t<double> x1_range, py::array_t<double> x2_range, py::array_t<double> x3_range,
        py::array_t<double> saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<T> saw_phihats, int saw_nharmonics,
        py::array_t<T> loc, py::array_t<T> vpar, py::array_t<T> time, double v_total, double m, double q,  double psi0, int n_points,
        std::optional<py::array_t<double>> saw_phases){
    prepare_saw_tables<T>(saw_omega, saw_phases, saw_srange, saw_m, saw_n, saw_phihats, saw_nharmonics, false);
    validate_test_derivs_inputs<T, RHS::GC_BoozerVacuumSAW>(
        quad_pts, x1_range, x2_range, x3_range, loc, vpar, time, n_points);
    if (n_points == 0) {
        return py::array_t<T>(0);
    }
    SawDeviceTables<T> saw = prepare_saw_tables<T>(saw_omega, saw_phases, saw_srange,
        saw_m, saw_n, saw_phihats, saw_nharmonics, true);
    upload_psi0(psi0, q, false);

    py::array_t<T> out = test_gpu_derivatives<T, RHS::GC_BoozerVacuumSAW>(quad_pts, x1_range, x2_range, x3_range, loc, vpar, time, v_total, m, q, n_points,
                                                                        saw.params.get(), saw.m.get(), saw.n.get(), saw.phihats.get(), saw_nharmonics);
    return out;
}

template py::array_t<double> test_derivatives_saw<double>(py::array_t<double> quad_pts, py::array_t<double> x1_range, py::array_t<double> x2_range, py::array_t<double> x3_range,
        py::array_t<double> saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<double> saw_phihats, int saw_nharmonics,
        py::array_t<double> loc, py::array_t<double> vpar, py::array_t<double> time, double v_total, double m, double q,  double psi0, int n_points, std::optional<py::array_t<double>> saw_phases);
template py::array_t<float> test_derivatives_saw<float>(py::array_t<float> quad_pts, py::array_t<double> x1_range, py::array_t<double> x2_range, py::array_t<double> x3_range,
        py::array_t<double> saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<float> saw_phihats, int saw_nharmonics,
        py::array_t<float> loc, py::array_t<float> vpar, py::array_t<float> time, double v_total, double m, double q,  double psi0, int n_points, std::optional<py::array_t<double>> saw_phases);

template<typename T>
py::array_t<T> test_derivatives_saw_nok(py::array_t<T> quad_pts, py::array_t<double> x1_range, py::array_t<double> x2_range, py::array_t<double> x3_range,
        py::array_t<double> saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<T> saw_phihats, int saw_nharmonics,
        py::array_t<T> loc, py::array_t<T> vpar, py::array_t<T> time, double v_total, double m, double q,  double psi0, int n_points,
        std::optional<py::array_t<double>> saw_phases){
    prepare_saw_tables<T>(saw_omega, saw_phases, saw_srange, saw_m, saw_n, saw_phihats, saw_nharmonics, false);
    validate_test_derivs_inputs<T, RHS::GC_BoozerNoKSAW>(
        quad_pts, x1_range, x2_range, x3_range, loc, vpar, time, n_points);
    if (n_points == 0) {
        return py::array_t<T>(0);
    }
    SawDeviceTables<T> saw = prepare_saw_tables<T>(saw_omega, saw_phases, saw_srange,
        saw_m, saw_n, saw_phihats, saw_nharmonics, true);
    upload_psi0(psi0, q, false);

    py::array_t<T> out = test_gpu_derivatives<T, RHS::GC_BoozerNoKSAW>(quad_pts, x1_range, x2_range, x3_range, loc, vpar, time, v_total, m, q, n_points,
                                                                        saw.params.get(), saw.m.get(), saw.n.get(), saw.phihats.get(), saw_nharmonics);
    return out;
}

template py::array_t<double> test_derivatives_saw_nok<double>(py::array_t<double> quad_pts, py::array_t<double> x1_range, py::array_t<double> x2_range, py::array_t<double> x3_range,
        py::array_t<double> saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<double> saw_phihats, int saw_nharmonics,
        py::array_t<double> loc, py::array_t<double> vpar, py::array_t<double> time, double v_total, double m, double q,  double psi0, int n_points, std::optional<py::array_t<double>> saw_phases);
template py::array_t<float> test_derivatives_saw_nok<float>(py::array_t<float> quad_pts, py::array_t<double> x1_range, py::array_t<double> x2_range, py::array_t<double> x3_range,
        py::array_t<double> saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<float> saw_phihats, int saw_nharmonics,
        py::array_t<float> loc, py::array_t<float> vpar, py::array_t<float> time, double v_total, double m, double q,  double psi0, int n_points, std::optional<py::array_t<double>> saw_phases);

template<RHS id, typename... Args>
__global__ void test_gpu_timestep_kernel(double* out, double* init_pos, double* quadpts_arr, double* derivs, double* mu,
                                            double* tmax, double* t, double* dt, double* dtmax, int nparticles, Args... args){
    int idx = threadIdx.x + blockIdx.x*PARTICLES_PER_BLOCK;
    double* loc_arr = init_pos + 4*idx;

    __shared__ double x_temp[5 * PARTICLES_PER_BLOCK];
    __shared__ double block_dt[PARTICLES_PER_BLOCK];
    __shared__ bool symmetry_exploited[PARTICLES_PER_BLOCK];
    double* block_derivs = derivs + 7*map_rhs_to_n_deriv_outputs<id, false>()*blockIdx.x*PARTICLES_PER_BLOCK;
    double* block_tmax = tmax + blockIdx.x*PARTICLES_PER_BLOCK;
    __shared__ int cell_index_start[3 * PARTICLES_PER_BLOCK];
    __shared__ double shape_fun_vals[12 * PARTICLES_PER_BLOCK];
    __shared__ double block_mu[PARTICLES_PER_BLOCK];
    __shared__ double block_t[PARTICLES_PER_BLOCK];
    __shared__ double block_dtmax[PARTICLES_PER_BLOCK];
    __shared__ double state[4 * PARTICLES_PER_BLOCK];
    __shared__ bool has_left[PARTICLES_PER_BLOCK];
    __shared__ double scratch[map_rhs_to_n_interpolants<id, false>() * PARTICLES_PER_BLOCK];

    bool is_valid = idx < nparticles && threadIdx.x < PARTICLES_PER_BLOCK;
    __shared__ bool is_valid_arr[PARTICLES_PER_BLOCK];
    if(threadIdx.x < PARTICLES_PER_BLOCK){
        is_valid_arr[threadIdx.x] = is_valid;
    }
    // if thread is responsible for a valid particle id, load that particle's data
    if(is_valid){
        has_left[threadIdx.x] = false;
        for(int i=0; i<4; ++i){
            state[i*PARTICLES_PER_BLOCK + threadIdx.x] = loc_arr[i];
        }

        // load shared dt, t, mu, dtmax
        block_dt[threadIdx.x] = dt[idx];
        block_mu[threadIdx.x] = mu[idx];
        block_t[threadIdx.x] = t[idx];
        block_dtmax[threadIdx.x] = dtmax[idx];

    }
    warp_sync();

    // if there exists a particle at t=0, which is a real particle, then keep tracing
    while(warp_count(block_t[threadIdx.x % PARTICLES_PER_BLOCK] == 0.0  && is_valid_arr[threadIdx.x % PARTICLES_PER_BLOCK]) > 0){
        // calculate the 7 Dormand-Prince 5 derivatives
        #pragma unroll 1
        for(int stage = 0; stage < 7; ++stage){
            dp5_one_step<double, id, false, false>(stage, x_temp, block_derivs, scratch, quadpts_arr, cell_index_start, shape_fun_vals,
                                block_t, block_dt, symmetry_exploited, state, block_mu, is_valid_arr, args...);
        }
        adjust_time<double, id, false>(block_t, block_dt, block_tmax, state,
            block_derivs, x_temp, has_left, block_dtmax, is_valid_arr,
            quadpts_arr, nullptr, WbaPointers{});
        // if the particle moved, write output and load the next particle that is needed
        if(threadIdx.x < PARTICLES_PER_BLOCK && is_valid_arr[threadIdx.x] && block_t[threadIdx.x] != 0.0){
            // write output for current particle
            out[5*idx] = block_t[threadIdx.x];
            for(int i=0; i<4; ++i){
                out[5*idx + i + 1] = state[i*PARTICLES_PER_BLOCK + threadIdx.x];
            }

            // load the next particle
            idx = atomicAdd(&next_particle_d, 1);
            if(idx < nparticles){
                loc_arr = init_pos + 4*idx;
                for(int i=0; i<4; ++i){
                    state[i*PARTICLES_PER_BLOCK + threadIdx.x] = loc_arr[i];
                }
                block_dt[threadIdx.x] = dt[idx];
                block_mu[threadIdx.x] = mu[idx];
                block_t[threadIdx.x] = t[idx];
                block_dtmax[threadIdx.x] = dtmax[idx];
                has_left[threadIdx.x] = false;
                symmetry_exploited[threadIdx.x] = false;
            } else {
                is_valid_arr[threadIdx.x] = false;
            }
        }

        warp_sync();
    }
    return;
}

template<RHS id, typename... Args>
vector<double> test_gpu_timestep(py::array_t<double> quad_pts, py::array_t<double> x1_range,
        py::array_t<double> x2_range, py::array_t<double> x3_range, py::array_t<double> loc_init, double m, double q, double vtotal, py::array_t<double> vtang,
        double tol, int nparticles, Args... args){
    if (nparticles < 0) {
        throw std::invalid_argument("nparticles must be non-negative");
    }
    double x1_range_ext[4];
    double x2_range_ext[4];
    double x3_range_ext[4];
    const int n_x1 = read_grid_range(x1_range, x1_range_ext, "x1_range");
    const int n_x2 = read_grid_range(x2_range, x2_range_ext, "x2_range");
    const int n_x3 = read_grid_range(x3_range, x3_range_ext, "x3_range");
    const size_t n_cells = checked_mul_size(checked_mul_size(static_cast<size_t>(n_x1), static_cast<size_t>(n_x2)), static_cast<size_t>(n_x3));
    const size_t n_x23_sz = checked_mul_size(static_cast<size_t>(64), n_cells);
    constexpr int n_interps = map_rhs_to_n_interpolants<id, false>();
    const size_t quad_count = checked_mul_size(n_x23_sz, static_cast<size_t>(n_interps));
    if (quad_count > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument(
            "the interpolant grid is too large for 32-bit indexing: "
            "n_cells * 64 * ncols must not exceed INT_MAX");
    }
    const int n_x23 = static_cast<int>(n_x23_sz);
    require_buffer(quad_pts, quad_count, "quad_pts", " must cover the interpolant grid");

    const size_t np = static_cast<size_t>(nparticles);
    constexpr size_t derivs_stride = static_cast<size_t>(7 * map_rhs_to_n_deriv_outputs<id, false>());
    const size_t setup_nblks_sz = (np + static_cast<size_t>(PARTICLES_PER_BLOCK - 1)) / static_cast<size_t>(PARTICLES_PER_BLOCK);
    const size_t setup_derivs_count = checked_mul_size(
        checked_mul_size(derivs_stride, setup_nblks_sz),
        static_cast<size_t>(PARTICLES_PER_BLOCK));
    const size_t out_count = checked_mul_size(static_cast<size_t>(5), np);
    if (out_count > static_cast<size_t>(std::numeric_limits<int>::max())
        || setup_derivs_count > static_cast<size_t>(std::numeric_limits<int>::max())
        || setup_nblks_sz > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("nparticles exceeds 32-bit kernel indexing");
    }
    require_buffer(loc_init, checked_mul_size(static_cast<size_t>(3), np), "loc_init", " must hold at least 3*nparticles elements");
    require_buffer(vtang, np, "vtang", " must hold at least nparticles elements");
    if (nparticles == 0) {
        return {};
    }

    const unsigned char* loc_bytes = static_cast<const unsigned char*>(loc_init.request().ptr);
    const unsigned char* vtang_bytes = static_cast<const unsigned char*>(vtang.request().ptr);
    std::vector<double> init_pos(checked_mul_size(static_cast<size_t>(4), np));
    // load initial conditions
    for (size_t i = 0; i < np; ++i) {
        double s, theta, zeta, vpar_val;
        std::memcpy(&s, loc_bytes + (3u * i + 0u) * sizeof(double), sizeof(double));
        std::memcpy(&theta, loc_bytes + (3u * i + 1u) * sizeof(double), sizeof(double));
        std::memcpy(&zeta, loc_bytes + (3u * i + 2u) * sizeof(double), sizeof(double));
        std::memcpy(&vpar_val, vtang_bytes + i * sizeof(double), sizeof(double));
        init_pos[4u * i + 0u] = s * cos(theta);
        init_pos[4u * i + 1u] = s * sin(theta);
        init_pos[4u * i + 2u] = zeta;
        init_pos[4u * i + 3u] = vpar_val;
    }

    // precompute inverse grid sizes
    x1_range_ext[3] = (x1_range_ext[2] - 1) / (x1_range_ext[1] - x1_range_ext[0]);
    x2_range_ext[3] = (x2_range_ext[2] - 1) / (x2_range_ext[1] - x2_range_ext[0]);
    x3_range_ext[3] = (x3_range_ext[2] - 1) / (x3_range_ext[1] - x3_range_ext[0]);

    double grid_ranges[12];
    for(int i=0; i<4; ++i){
        grid_ranges[i] = x1_range_ext[i];
        grid_ranges[4 + i] = x2_range_ext[i];
        grid_ranges[8 + i] = x3_range_ext[i];
    }

    upload_grid_ranges(grid_ranges);
    cuda_throw(cudaMemcpyToSymbol(mass_d, &m, sizeof(double)), "cudaMemcpyToSymbol(mass_d)");
    cuda_throw(cudaMemcpyToSymbol(charge_d, &q, sizeof(double)), "cudaMemcpyToSymbol(charge_d)");
    cuda_throw(cudaMemcpyToSymbol(atol_d, &tol, sizeof(double)), "cudaMemcpyToSymbol(atol_d)");
    cuda_throw(cudaMemcpyToSymbol(rtol_d, &tol, sizeof(double)), "cudaMemcpyToSymbol(rtol_d)");
    cuda_throw(cudaMemcpyToSymbol(v_total_d, &vtotal, sizeof(double)), "cudaMemcpyToSymbol(v_total_d)");

    cuda_throw(cudaMemcpyToSymbol(n_x2_d, &n_x2, sizeof(int)), "cudaMemcpyToSymbol(n_x2_d)");
    cuda_throw(cudaMemcpyToSymbol(n_x3_d, &n_x3, sizeof(int)), "cudaMemcpyToSymbol(n_x3_d)");
    cuda_throw(cudaMemcpyToSymbol(n_x23_d, &n_x23, sizeof(int)), "cudaMemcpyToSymbol(n_x23_d)");

    LaunchDeviceBuffer<double> init_pos_d;
    init_pos_d.upload(init_pos.data(), init_pos.size(), "uploading init_pos_d");

    LaunchDeviceBuffer<double> quadpts_d;
    quadpts_d.upload(create_array(quad_pts), static_cast<size_t>(quad_pts.size()), "uploading quadpts_d");

    std::vector<double> mu_init(np, -1.0);
    LaunchDeviceBuffer<double> mu_d;
    mu_d.upload(mu_init.data(), np, "uploading mu_d");

    LaunchDeviceBuffer<double> t_d;
    t_d.allocate(np, "allocating t_d");
    cuda_throw(cudaMemset(t_d.get(), 0, np * sizeof(double)), "clearing t_d");

    // scratch workspaces
    std::vector<double> dt_init(np, double(-1.0));
    LaunchDeviceBuffer<double> dt_d;
    dt_d.upload(dt_init.data(), np, "uploading dt_d");

    std::vector<double> tmax_init(np, double(1e-2));
    LaunchDeviceBuffer<double> tmax_d;
    tmax_d.upload(tmax_init.data(), np, "uploading tmax_d");

    LaunchDeviceBuffer<double> dtmax_d;
    dtmax_d.allocate(np, "allocating dtmax_d");

    LaunchDeviceBuffer<double> out_d;
    out_d.allocate(out_count, "allocating out_d");

    // launch params
    int nthreads = THREADS_PER_BLOCK;
    int setup_nblks = static_cast<int>(setup_nblks_sz);

    // compute maximum number of blocks for a single wave for persistent threads
    int dev = 0;
    cuda_throw(cudaGetDevice(&dev), "cudaGetDevice");
    int numSMs = 0;
    cuda_throw(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev), "cudaDeviceGetAttribute");
    int blocks_per_sm = 0;
    cuda_throw(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm,
        test_gpu_timestep_kernel<id, Args...>, THREADS_PER_BLOCK, 0), "cudaOccupancyMaxActiveBlocksPerMultiprocessor");
    const size_t nblks_sz = std::max(checked_mul_size(static_cast<size_t>(blocks_per_sm), static_cast<size_t>(numSMs)), static_cast<size_t>(1));
    const size_t scratch_nblks_sz = std::max(setup_nblks_sz, nblks_sz);
    const size_t derivs_count = checked_mul_size(
        checked_mul_size(derivs_stride, scratch_nblks_sz),
        static_cast<size_t>(PARTICLES_PER_BLOCK));
    if (derivs_count > static_cast<size_t>(std::numeric_limits<int>::max())
        || checked_mul_size(nblks_sz, static_cast<size_t>(PARTICLES_PER_BLOCK)) > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("launch grid exceeds 32-bit kernel indexing");
    }
    int nblks = static_cast<int>(nblks_sz);
    LaunchDeviceBuffer<double> derivs_d;
    derivs_d.allocate(derivs_count, "allocating derivs_d");

    setup_kernel<double, id, false><<<setup_nblks, nthreads>>>(init_pos_d.get(), quadpts_d.get(), mu_d.get(), dt_d.get(), dtmax_d.get(),
                                            t_d.get(), static_cast<double*>(nullptr), derivs_d.get(), nparticles, args...);
    cuda_throw(cudaPeekAtLastError(), "launching setup_kernel");

    // initialize global counter
    int n_total_threads = nblks * PARTICLES_PER_BLOCK;
    cuda_throw(cudaMemcpyToSymbol(next_particle_d, &n_total_threads, sizeof(int)), "cudaMemcpyToSymbol(next_particle_d)");
    test_gpu_timestep_kernel<id><<<nblks, nthreads>>>(out_d.get(), init_pos_d.get(), quadpts_d.get(), derivs_d.get(), mu_d.get(),
        tmax_d.get(), t_d.get(), dt_d.get(), dtmax_d.get(), nparticles, args...);

    cuda_throw(cudaPeekAtLastError(), "launching test_gpu_timestep_kernel");
    cuda_throw(cudaDeviceSynchronize(), "synchronizing test_gpu_timestep_kernel");

    vector<double> particle_output(out_count);
    cuda_throw(cudaMemcpy(particle_output.data(), out_d.get(), out_count * sizeof(double), cudaMemcpyDeviceToHost),
        "copying test_gpu_timestep output");

    return particle_output;
}

vector<double> test_timestep_cartesian(py::array_t<double> quad_pts, py::array_t<double> x1_range,
        py::array_t<double> x2_range, py::array_t<double> x3_range, py::array_t<double> loc_init, double m, double q, double vtotal, py::array_t<double> vtang,
        double tol, int nparticles){
    // restore the default on every exit so later launches are unaffected
    struct RestoreRescale {
        ~RestoreRescale() {
            const bool restore = true;
            cudaMemcpyToSymbol(rescale_abstol_var_d, &restore, sizeof(bool));
        }
    } restore_rescale;
    bool rescale_abstol_var = false;
    gpuErrchk(cudaMemcpyToSymbol(rescale_abstol_var_d, &rescale_abstol_var, sizeof(bool)) );
    return test_gpu_timestep<RHS::GC_CartesianVacuum>(quad_pts, x1_range, x2_range, x3_range, loc_init, m, q, vtotal, vtang, tol, nparticles);
}

vector<double> test_timestep_boozer(py::array_t<double> quad_pts, py::array_t<double> x1_range,
        py::array_t<double> x2_range, py::array_t<double> x3_range, py::array_t<double> loc_init, double m, double q, double vtotal, py::array_t<double> vtang,
        double tol, double psi0, int nparticles, bool vacuum){

    gpuErrchk(cudaMemcpyToSymbol(psi0_d, &psi0, sizeof(double)));
    double inv_psi0_charge = 1.0 / (psi0*q);
    gpuErrchk(cudaMemcpyToSymbol(inv_psi0_charge_d, &inv_psi0_charge, sizeof(double)));
    double inv_psi0 = 1.0 / psi0;
    gpuErrchk(cudaMemcpyToSymbol(inv_psi0_d, &inv_psi0, sizeof(double)));

    vector<double> particle_output;
    if (vacuum) {
        particle_output = test_gpu_timestep<RHS::GC_BoozerVacuum>(quad_pts, x1_range, x2_range, x3_range, loc_init, m, q, vtotal, vtang, tol, nparticles);
    } else {
        particle_output = test_gpu_timestep<RHS::GC_Boozer>(quad_pts, x1_range, x2_range, x3_range, loc_init, m, q, vtotal, vtang, tol, nparticles);
    }

    for(int i=0; i<nparticles; ++i){
        double x1 = particle_output[5*i + 1];
        double x2 = particle_output[5*i + 2];
        double s = sqrt(x1*x1 + x2*x2);
        double theta = atan2(x2, x1);

        particle_output[5*i] = particle_output[5*i];
        particle_output[5*i+1] = s;
        particle_output[5*i+2] = theta;
        particle_output[5*i+3] = particle_output[5*i+3];
        particle_output[5*i+4] = particle_output[5*i+4];
    }

    return particle_output;
}

template<RHS id>
static void validate_test_timestep_inputs(py::array_t<double> const& quad_pts,
        py::array_t<double> const& x1_range, py::array_t<double> const& x2_range,
        py::array_t<double> const& x3_range, py::array_t<double> const& loc_init,
        py::array_t<double> const& vtang, int nparticles)
{
    if (nparticles < 0) {
        throw std::invalid_argument("nparticles must be non-negative");
    }
    double x1_range_ext[4];
    double x2_range_ext[4];
    double x3_range_ext[4];
    const int n_x1 = read_grid_range(x1_range, x1_range_ext, "x1_range");
    const int n_x2 = read_grid_range(x2_range, x2_range_ext, "x2_range");
    const int n_x3 = read_grid_range(x3_range, x3_range_ext, "x3_range");
    const size_t n_cells = checked_mul_size(checked_mul_size(static_cast<size_t>(n_x1), static_cast<size_t>(n_x2)), static_cast<size_t>(n_x3));
    const size_t n_x23_sz = checked_mul_size(static_cast<size_t>(64), n_cells);
    constexpr int n_interps = map_rhs_to_n_interpolants<id, false>();
    const size_t quad_count = checked_mul_size(n_x23_sz, static_cast<size_t>(n_interps));
    if (quad_count > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument(
            "the interpolant grid is too large for 32-bit indexing: "
            "n_cells * 64 * ncols must not exceed INT_MAX");
    }
    require_buffer(quad_pts, quad_count, "quad_pts", " must cover the interpolant grid");

    const size_t np = static_cast<size_t>(nparticles);
    constexpr size_t derivs_stride = static_cast<size_t>(7 * map_rhs_to_n_deriv_outputs<id, false>());
    const size_t setup_nblks_sz = (np + static_cast<size_t>(PARTICLES_PER_BLOCK - 1)) / static_cast<size_t>(PARTICLES_PER_BLOCK);
    const size_t setup_derivs_count = checked_mul_size(
        checked_mul_size(derivs_stride, setup_nblks_sz),
        static_cast<size_t>(PARTICLES_PER_BLOCK));
    const size_t out_count = checked_mul_size(static_cast<size_t>(5), np);
    if (out_count > static_cast<size_t>(std::numeric_limits<int>::max())
        || setup_derivs_count > static_cast<size_t>(std::numeric_limits<int>::max())
        || setup_nblks_sz > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("nparticles exceeds 32-bit kernel indexing");
    }
    require_buffer(loc_init, checked_mul_size(static_cast<size_t>(3), np), "loc_init", " must hold at least 3*nparticles elements");
    require_buffer(vtang, np, "vtang", " must hold at least nparticles elements");
}

vector<double> test_timestep_saw(py::array_t<double> quad_pts, py::array_t<double> x1_range, py::array_t<double> x2_range, py::array_t<double> x3_range,
        py::array_t<double> saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<double> saw_phihats, int saw_nharmonics,
        py::array_t<double> loc_init, double m, double q, double v_total, py::array_t<double> vtang, py::array_t<double> time,
        double tol, double psi0, int nparticles,
        std::optional<py::array_t<double>> saw_phases){
    prepare_saw_tables<double>(saw_omega, saw_phases, saw_srange, saw_m, saw_n, saw_phihats, saw_nharmonics, false);
    validate_test_timestep_inputs<RHS::GC_BoozerVacuumSAW>(
        quad_pts, x1_range, x2_range, x3_range, loc_init, vtang, nparticles);
    if (nparticles == 0) {
        return {};
    }
    SawDeviceTables<double> saw = prepare_saw_tables<double>(saw_omega, saw_phases,
        saw_srange, saw_m, saw_n, saw_phihats, saw_nharmonics, true);
    upload_psi0(psi0, q, false);
    vector<double> particle_output = test_gpu_timestep<RHS::GC_BoozerVacuumSAW>(quad_pts, x1_range, x2_range, x3_range, loc_init, m, q, v_total, vtang, tol, nparticles,
                                                                        saw.params.get(), saw.m.get(), saw.n.get(), saw.phihats.get(), saw_nharmonics);
    for(int i=0; i<nparticles; ++i){
        double x1 = particle_output[5*i + 1];
        double x2 = particle_output[5*i + 2];
        double s = sqrt(x1*x1 + x2*x2);
        double theta = atan2(x2, x1);

        particle_output[5*i+1] = s;
        particle_output[5*i+2] = theta;
    }

    return particle_output;
}

vector<double> test_timestep_saw_nok(py::array_t<double> quad_pts, py::array_t<double> x1_range, py::array_t<double> x2_range, py::array_t<double> x3_range,
        py::array_t<double> saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<double> saw_phihats, int saw_nharmonics,
        py::array_t<double> loc_init, double m, double q, double v_total, py::array_t<double> vtang, py::array_t<double> time,
        double tol, double psi0, int nparticles,
        std::optional<py::array_t<double>> saw_phases){
    prepare_saw_tables<double>(saw_omega, saw_phases, saw_srange, saw_m, saw_n, saw_phihats, saw_nharmonics, false);
    validate_test_timestep_inputs<RHS::GC_BoozerNoKSAW>(
        quad_pts, x1_range, x2_range, x3_range, loc_init, vtang, nparticles);
    if (nparticles == 0) {
        return {};
    }
    SawDeviceTables<double> saw = prepare_saw_tables<double>(saw_omega, saw_phases,
        saw_srange, saw_m, saw_n, saw_phihats, saw_nharmonics, true);
    upload_psi0(psi0, q, false);
    vector<double> particle_output = test_gpu_timestep<RHS::GC_BoozerNoKSAW>(quad_pts, x1_range, x2_range, x3_range, loc_init, m, q, v_total, vtang, tol, nparticles,
                                                                        saw.params.get(), saw.m.get(), saw.n.get(), saw.phihats.get(), saw_nharmonics);
    for(int i=0; i<nparticles; ++i){
        double x1 = particle_output[5*i + 1];
        double x2 = particle_output[5*i + 2];
        double s = sqrt(x1*x1 + x2*x2);
        double theta = atan2(x2, x1);

        particle_output[5*i+1] = s;
        particle_output[5*i+2] = theta;
    }

    return particle_output;
}

// ---------------------------------------------------------------------------
// FP64 symplectic Boozer tracer in canonical coordinates (s, theta, zeta,
// p_zeta).  One thread integrates one particle; the table evaluation reuses
// the scalar WBA helpers above and therefore the P5 1D-flux fast path.
// ---------------------------------------------------------------------------
struct SymplFieldVals {
    double Atheta, Azeta, htheta, hzeta, modB, G, I, iota, psip;
    double dAtheta[3], dAzeta[3], dhtheta[3], dhzeta[3], dmodB[3];
    double vpar, H, ptheta;
    double dvpar[4], dH[4], dptheta[4];
};

struct SymplConfig {
    double m, q, vtotal, psi0, dt, dt_save, roottol;
    double s_min, s_max;
    int max_hits, max_save_pts, n_phases, n_vpars;
    bool phases_stop, vpars_stop, forget_exact_path, predictor_step;
    bool stop_on_max_hits;
};

struct SymplWall {
    bool hit;
    double u;
    int bound;  // -1 = s_max, -2 = s_min
};

struct SymplEvent {
    bool found;
    bool overflow;
    double u;
    int type;   // [0, n_phases) phases, [n_phases, n_phases+n_vpars) vpars
};

template <bool vacuum>
__device__ __forceinline__ void sympl_eval_field(
    const double* __restrict__ quadpts, const double* __restrict__ psip_cells,
    double s, double theta, double zeta, SymplFieldVals& f)
{
    constexpr int ncols = vacuum ? 6 : 12;
    const double two_pi = 2.0 * M_PI;
    const double inv_two_pi = 1.0 / (2.0 * M_PI);

    // Stellarator symmetry folding: dmodB/dtheta and dmodB/dzeta are odd,
    // every other field quantity is even.
    const double th = wrap_periodic_T(theta, two_pi, inv_two_pi);
    const bool sym = (th > M_PI);
    const double th_fold = sym ? (two_pi - th) : th;
    const double period = grid_ranges_d[9];
    const double z = wrap_periodic_T(zeta, period, inv_grid_end_d[2]);
    double z_fold = sym ? (period - z) : z;
    if (z_fold >= period) z_fold = 0.0;

    const WbaScalarAxis ax = wba_axis_weights(s, 0);
    const WbaScalarAxis ay = wba_axis_weights(th_fold, 1);
    const WbaScalarAxis az = wba_axis_weights(z_fold, 2);
    const double* wx = ax.w;
    const double* wy = ay.w;
    const double* wz = az.w;
    const int cell_idx = ax.cell * n_x2_d * n_x3_d
                       + ay.cell * n_x3_d + az.cell;
    const unsigned int mask_1d = flux_1d_mask_d;

    f.modB = wba_sum_3d(quadpts, ncols, cell_idx, 0, wx, wy, wz);
    f.dmodB[0] = wba_sum_3d(quadpts, ncols, cell_idx, 1, wx, wy, wz);
    f.dmodB[1] = wba_sum_3d(quadpts, ncols, cell_idx, 2, wx, wy, wz);
    f.dmodB[2] = wba_sum_3d(quadpts, ncols, cell_idx, 3, wx, wy, wz);
    f.G = (mask_1d & (1u << 4))
        ? wba_sum_1d(quadpts, ncols, ax.cell, 4, wx)
        : wba_sum_3d(quadpts, ncols, cell_idx, 4, wx, wy, wz);
    if (sym) {
        f.dmodB[1] = -f.dmodB[1];
        f.dmodB[2] = -f.dmodB[2];
    }

    double dGds, I, dIds, iota;
    if constexpr (vacuum) {
        dGds = 0.0;
        I = 0.0;
        dIds = 0.0;
        iota = (mask_1d & (1u << 5))
            ? wba_sum_1d(quadpts, ncols, ax.cell, 5, wx)
            : wba_sum_3d(quadpts, ncols, cell_idx, 5, wx, wy, wz);
    } else {
        dGds = (mask_1d & (1u << 5))
            ? wba_sum_1d(quadpts, ncols, ax.cell, 5, wx)
            : wba_sum_3d(quadpts, ncols, cell_idx, 5, wx, wy, wz);
        I = (mask_1d & (1u << 6))
            ? wba_sum_1d(quadpts, ncols, ax.cell, 6, wx)
            : wba_sum_3d(quadpts, ncols, cell_idx, 6, wx, wy, wz);
        dIds = (mask_1d & (1u << 7))
            ? wba_sum_1d(quadpts, ncols, ax.cell, 7, wx)
            : wba_sum_3d(quadpts, ncols, cell_idx, 7, wx, wy, wz);
        iota = (mask_1d & (1u << 8))
            ? wba_sum_1d(quadpts, ncols, ax.cell, 8, wx)
            : wba_sum_3d(quadpts, ncols, cell_idx, 8, wx, wy, wz);
    }
    // Match CPU SymplField: psip(s) and iota(s) are interpolated from separate
    // splines (O(h^3) consistency gap between d(psip)/ds and iota*psi0 on the
    // discrete grid, vanishing with table refinement).
    f.psip = wba_sum_cells(psip_cells, ax.cell, wx);

    const double psi0 = psi0_d;
    f.Atheta = s * psi0;
    f.Azeta = -f.psip;
    f.dAtheta[0] = psi0;
    f.dAzeta[0] = -iota * psi0;
    #pragma unroll
    for (int i = 1; i < 3; ++i) {
        f.dAtheta[i] = 0.0;
        f.dAzeta[i] = 0.0;
    }

    const double modB2 = f.modB * f.modB;
    f.I = I;
    f.iota = iota;
    f.htheta = I / f.modB;
    f.hzeta = f.G / f.modB;
    f.dhtheta[0] = dIds / f.modB - I * f.dmodB[0] / modB2;
    f.dhzeta[0] = dGds / f.modB - f.G * f.dmodB[0] / modB2;
    #pragma unroll
    for (int i = 1; i < 3; ++i) {
        f.dhtheta[i] = -I * f.dmodB[i] / modB2;
        f.dhzeta[i] = -f.G * f.dmodB[i] / modB2;
    }
}

__device__ __forceinline__ void sympl_derivatives(
    SymplFieldVals& f, double pzeta, double m, double q, double mu,
    double vnorm, double tnorm)
{
    const double hzeta = f.hzeta;
    f.vpar = (pzeta * m * vnorm * tnorm - q * f.Azeta / vnorm)
           / (hzeta * m);
    f.H = 0.5 * f.vpar * f.vpar + mu * f.modB / (vnorm * vnorm);
    f.ptheta = (m * f.htheta * f.vpar + q * f.Atheta / vnorm)
             / (m * vnorm * tnorm);

    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        f.dvpar[i] = -q * f.dAzeta[i] / (vnorm * hzeta * m)
                   - (f.vpar / hzeta) * f.dhzeta[i];
    }
    f.dvpar[3] = vnorm * tnorm / hzeta;

    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        f.dH[i] = f.vpar * f.dvpar[i] + mu * f.dmodB[i] / (vnorm * vnorm);
    }
    f.dH[3] = f.vpar * f.dvpar[3];

    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        f.dptheta[i] = (m * f.dvpar[i] * f.htheta
                      + m * f.vpar * f.dhtheta[i]
                      + q * f.dAtheta[i] / vnorm)
                     / (m * vnorm * tnorm);
    }
    f.dptheta[3] = (m * f.htheta * f.dvpar[3]) / (m * vnorm * tnorm);
}

__device__ __forceinline__ void sympl_rates(
    const SymplFieldVals& f, double vnorm, double tnorm, double* dy)
{
    const double dsdtau = (-f.dH[1] + f.dptheta[3] * f.dH[2]
                         - f.dptheta[2] * f.dH[3]) / f.dptheta[0];
    const double dthdtau = f.dH[0] / f.dptheta[0];
    const double dzedtau = (f.vpar * tnorm * vnorm
                          - dthdtau * f.htheta) / f.hzeta;
    const double dpzdtau = -f.dH[2] + f.dH[0] * f.dptheta[2] / f.dptheta[0];
    dy[0] = dsdtau;
    dy[1] = dthdtau;
    dy[2] = dzedtau;
    dy[3] = f.dvpar[0] * dsdtau + f.dvpar[1] * dthdtau
          + f.dvpar[2] * dzedtau + f.dvpar[3] * dpzdtau;
}

template <bool vacuum>
__device__ __forceinline__ void sympl_residual(
    const double* __restrict__ quadpts, const double* __restrict__ psip_cells,
    double s_try, double pz_try, double theta_old, double zeta_old,
    double ptheta_old, double pz_old, double dtau,
    double m, double q, double mu, double vnorm, double tnorm,
    double& f0, double& f1)
{
    // Keep the table coordinate inside the range wba_axis_weights can index;
    // a Newton trial that leaves it this far is a clean failure, not garbage.
    if (!isfinite(s_try) || fabs(s_try) > 1e6) {
        f0 = NAN;
        f1 = NAN;
        return;
    }
    SymplFieldVals f;
    sympl_eval_field<vacuum>(quadpts, psip_cells, s_try, theta_old, zeta_old, f);
    sympl_derivatives(f, pz_try, m, q, mu, vnorm, tnorm);

    const double s_norm = fmax(fabs(s_try), 1e-12);
    const double norm = q * (s_norm * psi0_d) / (m * vnorm * vnorm * tnorm);
    const double inv_norm2 = 1.0 / (norm * norm);
    f0 = (f.dptheta[0] * (f.ptheta - ptheta_old)
        + dtau * (f.dH[1] * f.dptheta[0] - f.dH[0] * f.dptheta[1]))
       * inv_norm2;
    f1 = (f.dptheta[0] * (pz_try - pz_old)
        + dtau * (f.dH[2] * f.dptheta[0] - f.dH[0] * f.dptheta[2]))
       * inv_norm2;
}

template <bool vacuum>
__device__ __forceinline__ bool sympl_newton(
    const double* __restrict__ quadpts, const double* __restrict__ psip_cells,
    double theta_old, double zeta_old, double ptheta_old, double pz_old,
    double dtau, double m, double q, double mu, double vnorm, double tnorm,
    double roottol, double& s, double& pz)
{
    double f0, f1;
    sympl_residual<vacuum>(quadpts, psip_cells, s, pz, theta_old, zeta_old,
        ptheta_old, pz_old, dtau, m, q, mu, vnorm, tnorm, f0, f1);
    double res = fabs(f0) + fabs(f1);
    int iter = 0;
    while (isfinite(res) && res >= roottol && iter < 50) {
        const double s_cur = s;
        const double pz_cur = pz;
        const double hs = 1.4901161193847656e-8 * fmax(1.0, fabs(s_cur));
        const double hp = 1.4901161193847656e-8 * fmax(1.0, fabs(pz_cur));

        double f0s, f1s, f0p, f1p;
        sympl_residual<vacuum>(quadpts, psip_cells, s_cur + hs, pz_cur,
            theta_old, zeta_old, ptheta_old, pz_old, dtau, m, q, mu,
            vnorm, tnorm, f0s, f1s);
        sympl_residual<vacuum>(quadpts, psip_cells, s_cur, pz_cur + hp,
            theta_old, zeta_old, ptheta_old, pz_old, dtau, m, q, mu,
            vnorm, tnorm, f0p, f1p);

        const double J00 = (f0s - f0) / hs;
        const double J10 = (f1s - f1) / hs;
        const double J01 = (f0p - f0) / hp;
        const double J11 = (f1p - f1) / hp;
        const double det = fma(J00, J11, -J01 * J10);
        if (!isfinite(det) || det == 0.0) return false;

        const double ds = (-f0 * J11 + J01 * f1) / det;
        const double dp = (-f1 * J00 + J10 * f0) / det;
        if (!isfinite(ds) || !isfinite(dp)) return false;

        bool accepted = false;
        double alpha = 1.0;
        #pragma unroll 1
        for (int halving = 0; halving <= 8; ++halving) {
            const double s_try = s_cur + alpha * ds;
            const double pz_try = pz_cur + alpha * dp;
            double t0, t1;
            sympl_residual<vacuum>(quadpts, psip_cells, s_try, pz_try,
                theta_old, zeta_old, ptheta_old, pz_old, dtau, m, q, mu,
                vnorm, tnorm, t0, t1);
            const double tres = fabs(t0) + fabs(t1);
            if (isfinite(tres) && (tres < res || tres < roottol)) {
                s = s_try;
                pz = pz_try;
                f0 = t0;
                f1 = t1;
                res = tres;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if (!accepted) return false;
        ++iter;
    }
    return isfinite(s) && isfinite(pz) && isfinite(res) && res < roottol;
}

__device__ __forceinline__ double sympl_dmul_rn(double a, double b)
{
#ifdef __CUDA_ARCH__
    return __dmul_rn(a, b);
#else
    volatile double prod = a * b;
    return prod;
#endif
}

__device__ __forceinline__ double sympl_dadd_rn(double a, double b)
{
#ifdef __CUDA_ARCH__
    return __dadd_rn(a, b);
#else
    volatile double sum = a + b;
    return sum;
#endif
}

__device__ __forceinline__ void sympl_hermite_coeffs_from_slopes(
    double dy, double m0, double m1, double& c2, double& c3)
{
    const double two_m0 = sympl_dmul_rn(2.0, m0);
    const double two_dy = sympl_dmul_rn(2.0, dy);
    c2 = sympl_dmul_rn(3.0, dy) - sympl_dadd_rn(two_m0, m1);
    c3 = sympl_dadd_rn(m0, m1) - two_dy;
}

__device__ __forceinline__ void sympl_hermite_coeffs(
    double y0, double dy0, double y1, double dy1, double dtau,
    double& m0, double& c2, double& c3)
{
    m0 = sympl_dmul_rn(dtau, dy0);
    const double m1 = sympl_dmul_rn(dtau, dy1);
    sympl_hermite_coeffs_from_slopes(y1 - y0, m0, m1, c2, c3);
}

__device__ __forceinline__ double sympl_hermite_eval(
    double u, double y0, double dy0, double y1, double dy1, double dtau)
{
    if (u == 0.0) return y0;
    if (u == 1.0) return y1;
    const double m0 = sympl_dmul_rn(dtau, dy0);
    const double m1 = sympl_dmul_rn(dtau, dy1);
    if (y0 == y1 && m0 == 0.0 && m1 == 0.0) return y0;
    double c2, c3;
    sympl_hermite_coeffs_from_slopes(y1 - y0, m0, m1, c2, c3);
    return y0 + u * (m0 + u * (c2 + u * c3));
}

struct SymplExtrema {
    double r0;
    double r1;
    int n_roots;
};

// Compute the <= 2 real roots of c1 + 2*c2*u + 3*c3*u^2 = 0 in (u_lo, u_hi)
// in scalar registers (zero local stack frame).
__device__ __forceinline__ SymplExtrema sympl_cubic_extrema(
    double c1, double c2, double c3, double u_lo, double u_hi)
{
    SymplExtrema ex{-1.0, -1.0, 0};
    const double a = 3.0 * c3;
    const double b = 2.0 * c2;
    const double c = c1;
    const double scale = fmax(fabs(a), fmax(fabs(b), fabs(c)));
    if (scale > 0.0 && isfinite(scale)) {
        const double as = a / scale;
        const double bs = b / scale;
        const double cs = c / scale;
        if (as != 0.0) {
            const double disc = fma(bs, bs, -4.0 * as * cs);
            if (disc >= 0.0) {
                const double sq = sqrt(disc);
                double x0, x1;
                if (bs != 0.0) {
                    const double q_root = -0.5 * (bs + copysign(sq, bs));
                    x0 = q_root / as;
                    x1 = (q_root != 0.0) ? (cs / q_root) : (-bs / as);
                } else {
                    const double r = sq / (2.0 * fabs(as));
                    x0 = -r;
                    x1 = r;
                }
                if (x0 > x1) {
                    const double tmp = x0;
                    x0 = x1;
                    x1 = tmp;
                }
                if (x0 > u_lo && x0 < u_hi) {
                    ex.r0 = x0;
                    ex.n_roots = 1;
                }
                if (x1 > u_lo && x1 < u_hi && (!ex.n_roots || x1 > ex.r0)) {
                    if (!ex.n_roots) {
                        ex.r0 = x1;
                        ex.n_roots = 1;
                    } else {
                        ex.r1 = x1;
                        ex.n_roots = 2;
                    }
                }
            }
        } else if (bs != 0.0) {
            const double x = -cs / bs;
            if (x > u_lo && x < u_hi) {
                ex.r0 = x;
                ex.n_roots = 1;
            }
        }
    }
    return ex;
}

__device__ __forceinline__ double sympl_seg_pt(
    const SymplExtrema& ex, int idx, double u_lo, double u_hi)
{
    if (idx == 0) return u_lo;
    if (idx == 1) return (ex.n_roots > 0) ? ex.r0 : u_hi;
    if (idx == 2) return (ex.n_roots > 1) ? ex.r1 : u_hi;
    return u_hi;
}

__device__ __forceinline__ SymplWall sympl_find_wall(
    double s0, double ds0, double s1, double ds1, double dtau, double u_end,
    double s_min, double s_max)
{
    SymplWall wall{false, 0.0, 0};
    if (s0 >= s_max) {
        wall.hit = true;
        wall.u = 0.0;
        wall.bound = -1;
        return wall;
    }
    if (s0 <= s_min) {
        wall.hit = true;
        wall.u = 0.0;
        wall.bound = -2;
        return wall;
    }

    double c1, c2, c3;
    sympl_hermite_coeffs(s0, ds0, s1, ds1, dtau, c1, c2, c3);

    const SymplExtrema ex = sympl_cubic_extrema(c1, c2, c3, 0.0, u_end);
    for (int seg = 0; seg <= ex.n_roots; ++seg) {
        const double u_prev = sympl_seg_pt(ex, seg, 0.0, u_end);
        const double u_next = sympl_seg_pt(ex, seg + 1, 0.0, u_end);
        const double s_next = sympl_hermite_eval(
            u_next, s0, ds0, s1, ds1, dtau);
        const bool upper = (s_next >= s_max);
        const bool lower = (s_next <= s_min);
        if (upper || lower) {
            double lo = u_prev;
            double hi = u_next;
            #pragma unroll 1
            for (int it = 0; it < 120; ++it) {
                const double mid = 0.5 * (lo + hi);
                if (mid == lo || mid == hi) break;
                const double sm = sympl_hermite_eval(
                    mid, s0, ds0, s1, ds1, dtau);
                const bool out = upper ? (sm >= s_max) : (sm <= s_min);
                if (out) hi = mid;
                else lo = mid;
            }
            wall.hit = true;
            wall.u = hi;
            wall.bound = upper ? -1 : -2;
            return wall;
        }
    }
    return wall;
}

__device__ __forceinline__ double sympl_phase_value(
    double u, double nz, double mt, double omega,
    double t_step_start, double dt_phys, double dtau,
    double th0, double dth0, double th1, double dth1,
    double ze0, double dze0, double ze1, double dze1)
{
    const double th = sympl_hermite_eval(u, th0, dth0, th1, dth1, dtau);
    const double ze = sympl_hermite_eval(u, ze0, dze0, ze1, dze1, dtau);
    const double t = t_step_start + u * dt_phys;
    return nz * ze + mt * th - omega * t;
}

__device__ __forceinline__ void sympl_consider_event(
    SymplEvent& best, double u, int type, double u_end,
    double prev_u, int prev_type)
{
    if (!isfinite(u) || u < 0.0 || u > u_end) return;
    if (u < prev_u) return;
    if (u == prev_u && type <= prev_type) return;
    if (!best.found || u < best.u
        || (u == best.u && type < best.type)) {
        best.found = true;
        best.u = u;
        best.type = type;
    }
}

__device__ __forceinline__ SymplEvent sympl_next_event(
    const double* __restrict__ phases, const double* __restrict__ n_zetas,
    const double* __restrict__ m_thetas, const double* __restrict__ omegas,
    const double* __restrict__ vpars, int n_phases, int n_vpars,
    bool check_phases, bool check_vpars,
    double prev_u, int prev_type, double u_end,
    double t_step_start, double dt_phys, double dtau, double vnorm,
    double th0, double dth0, double th1, double dth1,
    double ze0, double dze0, double ze1, double dze1,
    double vp0, double dvp0, double vp1, double dvp1)
{
    SymplEvent best{false, false, 0.0, 0};
    const double two_pi = 2.0 * M_PI;
    // Keep phase index k strictly below 2^52 so k is exact in float64.
    // Note: phase timing resolution already degrades above |p| ~ 1e15 rad
    // (ulp(p) >= 0.125 rad, reaching 4.0 rad near |k| = 4.5e15); any sub-ULP
    // period collapse at u_hit is caught below and reported as stop_status -3.
    constexpr long long k_safe_limit = 4500000000000000LL;

    bool has_overflow = false;
    double overflow_u = u_end + 1.0;
    auto record_overflow = [&](double u_ov) {
        if (!isfinite(u_ov) || u_ov < 0.0) u_ov = 0.0;
        if (!has_overflow || u_ov < overflow_u) {
            has_overflow = true;
            overflow_u = u_ov;
        }
    };

    if (check_phases && n_phases > 0) {
        double dth_c1, dth_c2, dth_c3;
        sympl_hermite_coeffs(th0, dth0, th1, dth1, dtau, dth_c1, dth_c2, dth_c3);
        double dze_c1, dze_c2, dze_c3;
        sympl_hermite_coeffs(ze0, dze0, ze1, dze1, dtau, dze_c1, dze_c2, dze_c3);

        for (int i = 0; i < n_phases; ++i) {
            const double phase = __ldg(phases + i);
            const double nz = __ldg(n_zetas + i);
            const double mt = __ldg(m_thetas + i);
            const double omega = __ldg(omegas + i);

            const double c1 = nz * dze_c1 + mt * dth_c1 - omega * dt_phys;
            const double c2 = nz * dze_c2 + mt * dth_c2;
            const double c3 = nz * dze_c3 + mt * dth_c3;
            const SymplExtrema ex = sympl_cubic_extrema(
                c1, c2, c3, 0.0, u_end);

            for (int seg = 0; seg <= ex.n_roots; ++seg) {
                const double u_a = sympl_seg_pt(ex, seg, 0.0, u_end);
                const double u_b = sympl_seg_pt(ex, seg + 1, 0.0, u_end);
                if (u_b <= u_a || u_b < prev_u
                    || (u_b == prev_u && i <= prev_type)) {
                    continue;
                }
                const double u_lo = (prev_u > u_a) ? prev_u : u_a;
                const double p_a = sympl_phase_value(u_a, nz, mt, omega,
                    t_step_start, dt_phys, dtau, th0, dth0, th1, dth1,
                    ze0, dze0, ze1, dze1);
                const double p_b = sympl_phase_value(u_b, nz, mt, omega,
                    t_step_start, dt_phys, dtau, th0, dth0, th1, dth1,
                    ze0, dze0, ze1, dze1);
                const double p_lo = sympl_phase_value(u_lo, nz, mt, omega,
                    t_step_start, dt_phys, dtau, th0, dth0, th1, dth1,
                    ze0, dze0, ze1, dze1);
                const double q_a = (p_a - phase) / two_pi;
                const double q_b = (p_b - phase) / two_pi;
                const double q_lo = (p_lo - phase) / two_pi;
                if (!isfinite(p_a) || !isfinite(p_b) || !isfinite(p_lo)
                    || !isfinite(q_a) || !isfinite(q_b) || !isfinite(q_lo)) {
                    record_overflow(u_lo);
                    break;
                }
                if (p_b == p_a) {
                    if ((c1 != 0.0 || c2 != 0.0 || c3 != 0.0)
                        && fabs(q_lo) >= static_cast<double>(k_safe_limit)) {
                        record_overflow(u_lo);
                        break;
                    }
                    continue;
                }
                if (fabs(q_lo) >= static_cast<double>(k_safe_limit)) {
                    record_overflow(u_lo);
                    break;
                }
                if (p_b > p_a) {
                    const long long k0 = static_cast<long long>(floor(q_lo));
                    bool plane_done = false;
                    bool seg_exhausted = false;
                    #pragma unroll 1
                    for (int adj = 0; adj < 5; ++adj) {
                        const long long k = k0 - 1 + adj;
                        const double shift = static_cast<double>(k) * two_pi
                            + phase;
                        if (shift <= p_a) continue;
                        if (shift > p_b) {
                            seg_exhausted = true;
                            break;
                        }
                        double lo = u_a, hi = u_b;
                        #pragma unroll 1
                        for (int it = 0; it < 120; ++it) {
                            const double mid = 0.5 * (lo + hi);
                            if (mid == lo || mid == hi) break;
                            const double fm = sympl_phase_value(mid, nz, mt,
                                omega, t_step_start, dt_phys, dtau, th0, dth0,
                                th1, dth1, ze0, dze0, ze1, dze1) - shift;
                            if (fm >= 0.0) hi = mid;
                            else lo = mid;
                        }
                        const double u_hit = hi;
                        if (u_hit < prev_u
                            || (u_hit == prev_u && i <= prev_type)) {
                            continue;
                        }
                        if (llabs(k) >= k_safe_limit) {
                            record_overflow(u_hit);
                            plane_done = true;
                            break;
                        }
                        const double next_shift =
                            static_cast<double>(k + 1) * two_pi + phase;
                        if (next_shift <= p_b) {
                            const double p_hit = sympl_phase_value(u_hit, nz,
                                mt, omega, t_step_start, dt_phys, dtau, th0,
                                dth0, th1, dth1, ze0, dze0, ze1, dze1);
                            if (next_shift <= shift || p_hit >= next_shift) {
                                record_overflow(u_hit);
                                plane_done = true;
                                break;
                            }
                        }
                        sympl_consider_event(best, u_hit, i, u_end,
                            prev_u, prev_type);
                        plane_done = true;
                        break;
                    }
                    if (!plane_done && !seg_exhausted) {
                        record_overflow(u_lo);
                        plane_done = true;
                    }
                    if (plane_done) break;
                } else {
                    const long long k0 = static_cast<long long>(ceil(q_lo));
                    bool plane_done = false;
                    bool seg_exhausted = false;
                    #pragma unroll 1
                    for (int adj = 0; adj < 5; ++adj) {
                        const long long k = k0 + 1 - adj;
                        const double shift = static_cast<double>(k) * two_pi
                            + phase;
                        if (shift >= p_a) continue;
                        if (shift < p_b) {
                            seg_exhausted = true;
                            break;
                        }
                        double lo = u_a, hi = u_b;
                        #pragma unroll 1
                        for (int it = 0; it < 120; ++it) {
                            const double mid = 0.5 * (lo + hi);
                            if (mid == lo || mid == hi) break;
                            const double fm = sympl_phase_value(mid, nz, mt,
                                omega, t_step_start, dt_phys, dtau, th0, dth0,
                                th1, dth1, ze0, dze0, ze1, dze1) - shift;
                            if (fm <= 0.0) hi = mid;
                            else lo = mid;
                        }
                        const double u_hit = hi;
                        if (u_hit < prev_u
                            || (u_hit == prev_u && i <= prev_type)) {
                            continue;
                        }
                        if (llabs(k) >= k_safe_limit) {
                            record_overflow(u_hit);
                            plane_done = true;
                            break;
                        }
                        const double next_shift =
                            static_cast<double>(k - 1) * two_pi + phase;
                        if (next_shift >= p_b) {
                            const double p_hit = sympl_phase_value(u_hit, nz,
                                mt, omega, t_step_start, dt_phys, dtau, th0,
                                dth0, th1, dth1, ze0, dze0, ze1, dze1);
                            if (next_shift >= shift || p_hit <= next_shift) {
                                record_overflow(u_hit);
                                plane_done = true;
                                break;
                            }
                        }
                        sympl_consider_event(best, u_hit, i, u_end,
                            prev_u, prev_type);
                        plane_done = true;
                        break;
                    }
                    if (!plane_done && !seg_exhausted) {
                        record_overflow(u_lo);
                        plane_done = true;
                    }
                    if (plane_done) break;
                }
            }
        }
    }

    const double vp_m0 = sympl_dmul_rn(dtau, dvp0);
    const double vp_m1 = sympl_dmul_rn(dtau, dvp1);
    if (check_vpars && n_vpars > 0
        && !(vp0 == vp1 && vp_m0 == 0.0 && vp_m1 == 0.0)) {
        const double vc1 = vp_m0;
        double vc2, vc3;
        sympl_hermite_coeffs_from_slopes(vp1 - vp0, vp_m0, vp_m1, vc2, vc3);
        const SymplExtrema vp_ex = sympl_cubic_extrema(
            vc1, vc2, vc3, 0.0, u_end);

        for (int i = 0; i < n_vpars; ++i) {
            const double target = __ldg(vpars + i);
            const int ev_type = n_phases + i;
            for (int seg = 0; seg <= vp_ex.n_roots; ++seg) {
                const double u_a = sympl_seg_pt(vp_ex, seg, 0.0, u_end);
                const double u_b = sympl_seg_pt(vp_ex, seg + 1, 0.0, u_end);
                if (u_b <= u_a || u_b < prev_u
                    || (u_b == prev_u && ev_type <= prev_type)) {
                    continue;
                }
                const double dv_a = sympl_dmul_rn(sympl_hermite_eval(
                    u_a, vp0, dvp0, vp1, dvp1, dtau), vnorm) - target;
                const double dv_b = sympl_dmul_rn(sympl_hermite_eval(
                    u_b, vp0, dvp0, vp1, dvp1, dtau), vnorm) - target;
                if (!((dv_a > 0.0 && dv_b <= 0.0)
                      || (dv_a < 0.0 && dv_b >= 0.0))) {
                    continue;
                }
                double lo = u_a, hi = u_b;
                const bool pos0 = (dv_a > 0.0);
                #pragma unroll 1
                for (int it = 0; it < 120; ++it) {
                    const double mid = 0.5 * (lo + hi);
                    if (mid == lo || mid == hi) break;
                    const double vm = sympl_hermite_eval(
                        mid, vp0, dvp0, vp1, dvp1, dtau);
                    const double fm = sympl_dmul_rn(vm, vnorm) - target;
                    if (pos0 ? (fm <= 0.0) : (fm >= 0.0)) hi = mid;
                    else lo = mid;
                }
                const double u_hit = hi;
                if (u_hit > prev_u
                    || (u_hit == prev_u && ev_type > prev_type)) {
                    sympl_consider_event(best, u_hit, ev_type, u_end,
                        prev_u, prev_type);
                    break;
                }
            }
        }
    }

    if (has_overflow && (!best.found || overflow_u <= best.u)) {
        best.found = false;
        best.overflow = true;
        best.u = overflow_u;
        best.type = 0;
    }
    return best;
}

template <bool vacuum>
__global__ __launch_bounds__(128, 1) void sympl_trace_kernel(
    const double* __restrict__ quadpts, const double* __restrict__ psip_cells,
    const double* __restrict__ stz_init, const double* __restrict__ vtang,
    const double* __restrict__ tmax, const double* __restrict__ mu_in,
    const double* __restrict__ phases, const double* __restrict__ n_zetas,
    const double* __restrict__ m_thetas, const double* __restrict__ omegas,
    const double* __restrict__ vpars,
    double* __restrict__ endpoints, double* __restrict__ traj,
    int* __restrict__ traj_counts, double* __restrict__ hits,
    int* __restrict__ hit_counts, int* __restrict__ stop_status,
    int* __restrict__ save_overflow, int* __restrict__ hit_overflow_out,
    SymplConfig cfg, int nparticles)
{
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= nparticles) return;

    const double m = cfg.m;
    const double q = cfg.q;
    const double vtotal = cfg.vtotal;
    const double roottol = cfg.roottol;

    int hit_count = 0;
    int save_count = 0;
    int overflow = 0;
    int hit_overflow = 0;
    int status = 0;

    const double s0 = __ldg(stz_init + 3 * p);
    const double th0 = __ldg(stz_init + 3 * p + 1);
    const double ze0 = __ldg(stz_init + 3 * p + 2);
    const double vpar0 = fmin(vtotal, fmax(-vtotal, __ldg(vtang + p)));
    const double tmax_p = __ldg(tmax + p);

    SymplFieldVals f;
    sympl_eval_field<vacuum>(quadpts, psip_cells, s0, th0, ze0, f);

    double mu;
    if (__ldg(mu_in + p) >= 0.0) {
        mu = __ldg(mu_in + p);
    } else {
        const double vv = (vtotal * vtotal - vpar0 * vpar0)
                        / (2.0 * f.modB);
        mu = vv > 0.0 ? vv : 0.0;
    }

    const double vnorm = vtotal;
    const double r0 = fabs(f.G) / f.modB;
    const double tnorm = r0 * 2.0 * M_PI / vtotal;
    const double vpar_n = vpar0 / vnorm;

    auto write_init_row = [&]() {
        if (!cfg.forget_exact_path) {
            if (cfg.max_save_pts > 0) {
                const size_t base = ((size_t)p * (size_t)cfg.max_save_pts) * 5u;
                traj[base + 0] = 0.0;
                traj[base + 1] = s0;
                traj[base + 2] = th0;
                traj[base + 3] = ze0;
                traj[base + 4] = vpar0;
                save_count = 1;
            } else {
                overflow = 1;
            }
        }
    };

    if (!isfinite(f.modB) || !(f.modB > 0.0) || !isfinite(f.G)
        || !isfinite(r0) || !(r0 > 0.0) || !isfinite(tnorm)
        || !(tnorm > 0.0) || !isfinite(mu) || !isfinite(vpar_n)
        || !isfinite(tmax_p) || tmax_p < 0.0) {
        write_init_row();
        endpoints[5 * p + 0] = 0.0;
        endpoints[5 * p + 1] = s0;
        endpoints[5 * p + 2] = th0;
        endpoints[5 * p + 3] = ze0;
        endpoints[5 * p + 4] = vpar0;
        hit_counts[p] = 0;
        traj_counts[p] = save_count;
        stop_status[p] = -3;
        save_overflow[p] = overflow;
        hit_overflow_out[p] = 0;
        return;
    }

    const double dtau = cfg.dt / tnorm;
    if (!isfinite(dtau) || !(dtau > 0.0)) {
        write_init_row();
        endpoints[5 * p + 0] = 0.0;
        endpoints[5 * p + 1] = s0;
        endpoints[5 * p + 2] = th0;
        endpoints[5 * p + 3] = ze0;
        endpoints[5 * p + 4] = vpar0;
        hit_counts[p] = 0;
        traj_counts[p] = save_count;
        stop_status[p] = -3;
        save_overflow[p] = overflow;
        hit_overflow_out[p] = 0;
        return;
    }

    double pzeta = (m * f.hzeta * vpar_n + q * f.Azeta / vnorm)
                 / (m * vnorm * tnorm);
    sympl_derivatives(f, pzeta, m, q, mu, vnorm, tnorm);
    double ptheta_old = f.ptheta;

    double y_prev[4] = {s0, th0, ze0, vpar_n};
    double dy_prev[4];
    sympl_rates(f, vnorm, tnorm, dy_prev);

    double s_guess = s0;
    double pz_guess = pzeta;
    double pz_prev = pzeta;
    long long step_idx = 0;
    long long next_save_idx = 1;
    double t_final = 0.0;
    double t_last_saved = 0.0;

    write_init_row();

    bool stopped = false;
    bool newton_err = false;
    double y_final[4] = {s0, th0, ze0, vpar_n};

    // Check initial radial wall before the first implicit solve so an
    // already-met wall takes precedence over any Newton failure at t = 0.
    if (tmax_p > 0.0 && (s0 >= cfg.s_max || s0 <= cfg.s_min)) {
        const int bound = (s0 >= cfg.s_max) ? -1 : -2;
        if (cfg.max_hits > 0 && hit_count < cfg.max_hits) {
            double* row = hits
                + ((size_t)p * (size_t)cfg.max_hits + (size_t)hit_count) * 6u;
            row[0] = 0.0;
            row[1] = static_cast<double>(bound);
            row[2] = s0;
            row[3] = th0;
            row[4] = ze0;
            row[5] = vpar0;
            ++hit_count;
        } else if (!cfg.stop_on_max_hits && cfg.max_hits > 0) {
            hit_overflow = 1;
        }
        stopped = true;
        status = bound;
    }

    while (!stopped && t_final < tmax_p) {
        const double t_step_start = static_cast<double>(step_idx) * cfg.dt;
        const double t_step_end = static_cast<double>(step_idx + 1) * cfg.dt;
        if (!(t_step_end > t_step_start)) {
            newton_err = true;
            status = -3;
            break;
        }
        const bool last_step = (t_step_end >= tmax_p);
        const double u_end = last_step
            ? fmin(1.0, fmax(0.0, (tmax_p - t_step_start) / cfg.dt)) : 1.0;

        double s_new = s_guess;
        double pz_new = pz_guess;
        if (!sympl_newton<vacuum>(quadpts, psip_cells, y_prev[1], y_prev[2],
                ptheta_old, pz_prev, dtau, m, q, mu, vnorm, tnorm, roottol,
                s_new, pz_new)) {
            newton_err = true;
            status = -3;
            break;
        }

        // Explicit angle update at (s_new, theta_old, zeta_old, pzeta_new).
        SymplFieldVals f_ang;
        sympl_eval_field<vacuum>(quadpts, psip_cells, s_new, y_prev[1],
            y_prev[2], f_ang);
        sympl_derivatives(f_ang, pz_new, m, q, mu, vnorm, tnorm);
        const double dthdtau = f_ang.dH[0] / f_ang.dptheta[0];
        const double th_new = y_prev[1] + dtau * dthdtau;
        const double ze_new = y_prev[2] + dtau
            * (f_ang.vpar * tnorm * vnorm - dthdtau * f_ang.htheta)
            / f_ang.hzeta;
        if (!isfinite(th_new) || !isfinite(ze_new)) {
            newton_err = true;
            status = -3;
            break;
        }

        // End-of-step state and derivatives for the C1 dense output.
        SymplFieldVals f_cur;
        sympl_eval_field<vacuum>(quadpts, psip_cells, s_new, th_new, ze_new,
            f_cur);
        sympl_derivatives(f_cur, pz_new, m, q, mu, vnorm, tnorm);
        double y_cur[4] = {s_new, th_new, ze_new, f_cur.vpar};
        double dy_cur[4];
        sympl_rates(f_cur, vnorm, tnorm, dy_cur);

        if (!isfinite(s_new) || !isfinite(th_new) || !isfinite(ze_new)
            || !isfinite(y_cur[3]) || !isfinite(dy_cur[0])
            || !isfinite(dy_cur[1]) || !isfinite(dy_cur[2])
            || !isfinite(dy_cur[3])) {
            newton_err = true;
            status = -3;
            break;
        }

        // Capture everything the predictor and the next residual need so the
        // full field evaluation dies before the event search.
        const double pred_s_rate = dy_cur[0];
        const double pred_pz_rate = -f_cur.dH[2]
            + f_cur.dH[0] * f_cur.dptheta[2] / f_cur.dptheta[0];
        const double ptheta_cur = f_cur.ptheta;

        const bool events_enabled = (cfg.max_hits > 0 || cfg.phases_stop
            || cfg.vpars_stop) && (cfg.n_phases > 0 || cfg.n_vpars > 0);

        SymplWall wall = sympl_find_wall(y_prev[0], dy_prev[0], y_cur[0],
            dy_cur[0], dtau, u_end, cfg.s_min, cfg.s_max);
        const bool have_wall = wall.hit && wall.u <= u_end;
        const double wall_u = have_wall ? wall.u : 2.0;

        double u_stop = u_end;
        int step_status = 0;
        bool step_stopped = false;

        if (events_enabled) {
            double prev_u = -1.0;
            int prev_type = -1;
            const double u_search_end = have_wall ? wall_u : u_end;
            while (true) {
                const bool can_record_hits = (cfg.max_hits > 0 && !hit_overflow);
                const bool check_phases = cfg.phases_stop || can_record_hits;
                const bool check_vpars = cfg.vpars_stop || can_record_hits;
                if (!check_phases && !check_vpars) break;
                SymplEvent ev = sympl_next_event(phases, n_zetas, m_thetas,
                    omegas, vpars, cfg.n_phases, cfg.n_vpars, check_phases,
                    check_vpars, prev_u,
                    prev_type, u_search_end, t_step_start, cfg.dt, dtau, vnorm,
                    y_prev[1], dy_prev[1], y_cur[1], dy_cur[1],
                    y_prev[2], dy_prev[2], y_cur[2], dy_cur[2],
                    y_prev[3], dy_prev[3], y_cur[3], dy_cur[3]);
                if (ev.overflow) {
                    if (have_wall && wall_u <= ev.u) break;
                    newton_err = true;
                    status = -3;
                    break;
                }
                if (!ev.found) break;
                if (have_wall && wall_u <= ev.u) break;

                const bool is_phase = ev.type < cfg.n_phases;
                const bool flag_stop = is_phase ? cfg.phases_stop
                                                : cfg.vpars_stop;
                if (cfg.max_hits > 0 && hit_count < cfg.max_hits) {
                    const double u = ev.u;
                    const double t_hit = t_step_start + u * cfg.dt;
                    const double sh = sympl_hermite_eval(u, y_prev[0],
                        dy_prev[0], y_cur[0], dy_cur[0], dtau);
                    const double thh = sympl_hermite_eval(u, y_prev[1],
                        dy_prev[1], y_cur[1], dy_cur[1], dtau);
                    const double zeh = sympl_hermite_eval(u, y_prev[2],
                        dy_prev[2], y_cur[2], dy_cur[2], dtau);
                    const double vph = sympl_hermite_eval(u, y_prev[3],
                        dy_prev[3], y_cur[3], dy_cur[3], dtau) * vnorm;
                    double* row = hits
                        + ((size_t)p * (size_t)cfg.max_hits + (size_t)hit_count)
                          * 6u;
                    row[0] = t_hit;
                    row[1] = static_cast<double>(ev.type);
                    row[2] = sh;
                    row[3] = thh;
                    row[4] = zeh;
                    row[5] = vph;
                    ++hit_count;
                    if (cfg.stop_on_max_hits && hit_count >= cfg.max_hits) {
                        step_stopped = true;
                        step_status = 1;
                        u_stop = u;
                        break;
                    }
                } else if (!cfg.stop_on_max_hits && cfg.max_hits > 0) {
                    hit_overflow = 1;
                    if (!cfg.phases_stop && !cfg.vpars_stop) {
                        break;
                    }
                }
                if (flag_stop) {
                    step_stopped = true;
                    step_status = 1;
                    u_stop = ev.u;
                    break;
                }
                prev_u = ev.u;
                prev_type = ev.type;
            }
            if (newton_err) {
                break;
            }
        }

        if (!step_stopped && have_wall) {
            if (cfg.max_hits > 0 && hit_count < cfg.max_hits) {
                const double u = wall_u;
                const double t_hit = t_step_start + u * cfg.dt;
                const double sh = sympl_hermite_eval(u, y_prev[0], dy_prev[0],
                    y_cur[0], dy_cur[0], dtau);
                const double thh = sympl_hermite_eval(u, y_prev[1], dy_prev[1],
                    y_cur[1], dy_cur[1], dtau);
                const double zeh = sympl_hermite_eval(u, y_prev[2], dy_prev[2],
                    y_cur[2], dy_cur[2], dtau);
                const double vph = sympl_hermite_eval(u, y_prev[3], dy_prev[3],
                    y_cur[3], dy_cur[3], dtau) * vnorm;
                double* row = hits
                    + ((size_t)p * (size_t)cfg.max_hits + (size_t)hit_count)
                      * 6u;
                row[0] = t_hit;
                row[1] = static_cast<double>(wall.bound);
                row[2] = sh;
                row[3] = thh;
                row[4] = zeh;
                row[5] = vph;
                ++hit_count;
            } else if (!cfg.stop_on_max_hits && cfg.max_hits > 0) {
                hit_overflow = 1;
            }
            step_stopped = true;
            step_status = wall.bound;
            u_stop = wall_u;
        }

        const double t_valid_end = step_stopped
            ? (t_step_start + u_stop * cfg.dt)
            : (last_step ? tmax_p : t_step_end);

        if (!cfg.forget_exact_path && overflow == 0) {
            while (true) {
                const double t_save = static_cast<double>(next_save_idx)
                    * cfg.dt_save;
                if (!(t_save > t_last_saved)) {
                    overflow = 1;
                    break;
                }
                if (t_save > t_valid_end) {
                    break;
                }
                if (save_count >= cfg.max_save_pts) {
                    overflow = 1;
                    break;
                }
                double u = (t_save - t_step_start) / cfg.dt;
                if (u < 0.0) u = 0.0;
                if (u > 1.0) u = 1.0;
                const size_t base = ((size_t)p * (size_t)cfg.max_save_pts
                                   + (size_t)save_count) * 5u;
                traj[base + 0] = t_save;
                traj[base + 1] = sympl_hermite_eval(u, y_prev[0],
                    dy_prev[0], y_cur[0], dy_cur[0], dtau);
                traj[base + 2] = sympl_hermite_eval(u, y_prev[1],
                    dy_prev[1], y_cur[1], dy_cur[1], dtau);
                traj[base + 3] = sympl_hermite_eval(u, y_prev[2],
                    dy_prev[2], y_cur[2], dy_cur[2], dtau);
                traj[base + 4] = sympl_hermite_eval(u, y_prev[3],
                    dy_prev[3], y_cur[3], dy_cur[3], dtau) * vnorm;
                ++save_count;
                t_last_saved = t_save;
                ++next_save_idx;
            }
        }

        const double u_final = u_stop;
        y_final[0] = sympl_hermite_eval(u_final, y_prev[0], dy_prev[0],
            y_cur[0], dy_cur[0], dtau);
        y_final[1] = sympl_hermite_eval(u_final, y_prev[1], dy_prev[1],
            y_cur[1], dy_cur[1], dtau);
        y_final[2] = sympl_hermite_eval(u_final, y_prev[2], dy_prev[2],
            y_cur[2], dy_cur[2], dtau);
        y_final[3] = sympl_hermite_eval(u_final, y_prev[3], dy_prev[3],
            y_cur[3], dy_cur[3], dtau);

        t_final = t_valid_end;
        stopped = step_stopped;
        status = step_status;
        ++step_idx;

        if (stopped || last_step) {
            break;
        }

        y_prev[0] = y_cur[0];
        y_prev[1] = y_cur[1];
        y_prev[2] = y_cur[2];
        y_prev[3] = y_cur[3];
        dy_prev[0] = dy_cur[0];
        dy_prev[1] = dy_cur[1];
        dy_prev[2] = dy_cur[2];
        dy_prev[3] = dy_cur[3];
        pz_prev = pz_new;
        ptheta_old = ptheta_cur;

        if (cfg.predictor_step) {
            s_guess = s_new + dtau * pred_s_rate;
            pz_guess = pz_new + dtau * pred_pz_rate;
        } else {
            s_guess = s_new;
            pz_guess = pz_new;
        }
    }

    if (newton_err) {
        y_final[0] = y_prev[0];
        y_final[1] = y_prev[1];
        y_final[2] = y_prev[2];
        y_final[3] = y_prev[3];
    }

    if (!cfg.forget_exact_path && !newton_err) {
        const bool need_final = (t_final > t_last_saved);
        if (need_final) {
            if (save_count < cfg.max_save_pts) {
                const size_t base = ((size_t)p * (size_t)cfg.max_save_pts
                                   + (size_t)save_count) * 5u;
                traj[base + 0] = t_final;
                traj[base + 1] = y_final[0];
                traj[base + 2] = y_final[1];
                traj[base + 3] = y_final[2];
                traj[base + 4] = y_final[3] * vnorm;
                ++save_count;
            } else {
                overflow = 1;
            }
        } else if (stopped && save_count > 0 && t_final == t_last_saved) {
            const size_t base = ((size_t)p * (size_t)cfg.max_save_pts
                               + (size_t)(save_count - 1)) * 5u;
            traj[base + 0] = t_final;
            traj[base + 1] = y_final[0];
            traj[base + 2] = y_final[1];
            traj[base + 3] = y_final[2];
            traj[base + 4] = y_final[3] * vnorm;
        }
    }

    endpoints[5 * p + 0] = t_final;
    endpoints[5 * p + 1] = y_final[0];
    endpoints[5 * p + 2] = y_final[1];
    endpoints[5 * p + 3] = y_final[2];
    endpoints[5 * p + 4] = y_final[3] * vnorm;
    hit_counts[p] = hit_count;
    traj_counts[p] = save_count;
    stop_status[p] = status;
    save_overflow[p] = overflow;
    hit_overflow_out[p] = hit_overflow;
}

static void upload_sympl_grid(DeviceInterpolantTable<double> const& table)
{
    double ext[3][4];
    const double* ranges[3] = {table.x1_range(), table.x2_range(), table.x3_range()};
    for (int d = 0; d < 3; ++d) {
        for (int i = 0; i < 3; ++i) ext[d][i] = ranges[d][i];
        ext[d][3] = (ext[d][2] - 1.0) / (ext[d][1] - ext[d][0]);
    }
    double grid_ranges[12];
    for (int d = 0; d < 3; ++d) {
        for (int i = 0; i < 4; ++i) grid_ranges[4 * d + i] = ext[d][i];
    }
    upload_grid_ranges(grid_ranges);
    const int n_x2 = table.n_x2();
    const int n_x3 = table.n_x3();
    const int n_x23 = 64 * table.n_x1() * n_x2 * n_x3;
    cuda_throw(cudaMemcpyToSymbol(n_x2_d, &n_x2, sizeof(int)), "cudaMemcpyToSymbol(n_x2_d)");
    cuda_throw(cudaMemcpyToSymbol(n_x3_d, &n_x3, sizeof(int)), "cudaMemcpyToSymbol(n_x3_d)");
    cuda_throw(cudaMemcpyToSymbol(n_x23_d, &n_x23, sizeof(int)), "cudaMemcpyToSymbol(n_x23_d)");
    const unsigned int flux_1d_mask = table.flux_1d_mask();
    cuda_throw(cudaMemcpyToSymbol(flux_1d_mask_d, &flux_1d_mask, sizeof(unsigned int)),
        "cudaMemcpyToSymbol(flux_1d_mask_d)");
}

static SymplArrays empty_sympl_arrays(int nparticles, int64_t max_hits,
    int64_t max_save_pts, bool forget_exact_path)
{
    const py::ssize_t np = static_cast<py::ssize_t>(nparticles);
    const py::ssize_t nh = static_cast<py::ssize_t>(max_hits);
    const py::ssize_t ns = forget_exact_path ? 0
        : static_cast<py::ssize_t>(max_save_pts);
    py::array_t<double> endpoints({np, static_cast<py::ssize_t>(5)});
    py::array_t<double> traj({np, ns, static_cast<py::ssize_t>(5)});
    py::array_t<int> traj_counts(np);
    py::array_t<double> hits({np, nh, static_cast<py::ssize_t>(6)});
    py::array_t<int> hit_counts(np);
    py::array_t<int> stop_status(np);
    py::array_t<int> save_overflow(np);
    py::array_t<int> hit_overflow(np);
    return SymplArrays(endpoints, traj, traj_counts, hits, hit_counts,
        stop_status, save_overflow, hit_overflow);
}

struct SymplValidated {
    int n_x1 = 0;
    int max_hits = 0;
    int max_save_pts = 0;
};

static SymplValidated validate_sympl_inputs(
    py::array_t<double> const& srange, py::array_t<double> const& psip_cells,
    py::array_t<double> const& stz_init, double m, double q, double vtotal,
    py::array_t<double> const& vtang, py::array_t<double> const& tmax,
    double dt, double roottol, double dt_save, py::array_t<double> const& mu_in,
    double psi0, int nparticles, const vector<double>& phases,
    const vector<double>& n_zetas, const vector<double>& m_thetas,
    const vector<double>& omegas, const vector<double>& vpars,
    int64_t max_hits, double s_min, double s_max, bool vpars_stop,
    int64_t max_save_pts)
{
    if (nparticles < 0) {
        throw std::invalid_argument("nparticles must be non-negative");
    }
    if (nparticles > std::numeric_limits<int>::max() / 8) {
        throw std::invalid_argument("nparticles exceeds 32-bit kernel indexing");
    }
    if (!std::isfinite(m) || !(m > 0.0)) {
        throw std::invalid_argument("m must be finite and positive");
    }
    if (!std::isfinite(q) || q == 0.0) {
        throw std::invalid_argument("q must be finite and non-zero");
    }
    if (!std::isfinite(vtotal) || !(vtotal > 0.0)) {
        throw std::invalid_argument("vtotal must be finite and positive");
    }
    if (!std::isfinite(dt) || !(dt > 0.0)) {
        throw std::invalid_argument("dt must be finite and positive");
    }
    if (!std::isfinite(roottol) || !(roottol > 0.0)) {
        throw std::invalid_argument("roottol must be finite and positive");
    }
    if (!std::isfinite(dt_save) || !(dt_save > 0.0)) {
        throw std::invalid_argument("dt_save must be finite and positive");
    }
    if (!std::isfinite(psi0) || psi0 == 0.0) {
        throw std::invalid_argument("psi0 must be finite and non-zero");
    }
    if (!std::isfinite(1.0 / (psi0 * q))) {
        throw std::invalid_argument("1 / (psi0 * q) must be finite");
    }
    if (!std::isfinite(s_min) || !std::isfinite(s_max)
        || s_min < 0.0 || s_max > 1.0 || !(s_min < s_max)) {
        throw std::invalid_argument(
            "s_min and s_max must be finite with 0 <= s_min < s_max <= 1");
    }
    if (max_hits < 0 || max_hits > std::numeric_limits<int>::max()) {
        throw std::invalid_argument("max_hits must be in [0, INT_MAX]");
    }
    if (max_save_pts < 0
        || max_save_pts > std::numeric_limits<int>::max() / 5) {
        throw std::invalid_argument("max_save_pts must be in [0, INT_MAX/5]");
    }
    if (phases.size() != n_zetas.size() || phases.size() != m_thetas.size()
        || phases.size() != omegas.size()) {
        throw std::invalid_argument(
            "phases, n_zetas, m_thetas and omegas must have matching lengths");
    }
    if (vpars_stop && vpars.empty()) {
        throw std::invalid_argument(
            "No vpars provided for the vpar stopping criterion");
    }
    auto require_finite = [](const vector<double>& values, const char* name) {
        for (double v : values) {
            if (!std::isfinite(v)) {
                throw std::invalid_argument(std::string(name)
                    + " must hold finite values");
            }
        }
    };
    require_finite(phases, "phases");
    require_finite(n_zetas, "n_zetas");
    require_finite(m_thetas, "m_thetas");
    require_finite(omegas, "omegas");
    require_finite(vpars, "vpars");
    if (phases.size() > static_cast<size_t>(std::numeric_limits<int>::max())
        || vpars.size() > static_cast<size_t>(std::numeric_limits<int>::max())
        || phases.size()
               > static_cast<size_t>(std::numeric_limits<int>::max())
                 - vpars.size()) {
        throw std::invalid_argument("too many phase or vpar planes");
    }

    SymplValidated out;
    double srange_ext[3];
    out.n_x1 = read_grid_range(srange, srange_ext, "srange");
    if (psip_cells.ndim() != 2 || psip_cells.shape(0) != out.n_x1
        || psip_cells.shape(1) != 4) {
        throw std::invalid_argument("psip_cells must have shape (n_x1, 4)");
    }
    require_buffer(psip_cells, 4u * static_cast<size_t>(out.n_x1),
        "psip_cells", " must hold exactly 4*n_x1 finite values");
    validate_wba_cell_buffer(psip_cells, out.n_x1, "psip_cells");

    const size_t n = static_cast<size_t>(nparticles);
    const py::ssize_t np = static_cast<py::ssize_t>(nparticles);
    if (stz_init.ndim() != 2 || stz_init.shape(1) != 3
        || stz_init.shape(0) != np) {
        throw std::invalid_argument("stz_init must have shape (nparticles, 3)");
    }
    if (vtang.ndim() != 1 || vtang.shape(0) != np) {
        throw std::invalid_argument("vtang must have shape (nparticles,)");
    }
    if (tmax.ndim() != 1 || tmax.shape(0) != np) {
        throw std::invalid_argument("tmax must have shape (nparticles,)");
    }
    if (mu_in.ndim() != 1 || mu_in.shape(0) != np) {
        throw std::invalid_argument("mu_in must have shape (nparticles,)");
    }
    require_buffer(stz_init, 3u * n, "stz_init",
        " must hold at least 3*nparticles elements");
    require_buffer(vtang, n, "vtang", " must have at least one entry per particle");
    require_buffer(tmax, n, "tmax", " must have at least one entry per particle");
    require_buffer(mu_in, n, "mu_in", " must have at least one entry per particle");
    validate_wba_finite_values(stz_init, 3u * n, "stz_init");
    validate_wba_finite_values(vtang, n, "vtang");
    {
        py::buffer_info info = vtang.request();
        const unsigned char* bytes =
            static_cast<const unsigned char*>(info.ptr);
        const double vtang_limit = vtotal
            * (1.0 + 4.0 * std::numeric_limits<double>::epsilon());
        for (size_t i = 0; i < n; ++i) {
            double val;
            std::memcpy(&val, bytes + i * sizeof(double), sizeof(double));
            if (std::fabs(val) > vtang_limit) {
                throw std::invalid_argument(
                    "|vtang| must not exceed vtotal, else mu is negative");
            }
        }
    }
    validate_wba_finite_values(tmax, n, "tmax", true);
    validate_wba_finite_values(mu_in, n, "mu_in");

    out.max_hits = static_cast<int>(max_hits);
    out.max_save_pts = static_cast<int>(max_save_pts);
    checked_mul_size(checked_mul_size(n, static_cast<size_t>(5)),
        sizeof(double));
    checked_mul_size(
        checked_mul_size(checked_mul_size(n, static_cast<size_t>(out.max_hits)),
            static_cast<size_t>(6)),
        sizeof(double));
    checked_mul_size(
        checked_mul_size(
            checked_mul_size(n, static_cast<size_t>(out.max_save_pts)),
            static_cast<size_t>(5)),
        sizeof(double));
    return out;
}

static bool sympl_launch_needed(DeviceInterpolantTable<double> const& table,
    py::array_t<double> const& srange, py::array_t<double> const& trange,
    py::array_t<double> const& zrange, int ncols, int nparticles)
{
    if (nparticles < 0) {
        throw std::invalid_argument("nparticles must be non-negative");
    }
    if (nparticles > std::numeric_limits<int>::max() / 8) {
        throw std::invalid_argument("nparticles exceeds 32-bit kernel indexing");
    }
    table.check_compatible(srange, trange, zrange, ncols, nparticles > 0);
    return nparticles > 0;
}

static SymplArrays sympl_gpu_tracing_launch(
    DeviceInterpolantTable<double> const& table,
    py::array_t<double> psip_cells,
    py::array_t<double> stz_init, double m, double q, double vtotal,
    py::array_t<double> vtang, py::array_t<double> tmax, double dt,
    double roottol, double dt_save, py::array_t<double> mu_in, double psi0,
    int nparticles, const vector<double>& phases,
    const vector<double>& n_zetas, const vector<double>& m_thetas,
    const vector<double>& omegas, const vector<double>& vpars,
    int64_t max_hits, double s_min, double s_max, bool phases_stop,
    bool vpars_stop, bool vacuum, bool forget_exact_path,
    bool predictor_step, int64_t max_save_pts, bool stop_on_max_hits,
    SymplValidated const& v)
{
    const int n_phases = static_cast<int>(phases.size());
    const int n_vpars = static_cast<int>(vpars.size());
    const size_t n = static_cast<size_t>(nparticles);
    if (v.max_hits > 0 || (!forget_exact_path && v.max_save_pts > 0)) {
        size_t free_bytes = 0;
        size_t total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess
            && total_bytes > 0) {
            const size_t per_particle_hits_bytes = checked_mul_size(
                checked_mul_size(static_cast<size_t>(v.max_hits),
                    static_cast<size_t>(6)),
                sizeof(double));
            if (per_particle_hits_bytes > total_bytes) {
                throw std::invalid_argument(
                    "max_hits requires more device memory per particle than "
                    "total GPU VRAM");
            }
            if (!forget_exact_path && v.max_save_pts > 0) {
                const size_t per_particle_save_bytes = checked_mul_size(
                    checked_mul_size(static_cast<size_t>(v.max_save_pts),
                        static_cast<size_t>(5)),
                    sizeof(double));
                if (per_particle_save_bytes > total_bytes) {
                    throw std::invalid_argument(
                        "max_save_pts requires more device memory per particle "
                        "than total GPU VRAM");
                }
                if (per_particle_save_bytes
                    > total_bytes - per_particle_hits_bytes) {
                    throw std::invalid_argument(
                        "max_hits and max_save_pts combined require more "
                        "device memory per particle than total GPU VRAM");
                }
            }
        }
    }
    SymplConfig cfg{};
    cfg.m = m;
    cfg.q = q;
    cfg.vtotal = vtotal;
    cfg.psi0 = psi0;
    cfg.dt = dt;
    cfg.dt_save = dt_save;
    cfg.roottol = roottol;
    cfg.s_min = s_min;
    cfg.s_max = s_max;
    cfg.max_hits = v.max_hits;
    cfg.max_save_pts = v.max_save_pts;
    cfg.n_phases = n_phases;
    cfg.n_vpars = n_vpars;
    cfg.phases_stop = phases_stop;
    cfg.vpars_stop = vpars_stop;
    cfg.forget_exact_path = forget_exact_path;
    cfg.predictor_step = predictor_step;
    cfg.stop_on_max_hits = stop_on_max_hits;

    upload_sympl_grid(table);
    upload_psi0(psi0, q, true);
    cuda_throw(cudaMemcpyToSymbol(mass_d, &m, sizeof(double)),
        "cudaMemcpyToSymbol(mass_d)");
    cuda_throw(cudaMemcpyToSymbol(charge_d, &q, sizeof(double)),
        "cudaMemcpyToSymbol(charge_d)");

    LaunchDeviceBuffer<double> psip_d;
    psip_d.upload(static_cast<const double*>(psip_cells.request().ptr),
        4u * static_cast<size_t>(v.n_x1), "uploading psip_cells_d");

    LaunchDeviceBuffer<double> stz_d, vtang_d, tmax_d, mu_d;
    stz_d.upload(static_cast<const double*>(stz_init.request().ptr), 3u * n,
        "uploading stz_init_d");
    vtang_d.upload(static_cast<const double*>(vtang.request().ptr), n,
        "uploading vtang_d");
    tmax_d.upload(static_cast<const double*>(tmax.request().ptr), n,
        "uploading tmax_d");
    mu_d.upload(static_cast<const double*>(mu_in.request().ptr), n,
        "uploading mu_in_d");

    LaunchDeviceBuffer<double> phases_d, n_zetas_d, m_thetas_d, omegas_d, vpars_d;
    if (n_phases > 0) {
        constexpr double two_pi = 2.0 * M_PI;
        vector<double> phases_reduced(phases.size());
        for (size_t i = 0; i < phases.size(); ++i) {
            double ph = std::fmod(phases[i], two_pi);
            if (ph < 0.0) ph += two_pi;
            if (ph >= two_pi) ph = 0.0;
            phases_reduced[i] = ph;
        }
        phases_d.upload(phases_reduced.data(), static_cast<size_t>(n_phases),
            "uploading phases_d");
        n_zetas_d.upload(n_zetas.data(), static_cast<size_t>(n_phases),
            "uploading n_zetas_d");
        m_thetas_d.upload(m_thetas.data(), static_cast<size_t>(n_phases),
            "uploading m_thetas_d");
        omegas_d.upload(omegas.data(), static_cast<size_t>(n_phases),
            "uploading omegas_d");
    }
    if (n_vpars > 0) {
        vpars_d.upload(vpars.data(), static_cast<size_t>(n_vpars),
            "uploading vpars_d");
    }

    const size_t n_endpoints = checked_mul_size(n, static_cast<size_t>(5));
    LaunchDeviceBuffer<double> endpoints_d, traj_d, hits_d;
    LaunchDeviceBuffer<int> traj_counts_d, hit_counts_d, stop_status_d,
        save_overflow_d, hit_overflow_d;

    endpoints_d.allocate(n_endpoints, "cudaMalloc(endpoints_d)");
    traj_counts_d.allocate(n, "cudaMalloc(traj_counts_d)");
    hit_counts_d.allocate(n, "cudaMalloc(hit_counts_d)");
    stop_status_d.allocate(n, "cudaMalloc(stop_status_d)");
    save_overflow_d.allocate(n, "cudaMalloc(save_overflow_d)");
    hit_overflow_d.allocate(n, "cudaMalloc(hit_overflow_d)");
    cuda_throw(cudaMemset(hit_counts_d.get(), 0, n * sizeof(int)),
        "cudaMemset(hit_counts_d)");

    if (!forget_exact_path && v.max_save_pts > 0) {
        const size_t traj_count = checked_mul_size(
            checked_mul_size(n, static_cast<size_t>(v.max_save_pts)),
            static_cast<size_t>(5));
        traj_d.allocate(traj_count, "cudaMalloc(traj_d)");
        cuda_throw(cudaMemset(traj_d.get(), 0, traj_count * sizeof(double)),
            "cudaMemset(traj_d)");
    }
    if (v.max_hits > 0) {
        const size_t hits_count = checked_mul_size(
            checked_mul_size(n, static_cast<size_t>(v.max_hits)),
            static_cast<size_t>(6));
        hits_d.allocate(hits_count, "cudaMalloc(hits_d)");
        cuda_throw(cudaMemset(hits_d.get(), 0, hits_count * sizeof(double)),
            "cudaMemset(hits_d)");
    }

    const int nthreads = 128;
    const int nblocks = static_cast<int>((n + nthreads - 1) / nthreads);
    if (vacuum) {
        sympl_trace_kernel<true><<<nblocks, nthreads>>>(table.data(),
            psip_d.get(), stz_d.get(), vtang_d.get(), tmax_d.get(), mu_d.get(),
            phases_d.get(), n_zetas_d.get(), m_thetas_d.get(), omegas_d.get(),
            vpars_d.get(), endpoints_d.get(), traj_d.get(),
            traj_counts_d.get(), hits_d.get(), hit_counts_d.get(),
            stop_status_d.get(), save_overflow_d.get(), hit_overflow_d.get(),
            cfg, nparticles);
    } else {
        sympl_trace_kernel<false><<<nblocks, nthreads>>>(table.data(),
            psip_d.get(), stz_d.get(), vtang_d.get(), tmax_d.get(), mu_d.get(),
            phases_d.get(), n_zetas_d.get(), m_thetas_d.get(), omegas_d.get(),
            vpars_d.get(), endpoints_d.get(), traj_d.get(),
            traj_counts_d.get(), hits_d.get(), hit_counts_d.get(),
            stop_status_d.get(), save_overflow_d.get(), hit_overflow_d.get(),
            cfg, nparticles);
    }
    cuda_throw(cudaPeekAtLastError(), "sympl_trace_kernel launch");

    const py::ssize_t np = static_cast<py::ssize_t>(nparticles);
    const py::ssize_t ns = forget_exact_path ? 0
        : static_cast<py::ssize_t>(v.max_save_pts);
    py::array_t<double> endpoints({np, static_cast<py::ssize_t>(5)});
    py::array_t<double> traj({np, ns, static_cast<py::ssize_t>(5)});
    py::array_t<int> traj_counts(np);
    py::array_t<double> hits({np, static_cast<py::ssize_t>(v.max_hits),
                              static_cast<py::ssize_t>(6)});
    py::array_t<int> hit_counts(np);
    py::array_t<int> stop_status(np);
    py::array_t<int> save_overflow(np);
    py::array_t<int> hit_overflow(np);

    cuda_throw(cudaMemcpy(endpoints.mutable_data(), endpoints_d.get(),
        n_endpoints * sizeof(double), cudaMemcpyDeviceToHost),
        "cudaMemcpy(endpoints)");
    if (traj_d.get() != nullptr) {
        const size_t traj_count = checked_mul_size(
            checked_mul_size(n, static_cast<size_t>(v.max_save_pts)),
            static_cast<size_t>(5));
        cuda_throw(cudaMemcpy(traj.mutable_data(), traj_d.get(),
            traj_count * sizeof(double), cudaMemcpyDeviceToHost),
            "cudaMemcpy(traj)");
    }
    cuda_throw(cudaMemcpy(traj_counts.mutable_data(), traj_counts_d.get(),
        n * sizeof(int), cudaMemcpyDeviceToHost), "cudaMemcpy(traj_counts)");
    if (hits_d.get() != nullptr) {
        const size_t hits_count = checked_mul_size(
            checked_mul_size(n, static_cast<size_t>(v.max_hits)),
            static_cast<size_t>(6));
        cuda_throw(cudaMemcpy(hits.mutable_data(), hits_d.get(),
            hits_count * sizeof(double), cudaMemcpyDeviceToHost),
            "cudaMemcpy(hits)");
    }
    cuda_throw(cudaMemcpy(hit_counts.mutable_data(), hit_counts_d.get(),
        n * sizeof(int), cudaMemcpyDeviceToHost), "cudaMemcpy(hit_counts)");
    cuda_throw(cudaMemcpy(stop_status.mutable_data(), stop_status_d.get(),
        n * sizeof(int), cudaMemcpyDeviceToHost), "cudaMemcpy(stop_status)");
    cuda_throw(cudaMemcpy(save_overflow.mutable_data(), save_overflow_d.get(),
        n * sizeof(int), cudaMemcpyDeviceToHost), "cudaMemcpy(save_overflow)");
    cuda_throw(cudaMemcpy(hit_overflow.mutable_data(), hit_overflow_d.get(),
        n * sizeof(int), cudaMemcpyDeviceToHost), "cudaMemcpy(hit_overflow)");

    return SymplArrays(endpoints, traj, traj_counts, hits, hit_counts,
        stop_status, save_overflow, hit_overflow);
}

SymplArrays boozer_sympl_gpu_tracing_with_table(
    DeviceInterpolantTable<double> const& table, py::array_t<double> srange,
    py::array_t<double> trange, py::array_t<double> zrange,
    py::array_t<double> psip_cells, py::array_t<double> stz_init, double m,
    double q, double vtotal, py::array_t<double> vtang,
    py::array_t<double> tmax, double dt, double roottol, double dt_save,
    py::array_t<double> mu_in, double psi0, int nparticles,
    const vector<double>& phases, const vector<double>& n_zetas,
    const vector<double>& m_thetas, const vector<double>& omegas,
    const vector<double>& vpars, int64_t max_hits, double s_min,
    double s_max, bool phases_stop, bool vpars_stop, bool vacuum,
    bool forget_exact_path, bool predictor_step, int64_t max_save_pts,
    bool stop_on_max_hits)
{
    SymplValidated v = validate_sympl_inputs(srange, psip_cells, stz_init, m,
        q, vtotal, vtang, tmax, dt, roottol, dt_save, mu_in, psi0,
        nparticles, phases, n_zetas, m_thetas, omegas, vpars, max_hits,
        s_min, s_max, vpars_stop, max_save_pts);
    if (!sympl_launch_needed(table, srange, trange, zrange,
            vacuum ? 6 : 12, nparticles)) {
        return empty_sympl_arrays(nparticles, max_hits, max_save_pts,
            forget_exact_path);
    }
    return sympl_gpu_tracing_launch(table, psip_cells, stz_init, m, q, vtotal,
        vtang, tmax, dt, roottol, dt_save, mu_in, psi0, nparticles, phases,
        n_zetas, m_thetas, omegas, vpars, max_hits, s_min, s_max,
        phases_stop, vpars_stop, vacuum, forget_exact_path, predictor_step,
        max_save_pts, stop_on_max_hits, v);
}

SymplArrays boozer_sympl_gpu_tracing(
    py::array_t<double> quad_pts, py::array_t<double> srange,
    py::array_t<double> trange, py::array_t<double> zrange,
    py::array_t<double> psip_cells, py::array_t<double> stz_init, double m,
    double q, double vtotal, py::array_t<double> vtang,
    py::array_t<double> tmax, double dt, double roottol, double dt_save,
    py::array_t<double> mu_in, double psi0, int nparticles,
    const vector<double>& phases, const vector<double>& n_zetas,
    const vector<double>& m_thetas, const vector<double>& omegas,
    const vector<double>& vpars, int64_t max_hits, double s_min,
    double s_max, bool phases_stop, bool vpars_stop, bool vacuum,
    bool forget_exact_path, bool predictor_step, int64_t max_save_pts,
    bool stop_on_max_hits)
{
    SymplValidated v = validate_sympl_inputs(srange, psip_cells, stz_init, m,
        q, vtotal, vtang, tmax, dt, roottol, dt_save, mu_in, psi0,
        nparticles, phases, n_zetas, m_thetas, omegas, vpars, max_hits,
        s_min, s_max, vpars_stop, max_save_pts);
    // Validate C-contiguity and shape before scanning raw quad_pts for finiteness,
    // including for empty particle batches.
    if (!wba_raw_launch_needed(quad_pts, srange, trange, zrange,
            vacuum ? 6 : 12, nparticles)) {
        return empty_sympl_arrays(nparticles, max_hits, max_save_pts,
            forget_exact_path);
    }
    DeviceInterpolantTable<double> table(quad_pts, srange, trange, zrange);
    return sympl_gpu_tracing_launch(table, psip_cells, stz_init, m, q, vtotal,
        vtang, tmax, dt, roottol, dt_save, mu_in, psi0, nparticles, phases,
        n_zetas, m_thetas, omegas, vpars, max_hits, s_min, s_max,
        phases_stop, vpars_stop, vacuum, forget_exact_path, predictor_step,
        max_save_pts, stop_on_max_hits, v);
}
