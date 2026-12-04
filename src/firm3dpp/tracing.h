#pragma once
#include <cstddef>
#include <memory>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>
#include <cstdint>
#include <stdexcept>
#include "boozermagneticfield.h"
#include "shearalfvenwave.h"
#include "regular_grid_interpolant_3d.h"
#include "tracing_helpers.h"
#include "collisions.h"

using std::array;
using std::shared_ptr;
using std::vector;
using std::tuple;
using std::function;

namespace py = pybind11;


// Base class for RHS functions
class BaseRHS {
public:
    virtual ~BaseRHS() = default;
    virtual void operator()(const vector<double>& y, vector<double>& dydt, double t) = 0;
    virtual int get_state_size() const = 0;
    virtual void set_mu(double) {
        throw std::invalid_argument(
            "this right-hand side does not support collisions: mu is not settable"
        );
    }
};

// Overloaded solve() function that accepts a BaseRHS object
tuple<vector<vector<double>>, vector<vector<double>>>
solve(
    BaseRHS& rhs,
    vector<double> stzvt,
    double tau_max,
    double dtau,
    double dtau_max,
    double abstol,
    double reltol,
    vector<double> phases,
    vector<double> n_zetas,
    vector<double> m_thetas,
    vector<double> omegas,
    vector<shared_ptr<StoppingCriterion>> stopping_criteria,
    double dtau_save,
    vector<double> vpars,
    bool phases_stop=false,
    bool vpars_stop=false,
    bool forget_exact_path=false,
    int axis=0,
    double vnorm=1,
    double tnorm=1,
    string ode_solver="boost",
    double DP_hmin=0.0
);

tuple<vector<vector<double>>, vector<vector<double>>>
particle_guiding_center_boozer_perturbed_tracing(
        shared_ptr<ShearAlfvenWave> perturbed_field,
        vector<double> stz_init,
        double m,
        double q,
        double vtotal,
        double vtang,
        double mu,
        double tmax,
        double abstol,
        double reltol,
        bool vacuum,
        bool noK,
        vector<double> phases,
        vector<double> n_zetas,
        vector<double> m_thetas,
        vector<double> omegas,
        vector<shared_ptr<StoppingCriterion>> stopping_criteria,
        double dt_save=1e-6,
        bool phases_stop=false,
        bool vpars_stop=false,
        bool forget_exact_path=false,
        int axis=0,
        vector<double> vpars={},
        string ode_solver="boost",
        double DP_hmin=0.0
);


tuple<vector<vector<double>>, vector<vector<double>>>
particle_guiding_center_boozer_collision_tracing(
        shared_ptr<BoozerMagneticField> field,
        vector<double> stz_init,
        double m,
        double q,
        double vtotal,
        double vtang,
        double tmax,
        const vector<ThermalBackground>& backgrounds,
        bool vacuum,
        bool noK,
        vector<shared_ptr<StoppingCriterion>> stopping_criteria={},
        int axis=2,
        double abstol=1e-9,
        double reltol=1e-9,
        string ode_solver="dormand_prince",
        double DP_hmin=0.0,
        uint64_t rng_seed=0,
        vector<double> phases={},
        vector<double> n_zetas={},
        vector<double> m_thetas={},
        vector<double> omegas={},
        vector<double> vpars={},
        bool phases_stop=false,
        bool vpars_stop=false
);

tuple<vector<vector<double>>, vector<vector<double>>>
particle_guiding_center_boozer_perturbed_collision_tracing(
        shared_ptr<ShearAlfvenWave> perturbed_field,
        vector<double> stz_init,
        double m,
        double q,
        double vtang,
        double mu_init,
        double tmax,
        const vector<ThermalBackground>& backgrounds,
        bool vacuum,
        bool noK,
        vector<shared_ptr<StoppingCriterion>> stopping_criteria={},
        int axis=2,
        double abstol=1e-9,
        double reltol=1e-9,
        string ode_solver="dormand_prince",
        double DP_hmin=0.0,
        uint64_t rng_seed=0,
        vector<double> phases={},
        vector<double> n_zetas={},
        vector<double> m_thetas={},
        vector<double> omegas={},
        vector<double> vpars={},
        bool phases_stop=false,
        bool vpars_stop=false
);

tuple<vector<vector<double>>, vector<vector<double>>>
particle_guiding_center_boozer_tracing(
        shared_ptr<BoozerMagneticField> field,
        vector<double> stz_init,
        double m,
        double q,
        double vtotal,
        double vtang,
        double tmax,
        bool vacuum,
        bool noK,
        vector<double> phases={},
        vector<double> n_zetas={},
        vector<double> m_thetas={},
        vector<double> omegas={},
        vector<double> vpars={},
        vector<shared_ptr<StoppingCriterion>> stopping_criteria={},
        double dt_save=1e-6,
        bool forget_exact_path=false,
        bool phases_stop=false,
        bool vpars_stop=false,
        int axis=0,
        double abstol=1e-9,
        double reltol=1e-9,
        string ode_solver="boost",
        bool predictor_step=true,
        double roottol=1e-9,
        double dt=1e-7,
        double DP_hmin=0.0
);

vector<double> simsopt_derivs_boozer(shared_ptr<BoozerMagneticField> field, vector<double> loc, double m, double q, double vtotal, double vtang, bool vacuum);
vector<double> simsopt_derivs_saw(shared_ptr<ShearAlfvenWave> perturbed_field, vector<double> loc, double m, double q, double vtotal, double vtang, double time, std::string rhs);

#ifdef USE_CUDA
// Owns the device copy of a cell-major CATAPULT interpolant table,
// (n_x1*n_x2*n_x3 cells, ncols, 64 spline nodes), so that repeated tracing
// calls reuse one upload. Construction validates the size against the grid
// ranges; an empty (default or released) table is rejected by every launch.
template <typename T>
class DeviceInterpolantTable {
public:
    DeviceInterpolantTable() = default;
    DeviceInterpolantTable(py::array_t<T> quad_pts, py::array_t<double> x1_range,
                           py::array_t<double> x2_range, py::array_t<double> x3_range);
    DeviceInterpolantTable(const DeviceInterpolantTable&) = delete;
    DeviceInterpolantTable& operator=(const DeviceInterpolantTable&) = delete;
    DeviceInterpolantTable(DeviceInterpolantTable&& other) noexcept;
    DeviceInterpolantTable& operator=(DeviceInterpolantTable&& other) noexcept;
    ~DeviceInterpolantTable() { release(); }

    // Frees the device buffer. Idempotent; the handle is empty afterwards.
    void release() noexcept;
    // Like release(), but throws if a live allocation cannot be freed. A
    // pointer whose context is gone (e.g. after cudaDeviceReset) is just cleared.
    void release_checked();

    const T* data() const { return s_.d_quad_pts; }
    size_t count() const { return s_.count; }
    size_t nbytes() const { return s_.count * s_.ncols * sizeof(T); }
    int ncols() const { return s_.ncols; }
    int n_x1() const { return s_.n_x1; }
    int n_x2() const { return s_.n_x2; }
    int n_x3() const { return s_.n_x3; }
    int device_id() const { return s_.device_id; }
    // Bit c is set when column c is a 1D flux function (constant in angle).
    unsigned int flux_1d_mask() const { return s_.flux_1d_mask; }
    const double* x1_range() const { return s_.x1_range; }
    const double* x2_range() const { return s_.x2_range; }
    const double* x3_range() const { return s_.x3_range; }
    bool empty() const { return s_.d_quad_pts == nullptr; }
    const char* dtype() const { return std::is_same_v<T, float> ? "float32" : "float64"; }

    // True while the cached pointer is still the same device allocation, on
    // the CUDA device and context that uploaded it; false after
    // cudaDeviceReset or a device switch.
    bool is_valid() const;

    // Throws std::invalid_argument unless this table was uploaded for these
    // grid ranges with exactly ncols columns, and std::runtime_error if
    // check_device is true and the device allocation is no longer valid.
    void check_compatible(py::array_t<double> x1_range, py::array_t<double> x2_range,
                          py::array_t<double> x3_range, int ncols,
                          bool check_device = true) const;

private:
    bool is_valid_on_owning_device() const noexcept;

    struct State {
        T* d_quad_pts = nullptr;
        size_t count = 0;  // table rows, i.e. 64 per interpolation cell
        int ncols = 0, n_x1 = 0, n_x2 = 0, n_x3 = 0;
        int device_id = -1;
        unsigned int flux_1d_mask = 0u;  // see compute_flux_1d_mask
        unsigned long long buffer_id = 0;  // CU_POINTER_ATTRIBUTE_BUFFER_ID
        bool has_buffer_id = false;
        double x1_range[3] = {0.0, 0.0, 0.0};
        double x2_range[3] = {0.0, 0.0, 0.0};
        double x3_range[3] = {0.0, 0.0, 0.0};
    };
    State s_;
};

template<typename T>
vector<T> cartesian_gpu_tracing_with_table(DeviceInterpolantTable<T> const& table, py::array_t<double> rrange,
        py::array_t<double> phirange, py::array_t<double> zrange, py::array_t<T> xyz_init, double m, double q, double vtotal, py::array_t<T> vtang,
        py::array_t<double> tmax, double tol, py::array_t<T> dt_in, py::array_t<T> mu_in, int nparticles);

template<typename T>
vector<T> boozer_gpu_tracing_with_table(DeviceInterpolantTable<T> const& table, py::array_t<double> srange,
        py::array_t<double> trange, py::array_t<double> zrange, py::array_t<T> stz_init, double m, double q, double vtotal, py::array_t<T> vtang,
        py::array_t<double> tmax, double tol, py::array_t<T> dt_in, py::array_t<T> mu_in, double psi0, int nparticles, bool vacuum=false);

template<typename T>
vector<T> cartesian_gpu_tracing(py::array_t<T> quad_pts, py::array_t<double> rrange,
        py::array_t<double> phirange, py::array_t<double> zrange, py::array_t<T> xyz_init, double m, double q, double vtotal, py::array_t<T> vtang,
        py::array_t<double> tmax, double tol, py::array_t<T> dt_in, py::array_t<T> mu_in, int nparticles);

template<typename T>
vector<T> boozer_gpu_tracing(py::array_t<T> quad_pts, py::array_t<double> srange,
        py::array_t<double> trange, py::array_t<double> zrange, py::array_t<T> stz_init, double m, double q, double vtotal, py::array_t<T> vtang,
        py::array_t<double> tmax, double tol, py::array_t<T> dt_in, py::array_t<T> mu_in, double psi0, int nparticles, bool vacuum);

vector<double> cartesian_collision_gpu_tracing_with_table(DeviceInterpolantTable<double> const& table,
        py::array_t<double> rrange, py::array_t<double> phirange, py::array_t<double> zrange, py::array_t<double> xyz_init,
        double m, double q, double vtotal, py::array_t<double> vtang, py::array_t<double> tmax, double tol, py::array_t<double> dt_in,
        int nparticles, const vector<ThermalBackground>& backgrounds, unsigned long long rng_seed=0);

vector<double> boozer_collision_gpu_tracing_with_table(DeviceInterpolantTable<double> const& table,
        py::array_t<double> srange, py::array_t<double> trange, py::array_t<double> zrange, py::array_t<double> stz_init,
        double m, double q, double vtotal, py::array_t<double> vtang, py::array_t<double> tmax, double tol, py::array_t<double> dt_in,
        double psi0, int nparticles, const vector<ThermalBackground>& backgrounds, bool vacuum=false, unsigned long long rng_seed=0);

inline py::array_t<double> saw_scalar_omega_array(double saw_omega) {
    py::array_t<double> arr(std::vector<py::ssize_t>{});
    *arr.mutable_data() = saw_omega;
    return arr;
}

template<typename T>
vector<T> boozer_saw_gpu_tracing_with_table(DeviceInterpolantTable<T> const& table, py::array_t<double> srange, py::array_t<double> trange, py::array_t<double> zrange,
        py::array_t<double> saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<T> saw_phihats, int saw_nharmonics,
        py::array_t<T> stz_init, double m, double q, double vtotal, py::array_t<T> vtang, py::array_t<double> tmax, double tol, py::array_t<T> dt_in, py::array_t<T> mu_in, double psi0, int nparticles, std::optional<py::array_t<double>> saw_phases = std::nullopt);

template<typename T>
inline vector<T> boozer_saw_gpu_tracing_with_table(DeviceInterpolantTable<T> const& table, py::array_t<double> srange, py::array_t<double> trange, py::array_t<double> zrange,
        double saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<T> saw_phihats, int saw_nharmonics,
        py::array_t<T> stz_init, double m, double q, double vtotal, py::array_t<T> vtang, py::array_t<double> tmax, double tol, py::array_t<T> dt_in, py::array_t<T> mu_in, double psi0, int nparticles, std::optional<py::array_t<double>> saw_phases = std::nullopt) {
    return boozer_saw_gpu_tracing_with_table<T>(table, srange, trange, zrange,
        saw_scalar_omega_array(saw_omega), saw_srange, saw_m, saw_n, saw_phihats, saw_nharmonics,
        stz_init, m, q, vtotal, vtang, tmax, tol, dt_in, mu_in, psi0, nparticles, saw_phases);
}

template<typename T>
vector<T> boozer_saw_nok_gpu_tracing_with_table(DeviceInterpolantTable<T> const& table, py::array_t<double> srange, py::array_t<double> trange, py::array_t<double> zrange,
        py::array_t<double> saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<T> saw_phihats, int saw_nharmonics,
        py::array_t<T> stz_init, double m, double q, double vtotal, py::array_t<T> vtang, py::array_t<double> tmax, double tol, py::array_t<T> dt_in, py::array_t<T> mu_in, double psi0, int nparticles, std::optional<py::array_t<double>> saw_phases = std::nullopt);

template<typename T>
inline vector<T> boozer_saw_nok_gpu_tracing_with_table(DeviceInterpolantTable<T> const& table, py::array_t<double> srange, py::array_t<double> trange, py::array_t<double> zrange,
        double saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<T> saw_phihats, int saw_nharmonics,
        py::array_t<T> stz_init, double m, double q, double vtotal, py::array_t<T> vtang, py::array_t<double> tmax, double tol, py::array_t<T> dt_in, py::array_t<T> mu_in, double psi0, int nparticles, std::optional<py::array_t<double>> saw_phases = std::nullopt) {
    return boozer_saw_nok_gpu_tracing_with_table<T>(table, srange, trange, zrange,
        saw_scalar_omega_array(saw_omega), saw_srange, saw_m, saw_n, saw_phihats, saw_nharmonics,
        stz_init, m, q, vtotal, vtang, tmax, tol, dt_in, mu_in, psi0, nparticles, saw_phases);
}

// Collisional tracing runs in double precision only: the collision
// coefficients and the Milstein step are evaluated in double on the CPU too,
// and the kick is small compared with the orbit step it corrects.
vector<double> cartesian_collision_gpu_tracing(py::array_t<double> quad_pts, py::array_t<double> rrange,
        py::array_t<double> phirange, py::array_t<double> zrange, py::array_t<double> xyz_init, double m, double q, double vtotal, py::array_t<double> vtang,
        py::array_t<double> tmax, double tol, py::array_t<double> dt_in, int nparticles,
        const vector<ThermalBackground>& backgrounds, unsigned long long rng_seed=0);

vector<double> boozer_collision_gpu_tracing(py::array_t<double> quad_pts, py::array_t<double> srange,
        py::array_t<double> trange, py::array_t<double> zrange, py::array_t<double> stz_init, double m, double q, double vtotal, py::array_t<double> vtang,
        py::array_t<double> tmax, double tol, py::array_t<double> dt_in, double psi0, int nparticles,
        const vector<ThermalBackground>& backgrounds, bool vacuum=false, unsigned long long rng_seed=0);

template<typename T>
vector<T> boozer_saw_gpu_tracing(py::array_t<T> quad_pts, py::array_t<double> srange, py::array_t<double> trange, py::array_t<double> zrange,
        py::array_t<double> saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<T> saw_phihats, int saw_nharmonics,
        py::array_t<T> stz_init, double m, double q, double vtotal, py::array_t<T> vtang, py::array_t<double> tmax, double tol, py::array_t<T> dt_in, py::array_t<T> mu_in, double psi0, int nparticles, std::optional<py::array_t<double>> saw_phases = std::nullopt);

template<typename T>
inline vector<T> boozer_saw_gpu_tracing(py::array_t<T> quad_pts, py::array_t<double> srange, py::array_t<double> trange, py::array_t<double> zrange,
        double saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<T> saw_phihats, int saw_nharmonics,
        py::array_t<T> stz_init, double m, double q, double vtotal, py::array_t<T> vtang, py::array_t<double> tmax, double tol, py::array_t<T> dt_in, py::array_t<T> mu_in, double psi0, int nparticles, std::optional<py::array_t<double>> saw_phases = std::nullopt) {
    return boozer_saw_gpu_tracing<T>(quad_pts, srange, trange, zrange,
        saw_scalar_omega_array(saw_omega), saw_srange, saw_m, saw_n, saw_phihats, saw_nharmonics,
        stz_init, m, q, vtotal, vtang, tmax, tol, dt_in, mu_in, psi0, nparticles, saw_phases);
}

template<typename T>
vector<T> boozer_saw_nok_gpu_tracing(py::array_t<T> quad_pts, py::array_t<double> srange, py::array_t<double> trange, py::array_t<double> zrange,
        py::array_t<double> saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<T> saw_phihats, int saw_nharmonics,
        py::array_t<T> stz_init, double m, double q, double vtotal, py::array_t<T> vtang, py::array_t<double> tmax, double tol, py::array_t<T> dt_in, py::array_t<T> mu_in, double psi0, int nparticles, std::optional<py::array_t<double>> saw_phases = std::nullopt);

template<typename T>
inline vector<T> boozer_saw_nok_gpu_tracing(py::array_t<T> quad_pts, py::array_t<double> srange, py::array_t<double> trange, py::array_t<double> zrange,
        double saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<T> saw_phihats, int saw_nharmonics,
        py::array_t<T> stz_init, double m, double q, double vtotal, py::array_t<T> vtang, py::array_t<double> tmax, double tol, py::array_t<T> dt_in, py::array_t<T> mu_in, double psi0, int nparticles, std::optional<py::array_t<double>> saw_phases = std::nullopt) {
    return boozer_saw_nok_gpu_tracing<T>(quad_pts, srange, trange, zrange,
        saw_scalar_omega_array(saw_omega), saw_srange, saw_m, saw_n, saw_phihats, saw_nharmonics,
        stz_init, m, q, vtotal, vtang, tmax, tol, dt_in, mu_in, psi0, nparticles, saw_phases);
}

#define SAW_COLLISION_DECL(name) \
vector<double> name##_with_table(DeviceInterpolantTable<double> const& table, py::array_t<double> srange, py::array_t<double> trange, py::array_t<double> zrange, py::array_t<double> saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<double> saw_phihats, int saw_nharmonics, py::array_t<double> stz_init, double m, double q, double vtotal, py::array_t<double> vtang, py::array_t<double> tmax, double tol, py::array_t<double> dt_in, py::array_t<double> mu_in, double psi0, int nparticles, const vector<ThermalBackground>& backgrounds, unsigned long long rng_seed=0, std::optional<py::array_t<double>> saw_phases = std::nullopt); \
inline vector<double> name##_with_table(DeviceInterpolantTable<double> const& table, py::array_t<double> srange, py::array_t<double> trange, py::array_t<double> zrange, double saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<double> saw_phihats, int saw_nharmonics, py::array_t<double> stz_init, double m, double q, double vtotal, py::array_t<double> vtang, py::array_t<double> tmax, double tol, py::array_t<double> dt_in, py::array_t<double> mu_in, double psi0, int nparticles, const vector<ThermalBackground>& backgrounds, unsigned long long rng_seed=0, std::optional<py::array_t<double>> saw_phases = std::nullopt) { \
    return name##_with_table(table, srange, trange, zrange, saw_scalar_omega_array(saw_omega), saw_srange, saw_m, saw_n, saw_phihats, saw_nharmonics, stz_init, m, q, vtotal, vtang, tmax, tol, dt_in, mu_in, psi0, nparticles, backgrounds, rng_seed, saw_phases); \
} \
vector<double> name(py::array_t<double> quad_pts, py::array_t<double> srange, py::array_t<double> trange, py::array_t<double> zrange, py::array_t<double> saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<double> saw_phihats, int saw_nharmonics, py::array_t<double> stz_init, double m, double q, double vtotal, py::array_t<double> vtang, py::array_t<double> tmax, double tol, py::array_t<double> dt_in, py::array_t<double> mu_in, double psi0, int nparticles, const vector<ThermalBackground>& backgrounds, unsigned long long rng_seed=0, std::optional<py::array_t<double>> saw_phases = std::nullopt); \
inline vector<double> name(py::array_t<double> quad_pts, py::array_t<double> srange, py::array_t<double> trange, py::array_t<double> zrange, double saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<double> saw_phihats, int saw_nharmonics, py::array_t<double> stz_init, double m, double q, double vtotal, py::array_t<double> vtang, py::array_t<double> tmax, double tol, py::array_t<double> dt_in, py::array_t<double> mu_in, double psi0, int nparticles, const vector<ThermalBackground>& backgrounds, unsigned long long rng_seed=0, std::optional<py::array_t<double>> saw_phases = std::nullopt) { \
    return name(quad_pts, srange, trange, zrange, saw_scalar_omega_array(saw_omega), saw_srange, saw_m, saw_n, saw_phihats, saw_nharmonics, stz_init, m, q, vtotal, vtang, tmax, tol, dt_in, mu_in, psi0, nparticles, backgrounds, rng_seed, saw_phases); \
}
SAW_COLLISION_DECL(boozer_saw_collision_gpu_tracing)
SAW_COLLISION_DECL(boozer_saw_nok_collision_gpu_tracing)
#undef SAW_COLLISION_DECL

// Poincare crossing launches: returns (endpoints, hits, hit_counts).
// - endpoints: (nparticles, 7 or 8) end-of-step states committed at the
//   stopping or final accepted step (not interpolated back to an interior hit).
// - hits: (nparticles, max_hits, 7) = [t_hit, hit_idx, s, theta_unwrapped,
//   zeta_unwrapped, v_par, mu], where theta and zeta are continuous unwrapped
//   angles starting from atan2(x2, x1) in (-pi, pi] and the initial zeta, and
//   column 6 is magnetic moment mu (CPU collisional hits store total speed v).
// - hit_counts: (nparticles,) number of valid rows written per particle.
//   Setting max_hits == 0 records no rows while still honoring stop flags.
//   s_max <= 0 defaults to the domain boundary 1.0; s_max > 1.0 is rejected.
using PoincareArrays = std::tuple<py::array_t<double>, py::array_t<double>, py::array_t<int>>;

// Query (free_bytes, total_bytes) of the active CUDA device via cudaMemGetInfo.
std::pair<size_t, size_t> cuda_mem_get_info();

// Weighted-Birkhoff-average launches.  Besides the usual endpoints / Poincare
// hits, they return the per-particle sample counts and overflow flags (the
// full peta buffer stays in VRAM), the requested DA evaluations, and a compact
// 12-column summary:
//   [peta_0, E_0, t_last, s_last, th_last, ze_last, vp_last,
//    peta_last, E_last, s_mean, peta_mean, E_mean]
using WbaArrays = std::tuple<
    py::array_t<double>,  // 0: endpoints      (nparticles, 7)
    py::array_t<double>,  // 1: hits           (nparticles, max_hits, 7)
    py::array_t<int>,     // 2: hit_counts     (nparticles,)
    py::array_t<int>,     // 3: sample_counts  (nparticles,)
    py::array_t<int>,     // 4: sample_overflow(nparticles,)
    py::array_t<double>,  // 5: da_values      (nparticles, n_evals)
    py::array_t<double>,  // 6: da_times       (nparticles, n_evals)
    py::array_t<double>,  // 7: eval_petas     (nparticles, n_evals)
    py::array_t<double>,  // 8: eval_energies  (nparticles, n_evals)
    py::array_t<double>   // 9: summary        (nparticles, 12)
>;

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
        double seg_tmax, bool record_energy);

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
        double seg_tmax, bool record_energy);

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
        std::optional<py::array_t<double>> saw_phases = std::nullopt);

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
        std::optional<py::array_t<double>> saw_phases = std::nullopt);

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
        std::optional<py::array_t<double>> saw_phases = std::nullopt);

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
        std::optional<py::array_t<double>> saw_phases = std::nullopt);

// Symplectic FP64 Boozer tracing in canonical (s, theta, zeta, p_zeta)
// coordinates.  Returns
//   (endpoints [N,5], traj [N,max_save_pts,5] or [N,0,5], traj_counts [N],
//    hits [N,max_hits,6], hit_counts [N], stop_status [N],
//    save_overflow [N], hit_overflow [N]).
// stop_status is 0 at tmax, -1 at s_max, -2 at s_min, 1 on a
// phase/vpar/max_hits stop, and -3 on a Newton convergence failure,
// non-finite state/step, or phase-index overflow/sub-ULP crossing collapse.
using SymplArrays = std::tuple<
    py::array_t<double>,  // 0: endpoints
    py::array_t<double>,  // 1: traj
    py::array_t<int>,     // 2: traj_counts
    py::array_t<double>,  // 3: hits
    py::array_t<int>,     // 4: hit_counts
    py::array_t<int>,     // 5: stop_status
    py::array_t<int>,     // 6: save_overflow
    py::array_t<int>      // 7: hit_overflow
>;

SymplArrays boozer_sympl_gpu_tracing_with_table(
        DeviceInterpolantTable<double> const& table,
        py::array_t<double> srange, py::array_t<double> trange, py::array_t<double> zrange,
        py::array_t<double> psip_cells,
        py::array_t<double> stz_init, double m, double q, double vtotal,
        py::array_t<double> vtang, py::array_t<double> tmax, double dt,
        double roottol, double dt_save, py::array_t<double> mu_in, double psi0,
        int nparticles, const vector<double>& phases, const vector<double>& n_zetas,
        const vector<double>& m_thetas, const vector<double>& omegas,
        const vector<double>& vpars, int64_t max_hits, double s_min, double s_max,
        bool phases_stop, bool vpars_stop, bool vacuum, bool forget_exact_path,
        bool predictor_step, int64_t max_save_pts, bool stop_on_max_hits = true);

SymplArrays boozer_sympl_gpu_tracing(
        py::array_t<double> quad_pts,
        py::array_t<double> srange, py::array_t<double> trange, py::array_t<double> zrange,
        py::array_t<double> psip_cells,
        py::array_t<double> stz_init, double m, double q, double vtotal,
        py::array_t<double> vtang, py::array_t<double> tmax, double dt,
        double roottol, double dt_save, py::array_t<double> mu_in, double psi0,
        int nparticles, const vector<double>& phases, const vector<double>& n_zetas,
        const vector<double>& m_thetas, const vector<double>& omegas,
        const vector<double>& vpars, int64_t max_hits, double s_min, double s_max,
        bool phases_stop, bool vpars_stop, bool vacuum, bool forget_exact_path,
        bool predictor_step, int64_t max_save_pts, bool stop_on_max_hits = true);

#define POINCARE_DECL_TAIL \
    const vector<double>& phases, const vector<double>& n_zetas, \
    const vector<double>& m_thetas, const vector<double>& omegas, \
    const vector<double>& vpars, int max_hits, double s_min=0.0, \
    double s_max=1.0, bool phases_stop=false, bool vpars_stop=false

PoincareArrays boozer_poincare_gpu_tracing_with_table(
        DeviceInterpolantTable<double> const& table, py::array_t<double> srange,
        py::array_t<double> trange, py::array_t<double> zrange,
        py::array_t<double> stz_init, double m, double q, double vtotal,
        py::array_t<double> vtang, py::array_t<double> tmax, double tol,
        py::array_t<double> dt_in, py::array_t<double> mu_in, double psi0,
        int nparticles, POINCARE_DECL_TAIL, bool vacuum=false);

PoincareArrays boozer_poincare_gpu_tracing(
        py::array_t<double> quad_pts, py::array_t<double> srange,
        py::array_t<double> trange, py::array_t<double> zrange,
        py::array_t<double> stz_init, double m, double q, double vtotal,
        py::array_t<double> vtang, py::array_t<double> tmax, double tol,
        py::array_t<double> dt_in, py::array_t<double> mu_in, double psi0,
        int nparticles, POINCARE_DECL_TAIL, bool vacuum=false);

PoincareArrays boozer_collision_poincare_gpu_tracing_with_table(
        DeviceInterpolantTable<double> const& table, py::array_t<double> srange,
        py::array_t<double> trange, py::array_t<double> zrange,
        py::array_t<double> stz_init, double m, double q, double vtotal,
        py::array_t<double> vtang, py::array_t<double> tmax, double tol,
        py::array_t<double> dt_in, double psi0, int nparticles,
        const vector<ThermalBackground>& backgrounds, POINCARE_DECL_TAIL,
        bool vacuum=false, unsigned long long rng_seed=0);

PoincareArrays boozer_collision_poincare_gpu_tracing(
        py::array_t<double> quad_pts, py::array_t<double> srange,
        py::array_t<double> trange, py::array_t<double> zrange,
        py::array_t<double> stz_init, double m, double q, double vtotal,
        py::array_t<double> vtang, py::array_t<double> tmax, double tol,
        py::array_t<double> dt_in, double psi0, int nparticles,
        const vector<ThermalBackground>& backgrounds, POINCARE_DECL_TAIL,
        bool vacuum=false, unsigned long long rng_seed=0);

#define SAW_POINCARE_DECL_PREFIX \
    py::array_t<double> srange, py::array_t<double> trange, \
    py::array_t<double> zrange, py::array_t<double> saw_omega, py::array_t<double> saw_srange, \
    py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<double> saw_phihats, \
    int saw_nharmonics, py::array_t<double> stz_init, double m, double q, \
    double vtotal, py::array_t<double> vtang, py::array_t<double> tmax, double tol, \
    py::array_t<double> dt_in, py::array_t<double> mu_in, double psi0, int nparticles

#define SAW_POINCARE_SCALAR_DECL_PREFIX \
    py::array_t<double> srange, py::array_t<double> trange, \
    py::array_t<double> zrange, double saw_omega, py::array_t<double> saw_srange, \
    py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<double> saw_phihats, \
    int saw_nharmonics, py::array_t<double> stz_init, double m, double q, \
    double vtotal, py::array_t<double> vtang, py::array_t<double> tmax, double tol, \
    py::array_t<double> dt_in, py::array_t<double> mu_in, double psi0, int nparticles

#define SAW_POINCARE_DECL(name) \
PoincareArrays name##_with_table( \
        DeviceInterpolantTable<double> const& table, SAW_POINCARE_DECL_PREFIX, \
        POINCARE_DECL_TAIL, std::optional<py::array_t<double>> saw_phases = std::nullopt); \
inline PoincareArrays name##_with_table( \
        DeviceInterpolantTable<double> const& table, SAW_POINCARE_SCALAR_DECL_PREFIX, \
        POINCARE_DECL_TAIL, std::optional<py::array_t<double>> saw_phases = std::nullopt) { \
    return name##_with_table(table, srange, trange, zrange, saw_scalar_omega_array(saw_omega), \
        saw_srange, saw_m, saw_n, saw_phihats, saw_nharmonics, stz_init, m, q, vtotal, vtang, \
        tmax, tol, dt_in, mu_in, psi0, nparticles, phases, n_zetas, m_thetas, omegas, vpars, \
        max_hits, s_min, s_max, phases_stop, vpars_stop, saw_phases); \
} \
PoincareArrays name( \
        py::array_t<double> quad_pts, SAW_POINCARE_DECL_PREFIX, POINCARE_DECL_TAIL, \
        std::optional<py::array_t<double>> saw_phases = std::nullopt); \
inline PoincareArrays name( \
        py::array_t<double> quad_pts, SAW_POINCARE_SCALAR_DECL_PREFIX, POINCARE_DECL_TAIL, \
        std::optional<py::array_t<double>> saw_phases = std::nullopt) { \
    return name(quad_pts, srange, trange, zrange, saw_scalar_omega_array(saw_omega), \
        saw_srange, saw_m, saw_n, saw_phihats, saw_nharmonics, stz_init, m, q, vtotal, vtang, \
        tmax, tol, dt_in, mu_in, psi0, nparticles, phases, n_zetas, m_thetas, omegas, vpars, \
        max_hits, s_min, s_max, phases_stop, vpars_stop, saw_phases); \
}

#define SAW_COLLISION_POINCARE_DECL(name) \
PoincareArrays name##_with_table( \
        DeviceInterpolantTable<double> const& table, SAW_POINCARE_DECL_PREFIX, \
        const vector<ThermalBackground>& backgrounds, POINCARE_DECL_TAIL, \
        unsigned long long rng_seed=0, std::optional<py::array_t<double>> saw_phases = std::nullopt); \
inline PoincareArrays name##_with_table( \
        DeviceInterpolantTable<double> const& table, SAW_POINCARE_SCALAR_DECL_PREFIX, \
        const vector<ThermalBackground>& backgrounds, POINCARE_DECL_TAIL, \
        unsigned long long rng_seed=0, std::optional<py::array_t<double>> saw_phases = std::nullopt) { \
    return name##_with_table(table, srange, trange, zrange, saw_scalar_omega_array(saw_omega), \
        saw_srange, saw_m, saw_n, saw_phihats, saw_nharmonics, stz_init, m, q, vtotal, vtang, \
        tmax, tol, dt_in, mu_in, psi0, nparticles, backgrounds, phases, n_zetas, m_thetas, omegas, \
        vpars, max_hits, s_min, s_max, phases_stop, vpars_stop, rng_seed, saw_phases); \
} \
PoincareArrays name( \
        py::array_t<double> quad_pts, SAW_POINCARE_DECL_PREFIX, \
        const vector<ThermalBackground>& backgrounds, POINCARE_DECL_TAIL, \
        unsigned long long rng_seed=0, std::optional<py::array_t<double>> saw_phases = std::nullopt); \
inline PoincareArrays name( \
        py::array_t<double> quad_pts, SAW_POINCARE_SCALAR_DECL_PREFIX, \
        const vector<ThermalBackground>& backgrounds, POINCARE_DECL_TAIL, \
        unsigned long long rng_seed=0, std::optional<py::array_t<double>> saw_phases = std::nullopt) { \
    return name(quad_pts, srange, trange, zrange, saw_scalar_omega_array(saw_omega), \
        saw_srange, saw_m, saw_n, saw_phihats, saw_nharmonics, stz_init, m, q, vtotal, vtang, \
        tmax, tol, dt_in, mu_in, psi0, nparticles, backgrounds, phases, n_zetas, m_thetas, omegas, \
        vpars, max_hits, s_min, s_max, phases_stop, vpars_stop, rng_seed, saw_phases); \
}

SAW_POINCARE_DECL(boozer_saw_poincare_gpu_tracing)
SAW_POINCARE_DECL(boozer_saw_nok_poincare_gpu_tracing)
SAW_COLLISION_POINCARE_DECL(boozer_saw_collision_poincare_gpu_tracing)
SAW_COLLISION_POINCARE_DECL(boozer_saw_nok_collision_poincare_gpu_tracing)

#undef SAW_COLLISION_POINCARE_DECL
#undef SAW_POINCARE_DECL
#undef SAW_POINCARE_SCALAR_DECL_PREFIX
#undef POINCARE_DECL_TAIL
#undef SAW_POINCARE_DECL_PREFIX

template<typename T>
py::array_t<T> test_gpu_interpolation(py::array_t<T> quad_pts, py::array_t<double> srange, py::array_t<double> trange, py::array_t<double> zrange, py::array_t<T> loc, std::string coordinates, int n_points);

template<typename T>
py::array_t<T> test_derivatives_cartesian(py::array_t<T> quad_pts, py::array_t<double> x1_range, py::array_t<double> x2_range, py::array_t<double> x3_range, py::array_t<T> loc, py::array_t<T> vpar, double v_total, double m, double q, int n_points);

template<typename T>
py::array_t<T> test_derivatives_boozer(py::array_t<T> quad_pts, py::array_t<double> srange, py::array_t<double> trange, py::array_t<double> zrange, py::array_t<T> loc, py::array_t<T> vpar, double v_total, double m, double q,  double psi0, int n_points, bool vacuum = false);

template<typename T>
py::array_t<T> test_derivatives_saw(py::array_t<T> quad_pts, py::array_t<double> x1_range, py::array_t<double> x2_range, py::array_t<double> x3_range,
        py::array_t<double> saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<T> saw_phihats, int saw_nharmonics,
        py::array_t<T> loc, py::array_t<T> vpar, py::array_t<T> time, double v_total, double m, double q,  double psi0, int n_points, std::optional<py::array_t<double>> saw_phases = std::nullopt);

template<typename T>
inline py::array_t<T> test_derivatives_saw(py::array_t<T> quad_pts, py::array_t<double> x1_range, py::array_t<double> x2_range, py::array_t<double> x3_range,
        double saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<T> saw_phihats, int saw_nharmonics,
        py::array_t<T> loc, py::array_t<T> vpar, py::array_t<T> time, double v_total, double m, double q,  double psi0, int n_points, std::optional<py::array_t<double>> saw_phases = std::nullopt) {
    return test_derivatives_saw<T>(quad_pts, x1_range, x2_range, x3_range,
        saw_scalar_omega_array(saw_omega), saw_srange, saw_m, saw_n, saw_phihats, saw_nharmonics,
        loc, vpar, time, v_total, m, q, psi0, n_points, saw_phases);
}

template<typename T>
py::array_t<T> test_derivatives_saw_nok(py::array_t<T> quad_pts, py::array_t<double> x1_range, py::array_t<double> x2_range, py::array_t<double> x3_range,
        py::array_t<double> saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<T> saw_phihats, int saw_nharmonics,
        py::array_t<T> loc, py::array_t<T> vpar, py::array_t<T> time, double v_total, double m, double q,  double psi0, int n_points, std::optional<py::array_t<double>> saw_phases = std::nullopt);

template<typename T>
inline py::array_t<T> test_derivatives_saw_nok(py::array_t<T> quad_pts, py::array_t<double> x1_range, py::array_t<double> x2_range, py::array_t<double> x3_range,
        double saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<T> saw_phihats, int saw_nharmonics,
        py::array_t<T> loc, py::array_t<T> vpar, py::array_t<T> time, double v_total, double m, double q,  double psi0, int n_points, std::optional<py::array_t<double>> saw_phases = std::nullopt) {
    return test_derivatives_saw_nok<T>(quad_pts, x1_range, x2_range, x3_range,
        saw_scalar_omega_array(saw_omega), saw_srange, saw_m, saw_n, saw_phihats, saw_nharmonics,
        loc, vpar, time, v_total, m, q, psi0, n_points, saw_phases);
}

vector<double> test_timestep_cartesian(py::array_t<double> quad_pts, py::array_t<double> rrange,
        py::array_t<double> phirange, py::array_t<double> zrange, py::array_t<double> loc_init, double m, double q, double vtotal, py::array_t<double> vtang,
        double tol, int nparticles);

vector<double> test_timestep_boozer(py::array_t<double> quad_pts, py::array_t<double> srange,
        py::array_t<double> trange, py::array_t<double> zrange, py::array_t<double> stz_init, double m, double q, double vtotal, py::array_t<double> vtang,
        double tol, double psi0, int nparticles, bool vacuum);

vector<double> test_timestep_saw(py::array_t<double> quad_pts, py::array_t<double> srange, py::array_t<double> trange, py::array_t<double> zrange,
        py::array_t<double> saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<double> saw_phihats, int saw_nharmonics,
        py::array_t<double> stz_init, double m, double q, double vtotal, py::array_t<double> vtang, py::array_t<double> time,
        double tol, double psi0, int nparticles, std::optional<py::array_t<double>> saw_phases = std::nullopt);

inline vector<double> test_timestep_saw(py::array_t<double> quad_pts, py::array_t<double> srange, py::array_t<double> trange, py::array_t<double> zrange,
        double saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<double> saw_phihats, int saw_nharmonics,
        py::array_t<double> stz_init, double m, double q, double vtotal, py::array_t<double> vtang, py::array_t<double> time,
        double tol, double psi0, int nparticles, std::optional<py::array_t<double>> saw_phases = std::nullopt) {
    return test_timestep_saw(quad_pts, srange, trange, zrange,
        saw_scalar_omega_array(saw_omega), saw_srange, saw_m, saw_n, saw_phihats, saw_nharmonics,
        stz_init, m, q, vtotal, vtang, time, tol, psi0, nparticles, saw_phases);
}

vector<double> test_timestep_saw_nok(py::array_t<double> quad_pts, py::array_t<double> x1_range, py::array_t<double> x2_range, py::array_t<double> x3_range,
        py::array_t<double> saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<double> saw_phihats, int saw_nharmonics,
        py::array_t<double> loc_init, double m, double q, double v_total, py::array_t<double> vtang, py::array_t<double> time,
        double tol, double psi0, int nparticles, std::optional<py::array_t<double>> saw_phases = std::nullopt);

inline vector<double> test_timestep_saw_nok(py::array_t<double> quad_pts, py::array_t<double> x1_range, py::array_t<double> x2_range, py::array_t<double> x3_range,
        double saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<double> saw_phihats, int saw_nharmonics,
        py::array_t<double> loc_init, double m, double q, double v_total, py::array_t<double> vtang, py::array_t<double> time,
        double tol, double psi0, int nparticles, std::optional<py::array_t<double>> saw_phases = std::nullopt) {
    return test_timestep_saw_nok(quad_pts, x1_range, x2_range, x3_range,
        saw_scalar_omega_array(saw_omega), saw_srange, saw_m, saw_n, saw_phihats, saw_nharmonics,
        loc_init, m, q, v_total, vtang, time, tol, psi0, nparticles, saw_phases);
}
#endif
