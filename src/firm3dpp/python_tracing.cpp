#include "pybind11/pybind11.h"
#include "pybind11/stl.h"
#include "pybind11/functional.h"
#include <limits>
namespace py = pybind11;
using std::shared_ptr;
using std::vector;
#include "tracing.h"
#include "tracing_helpers.h"
#ifdef USE_GSL
    #include "symplectic.h"
#endif


#ifdef USE_CUDA
using namespace pybind11::literals;

template <typename T>
static void bind_device_table(py::module_ &m, const char* name, const char* doc){
    using Table = DeviceInterpolantTable<T>;
    py::class_<Table>(m, name, doc)
        .def(py::init<py::array_t<T>, py::array_t<double>, py::array_t<double>, py::array_t<double>>(),
             py::arg("quad_pts").noconvert(), "x1_range"_a, "x2_range"_a, "x3_range"_a)
        .def("release", &Table::release_checked,
             "Free the device buffer; the table is empty afterwards. Throws if a "
             "live allocation cannot be freed.")
        .def("count", &Table::count)
        .def("nbytes", &Table::nbytes)
        .def("ncols", &Table::ncols)
        .def("n_x1", &Table::n_x1)
        .def("n_x2", &Table::n_x2)
        .def("n_x3", &Table::n_x3)
        .def("device_id", &Table::device_id)
        .def("flux_1d_mask", &Table::flux_1d_mask)
        .def("empty", &Table::empty)
        .def("is_valid", &Table::is_valid,
             "Whether the cached pointer is still a device allocation on its "
             "uploading CUDA device.")
        .def("dtype", &Table::dtype);
}

// Overloads of the tracing entry points that read a DeviceInterpolantTable in
// place of quad_pts. They are registered after the array overloads, so an
// array keeps resolving to the upload-per-call entry point.
template <typename Fn>
static void bind_saw_collision(py::module_ &m, const char* name, Fn fn){
    m.def(name, fn,
        py::arg("quad_pts").noconvert(),
        py::arg("srange"),
        py::arg("trange"),
        py::arg("zrange"),
        py::arg("saw_omega"),
        py::arg("saw_srange"),
        py::arg("saw_m"),
        py::arg("saw_n"),
        py::arg("saw_phihats").noconvert(),
        py::arg("saw_nharmonics"),
        py::arg("stz_init").noconvert(),
        py::arg("m"),
        py::arg("q"),
        py::arg("vtotal"),
        py::arg("vtang").noconvert(),
        py::arg("tmax"),
        py::arg("tol"),
        py::arg("dt_in").noconvert(),
        py::arg("mu_in").noconvert(),
        py::arg("psi0"),
        py::arg("nparticles"),
        py::arg("backgrounds"),
        py::arg("rng_seed") = (unsigned long long)0,
        py::arg("saw_phases") = py::none());
}

// Poincare entry points return (endpoints, hits, hit_counts).  The crossing
// planes and their stopping switches are the same ten trailing arguments for
// every kernel, so they are listed once per launch shape here rather than in
// six hand-written registrations.
template <bool coll, typename Fn>
static void bind_poincare_equilibrium(py::module_ &m, const char* name, Fn fn){
    if constexpr (coll) {
        m.def(name, fn,
            py::arg("quad_pts").noconvert(), py::arg("srange"), py::arg("trange"),
            py::arg("zrange"), py::arg("stz_init").noconvert(), py::arg("m"), py::arg("q"),
            py::arg("vtotal"), py::arg("vtang").noconvert(), py::arg("tmax"), py::arg("tol"),
            py::arg("dt_in").noconvert(), py::arg("psi0"), py::arg("nparticles"),
            py::arg("backgrounds"), py::arg("phases"), py::arg("n_zetas"),
            py::arg("m_thetas"), py::arg("omegas"), py::arg("vpars"),
            py::arg("max_hits"), py::arg("s_min") = 0.0, py::arg("s_max") = 1.0,
            py::arg("phases_stop") = false, py::arg("vpars_stop") = false,
            py::arg("vacuum") = false, py::arg("rng_seed") = (unsigned long long)0);
    } else {
        m.def(name, fn,
            py::arg("quad_pts").noconvert(), py::arg("srange"), py::arg("trange"),
            py::arg("zrange"), py::arg("stz_init").noconvert(), py::arg("m"), py::arg("q"),
            py::arg("vtotal"), py::arg("vtang").noconvert(), py::arg("tmax"), py::arg("tol"),
            py::arg("dt_in").noconvert(), py::arg("mu_in").noconvert(), py::arg("psi0"),
            py::arg("nparticles"), py::arg("phases"), py::arg("n_zetas"),
            py::arg("m_thetas"), py::arg("omegas"), py::arg("vpars"),
            py::arg("max_hits"), py::arg("s_min") = 0.0, py::arg("s_max") = 1.0,
            py::arg("phases_stop") = false, py::arg("vpars_stop") = false,
            py::arg("vacuum") = false);
    }
}

template <bool coll, typename Fn>
static void bind_poincare_saw(py::module_ &m, const char* name, Fn fn){
    if constexpr (coll) {
        m.def(name, fn,
            py::arg("quad_pts").noconvert(), py::arg("srange"), py::arg("trange"),
            py::arg("zrange"), py::arg("saw_omega"), py::arg("saw_srange"),
            py::arg("saw_m"), py::arg("saw_n"), py::arg("saw_phihats").noconvert(),
            py::arg("saw_nharmonics"), py::arg("stz_init").noconvert(), py::arg("m"),
            py::arg("q"), py::arg("vtotal"), py::arg("vtang").noconvert(),
            py::arg("tmax"), py::arg("tol"), py::arg("dt_in").noconvert(),
            py::arg("mu_in").noconvert(), py::arg("psi0"), py::arg("nparticles"),
            py::arg("backgrounds"), py::arg("phases"), py::arg("n_zetas"),
            py::arg("m_thetas"), py::arg("omegas"), py::arg("vpars"),
            py::arg("max_hits"), py::arg("s_min") = 0.0, py::arg("s_max") = 1.0,
            py::arg("phases_stop") = false, py::arg("vpars_stop") = false,
            py::arg("rng_seed") = (unsigned long long)0,
            py::arg("saw_phases") = py::none());
    } else {
        m.def(name, fn,
            py::arg("quad_pts").noconvert(), py::arg("srange"), py::arg("trange"),
            py::arg("zrange"), py::arg("saw_omega"), py::arg("saw_srange"),
            py::arg("saw_m"), py::arg("saw_n"), py::arg("saw_phihats").noconvert(),
            py::arg("saw_nharmonics"), py::arg("stz_init").noconvert(), py::arg("m"),
            py::arg("q"), py::arg("vtotal"), py::arg("vtang").noconvert(),
            py::arg("tmax"), py::arg("tol"), py::arg("dt_in").noconvert(),
            py::arg("mu_in").noconvert(), py::arg("psi0"), py::arg("nparticles"),
            py::arg("phases"), py::arg("n_zetas"), py::arg("m_thetas"),
            py::arg("omegas"), py::arg("vpars"), py::arg("max_hits"),
            py::arg("s_min") = 0.0, py::arg("s_max") = 1.0,
            py::arg("phases_stop") = false, py::arg("vpars_stop") = false,
            py::arg("saw_phases") = py::none());
    }
}

template <typename T, typename FirstArg>
using SawTraceFn = vector<T> (*)(FirstArg, py::array_t<double>, py::array_t<double>, py::array_t<double>,
    py::array_t<double>, py::array_t<double>, py::array_t<int>, py::array_t<int>, py::array_t<T>, int,
    py::array_t<T>, double, double, double, py::array_t<T>, py::array_t<double>, double, py::array_t<T>,
    py::array_t<T>, double, int, std::optional<py::array_t<double>>);

template <typename FirstArg>
using SawCollisionFn = vector<double> (*)(FirstArg, py::array_t<double>, py::array_t<double>, py::array_t<double>,
    py::array_t<double>, py::array_t<double>, py::array_t<int>, py::array_t<int>, py::array_t<double>, int,
    py::array_t<double>, double, double, double, py::array_t<double>, py::array_t<double>, double, py::array_t<double>,
    py::array_t<double>, double, int, const vector<ThermalBackground>&, unsigned long long, std::optional<py::array_t<double>>);

template <typename FirstArg>
using SawPoincareFn = PoincareArrays (*)(FirstArg, py::array_t<double>, py::array_t<double>, py::array_t<double>,
    py::array_t<double>, py::array_t<double>, py::array_t<int>, py::array_t<int>, py::array_t<double>, int,
    py::array_t<double>, double, double, double, py::array_t<double>, py::array_t<double>, double, py::array_t<double>,
    py::array_t<double>, double, int, const vector<double>&, const vector<double>&, const vector<double>&,
    const vector<double>&, const vector<double>&, int, double, double, bool, bool, std::optional<py::array_t<double>>);

template <typename FirstArg>
using SawCollisionPoincareFn = PoincareArrays (*)(FirstArg, py::array_t<double>, py::array_t<double>, py::array_t<double>,
    py::array_t<double>, py::array_t<double>, py::array_t<int>, py::array_t<int>, py::array_t<double>, int,
    py::array_t<double>, double, double, double, py::array_t<double>, py::array_t<double>, double, py::array_t<double>,
    py::array_t<double>, double, int, const vector<ThermalBackground>&, const vector<double>&, const vector<double>&,
    const vector<double>&, const vector<double>&, const vector<double>&, int, double, double, bool, bool,
    unsigned long long, std::optional<py::array_t<double>>);

static double strict_bool_reject_double(py::handle obj, const char* name)
{
    if (PyBool_Check(obj.ptr())) {
        throw std::invalid_argument(std::string(name) + " must be numeric, not bool");
    }
    if (PyFloat_Check(obj.ptr())) {
        return PyFloat_AsDouble(obj.ptr());
    }
    if (PyLong_Check(obj.ptr())) {
        const double val = PyLong_AsDouble(obj.ptr());
        if (val == -1.0 && PyErr_Occurred()) {
            PyErr_Clear();
            throw std::invalid_argument(std::string(name) + " must fit in float64");
        }
        return val;
    }
    py::module_ np = py::module_::import("numpy");
    if (py::isinstance(obj, np.attr("bool_"))) {
        throw std::invalid_argument(std::string(name) + " must be numeric, not bool");
    }
    if (!py::isinstance(obj, np.attr("floating"))
        && !py::isinstance(obj, np.attr("integer"))) {
        throw std::invalid_argument(std::string(name) + " must be a real scalar");
    }
    try {
        return py::cast<double>(obj);
    } catch (const py::cast_error&) {
        throw std::invalid_argument(std::string(name) + " must be numeric");
    }
}

static int64_t strict_int64(py::handle obj, const char* name)
{
    if (PyBool_Check(obj.ptr())) {
        throw std::invalid_argument(std::string(name) + " must be an integer");
    }
    if (!PyLong_Check(obj.ptr())) {
        py::module_ np = py::module_::import("numpy");
        if (py::isinstance(obj, np.attr("bool_"))
            || !py::isinstance(obj, np.attr("integer"))) {
            throw std::invalid_argument(std::string(name) + " must be an integer");
        }
    }
    py::object index = py::reinterpret_steal<py::object>(PyNumber_Index(obj.ptr()));
    if (!index) {
        PyErr_Clear();
        throw std::invalid_argument(std::string(name) + " must be an integer");
    }
    int overflow = 0;
    const long long value = PyLong_AsLongLongAndOverflow(index.ptr(), &overflow);
    if (overflow || PyErr_Occurred()
        || value < std::numeric_limits<int64_t>::min()
        || value > std::numeric_limits<int64_t>::max()) {
        PyErr_Clear();
        throw std::invalid_argument(std::string(name) + " must fit in a signed 64-bit integer");
    }
    return static_cast<int64_t>(value);
}

static int strict_int32(py::handle obj, const char* name)
{
    const int64_t value = strict_int64(obj, name);
    if (value < std::numeric_limits<int32_t>::min()
        || value > std::numeric_limits<int32_t>::max()) {
        throw std::invalid_argument(std::string(name) + " must fit in a signed 32-bit integer");
    }
    return static_cast<int>(value);
}

template <typename T>
static vector<T> strict_wba_vec(py::handle obj, const char* name, T (*extract)(py::handle, const char*))
{
    if (PyUnicode_Check(obj.ptr()) || PyBytes_Check(obj.ptr())) {
        throw std::invalid_argument(std::string(name) + " must be a sequence of numbers");
    }
    auto iterator = py::reinterpret_steal<py::iterator>(PyObject_GetIter(obj.ptr()));
    if (!iterator) {
        PyErr_Clear();
        throw std::invalid_argument(std::string(name) + " must be a sequence of numbers");
    }
    vector<T> values;
    for (py::handle value : iterator) {
        values.push_back(extract(value, name));
    }
    return values;
}

static vector<int> strict_int_vec(py::handle obj, const char* name)
{
    return strict_wba_vec(obj, name, strict_int32);
}

static vector<double> strict_double_vec(py::handle obj, const char* name)
{
    return strict_wba_vec(obj, name, strict_bool_reject_double);
}

template <typename First, typename... Args>
static void bind_wba_equilibrium(py::module_ &m, const char* name, WbaArrays (*fn)(First, Args...),
    const char* first_arg, bool noconvert_first = false)
{
    auto arg0 = py::arg(first_arg);
    if (noconvert_first) {
        arg0.noconvert();
    }
    m.def(name, [fn](First source, py::array_t<double> srange, py::array_t<double> trange,
            py::array_t<double> zrange, py::array_t<double> psip_cells,
            std::optional<py::array_t<double>> I_cells,
            py::array_t<double> stz_init, py::object m, py::object q,
            py::object vtotal, py::array_t<double> vtang, py::array_t<double> tmax,
            py::object tol, py::array_t<double> dt_in, py::array_t<double> mu_in,
            py::object psi0, py::object nparticles, py::object phases, py::object n_zetas,
            py::object m_thetas, py::object omegas, py::object vpars, py::object max_hits,
            py::object s_min, py::object s_max, bool phases_stop, bool vpars_stop, bool vacuum,
            py::object dt_save, py::object max_samples,
            py::object helicity_M, py::object helicity_N, py::object helicity_Mp,
            py::object helicity_Np, py::object eval_mode, py::object eval_indices,
            py::object hits_per_map, py::object seg_tmax, bool record_energy) {
            return fn(source, srange, trange, zrange, psip_cells, I_cells,
                stz_init, strict_bool_reject_double(m, "m"), strict_bool_reject_double(q, "q"),
                strict_bool_reject_double(vtotal, "vtotal"), vtang, tmax,
                strict_bool_reject_double(tol, "tol"), dt_in, mu_in,
                strict_bool_reject_double(psi0, "psi0"), strict_int32(nparticles, "nparticles"),
                strict_double_vec(phases, "phases"), strict_double_vec(n_zetas, "n_zetas"),
                strict_double_vec(m_thetas, "m_thetas"), strict_double_vec(omegas, "omegas"),
                strict_double_vec(vpars, "vpars"), strict_int64(max_hits, "max_hits"),
                strict_bool_reject_double(s_min, "s_min"), strict_bool_reject_double(s_max, "s_max"),
                phases_stop, vpars_stop, vacuum,
                strict_bool_reject_double(dt_save, "dt_save"), strict_int64(max_samples, "max_samples"),
                strict_int64(helicity_M, "helicity_M"), strict_int64(helicity_N, "helicity_N"),
                strict_int64(helicity_Mp, "helicity_Mp"), strict_int64(helicity_Np, "helicity_Np"),
                strict_int32(eval_mode, "eval_mode"), strict_int_vec(eval_indices, "eval_indices"),
                strict_int64(hits_per_map, "hits_per_map"), strict_bool_reject_double(seg_tmax, "seg_tmax"),
                record_energy);
        },
        arg0, py::arg("srange"), py::arg("trange"), py::arg("zrange"),
        py::arg("psip_cells"), py::arg("I_cells"),
        py::arg("stz_init").noconvert(), py::arg("m"), py::arg("q"),
        py::arg("vtotal"), py::arg("vtang").noconvert(), py::arg("tmax"),
        py::arg("tol"), py::arg("dt_in").noconvert(),
        py::arg("mu_in").noconvert(), py::arg("psi0"), py::arg("nparticles"),
        py::arg("phases"), py::arg("n_zetas"), py::arg("m_thetas"),
        py::arg("omegas"), py::arg("vpars"), py::arg("max_hits"),
        py::arg("s_min"), py::arg("s_max"),
        py::arg("phases_stop"), py::arg("vpars_stop"),
        py::arg("vacuum"), py::arg("dt_save"), py::arg("max_samples"),
        py::arg("helicity_M"), py::arg("helicity_N"), py::arg("helicity_Mp"),
        py::arg("helicity_Np"), py::arg("eval_mode"), py::arg("eval_indices"),
        py::arg("hits_per_map"), py::arg("seg_tmax"), py::arg("record_energy"));
}

template <typename First, typename... Args>
static void bind_wba_saw(py::module_ &m, const char* name, WbaArrays (*fn)(First, Args...),
    const char* first_arg, bool noconvert_first = false)
{
    auto arg0 = py::arg(first_arg);
    if (noconvert_first) {
        arg0.noconvert();
    }
    m.def(name, [fn](First source, py::array_t<double> srange, py::array_t<double> trange,
            py::array_t<double> zrange, py::array_t<double> psip_cells,
            py::array_t<double> saw_omega, py::array_t<double> saw_srange,
            py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<double> saw_phihats,
            int saw_nharmonics, py::array_t<double> stz_init, py::object m, py::object q,
            py::object vtotal, py::array_t<double> vtang, py::array_t<double> tmax,
            py::object tol, py::array_t<double> dt_in, py::array_t<double> mu_in,
            py::object psi0, py::object nparticles, py::object phases, py::object n_zetas,
            py::object m_thetas, py::object omegas, py::object vpars, py::object max_hits,
            py::object s_min, py::object s_max, bool phases_stop, bool vpars_stop,
            py::object dt_save, py::object max_samples,
            py::object helicity_M, py::object helicity_N, py::object helicity_Mp,
            py::object helicity_Np, py::object eval_mode, py::object eval_indices,
            py::object hits_per_map, py::object seg_tmax, bool record_energy,
            std::optional<py::array_t<double>> saw_phases) {
            return fn(source, srange, trange, zrange, psip_cells, saw_omega, saw_srange,
                saw_m, saw_n, saw_phihats, saw_nharmonics,
                stz_init, strict_bool_reject_double(m, "m"), strict_bool_reject_double(q, "q"),
                strict_bool_reject_double(vtotal, "vtotal"), vtang, tmax,
                strict_bool_reject_double(tol, "tol"), dt_in, mu_in,
                strict_bool_reject_double(psi0, "psi0"), strict_int32(nparticles, "nparticles"),
                strict_double_vec(phases, "phases"), strict_double_vec(n_zetas, "n_zetas"),
                strict_double_vec(m_thetas, "m_thetas"), strict_double_vec(omegas, "omegas"),
                strict_double_vec(vpars, "vpars"), strict_int64(max_hits, "max_hits"),
                strict_bool_reject_double(s_min, "s_min"), strict_bool_reject_double(s_max, "s_max"),
                phases_stop, vpars_stop,
                strict_bool_reject_double(dt_save, "dt_save"), strict_int64(max_samples, "max_samples"),
                strict_int64(helicity_M, "helicity_M"), strict_int64(helicity_N, "helicity_N"),
                strict_int64(helicity_Mp, "helicity_Mp"), strict_int64(helicity_Np, "helicity_Np"),
                strict_int32(eval_mode, "eval_mode"), strict_int_vec(eval_indices, "eval_indices"),
                strict_int64(hits_per_map, "hits_per_map"), strict_bool_reject_double(seg_tmax, "seg_tmax"),
                record_energy, saw_phases);
        },
        arg0, py::arg("srange"), py::arg("trange"), py::arg("zrange"),
        py::arg("psip_cells"), py::arg("saw_omega"), py::arg("saw_srange"),
        py::arg("saw_m"), py::arg("saw_n"), py::arg("saw_phihats").noconvert(),
        py::arg("saw_nharmonics"), py::arg("stz_init").noconvert(), py::arg("m"),
        py::arg("q"), py::arg("vtotal"), py::arg("vtang").noconvert(),
        py::arg("tmax"), py::arg("tol"), py::arg("dt_in").noconvert(),
        py::arg("mu_in").noconvert(), py::arg("psi0"), py::arg("nparticles"),
        py::arg("phases"), py::arg("n_zetas"), py::arg("m_thetas"),
        py::arg("omegas"), py::arg("vpars"), py::arg("max_hits"),
        py::arg("s_min"), py::arg("s_max"),
        py::arg("phases_stop"), py::arg("vpars_stop"),
        py::arg("dt_save"), py::arg("max_samples"),
        py::arg("helicity_M"), py::arg("helicity_N"), py::arg("helicity_Mp"),
        py::arg("helicity_Np"), py::arg("eval_mode"), py::arg("eval_indices"),
        py::arg("hits_per_map"), py::arg("seg_tmax"), py::arg("record_energy"),
        py::arg("saw_phases") = py::none());
}

static bool strict_bool(py::handle obj, const char* name)
{
    if (!PyBool_Check(obj.ptr())) {
        throw py::type_error(std::string(name) + " must be a bool");
    }
    return obj.ptr() == Py_True;
}

template <typename First, typename... Args>
static void bind_sympl(py::module_ &m, const char* name, SymplArrays (*fn)(First, Args...),
    const char* first_arg, bool noconvert_first = false)
{
    auto arg0 = py::arg(first_arg);
    if (noconvert_first) {
        arg0.noconvert();
    }
    m.def(name, [fn](First source, py::array_t<double> srange,
            py::array_t<double> trange, py::array_t<double> zrange,
            py::array_t<double> psip_cells, py::array_t<double> stz_init,
            py::object m, py::object q, py::object vtotal,
            py::array_t<double> vtang, py::array_t<double> tmax,
            py::object dt, py::object roottol, py::object dt_save,
            py::array_t<double> mu_in, py::object psi0, py::object nparticles,
            py::object phases, py::object n_zetas, py::object m_thetas,
            py::object omegas, py::object vpars, py::object max_hits,
            py::object s_min, py::object s_max, py::object phases_stop,
            py::object vpars_stop, py::object vacuum,
            py::object forget_exact_path, py::object predictor_step,
            py::object max_save_pts, py::object stop_on_max_hits) {
            return fn(source, srange, trange, zrange, psip_cells, stz_init,
                strict_bool_reject_double(m, "m"),
                strict_bool_reject_double(q, "q"),
                strict_bool_reject_double(vtotal, "vtotal"), vtang, tmax,
                strict_bool_reject_double(dt, "dt"),
                strict_bool_reject_double(roottol, "roottol"),
                strict_bool_reject_double(dt_save, "dt_save"), mu_in,
                strict_bool_reject_double(psi0, "psi0"),
                strict_int32(nparticles, "nparticles"),
                strict_double_vec(phases, "phases"),
                strict_double_vec(n_zetas, "n_zetas"),
                strict_double_vec(m_thetas, "m_thetas"),
                strict_double_vec(omegas, "omegas"),
                strict_double_vec(vpars, "vpars"),
                strict_int64(max_hits, "max_hits"),
                strict_bool_reject_double(s_min, "s_min"),
                strict_bool_reject_double(s_max, "s_max"),
                strict_bool(phases_stop, "phases_stop"),
                strict_bool(vpars_stop, "vpars_stop"),
                strict_bool(vacuum, "vacuum"),
                strict_bool(forget_exact_path, "forget_exact_path"),
                strict_bool(predictor_step, "predictor_step"),
                strict_int64(max_save_pts, "max_save_pts"),
                strict_bool(stop_on_max_hits, "stop_on_max_hits"));
        },
        arg0, py::arg("srange"), py::arg("trange"), py::arg("zrange"),
        py::arg("psip_cells").noconvert(), py::arg("stz_init").noconvert(),
        py::arg("m"), py::arg("q"), py::arg("vtotal"),
        py::arg("vtang").noconvert(), py::arg("tmax").noconvert(),
        py::arg("dt"), py::arg("roottol"), py::arg("dt_save"),
        py::arg("mu_in").noconvert(), py::arg("psi0"), py::arg("nparticles"),
        py::arg("phases"), py::arg("n_zetas"), py::arg("m_thetas"),
        py::arg("omegas"), py::arg("vpars"), py::arg("max_hits"),
        py::arg("s_min"), py::arg("s_max"), py::arg("phases_stop"),
        py::arg("vpars_stop"), py::arg("vacuum"),
        py::arg("forget_exact_path"),
        py::arg("predictor_step") = py::bool_(true),
        py::arg("max_save_pts") = py::int_(0),
        py::arg("stop_on_max_hits") = py::bool_(true));
}

template <typename T>
using SawTestDerivFn = py::array_t<T> (*)(py::array_t<T>, py::array_t<double>, py::array_t<double>, py::array_t<double>,
    py::array_t<double>, py::array_t<double>, py::array_t<int>, py::array_t<int>, py::array_t<T>, int,
    py::array_t<T>, py::array_t<T>, py::array_t<T>, double, double, double, double, int, std::optional<py::array_t<double>>);

using SawTestTimestepFn = vector<double> (*)(py::array_t<double>, py::array_t<double>, py::array_t<double>, py::array_t<double>,
    py::array_t<double>, py::array_t<double>, py::array_t<int>, py::array_t<int>, py::array_t<double>, int,
    py::array_t<double>, double, double, double, py::array_t<double>, py::array_t<double>, double, double, int,
    std::optional<py::array_t<double>>);

template <typename T>
static void bind_table_tracing(py::module_ &m){
    m.def("cartesian_gpu_tracing", &cartesian_gpu_tracing_with_table<T>,
        "quad_pts"_a, "rrange"_a, "phirange"_a, "zrange"_a, "xyz_init"_a.noconvert(), "m"_a, "q"_a,
        "vtotal"_a, "vtang"_a.noconvert(), "tmax"_a, "tol"_a, "dt_in"_a.noconvert(), "mu_in"_a.noconvert(),
        "nparticles"_a);
    m.def("boozer_gpu_tracing", &boozer_gpu_tracing_with_table<T>,
        "quad_pts"_a, "srange"_a, "trange"_a, "zrange"_a, "stz_init"_a.noconvert(), "m"_a, "q"_a,
        "vtotal"_a, "vtang"_a.noconvert(), "tmax"_a, "tol"_a, "dt_in"_a.noconvert(), "mu_in"_a.noconvert(),
        "psi0"_a, "nparticles"_a, "vacuum"_a = false);
    if constexpr (std::is_same_v<T, double>) {
        m.def("boozer_collision_gpu_tracing", &boozer_collision_gpu_tracing_with_table,
            "quad_pts"_a, "srange"_a, "trange"_a, "zrange"_a, "stz_init"_a.noconvert(), "m"_a, "q"_a,
            "vtotal"_a, "vtang"_a.noconvert(), "tmax"_a, "tol"_a, "dt_in"_a.noconvert(), "psi0"_a,
            "nparticles"_a, "backgrounds"_a, "vacuum"_a = false, "rng_seed"_a = (unsigned long long)0);
        m.def("cartesian_collision_gpu_tracing", &cartesian_collision_gpu_tracing_with_table,
            "quad_pts"_a, "rrange"_a, "phirange"_a, "zrange"_a, "xyz_init"_a.noconvert(), "m"_a, "q"_a,
            "vtotal"_a, "vtang"_a.noconvert(), "tmax"_a, "tol"_a, "dt_in"_a.noconvert(), "nparticles"_a,
            "backgrounds"_a, "rng_seed"_a = (unsigned long long)0);
        bind_saw_collision(m, "boozer_saw_collision_gpu_tracing",
            static_cast<SawCollisionFn<DeviceInterpolantTable<double> const&>>(&boozer_saw_collision_gpu_tracing_with_table));
        bind_saw_collision(m, "boozer_saw_nok_collision_gpu_tracing",
            static_cast<SawCollisionFn<DeviceInterpolantTable<double> const&>>(&boozer_saw_nok_collision_gpu_tracing_with_table));
        bind_poincare_equilibrium<false>(m, "boozer_poincare_gpu_tracing",
            &boozer_poincare_gpu_tracing_with_table);
        bind_poincare_equilibrium<true>(m, "boozer_collision_poincare_gpu_tracing",
            &boozer_collision_poincare_gpu_tracing_with_table);
        bind_poincare_saw<false>(m, "boozer_saw_poincare_gpu_tracing",
            static_cast<SawPoincareFn<DeviceInterpolantTable<double> const&>>(&boozer_saw_poincare_gpu_tracing_with_table));
        bind_poincare_saw<false>(m, "boozer_saw_nok_poincare_gpu_tracing",
            static_cast<SawPoincareFn<DeviceInterpolantTable<double> const&>>(&boozer_saw_nok_poincare_gpu_tracing_with_table));
        bind_poincare_saw<true>(m, "boozer_saw_collision_poincare_gpu_tracing",
            static_cast<SawCollisionPoincareFn<DeviceInterpolantTable<double> const&>>(&boozer_saw_collision_poincare_gpu_tracing_with_table));
        bind_poincare_saw<true>(m, "boozer_saw_nok_collision_poincare_gpu_tracing",
            static_cast<SawCollisionPoincareFn<DeviceInterpolantTable<double> const&>>(&boozer_saw_nok_collision_poincare_gpu_tracing_with_table));
    }
    using SawFn = SawTraceFn<T, DeviceInterpolantTable<T> const&>;
    const std::pair<const char*, SawFn> saw_entry_points[] = {
        {"boozer_saw_gpu_tracing", static_cast<SawFn>(&boozer_saw_gpu_tracing_with_table<T>)},
        {"boozer_saw_nok_gpu_tracing", static_cast<SawFn>(&boozer_saw_nok_gpu_tracing_with_table<T>)}};
    for (const auto& [name, fn] : saw_entry_points) {
        m.def(name, fn, "quad_pts"_a, "srange"_a, "trange"_a, "zrange"_a, "saw_omega"_a, "saw_srange"_a,
            "saw_m"_a, "saw_n"_a, "saw_phihats"_a.noconvert(), "saw_nharmonics"_a, "stz_init"_a.noconvert(),
            "m"_a, "q"_a, "vtotal"_a, "vtang"_a.noconvert(), "tmax"_a, "tol"_a, "dt_in"_a.noconvert(),
            "mu_in"_a.noconvert(), "psi0"_a, "nparticles"_a, "saw_phases"_a = py::none());
    }
}
#endif

void init_tracing(py::module_ &m){
    py::class_<StoppingCriterion, shared_ptr<StoppingCriterion>>(m, "StoppingCriterion", py::module_local());
    py::class_<IterationStoppingCriterion, shared_ptr<IterationStoppingCriterion>, StoppingCriterion>(m, "IterationStoppingCriterion", py::module_local())
        .def(py::init<int>());
    py::class_<MaxToroidalFluxStoppingCriterion, shared_ptr<MaxToroidalFluxStoppingCriterion>, StoppingCriterion>(m, "MaxToroidalFluxStoppingCriterion", py::module_local())
        .def(py::init<double>())
        .def("get_max_s", &MaxToroidalFluxStoppingCriterion::get_max_s);
    py::class_<MinToroidalFluxStoppingCriterion, shared_ptr<MinToroidalFluxStoppingCriterion>, StoppingCriterion>(m, "MinToroidalFluxStoppingCriterion", py::module_local())
        .def(py::init<double>())
        .def("get_min_s", &MinToroidalFluxStoppingCriterion::get_min_s);
    py::class_<ToroidalTransitStoppingCriterion, shared_ptr<ToroidalTransitStoppingCriterion>, StoppingCriterion>(m, "ToroidalTransitStoppingCriterion", py::module_local())
        .def(py::init<int>());
    py::class_<StepSizeStoppingCriterion, shared_ptr<StepSizeStoppingCriterion>, StoppingCriterion>(m, "StepSizeStoppingCriterion", py::module_local())
        .def(py::init<double>());

    m.attr("COLL_MAX_SPECIES") = py::int_(COLL_MAX_SPECIES);

    py::class_<ThermalBackground>(m, "ThermalBackground")
        .def(py::init<>())
        .def_readwrite("s_grid",     &ThermalBackground::s_grid)
        .def_readwrite("n_grid",     &ThermalBackground::n_grid)
        .def_readwrite("T_grid",     &ThermalBackground::T_grid)
        .def_readwrite("mass",       &ThermalBackground::mass)
        .def_readwrite("charge",     &ThermalBackground::charge);

    py::class_<CollisionCoefficients>(m, "CollisionCoefficients")
        .def_readonly("D_par",     &CollisionCoefficients::D_par)
        .def_readonly("dD_par_dv", &CollisionCoefficients::dD_par_dv)
        .def_readonly("nu_D",      &CollisionCoefficients::nu_D)
        .def_readonly("K",         &CollisionCoefficients::K)
        .def_readonly("v_cutoff",  &CollisionCoefficients::v_cutoff);

    m.def("chandrasekhar_G", &chandrasekhar_G, py::arg("x"));
    m.def("chandrasekhar_G_deriv", &chandrasekhar_G_deriv, py::arg("x"));

    m.def("milstein_collision_step",
        [](double v, double xi, const CollisionCoefficients& coef,
           double h, double dW_v, double dW_xi) {
            milstein_collision_step(v, xi, coef, h, dW_v, dW_xi);
            return py::make_tuple(v, xi);
        },
        py::arg("v"),
        py::arg("xi"),
        py::arg("coef"),
        py::arg("h"),
        py::arg("dW_v"),
        py::arg("dW_xi")
    );

    m.def("compute_collision_coefficients", &compute_collision_coefficients,
        py::arg("v"),
        py::arg("s"),
        py::arg("m_a"),
        py::arg("q_a"),
        py::arg("backgrounds")
    );

    m.def("min_coulomb_log", &min_coulomb_log,
        py::arg("v"),
        py::arg("s"),
        py::arg("m_a"),
        py::arg("q_a"),
        py::arg("backgrounds")
    );

    m.def("collision_substeps", &collision_substeps,
        py::arg("v"),
        py::arg("coef"),
        py::arg("h")
    );

    m.def("particle_guiding_center_boozer_collision_tracing",
        &particle_guiding_center_boozer_collision_tracing,
        py::arg("field"),
        py::arg("stz_init"),
        py::arg("m"),
        py::arg("q"),
        py::arg("vtotal"),
        py::arg("vtang"),
        py::arg("tmax"),
        py::arg("backgrounds"),
        py::arg("vacuum"),
        py::arg("noK"),
        py::arg("stopping_criteria")=vector<shared_ptr<StoppingCriterion>>{},
        py::arg("axis")=2,
        py::arg("abstol")=1e-9,
        py::arg("reltol")=1e-9,
        py::arg("ode_solver")="dormand_prince",
        py::arg("DP_hmin")=0.0,
        py::arg("rng_seed")=uint64_t(0),
        py::arg("phases")=vector<double>{},
        py::arg("n_zetas")=vector<double>{},
        py::arg("m_thetas")=vector<double>{},
        py::arg("omegas")=vector<double>{},
        py::arg("vpars")=vector<double>{},
        py::arg("phases_stop")=false,
        py::arg("vpars_stop")=false
    );

    m.def("particle_guiding_center_boozer_perturbed_collision_tracing",
        &particle_guiding_center_boozer_perturbed_collision_tracing,
        py::arg("perturbed_field"),
        py::arg("stz_init"),
        py::arg("m"),
        py::arg("q"),
        py::arg("vtang"),
        py::arg("mu_init"),
        py::arg("tmax"),
        py::arg("backgrounds"),
        py::arg("vacuum"),
        py::arg("noK"),
        py::arg("stopping_criteria")=vector<shared_ptr<StoppingCriterion>>{},
        py::arg("axis")=2,
        py::arg("abstol")=1e-9,
        py::arg("reltol")=1e-9,
        py::arg("ode_solver")="dormand_prince",
        py::arg("DP_hmin")=0.0,
        py::arg("rng_seed")=uint64_t(0),
        py::arg("phases")=vector<double>{},
        py::arg("n_zetas")=vector<double>{},
        py::arg("m_thetas")=vector<double>{},
        py::arg("omegas")=vector<double>{},
        py::arg("vpars")=vector<double>{},
        py::arg("phases_stop")=false,
        py::arg("vpars_stop")=false
    );

    m.def("particle_guiding_center_boozer_tracing", &particle_guiding_center_boozer_tracing,
        py::arg("field"),
        py::arg("stz_init"),
        py::arg("m"),
        py::arg("q"),
        py::arg("vtotal"),
        py::arg("vtang"),
        py::arg("tmax"),
        py::arg("vacuum"),
        py::arg("noK"),
        py::arg("phases")=vector<double>{},
        py::arg("n_zetas")=vector<double>{},
        py::arg("m_thetas")=vector<double>{},
        py::arg("omegas")=vector<double>{},
        py::arg("vpars")=vector<double>{},
        py::arg("stopping_criteria")=vector<shared_ptr<StoppingCriterion>>{},
        py::arg("dt_save")=1e-6,
        py::arg("forget_exact_path")=false,
        py::arg("phases_stop")=false,
        py::arg("vpars_stop")=false,
        py::arg("axis")=0,
        py::arg("abstol")=1e-9,
        py::arg("reltol")=1e-9,
        py::arg("ODE_solver")="boost",
        py::arg("predictor_step")=true,
        py::arg("roottol")=1e-9,
        py::arg("dt")=1e-7,
        py::arg("DP_hmin")=0.0
        );

    m.def("particle_guiding_center_boozer_perturbed_tracing", &particle_guiding_center_boozer_perturbed_tracing,
        py::arg("pertrurbed_field"),
        py::arg("stz_init"),
        py::arg("m"),
        py::arg("q"),
        py::arg("vtotal"),
        py::arg("vtang"),
        py::arg("mu"),
        py::arg("tmax"),
        py::arg("abstol"),
        py::arg("reltol"),
        py::arg("vacuum"),
        py::arg("noK"),
        py::arg("phases")=vector<double>{},
        py::arg("n_zetas")=vector<double>{},
        py::arg("m_thetas")=vector<double>{},
        py::arg("omegas")=vector<double>{},
        py::arg("stopping_criteria")=vector<shared_ptr<StoppingCriterion>>{},
        py::arg("dt_save")=1e-6,
        py::arg("phases_stop")=false,
        py::arg("vpars_stop")=false,
        py::arg("forget_exact_path")=false,
        py::arg("axis")=0,
        py::arg("vpars")=vector<double>{},
        py::arg("ODE_solver")="boost",
        py::arg("DP_hmin")=0.0
    );

#ifdef USE_CUDA
    m.def("cartesian_gpu_tracing", &cartesian_gpu_tracing<double>,
        py::arg("quad_pts").noconvert(),
        py::arg("rrange"),
        py::arg("phirange"),
        py::arg("zrange"),
        py::arg("xyz_init").noconvert(),
        py::arg("m"),
        py::arg("q"),
        py::arg("vtotal"),
        py::arg("vtang").noconvert(),
        py::arg("tmax"),
        py::arg("tol"),
        py::arg("dt_in").noconvert(),
        py::arg("mu_in").noconvert(),
        py::arg("nparticles")
        );

    m.def("cartesian_gpu_tracing", &cartesian_gpu_tracing<float>,
        py::arg("quad_pts").noconvert(),
        py::arg("rrange"),
        py::arg("phirange"),
        py::arg("zrange"),
        py::arg("xyz_init").noconvert(),
        py::arg("m"),
        py::arg("q"),
        py::arg("vtotal"),
        py::arg("vtang").noconvert(),
        py::arg("tmax"),
        py::arg("tol"),
        py::arg("dt_in").noconvert(),
        py::arg("mu_in").noconvert(),
        py::arg("nparticles")
        );

    m.def("boozer_gpu_tracing", &boozer_gpu_tracing<double>,
        py::arg("quad_pts").noconvert(),
        py::arg("srange"),
        py::arg("trange"),
        py::arg("zrange"),
        py::arg("stz_init").noconvert(),
        py::arg("m"),
        py::arg("q"),
        py::arg("vtotal"),
        py::arg("vtang").noconvert(),
        py::arg("tmax"),
        py::arg("tol"),
        py::arg("dt_in").noconvert(),
        py::arg("mu_in").noconvert(),
        py::arg("psi0"),
        py::arg("nparticles"),
        py::arg("vacuum") = false
        );

    m.def("boozer_gpu_tracing", &boozer_gpu_tracing<float>,
        py::arg("quad_pts").noconvert(),
        py::arg("srange"),
        py::arg("trange"),
        py::arg("zrange"),
        py::arg("stz_init").noconvert(),
        py::arg("m"),
        py::arg("q"),
        py::arg("vtotal"),
        py::arg("vtang").noconvert(),
        py::arg("tmax"),
        py::arg("tol"),
        py::arg("dt_in").noconvert(),
        py::arg("mu_in").noconvert(),
        py::arg("psi0"),
        py::arg("nparticles"),
        py::arg("vacuum") = false
        );


    m.def("boozer_collision_gpu_tracing", &boozer_collision_gpu_tracing,
        py::arg("quad_pts").noconvert(),
        py::arg("srange"),
        py::arg("trange"),
        py::arg("zrange"),
        py::arg("stz_init").noconvert(),
        py::arg("m"),
        py::arg("q"),
        py::arg("vtotal"),
        py::arg("vtang").noconvert(),
        py::arg("tmax"),
        py::arg("tol"),
        py::arg("dt_in").noconvert(),
        py::arg("psi0"),
        py::arg("nparticles"),
        py::arg("backgrounds"),
        py::arg("vacuum")=false,
        py::arg("rng_seed")=(unsigned long long)0
    );

    m.def("cartesian_collision_gpu_tracing", &cartesian_collision_gpu_tracing,
        py::arg("quad_pts").noconvert(),
        py::arg("rrange"),
        py::arg("phirange"),
        py::arg("zrange"),
        py::arg("xyz_init").noconvert(),
        py::arg("m"),
        py::arg("q"),
        py::arg("vtotal"),
        py::arg("vtang").noconvert(),
        py::arg("tmax"),
        py::arg("tol"),
        py::arg("dt_in").noconvert(),
        py::arg("nparticles"),
        py::arg("backgrounds"),
        py::arg("rng_seed")=(unsigned long long)0
    );

    m.def("boozer_saw_gpu_tracing", static_cast<SawTraceFn<double, py::array_t<double>>>(&boozer_saw_gpu_tracing<double>),
        py::arg("quad_pts").noconvert(),
        py::arg("srange"),
        py::arg("trange"),
        py::arg("zrange"),
        py::arg("saw_omega"),
        py::arg("saw_srange"),
        py::arg("saw_m"),
        py::arg("saw_n"),
        py::arg("saw_phihats").noconvert(),
        py::arg("saw_nharmonics"),
        py::arg("stz_init").noconvert(),
        py::arg("m"),
        py::arg("q"),
        py::arg("vtotal"),
        py::arg("vtang").noconvert(),
        py::arg("tmax"),
        py::arg("tol"),
        py::arg("dt_in").noconvert(),
        py::arg("mu_in").noconvert(),
        py::arg("psi0"),
        py::arg("nparticles"),
        py::arg("saw_phases") = py::none()
        );

    m.def("boozer_saw_gpu_tracing", static_cast<SawTraceFn<float, py::array_t<float>>>(&boozer_saw_gpu_tracing<float>),
        py::arg("quad_pts").noconvert(),
        py::arg("srange"),
        py::arg("trange"),
        py::arg("zrange"),
        py::arg("saw_omega"),
        py::arg("saw_srange"),
        py::arg("saw_m"),
        py::arg("saw_n"),
        py::arg("saw_phihats").noconvert(),
        py::arg("saw_nharmonics"),
        py::arg("stz_init").noconvert(),
        py::arg("m"),
        py::arg("q"),
        py::arg("vtotal"),
        py::arg("vtang").noconvert(),
        py::arg("tmax"),
        py::arg("tol"),
        py::arg("dt_in").noconvert(),
        py::arg("mu_in").noconvert(),
        py::arg("psi0"),
        py::arg("nparticles"),
        py::arg("saw_phases") = py::none()
        );

    m.def("boozer_saw_nok_gpu_tracing", static_cast<SawTraceFn<double, py::array_t<double>>>(&boozer_saw_nok_gpu_tracing<double>),
        py::arg("quad_pts").noconvert(),
        py::arg("srange"),
        py::arg("trange"),
        py::arg("zrange"),
        py::arg("saw_omega"),
        py::arg("saw_srange"),
        py::arg("saw_m"),
        py::arg("saw_n"),
        py::arg("saw_phihats").noconvert(),
        py::arg("saw_nharmonics"),
        py::arg("stz_init").noconvert(),
        py::arg("m"),
        py::arg("q"),
        py::arg("vtotal"),
        py::arg("vtang").noconvert(),
        py::arg("tmax"),
        py::arg("tol"),
        py::arg("dt_in").noconvert(),
        py::arg("mu_in").noconvert(),
        py::arg("psi0"),
        py::arg("nparticles"),
        py::arg("saw_phases") = py::none()
        );

    m.def("boozer_saw_nok_gpu_tracing", static_cast<SawTraceFn<float, py::array_t<float>>>(&boozer_saw_nok_gpu_tracing<float>),
        py::arg("quad_pts").noconvert(),
        py::arg("srange"),
        py::arg("trange"),
        py::arg("zrange"),
        py::arg("saw_omega"),
        py::arg("saw_srange"),
        py::arg("saw_m"),
        py::arg("saw_n"),
        py::arg("saw_phihats").noconvert(),
        py::arg("saw_nharmonics"),
        py::arg("stz_init").noconvert(),
        py::arg("m"),
        py::arg("q"),
        py::arg("vtotal"),
        py::arg("vtang").noconvert(),
        py::arg("tmax"),
        py::arg("tol"),
        py::arg("dt_in").noconvert(),
        py::arg("mu_in").noconvert(),
        py::arg("psi0"),
        py::arg("nparticles"),
        py::arg("saw_phases") = py::none()
        );

    bind_saw_collision(m, "boozer_saw_collision_gpu_tracing",
        static_cast<SawCollisionFn<py::array_t<double>>>(&boozer_saw_collision_gpu_tracing));
    bind_saw_collision(m, "boozer_saw_nok_collision_gpu_tracing",
        static_cast<SawCollisionFn<py::array_t<double>>>(&boozer_saw_nok_collision_gpu_tracing));

    bind_poincare_equilibrium<false>(m, "boozer_poincare_gpu_tracing",
        &boozer_poincare_gpu_tracing);
    bind_poincare_equilibrium<true>(m, "boozer_collision_poincare_gpu_tracing",
        &boozer_collision_poincare_gpu_tracing);
    bind_poincare_saw<false>(m, "boozer_saw_poincare_gpu_tracing",
        static_cast<SawPoincareFn<py::array_t<double>>>(&boozer_saw_poincare_gpu_tracing));
    bind_poincare_saw<false>(m, "boozer_saw_nok_poincare_gpu_tracing",
        static_cast<SawPoincareFn<py::array_t<double>>>(&boozer_saw_nok_poincare_gpu_tracing));
    bind_poincare_saw<true>(m, "boozer_saw_collision_poincare_gpu_tracing",
        static_cast<SawCollisionPoincareFn<py::array_t<double>>>(&boozer_saw_collision_poincare_gpu_tracing));
    bind_poincare_saw<true>(m, "boozer_saw_nok_collision_poincare_gpu_tracing",
        static_cast<SawCollisionPoincareFn<py::array_t<double>>>(&boozer_saw_nok_collision_poincare_gpu_tracing));

    bind_device_table<double>(m, "DeviceInterpolantTable",
        "A persistent device copy of a CATAPULT interpolant table, in double precision.");
    bind_device_table<float>(m, "DeviceInterpolantTableF32",
        "A persistent device copy of a CATAPULT interpolant table, in single precision.");
    bind_table_tracing<double>(m);
    bind_table_tracing<float>(m);

    m.def("cuda_mem_get_info", &cuda_mem_get_info,
        "Return (free_bytes, total_bytes) for the active CUDA device.");

    // WBA table entry points read DeviceInterpolantTable<double> directly;
    // raw entry points accept a host quad_pts float64 array.
    bind_wba_equilibrium(m, "boozer_wba_gpu_tracing_with_table",
        &boozer_wba_gpu_tracing_with_table, "table", false);
    bind_wba_equilibrium(m, "boozer_wba_gpu_tracing",
        &boozer_wba_gpu_tracing, "quad_pts", true);
    bind_wba_saw(m, "boozer_saw_wba_gpu_tracing_with_table",
        &boozer_saw_wba_gpu_tracing_with_table, "table", false);
    bind_wba_saw(m, "boozer_saw_wba_gpu_tracing",
        &boozer_saw_wba_gpu_tracing, "quad_pts", true);
    bind_wba_saw(m, "boozer_saw_nok_wba_gpu_tracing_with_table",
        &boozer_saw_nok_wba_gpu_tracing_with_table, "table", false);
    bind_wba_saw(m, "boozer_saw_nok_wba_gpu_tracing",
        &boozer_saw_nok_wba_gpu_tracing, "quad_pts", true);

    bind_sympl(m, "boozer_sympl_gpu_tracing_with_table",
        &boozer_sympl_gpu_tracing_with_table, "table", false);
    bind_sympl(m, "boozer_sympl_gpu_tracing",
        &boozer_sympl_gpu_tracing, "quad_pts", true);

    m.def("test_gpu_interpolation", &test_gpu_interpolation<double>,
        py::arg("quad_pts").noconvert(),
        py::arg("srange"),
        py::arg("trange"),
        py::arg("zrange"),
        py::arg("loc").noconvert(),
        py::arg("coordinates"),
        py::arg("n_points")
        );

    m.def("test_gpu_interpolation", &test_gpu_interpolation<float>,
        py::arg("quad_pts").noconvert(),
        py::arg("srange"),
        py::arg("trange"),
        py::arg("zrange"),
        py::arg("loc").noconvert(),
        py::arg("coordinates"),
        py::arg("n_points")
        );


    m.def("test_derivatives_cartesian", &test_derivatives_cartesian<double>,
        py::arg("quad_pts").noconvert(),
        py::arg("srange"),
        py::arg("trange"),
        py::arg("zrange"),
        py::arg("loc").noconvert(),
        py::arg("vpar").noconvert(),
        py::arg("v_total"),
        py::arg("m"),
        py::arg("q"),
        py::arg("n_points")
        );

    m.def("test_derivatives_cartesian", &test_derivatives_cartesian<float>,
        py::arg("quad_pts").noconvert(),
        py::arg("srange"),
        py::arg("trange"),
        py::arg("zrange"),
        py::arg("loc").noconvert(),
        py::arg("vpar").noconvert(),
        py::arg("v_total"),
        py::arg("m"),
        py::arg("q"),
        py::arg("n_points")
        );


    m.def("test_derivatives_boozer", &test_derivatives_boozer<double>,
        py::arg("quad_pts").noconvert(),
        py::arg("srange"),
        py::arg("trange"),
        py::arg("zrange"),
        py::arg("loc").noconvert(),
        py::arg("vpar").noconvert(),
        py::arg("v_total"),
        py::arg("m"),
        py::arg("q"),
        py::arg("psi0"),
        py::arg("n_points"),
        py::arg("vacuum") = false
    );

    m.def("test_derivatives_boozer", &test_derivatives_boozer<float>,
        py::arg("quad_pts").noconvert(),
        py::arg("srange"),
        py::arg("trange"),
        py::arg("zrange"),
        py::arg("loc").noconvert(),
        py::arg("vpar").noconvert(),
        py::arg("v_total"),
        py::arg("m"),
        py::arg("q"),
        py::arg("psi0"),
        py::arg("n_points"),
        py::arg("vacuum") = false
    );

    m.def("test_derivatives_saw", static_cast<SawTestDerivFn<double>>(&test_derivatives_saw<double>),
        py::arg("quad_pts").noconvert(),
        py::arg("srange"),
        py::arg("trange"),
        py::arg("zrange"),
        py::arg("saw_omega"),
        py::arg("saw_srange"),
        py::arg("saw_m"),
        py::arg("saw_n"),
        py::arg("saw_phihats").noconvert(),
        py::arg("saw_nharmonics"),
        py::arg("loc").noconvert(),
        py::arg("vpar").noconvert(),
        py::arg("time").noconvert(),
        py::arg("v_total"),
        py::arg("m"),
        py::arg("q"),
        py::arg("psi0"),
        py::arg("n_points"),
        py::arg("saw_phases") = py::none()
    );

    m.def("test_derivatives_saw", static_cast<SawTestDerivFn<float>>(&test_derivatives_saw<float>),
        py::arg("quad_pts").noconvert(),
        py::arg("srange"),
        py::arg("trange"),
        py::arg("zrange"),
        py::arg("saw_omega"),
        py::arg("saw_srange"),
        py::arg("saw_m"),
        py::arg("saw_n"),
        py::arg("saw_phihats").noconvert(),
        py::arg("saw_nharmonics"),
        py::arg("loc").noconvert(),
        py::arg("vpar").noconvert(),
        py::arg("time").noconvert(),
        py::arg("v_total"),
        py::arg("m"),
        py::arg("q"),
        py::arg("psi0"),
        py::arg("n_points"),
        py::arg("saw_phases") = py::none()
    );

    m.def("test_derivatives_saw_nok", static_cast<SawTestDerivFn<double>>(&test_derivatives_saw_nok<double>),
        py::arg("quad_pts").noconvert(),
        py::arg("srange"),
        py::arg("trange"),
        py::arg("zrange"),
        py::arg("saw_omega"),
        py::arg("saw_srange"),
        py::arg("saw_m"),
        py::arg("saw_n"),
        py::arg("saw_phihats").noconvert(),
        py::arg("saw_nharmonics"),
        py::arg("loc").noconvert(),
        py::arg("vpar").noconvert(),
        py::arg("time").noconvert(),
        py::arg("v_total"),
        py::arg("m"),
        py::arg("q"),
        py::arg("psi0"),
        py::arg("n_points"),
        py::arg("saw_phases") = py::none()
    );

    m.def("test_derivatives_saw_nok", static_cast<SawTestDerivFn<float>>(&test_derivatives_saw_nok<float>),
        py::arg("quad_pts").noconvert(),
        py::arg("srange"),
        py::arg("trange"),
        py::arg("zrange"),
        py::arg("saw_omega"),
        py::arg("saw_srange"),
        py::arg("saw_m"),
        py::arg("saw_n"),
        py::arg("saw_phihats").noconvert(),
        py::arg("saw_nharmonics"),
        py::arg("loc").noconvert(),
        py::arg("vpar").noconvert(),
        py::arg("time").noconvert(),
        py::arg("v_total"),
        py::arg("m"),
        py::arg("q"),
        py::arg("psi0"),
        py::arg("n_points"),
        py::arg("saw_phases") = py::none()
    );

    m.def("simsopt_derivs_boozer", &simsopt_derivs_boozer,
        py::arg("field"),
        py::arg("loc"),
        py::arg("m"),
        py::arg("q"),
        py::arg("vtotal"),
        py::arg("vtang"),
        py::arg("vacuum")
        );

    m.def("simsopt_derivs_saw", &simsopt_derivs_saw,
        py::arg("perturbed_field"),
        py::arg("loc"),
        py::arg("m"),
        py::arg("q"),
        py::arg("vtotal"),
        py::arg("vtang"),
        py::arg("time"),
        py::arg("rhs")
        );


    m.def("test_timestep_cartesian", &test_timestep_cartesian,
        py::arg("quad_pts"),
        py::arg("rrange"),
        py::arg("phirange"),
        py::arg("zrange"),
        py::arg("loc_init"),
        py::arg("m"),
        py::arg("q"),
        py::arg("vtotal"),
        py::arg("vtang"),
        py::arg("tol"),
        py::arg("nparticles")
        );

    m.def("test_timestep_boozer", &test_timestep_boozer,
        py::arg("quad_pts"),
        py::arg("srange"),
        py::arg("trange"),
        py::arg("zrange"),
        py::arg("stz_init"),
        py::arg("m"),
        py::arg("q"),
        py::arg("vtotal"),
        py::arg("vtang"),
        py::arg("tol"),
        py::arg("psi0"),
        py::arg("nparticles"),
        py::arg("vacuum")=false
        );

    m.def("test_timestep_saw", static_cast<SawTestTimestepFn>(&test_timestep_saw),
        py::arg("quad_pts"),
        py::arg("srange"),
        py::arg("trange"),
        py::arg("zrange"),
        py::arg("saw_omega"),
        py::arg("saw_srange"),
        py::arg("saw_m"),
        py::arg("saw_n"),
        py::arg("saw_phihats"),
        py::arg("saw_nharmonics"),
        py::arg("stz_init"),
        py::arg("m"),
        py::arg("q"),
        py::arg("vtotal"),
        py::arg("vtang"),
        py::arg("time"),
        py::arg("tol"),
        py::arg("psi0"),
        py::arg("nparticles"),
        py::arg("saw_phases") = py::none()
        );

        m.def("test_timestep_saw_nok", static_cast<SawTestTimestepFn>(&test_timestep_saw_nok),
        py::arg("quad_pts"),
        py::arg("srange"),
        py::arg("trange"),
        py::arg("zrange"),
        py::arg("saw_omega"),
        py::arg("saw_srange"),
        py::arg("saw_m"),
        py::arg("saw_n"),
        py::arg("saw_phihats"),
        py::arg("saw_nharmonics"),
        py::arg("stz_init"),
        py::arg("m"),
        py::arg("q"),
        py::arg("vtotal"),
        py::arg("vtang"),
        py::arg("time"),
        py::arg("tol"),
        py::arg("psi0"),
        py::arg("nparticles"),
        py::arg("saw_phases") = py::none()
        );
#endif


}
