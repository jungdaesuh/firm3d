#include "pybind11/pybind11.h"
#include "pybind11/numpy.h"
#include "pybind11/stl.h"
#include "pybind11/functional.h"
#define FORCE_IMPORT_ARRAY
#include <math.h>
#include <chrono>
#include <stdexcept>
#include <string>
#include "boozerradialinterpolant.h"

namespace py = pybind11;

using std::vector;
using std::shared_ptr;

namespace {
Array extract_writable_output(const py::object& obj, const char* name) {
    if (!PyArray_Check(obj.ptr())) {
        throw std::invalid_argument(std::string(name) + " must be a NumPy float64 ndarray");
    }
    PyArrayObject* pyarr = reinterpret_cast<PyArrayObject*>(obj.ptr());
    if (PyArray_TYPE(pyarr) != NPY_DOUBLE || !PyArray_ISNOTSWAPPED(pyarr)) {
        throw std::invalid_argument(std::string(name) + " must have native-endian float64 dtype");
    }
    if (!PyArray_ISWRITEABLE(pyarr)) {
        throw std::invalid_argument(std::string(name) + " must be writable");
    }
    return py::cast<Array>(obj);
}
}  // namespace

void init_boozermagneticfields(py::module_ &);
void init_tracing(py::module_ &);
void init_interpolant(py::module_ &);

PYBIND11_MODULE(firm3dpp, m) {
    xt::import_numpy();

    init_boozermagneticfields(m);
    init_interpolant(m);
    init_tracing(m);

    m.def("fourier_transform_even", &fourier_transform_even);
    m.def("fourier_transform_odd", &fourier_transform_odd);
    m.def("inverse_fourier_transform_even", &inverse_fourier_transform_even);
    m.def("inverse_fourier_transform_odd", &inverse_fourier_transform_odd);
    m.def("compute_kmns",
        [](py::object kmns_obj, Array& rmnc, Array& drmncds, Array& zmns, Array& dzmnsds,
           Array& numns, Array& dnumnsds, Array& bmnc, Array& iota, Array& G, Array& I,
           Array& xm, Array& xn, Array& thetas, Array& zetas) {
            Array kmns = extract_writable_output(kmns_obj, "kmns");
            compute_kmns(kmns, rmnc, drmncds, zmns, dzmnsds, numns, dnumnsds, bmnc,
                         iota, G, I, xm, xn, thetas, zetas);
        });
    m.def("compute_kmnc_kmns",
        [](py::object kmnc_obj, py::object kmns_obj, Array& rmnc, Array& drmncds,
           Array& zmns, Array& dzmnsds, Array& numns, Array& dnumnsds, Array& bmnc,
           Array& rmns, Array& drmnsds, Array& zmnc, Array& dzmncds,
           Array& numnc, Array& dnumncds, Array& bmns,
           Array& iota, Array& G, Array& I, Array& xm, Array& xn,
           Array& thetas, Array& zetas) {
            Array kmnc = extract_writable_output(kmnc_obj, "kmnc");
            Array kmns = extract_writable_output(kmns_obj, "kmns");
            compute_kmnc_kmns(kmnc, kmns, rmnc, drmncds, zmns, dzmnsds, numns, dnumnsds, bmnc,
                              rmns, drmnsds, zmnc, dzmncds, numnc, dnumncds, bmns,
                              iota, G, I, xm, xn, thetas, zetas);
        });
    m.def("simd_alignment", &simd_alignment);

#ifdef VERSION_INFO
    m.attr("__version__") = VERSION_INFO;
#else
    m.attr("__version__") = "dev";
#endif
}
