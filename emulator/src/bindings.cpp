#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "solver.hpp"

namespace py = pybind11;
using namespace ff1d;

namespace {

py::array_t<double> to_array(const std::vector<double>& v) {
    py::array_t<double> arr(v.size());
    auto buf = arr.mutable_unchecked<1>();
    for (size_t i = 0; i < v.size(); ++i) buf(i) = v[i];
    return arr;
}

}

PYBIND11_MODULE(_ffcore, m) {
    m.doc() = "C++ ядро уровня 1 (сферическое пламя)";

    py::class_<Params>(m, "Params")
        .def(py::init<int, double, double, double,
                       double, double, double,
                       double, double, double,
                       double, double, double,
                       bool, double, double,
                       double, double, double,
                       double, double, double,
                       double, double, double,
                       double, double, double, double, double,
                       double, double, int,
                       double, double,
                       double, double, double, double, double,
                       std::string, bool>(),
             py::arg("n"), py::arg("Rb"), py::arg("Rout"), py::arg("stretch"),
             py::arg("p"), py::arg("mdot"), py::arg("YF_inj"),
             py::arg("XO2_inf"), py::arg("T_inf"), py::arg("Tb"),
             py::arg("Tign"), py::arg("tign"), py::arg("ignition_kernel_Rb"),
             py::arg("rad_enabled"), py::arg("rad_mult"), py::arg("a_p_ref"),
             py::arg("lam_ref"), py::arg("lam_exponent"), py::arg("cp"),
             py::arg("Le_fuel"), py::arg("Le_o2"), py::arg("Le_product"),
             py::arg("Mo"), py::arg("Mn2"), py::arg("Mp"),
             py::arg("B"), py::arg("Ta"), py::arg("Qcp"), py::arg("s"), py::arg("Mf"),
             py::arg("cfl"), py::arg("t_end"), py::arg("n_iter"),
             py::arg("U") = 0.0, py::arg("dt_max") = 1.0e-3,
             py::arg("Y_co2_p") = 0.55, py::arg("Y_h2o_p") = 0.45,
             py::arg("Mco") = 0.028, py::arg("M_co2") = 0.044, py::arg("M_h2o") = 0.018,
             py::arg("fuel") = "CH4", py::arg("cp_constant") = false)
        .def_readonly("Yo_inf", &Params::Yo_inf)
        .def_readonly("Rout", &Params::Rout)
        .def_readonly("R_film", &Params::R_film);

    py::class_<Solver>(m, "Solver")
        .def(py::init<Params>())
        .def("step", &Solver::step)
        .def("run", &Solver::run, py::arg("t_end"), py::arg("max_steps") = -1)
        .def_property_readonly("t", &Solver::time)
        .def_property_readonly("n_steps", &Solver::steps)
        .def("state", [](const Solver& s) {
            py::dict d;
            d["r"] = to_array(s.grid().r_c);
            d["T"] = to_array(s.T());
            d["Yf"] = to_array(s.Yf());
            d["Yo"] = to_array(s.Yo());
            d["Yco"] = to_array(s.Yco());
            d["Yco2"] = to_array(s.Yco2());
            d["Yh2o"] = to_array(s.Yh2o());
            d["rho"] = to_array(s.density());
            return d;
        })
        .def("qoi", [](const Solver& s) {
            const QoiTracker& tr = s.tracker();
            py::dict d;
            d["t"] = s.time();
            d["r_f"] = s.r_f();
            d["T_max"] = s.T_max();
            d["T_peak"] = tr.T_peak;
            d["chi_rad"] = tr.chi_rad();
            d["chi_rad_inst"] = tr.chi_rad_instant();
            d["eta"] = tr.completeness();
            d["t_ext"] = tr.t_ext.has_value() ? py::cast(tr.t_ext.value()) : py::none();
            d["Q_chem"] = tr.Q_chem;
            d["Q_rad"] = tr.Q_rad;
            d["R_out"] = s.params().Rout;
            d["rad_ratio_decline"] = tr.ratio_at_decline.has_value()
                ? py::cast(tr.ratio_at_decline.value()) : py::none();
            d["regime"] = tr.regime();
            return d;
        });
}
