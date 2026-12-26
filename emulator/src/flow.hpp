#pragma once
#include <cmath>
#include <limits>

// Плёночная поправка на внешний поток (вентиляцию), ТЗ п. 5.9.
// Порт emulator/reference/flow.py — см. там физическое обоснование.

namespace ff1d {

constexpr double NU_AIR_300 = 1.57e-5;  // м²/с при 300 K и 1 атм
constexpr double FLOW_SC = 0.7;

inline double kinematic_viscosity(double T, double p) {
    return NU_AIR_300 * std::pow(T / 300.0, 1.7) * (101325.0 / p);
}

inline double reynolds_number(double U, double R, double T_film, double p) {
    return 2.0 * U * R / kinematic_viscosity(T_film, p);
}

inline double sherwood_number(double Re, double Sc = FLOW_SC) {
    return 2.0 + 0.6 * std::sqrt(Re) * std::pow(Sc, 1.0 / 3.0);
}

inline double film_radius(double U, double R, double T_film, double p) {
    if (U <= 0.0) return std::numeric_limits<double>::infinity();
    double Sh = sherwood_number(reynolds_number(U, R, T_film, p));
    return R * Sh / (Sh - 2.0);
}

}
