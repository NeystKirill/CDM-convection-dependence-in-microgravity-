#pragma once
#include <algorithm>
#include <cmath>

#include "formulas.hpp"

// Оптически тонкое излучение CO2 и H2O, планковские средние коэффициенты
// (RADCAL, форма TNF Workshop). Порт emulator/reference/radiation.py.

namespace ff1d {

inline double a_h2o(double T) {
    double x = 1000.0 / T;
    return -0.23093 - 1.12390 * x + 9.41530 * x * x - 2.99880 * x * x * x
           + 0.51382 * x * x * x * x - 1.86840e-5 * x * x * x * x * x;
}

inline double a_co2(double T) {
    double x = T / 1000.0;
    return 18.741 - 121.310 * x + 273.500 * x * x - 194.050 * x * x * x
           + 56.310 * x * x * x * x - 5.8169 * x * x * x * x * x;
}

// Yco2/Yh2o — настоящие массовые доли (не лумпед), W_mix — молярная масса смеси.
inline double planck_mean_absorption(double T, double Yco2, double Yh2o, double W_mix,
                                      double p, double M_co2, double M_h2o) {
    double p_atm = p / 101325.0;
    double x_co2 = Yco2 * W_mix / M_co2;
    double x_h2o = Yh2o * W_mix / M_h2o;
    double Tc = std::clamp(T, 300.0, 2500.0);
    double a = x_co2 * std::max(a_co2(Tc), 0.0) + x_h2o * std::max(a_h2o(Tc), 0.0);
    return p_atm * a;
}

inline double radiative_loss_kp(double T, double T_inf, double K_p) {
    double T2 = T * T, Tinf2 = T_inf * T_inf;
    return 4.0 * SIGMA_SB * K_p * (T2 * T2 - Tinf2 * Tinf2);
}

}
