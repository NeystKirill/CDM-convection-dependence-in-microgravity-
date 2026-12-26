"""Оптически тонкое излучение CO2 и H2O с планковскими средними коэффициентами.

Аппроксимации RADCAL в форме TNF Workshop, a_k(T) в 1/(м·атм):
K_p = p_CO2 a_CO2(T) + p_H2O a_H2O(T), q_rad = 4 sigma K_p (T^4 - T_inf^4).
Коэффициенты проверить по документу TNF «Radiation models» перед защитой.
"""
import numpy as np

from formulas import SIGMA_SB


def a_h2o(T):
    x = 1000.0 / T
    return (-0.23093 - 1.12390 * x + 9.41530 * x**2 - 2.99880 * x**3
            + 0.51382 * x**4 - 1.86840e-5 * x**5)


def a_co2(T):
    x = T / 1000.0
    return (18.741 - 121.310 * x + 273.500 * x**2 - 194.050 * x**3
            + 56.310 * x**4 - 5.8169 * x**5)


def planck_mean_absorption(T, Yco2, Yh2o, W_mix, p, M_co2, M_h2o):
    """K_p, 1/м. Yco2/Yh2o — настоящие массовые доли (не лумпед), W_mix — M смеси."""
    p_atm = p / 101325.0
    x_co2 = Yco2 * W_mix / M_co2
    x_h2o = Yh2o * W_mix / M_h2o
    Tc = np.clip(T, 300.0, 2500.0)
    a = x_co2 * np.maximum(a_co2(Tc), 0.0) + x_h2o * np.maximum(a_h2o(Tc), 0.0)
    return p_atm * a


def radiative_loss(T, T_inf, K_p):
    return 4.0 * SIGMA_SB * K_p * (T**4 - T_inf**4)
