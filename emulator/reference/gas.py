import numpy as np

from chem.thermo_nasa import cp_k

R_GAS = 8.314462618


def mean_molar_mass(Yf, Yo, Mf, Mo, Mp):
    Yp = 1.0 - Yf - Yo
    inv_w = Yf / Mf + Yo / Mo + Yp / Mp
    return 1.0 / inv_w


def density(p, T, W):
    return p * W / (R_GAS * T)


def conductivity(T, lam_ref, T_ref=300.0, exponent=0.7):
    return lam_ref * (T / T_ref) ** exponent


def species_diffusivity(lam, rho, cp, lewis):
    alpha = lam / (rho * cp)
    return alpha / lewis


def mole_to_mass_fraction(x, M, M_other):
    return x * M / (x * M + (1.0 - x) * M_other)


def mean_molar_mass_with_products(Yf, Yo, Yp, Mf, Mo, Mp, Mn2):
    """Молярная масса смеси: топливо, O2, продукты и N2 = остаток. Оставлено для
    уровней 2-3 (там продукты и N2 по-прежнему лумпед)."""
    Yn2 = np.clip(1.0 - Yf - Yo - Yp, 0.0, 1.0)
    inv_w = Yf / Mf + Yo / Mo + Yp / Mp + Yn2 / Mn2
    return 1.0 / inv_w


def mean_molar_mass_species(Yf, Yo, Yco, Yco2, Yh2o, Mf, Mo, Mco, Mco2, Mh2o, Mn2):
    """Молярная масса смеси по настоящим видам: топливо, O2, CO, CO2, H2O, N2=остаток."""
    Yn2 = np.clip(1.0 - Yf - Yo - Yco - Yco2 - Yh2o, 0.0, 1.0)
    inv_w = Yf / Mf + Yo / Mo + Yco / Mco + Yco2 / Mco2 + Yh2o / Mh2o + Yn2 / Mn2
    return 1.0 / inv_w


def cp_mix_species(Yf, Yo, Yco, Yco2, Yh2o, T, fuel):
    """Дж/(кг*К), NASA-7 (chem/thermo_nasa.py) по настоящим массовым долям видов."""
    Yn2 = np.clip(1.0 - Yf - Yo - Yco - Yco2 - Yh2o, 0.0, 1.0)
    return (Yf * cp_k(fuel, T) + Yo * cp_k("O2", T) + Yco * cp_k("CO", T)
            + Yco2 * cp_k("CO2", T) + Yh2o * cp_k("H2O", T) + Yn2 * cp_k("N2", T))
