import numpy as np

from formulas import radiative_loss, SIGMA_SB
from .reaction import reaction_rate
from .radiation import planck_mean_absorption, radiative_loss as radiative_loss_kp

# Пламя считается воспламенившимся, если после окончания поджига тепловыделение
# хотя бы раз превысило эту долю от мощности полного сгорания подаваемого топлива.
IGNITED_POWER_FRACTION = 0.1
EXTINCT_FRACTION = 0.01
# Разметка потухания: смотрим на отношение Q_rad/Q_chem в момент, когда тепловыделение
# после пика впервые упало до DECLINE_FRACTION от пика (пламя уже слабеет, но ещё
# горит). Если излучение в этот момент уносит больше RADIATIVE_RATIO от тепловыделения,
# потухание радиационное. Эвристика, проверяется парами «излучение вкл/выкл» (A3).
DECLINE_FRACTION = 0.5
RADIATIVE_RATIO = 0.3


def heat_release(T, Yf, Yo, rho, params):
    omega = reaction_rate(T, Yf, Yo, params)
    return rho * params.cp * params.Qcp * omega


# --- Старый вариант для уровней 2–3 (там продукты и N2 пока не разделены) ---

def absorption_coeff(Yf, Yo, params):
    Yp = 1.0 - Yf - Yo
    p_atm = params.p / 101325.0
    return params.rad_mult * params.a_p_ref * p_atm * np.clip(Yp, 0.0, 1.0)


def radiative_loss_field(T, Yf, Yo, params):
    if not params.rad_enabled:
        return np.zeros_like(T)
    a_p = absorption_coeff(Yf, Yo, params)
    return radiative_loss(T, params.T_inf, a_p)


def radiative_loss_linearized(T, Yf, Yo, params):
    if not params.rad_enabled:
        zeros = np.zeros_like(T)
        return zeros, zeros
    a_p = absorption_coeff(Yf, Yo, params)
    q_rad = radiative_loss(T, params.T_inf, a_p)
    slope = 16.0 * SIGMA_SB * a_p * T**3
    return q_rad, slope


# --- Уровень 1: излучают только CO2 и H2O (настоящие поля, не лумпед) ---

def absorption_coeff_species(T, Yco2, Yh2o, W, params):
    return params.rad_mult * planck_mean_absorption(
        T, Yco2, Yh2o, W, params.p, params.M_co2, params.M_h2o
    )


def radiative_loss_species(T, Yco2, Yh2o, W, params):
    if not params.rad_enabled:
        return np.zeros_like(T)
    return radiative_loss_kp(T, params.T_inf, absorption_coeff_species(T, Yco2, Yh2o, W, params))


def radiative_loss_species_linearized(T, Yco2, Yh2o, W, params):
    if not params.rad_enabled:
        zeros = np.zeros_like(T)
        return zeros, zeros
    K_p = absorption_coeff_species(T, Yco2, Yh2o, W, params)
    q_rad = radiative_loss_kp(T, params.T_inf, K_p)
    slope = 16.0 * SIGMA_SB * K_p * T**3
    return q_rad, slope


def flame_radius(T, Yf, Yo, rho, grid, params):
    q = heat_release(T, Yf, Yo, rho, params)
    return float(grid.r_c[np.argmax(q)])


class QoiTracker:
    """Накопительные величины по времени.

    chi_rad — доля излучения, накопленная по времени: ∫Q_rad dt / (∫Q_chem dt + E_ign)
    до момента потухания (если оно было). E_ign — энергия, внесённая поджигом: её
    тоже уносит излучение, и без неё доля получалась > 1. Мгновенное отношение
    после потухания делится на почти ноль и смысла не имеет.
    eta — полнота сгорания: сгоревшее топливо / поданное топливо.
    T_peak — максимум T после окончания поджига (поджиг даёт артефакт).
    t_ext ищется только после успешного воспламенения, пик тепловыделения — после поджига.
    """

    def __init__(self):
        self.peak_heat_release = 0.0
        self.ever_ignited = False
        self.t_ext = None
        self.fuel_injected = 0.0
        self.fuel_burned = 0.0
        self.E_chem = 0.0
        self.E_rad = 0.0
        self.E_ign = 0.0
        self.E_chem_at_ext = None
        self.E_rad_at_ext = None
        self.T_peak = 0.0
        self.ratio_at_decline = None
        self.Q_chem = 0.0
        self.Q_rad = 0.0

    def update(self, t, dt, Q_chem, Q_rad, fuel_burned_step, T_max, params, E_ign_step=0.0):
        self.Q_chem, self.Q_rad = Q_chem, Q_rad
        self.fuel_injected += params.mdot * params.YF_inj * dt
        self.fuel_burned += fuel_burned_step
        self.E_chem += Q_chem * dt
        self.E_rad += Q_rad * dt
        self.E_ign += E_ign_step
        if t <= params.tign:
            return
        # Ниже — только после поджига (пик тепловыделения, T_peak, воспламенение).
        self.peak_heat_release = max(self.peak_heat_release, Q_chem)
        self.T_peak = max(self.T_peak, T_max)

        P_full = params.mdot * params.YF_inj * params.cp * params.Qcp
        if Q_chem >= IGNITED_POWER_FRACTION * P_full:
            self.ever_ignited = True

        if (
            self.ratio_at_decline is None
            and self.ever_ignited
            and Q_chem < DECLINE_FRACTION * self.peak_heat_release
        ):
            self.ratio_at_decline = Q_rad / max(Q_chem, 1e-300)

        if (
            self.t_ext is None
            and self.ever_ignited
            and self.peak_heat_release > 0.0
            and Q_chem < EXTINCT_FRACTION * self.peak_heat_release
        ):
            self.t_ext = t
            self.E_chem_at_ext = self.E_chem + self.E_ign
            self.E_rad_at_ext = self.E_rad

    def chi_rad(self):
        E_chem = self.E_chem + self.E_ign if self.t_ext is None else self.E_chem_at_ext
        E_rad = self.E_rad if self.t_ext is None else self.E_rad_at_ext
        if E_chem <= 0.0:
            return 0.0
        return E_rad / E_chem

    def chi_rad_instant(self):
        if self.Q_chem < EXTINCT_FRACTION * max(self.peak_heat_release, 1e-300):
            return float("nan")
        return self.Q_rad / self.Q_chem

    def completeness(self):
        if self.fuel_injected <= 0.0:
            return 0.0
        return float(np.clip(self.fuel_burned / self.fuel_injected, 0.0, 1.0))

    def regime(self):
        if not self.ever_ignited:
            return "no_ignition"
        if self.t_ext is None:
            return "steady"
        ratio = self.ratio_at_decline if self.ratio_at_decline is not None else 0.0
        if ratio > RADIATIVE_RATIO:
            return "radiative_extinction"
        return "kinetic_extinction"
