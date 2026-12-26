#include <algorithm>
#include <cmath>

#include "formulas.hpp"
#include "kernels.hpp"
#include "radiation.hpp"

namespace ff1d {

// Пламя считается воспламенившимся, если после окончания поджига тепловыделение
// хотя бы раз превысило эту долю от мощности полного сгорания подаваемого топлива.
constexpr double IGNITED_POWER_FRACTION = 0.1;
constexpr double EXTINCT_FRACTION = 0.01;
// Разметка потухания: смотрим на отношение Q_rad/Q_chem в момент, когда тепловыделение
// после пика впервые упало до DECLINE_FRACTION от пика. Если излучение в этот момент
// уносит больше RADIATIVE_RATIO от тепловыделения, потухание радиационное.
constexpr double DECLINE_FRACTION = 0.5;
constexpr double RADIATIVE_RATIO = 0.3;

namespace {

// --- Старый вариант для уровней 2-3 (там продукты и N2 пока не разделены) ---
double absorption_coeff(double Yf, double Yo, const Params& p) {
    double Yp = clip01(1.0 - Yf - Yo);
    double p_atm = p.p / 101325.0;
    return p.rad_mult * p.a_p_ref * p_atm * Yp;
}

}

std::vector<double> heat_release(const std::vector<double>& T, const std::vector<double>& Yf,
                                  const std::vector<double>& Yo, const std::vector<double>& rho,
                                  const Params& p) {
    const int n = static_cast<int>(T.size());
    std::vector<double> q(n);
    for (int i = 0; i < n; ++i) {
        double omega = reaction_rate(T[i], Yf[i], Yo[i], p.B, p.Ta);
        q[i] = rho[i] * p.cp * p.Qcp * omega;
    }
    return q;
}

std::vector<double> radiative_loss_field(const std::vector<double>& T, const std::vector<double>& Yf,
                                          const std::vector<double>& Yo, const Params& p) {
    const int n = static_cast<int>(T.size());
    std::vector<double> q(n, 0.0);
    if (!p.rad_enabled) return q;
    for (int i = 0; i < n; ++i) {
        double a_p = absorption_coeff(Yf[i], Yo[i], p);
        q[i] = radiative_loss(T[i], p.T_inf, a_p);
    }
    return q;
}

void radiative_loss_linearized(const std::vector<double>& T, const std::vector<double>& Yf,
                                const std::vector<double>& Yo, const Params& p,
                                std::vector<double>& q_rad, std::vector<double>& slope) {
    const int n = static_cast<int>(T.size());
    q_rad.assign(n, 0.0);
    slope.assign(n, 0.0);
    if (!p.rad_enabled) return;
    for (int i = 0; i < n; ++i) {
        double a_p = absorption_coeff(Yf[i], Yo[i], p);
        q_rad[i] = radiative_loss(T[i], p.T_inf, a_p);
        slope[i] = 16.0 * SIGMA_SB * a_p * T[i] * T[i] * T[i];
    }
}

// --- Уровень 1: излучают только CO2 и H2O (настоящие поля) ---

void radiative_loss_species_linearized(const std::vector<double>& T, const std::vector<double>& Yco2,
                                        const std::vector<double>& Yh2o, const std::vector<double>& W,
                                        const Params& p,
                                        std::vector<double>& q_rad, std::vector<double>& slope) {
    const int n = static_cast<int>(T.size());
    q_rad.assign(n, 0.0);
    slope.assign(n, 0.0);
    if (!p.rad_enabled) return;
    for (int i = 0; i < n; ++i) {
        double K_p = p.rad_mult * planck_mean_absorption(T[i], Yco2[i], Yh2o[i], W[i], p.p,
                                                           p.M_co2, p.M_h2o);
        q_rad[i] = radiative_loss_kp(T[i], p.T_inf, K_p);
        slope[i] = 16.0 * SIGMA_SB * K_p * T[i] * T[i] * T[i];
    }
}

double flame_radius(const std::vector<double>& T, const std::vector<double>& Yf,
                     const std::vector<double>& Yo, const std::vector<double>& rho,
                     const Grid& g, const Params& p) {
    std::vector<double> q = heat_release(T, Yf, Yo, rho, p);
    int idx = static_cast<int>(std::max_element(q.begin(), q.end()) - q.begin());
    return g.r_c[idx];
}

double radiative_fraction(const std::vector<double>& T, const std::vector<double>& Yf,
                           const std::vector<double>& Yo, const std::vector<double>& rho,
                           const Grid& g, const Params& p) {
    std::vector<double> q_chem = heat_release(T, Yf, Yo, rho, p);
    std::vector<double> q_rad = radiative_loss_field(T, Yf, Yo, p);

    double total_chem = 0.0, total_rad = 0.0;
    for (int i = 0; i < g.n; ++i) {
        total_chem += q_chem[i] * g.volume[i];
        total_rad += q_rad[i] * g.volume[i];
    }
    if (total_chem <= 0.0) return 0.0;
    return total_rad / total_chem;
}

// --- QoiTracker: накопительные величины по времени ---
//
// chi_rad — доля излучения, накопленная по времени: Int Q_rad dt / (Int Q_chem dt + E_ign)
// до момента потухания (если оно было). eta — полнота сгорания: сгоревшее топливо /
// поданное топливо. T_peak — максимум T после окончания поджига (поджиг даёт артефакт).

void QoiTracker::update(double t, double dt, double Q_chem_step, double Q_rad_step,
                         double fuel_burned_step, double T_max, const Params& p, double E_ign_step) {
    Q_chem = Q_chem_step;
    Q_rad = Q_rad_step;
    fuel_injected += p.mdot * p.YF_inj * dt;
    fuel_burned += fuel_burned_step;
    E_chem += Q_chem * dt;
    E_rad += Q_rad * dt;
    E_ign += E_ign_step;
    if (t <= p.tign) return;

    // Ниже — только после поджига (пик тепловыделения, T_peak, воспламенение).
    peak_heat_release = std::max(peak_heat_release, Q_chem);
    T_peak = std::max(T_peak, T_max);

    double P_full = p.mdot * p.YF_inj * p.cp * p.Qcp;
    if (Q_chem >= IGNITED_POWER_FRACTION * P_full) {
        ever_ignited = true;
    }

    if (!ratio_at_decline.has_value() && ever_ignited
        && Q_chem < DECLINE_FRACTION * peak_heat_release) {
        ratio_at_decline = Q_rad / std::max(Q_chem, 1e-300);
    }

    if (!t_ext.has_value() && ever_ignited && peak_heat_release > 0.0
        && Q_chem < EXTINCT_FRACTION * peak_heat_release) {
        t_ext = t;
        E_chem_at_ext = E_chem + E_ign;
        E_rad_at_ext = E_rad;
    }
}

double QoiTracker::chi_rad() const {
    double E_chem_eff = t_ext.has_value() ? E_chem_at_ext.value() : (E_chem + E_ign);
    double E_rad_eff = t_ext.has_value() ? E_rad_at_ext.value() : E_rad;
    if (E_chem_eff <= 0.0) return 0.0;
    return E_rad_eff / E_chem_eff;
}

double QoiTracker::chi_rad_instant() const {
    if (Q_chem < EXTINCT_FRACTION * std::max(peak_heat_release, 1e-300)) {
        return std::nan("");
    }
    return Q_rad / Q_chem;
}

double QoiTracker::completeness() const {
    if (fuel_injected <= 0.0) return 0.0;
    return clip01(fuel_burned / fuel_injected);
}

std::string QoiTracker::regime() const {
    if (!ever_ignited) return "no_ignition";
    if (!t_ext.has_value()) return "steady";
    double ratio = ratio_at_decline.has_value() ? ratio_at_decline.value() : 0.0;
    if (ratio > RADIATIVE_RATIO) return "radiative_extinction";
    return "kinetic_extinction";
}

}
