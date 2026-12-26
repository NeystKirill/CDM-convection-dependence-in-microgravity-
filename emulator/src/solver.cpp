#include <algorithm>
#include <cmath>

#include "formulas.hpp"
#include "solver.hpp"

namespace ff1d {

Solver::Solver(Params params)
    : params_(params), grid_(params.Rb, params.Rout, params.n, params.stretch),
      T_(params.n, params.T_inf), Yf_(params.n, 0.0), Yo_(params.n, params.Yo_inf),
      Yco_(params.n, 0.0), Yco2_(params.n, 0.0), Yh2o_(params.n, 0.0)
{
    rho_prev_ = density();
}

std::vector<double> Solver::cp_mix() const {
    const Params& p = params_;
    const int n = p.n;
    std::vector<double> cp(n);
    if (p.cp_constant) {
        std::fill(cp.begin(), cp.end(), p.cp);
        return cp;
    }
    for (int i = 0; i < n; ++i) {
        double Yn2 = clip01(1.0 - Yf_[i] - Yo_[i] - Yco_[i] - Yco2_[i] - Yh2o_[i]);
        cp[i] = Yf_[i] * cp_k(p.nasa_fuel, T_[i]) + Yo_[i] * cp_k(p.nasa_o2, T_[i])
                + Yco_[i] * cp_k(p.nasa_co, T_[i]) + Yco2_[i] * cp_k(p.nasa_co2, T_[i])
                + Yh2o_[i] * cp_k(p.nasa_h2o, T_[i]) + Yn2 * cp_k(p.nasa_n2, T_[i]);
    }
    return cp;
}

std::vector<double> Solver::molar_mass() const {
    const int n = params_.n;
    const Params& p = params_;
    std::vector<double> W(n);
    for (int i = 0; i < n; ++i) {
        double Yn2 = clip01(1.0 - Yf_[i] - Yo_[i] - Yco_[i] - Yco2_[i] - Yh2o_[i]);
        double inv_w = Yf_[i] / p.Mf + Yo_[i] / p.Mo + Yco_[i] / p.Mco
                       + Yco2_[i] / p.M_co2 + Yh2o_[i] / p.M_h2o + Yn2 / p.Mn2;
        W[i] = 1.0 / inv_w;
    }
    return W;
}

std::vector<double> Solver::density() const {
    const int n = params_.n;
    std::vector<double> W = molar_mass();
    std::vector<double> rho(n);
    for (int i = 0; i < n; ++i) {
        rho[i] = gas_density(params_.p, T_[i], W[i]);
    }
    return rho;
}

double Solver::fuel_mass(const std::vector<double>& rho, const std::vector<double>& Yf) const {
    double sum = 0.0;
    for (int i = 0; i < params_.n; ++i) sum += rho[i] * Yf[i] * grid_.volume[i];
    return sum;
}

double Solver::step() {
    const Params& p = params_;
    const Grid& g = grid_;
    const int n = p.n;

    if (t_ >= p.t_end) return 0.0;

    std::vector<double> rho = density();
    std::vector<double> cp_local = cp_mix();

    // Gamma = lambda/cp для T и rho*D_k = lambda/(cp Le_k) для компонент. CO/CO2/H2O
    // пока делят общее Le_product (M2, как раньше для лумпед Yp).
    std::vector<double> G_T(n), G_f(n), G_o(n), G_p(n);
    for (int i = 0; i < n; ++i) {
        double lam = conductivity(T_[i], p.lam_ref, 300.0, p.lam_exponent);
        G_T[i] = lam / cp_local[i];
        G_f[i] = G_T[i] / p.Le_fuel;
        G_o[i] = G_T[i] / p.Le_o2;
        G_p[i] = G_T[i] / p.Le_product;
    }

    std::vector<double> drho_dt(n, 0.0);
    if (has_dt_) {
        for (int i = 0; i < n; ++i) drho_dt[i] = (rho[i] - rho_prev_[i]) / dt_;
    }
    std::vector<double> mdot_face = face_mass_flow(g, p.mdot, drho_dt);
    std::vector<double> u = cell_velocity(g, mdot_face, rho);

    double dt_adv = 1e300;
    for (int i = 0; i < n; ++i) {
        double dr = g.r_face[i + 1] - g.r_face[i];
        double u_pos = std::max(std::abs(u[i]), 1e-12);
        dt_adv = std::min(dt_adv, p.cfl * dr / u_pos);
    }
    double dt = std::min({dt_adv, p.dt_max, p.t_end - t_});
    dt_ = dt;
    has_dt_ = true;

    std::vector<double> Yf0 = Yf_;
    react_step_species(T_, Yf_, Yo_, Yco2_, Yh2o_, p, dt / 2.0);
    std::vector<double> delta0(n);
    for (int i = 0; i < n; ++i) delta0[i] = Yf0[i] - Yf_[i];
    double burned = fuel_mass(rho, delta0);

    std::vector<double> T_adv(n), Yf_adv(n), Yo_adv(n), Yco_adv(n), Yco2_adv(n), Yh2o_adv(n);
    {
        std::vector<double> dT = upwind_mass_flux_term(mdot_face, rho, g.volume, T_, p.Tb, p.T_inf);
        std::vector<double> dYf = upwind_mass_flux_term(mdot_face, rho, g.volume, Yf_, p.YF_inj, 0.0);
        std::vector<double> dYo = upwind_mass_flux_term(mdot_face, rho, g.volume, Yo_, 0.0, p.Yo_inf);
        std::vector<double> dYco = upwind_mass_flux_term(mdot_face, rho, g.volume, Yco_, 0.0, 0.0);
        std::vector<double> dYco2 = upwind_mass_flux_term(mdot_face, rho, g.volume, Yco2_, 0.0, 0.0);
        std::vector<double> dYh2o = upwind_mass_flux_term(mdot_face, rho, g.volume, Yh2o_, 0.0, 0.0);
        for (int i = 0; i < n; ++i) {
            T_adv[i] = T_[i] + dt * dT[i];
            Yf_adv[i] = Yf_[i] + dt * dYf[i];
            Yo_adv[i] = Yo_[i] + dt * dYo[i];
            Yco_adv[i] = Yco_[i] + dt * dYco[i];
            Yco2_adv[i] = Yco2_[i] + dt * dYco2[i];
            Yh2o_adv[i] = Yh2o_[i] + dt * dYh2o[i];
        }
    }

    std::vector<double> W = molar_mass();
    std::vector<double> q_rad, rad_slope;
    radiative_loss_species_linearized(T_, Yco2_, Yh2o_, W, p, q_rad, rad_slope);
    std::vector<double> diag_extra(n), rhs_extra(n);
    for (int i = 0; i < n; ++i) {
        double rad_const = q_rad[i] - rad_slope[i] * T_[i];
        diag_extra[i] = dt * rad_slope[i] / (rho[i] * cp_local[i]);
        rhs_extra[i] = -dt * rad_const / (rho[i] * cp_local[i]);
    }

    T_ = implicit_diffuse_conservative(g, T_adv, G_T, rho, p.Tb, G_T[0], p.T_inf, G_T[n - 1], dt,
                                        &diag_extra, &rhs_extra);
    Yf_ = implicit_diffuse_conservative(g, Yf_adv, G_f, rho, 0.0, 0.0, 0.0, G_f[n - 1], dt);
    Yo_ = implicit_diffuse_conservative(g, Yo_adv, G_o, rho, 0.0, 0.0, p.Yo_inf, G_o[n - 1], dt);
    Yco_ = implicit_diffuse_conservative(g, Yco_adv, G_p, rho, 0.0, 0.0, 0.0, G_p[n - 1], dt);
    Yco2_ = implicit_diffuse_conservative(g, Yco2_adv, G_p, rho, 0.0, 0.0, 0.0, G_p[n - 1], dt);
    Yh2o_ = implicit_diffuse_conservative(g, Yh2o_adv, G_p, rho, 0.0, 0.0, 0.0, G_p[n - 1], dt);
    for (int i = 0; i < n; ++i) {
        Yf_[i] = clip01(Yf_[i]);
        Yo_[i] = clip01(Yo_[i]);
        Yco_[i] = clip01(Yco_[i]);
        Yco2_[i] = clip01(Yco2_[i]);
        Yh2o_[i] = clip01(Yh2o_[i]);
    }

    std::vector<double> T_before_ign = T_;
    apply_ignition(T_, g, p, t_);
    double E_ign = 0.0;
    for (int i = 0; i < n; ++i) E_ign += rho[i] * p.cp * (T_[i] - T_before_ign[i]) * g.volume[i];

    std::vector<double> Yf1 = Yf_;
    react_step_species(T_, Yf_, Yo_, Yco2_, Yh2o_, p, dt / 2.0);
    std::vector<double> delta1(n);
    for (int i = 0; i < n; ++i) delta1[i] = Yf1[i] - Yf_[i];
    burned += fuel_mass(rho, delta1);

    double Q_chem = p.cp * p.Qcp * burned / dt;
    double Q_rad = 0.0;
    for (int i = 0; i < n; ++i) Q_rad += q_rad[i] * g.volume[i];

    double T_max = *std::max_element(T_.begin(), T_.end());
    tracker_.update(t_ + dt, dt, Q_chem, Q_rad, burned, T_max, p, E_ign);
    rho_prev_ = rho;
    t_ += dt;
    ++n_steps_;
    return dt;
}

void Solver::run(double t_end, long max_steps) {
    while (t_ < t_end) {
        if (max_steps >= 0 && n_steps_ >= max_steps) break;
        step();
    }
}

double Solver::T_max() const {
    return *std::max_element(T_.begin(), T_.end());
}

double Solver::r_f() const {
    std::vector<double> rho = density();
    return flame_radius(T_, Yf_, Yo_, rho, grid_, params_);
}

}
