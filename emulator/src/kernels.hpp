#pragma once
#include <optional>
#include <string>
#include <vector>

#include "grid.hpp"
#include "params.hpp"

namespace ff1d {

std::vector<double> thomas_solve(std::vector<double> sub, std::vector<double> diag,
                                  std::vector<double> sup, std::vector<double> rhs);

void diffusion_coeffs(const Grid& g, const std::vector<double>& gamma,
                       double gamma_rb, double gamma_out,
                       std::vector<double>& c_left, std::vector<double>& c_right);

std::vector<double> implicit_diffuse(const Grid& g, const std::vector<double>& phi_rhs,
                                      const std::vector<double>& gamma,
                                      double phi_rb, double gamma_rb,
                                      double phi_out, double gamma_out, double dt,
                                      const std::vector<double>* diag_extra = nullptr,
                                      const std::vector<double>* rhs_extra = nullptr);

// Неявная диффузия в консервативной форме: rho dphi/dt = div(Gamma grad phi).
// Gamma_rb = 0 means zero diffusive flux through the burner surface.
std::vector<double> implicit_diffuse_conservative(const Grid& g, const std::vector<double>& phi_rhs,
                                                   const std::vector<double>& Gamma,
                                                   const std::vector<double>& rho,
                                                   double phi_rb, double Gamma_rb,
                                                   double phi_out, double Gamma_out, double dt,
                                                   const std::vector<double>* diag_extra = nullptr,
                                                   const std::vector<double>* rhs_extra = nullptr);

std::vector<double> face_mass_flow(const Grid& g, double mdot, const std::vector<double>& drho_dt);

std::vector<double> cell_velocity(const Grid& g, const std::vector<double>& mdot_face,
                                   const std::vector<double>& rho);

std::vector<double> compute_velocity(const Grid& g, const Params& p,
                                      const std::vector<double>& rho,
                                      const std::vector<double>& drho_dt);

std::vector<double> upwind_term(const Grid& g, const std::vector<double>& phi,
                                 const std::vector<double>& u, double phi_rb);

// Конвекция в форме конечных объёмов через массовые потоки на гранях (ТЗ п. 5.6, тест V2).
std::vector<double> upwind_mass_flux_term(const std::vector<double>& mdot_face,
                                           const std::vector<double>& rho,
                                           const std::vector<double>& volume,
                                           const std::vector<double>& phi,
                                           double phi_in, double phi_out);

void react_step(std::vector<double>& T, std::vector<double>& Yf, std::vector<double>& Yo,
                 const Params& p, double dt_half);

// Копит продукт (1+s)*xi в настоящие Yco2/Yh2o по стехиометрии (fuel.py).
void react_step_species(std::vector<double>& T, std::vector<double>& Yf,
                         std::vector<double>& Yo, std::vector<double>& Yco2,
                         std::vector<double>& Yh2o, const Params& p, double dt_half);

void apply_ignition(std::vector<double>& T, const Grid& g, const Params& p, double t);

std::vector<double> heat_release(const std::vector<double>& T, const std::vector<double>& Yf,
                                  const std::vector<double>& Yo, const std::vector<double>& rho,
                                  const Params& p);

std::vector<double> radiative_loss_field(const std::vector<double>& T, const std::vector<double>& Yf,
                                          const std::vector<double>& Yo, const Params& p);

void radiative_loss_linearized(const std::vector<double>& T, const std::vector<double>& Yf,
                                const std::vector<double>& Yo, const Params& p,
                                std::vector<double>& q_rad, std::vector<double>& slope);

// Уровень 1: излучают только CO2 и H2O (настоящие поля), планковские коэффициенты RADCAL.
void radiative_loss_species_linearized(const std::vector<double>& T, const std::vector<double>& Yco2,
                                        const std::vector<double>& Yh2o, const std::vector<double>& W,
                                        const Params& p,
                                        std::vector<double>& q_rad, std::vector<double>& slope);

double flame_radius(const std::vector<double>& T, const std::vector<double>& Yf,
                     const std::vector<double>& Yo, const std::vector<double>& rho,
                     const Grid& g, const Params& p);

double radiative_fraction(const std::vector<double>& T, const std::vector<double>& Yf,
                           const std::vector<double>& Yo, const std::vector<double>& rho,
                           const Grid& g, const Params& p);

// Накопительные величины по времени (см. emulator/reference/qoi.py:QoiTracker).
struct QoiTracker {
    double peak_heat_release = 0.0;
    bool ever_ignited = false;
    std::optional<double> t_ext;
    double fuel_injected = 0.0;
    double fuel_burned = 0.0;
    double E_chem = 0.0;
    double E_rad = 0.0;
    double E_ign = 0.0;
    std::optional<double> E_chem_at_ext;
    std::optional<double> E_rad_at_ext;
    double T_peak = 0.0;
    std::optional<double> ratio_at_decline;
    double Q_chem = 0.0;
    double Q_rad = 0.0;

    void update(double t, double dt, double Q_chem_step, double Q_rad_step,
                double fuel_burned_step, double T_max, const Params& p, double E_ign_step = 0.0);

    double chi_rad() const;
    double chi_rad_instant() const;
    double completeness() const;
    std::string regime() const;
};

}
