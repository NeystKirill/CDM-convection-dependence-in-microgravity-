#pragma once
#include <vector>

#include "grid.hpp"
#include "kernels.hpp"
#include "params.hpp"

namespace ff1d {

// 1D сферическое пламя пористой горелки (уровень 1 ТЗ).
//
// Поля: T, Yf (топливо), Yo (O2), Yco (CO), Yco2 (CO2), Yh2o (H2O);
// N2 = 1 - Yf - Yo - Yco - Yco2 - Yh2o. Yco пока всегда 0 (кинетика CO — M3-M4).
// Подача через горелку — баланс потоков (конвекция газа горелки, нулевой
// диффузионный поток), внешняя граница — окружающая среда на min(Rout, r_film).
class Solver {
public:
    explicit Solver(Params params);

    double step();
    void run(double t_end, long max_steps = -1);

    const Grid& grid() const { return grid_; }
    const Params& params() const { return params_; }
    double time() const { return t_; }
    long steps() const { return n_steps_; }

    std::vector<double> density() const;

    const std::vector<double>& T() const { return T_; }
    const std::vector<double>& Yf() const { return Yf_; }
    const std::vector<double>& Yo() const { return Yo_; }
    const std::vector<double>& Yco() const { return Yco_; }
    const std::vector<double>& Yco2() const { return Yco2_; }
    const std::vector<double>& Yh2o() const { return Yh2o_; }

    double T_max() const;
    double r_f() const;
    const QoiTracker& tracker() const { return tracker_; }

private:
    std::vector<double> molar_mass() const;
    std::vector<double> cp_mix() const;
    double fuel_mass(const std::vector<double>& rho, const std::vector<double>& Yf) const;

    Params params_;
    Grid grid_;
    std::vector<double> T_, Yf_, Yo_, Yco_, Yco2_, Yh2o_;
    std::vector<double> rho_prev_;
    double t_ = 0.0;
    long n_steps_ = 0;
    double dt_ = 0.0;
    bool has_dt_ = false;
    QoiTracker tracker_;
};

}
