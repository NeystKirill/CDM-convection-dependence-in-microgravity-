#pragma once
#include <algorithm>
#include <string>

#include "flow.hpp"
#include "thermo.hpp"

namespace ff1d {

struct Params {
    int n;
    double Rb, Rout, stretch;
    double p, mdot, YF_inj;
    double XO2_inf, T_inf, Tb;
    double Tign, tign, ignition_kernel_Rb;
    bool rad_enabled;
    double rad_mult, a_p_ref;
    double lam_ref, lam_exponent, cp;
    double Le_fuel, Le_o2, Le_product;
    double Mo, Mn2, Mp;
    double B, Ta, Qcp, s, Mf;
    double cfl, t_end;
    int n_iter;
    double U, dt_max;
    double Y_co2_p, Y_h2o_p, Mco, M_co2, M_h2o;
    std::string fuel;
    // Для верификационных тестов численной схемы (V2 и т.п.), которые по условию
    // требуют постоянных свойств переноса: заморозить cp на Params::cp вместо
    // NASA-смеси. В боевых конфигах не трогать (ТЗ §5.4).
    bool cp_constant;

    double Yo_inf;
    // Доля продуктов во фронте (Z_st), T Бёрка–Шумана (временная калибровка,
    // см. fuel.py), плёночная поправка на поток (ТЗ п. 5.9).
    double Z_st, T_flame_bs, T_film, R_film;

    // Кэш NASA-7 по имени (см. thermo.hpp) — без хеш-поиска в горячем пути решателя.
    Nasa7 nasa_fuel, nasa_o2, nasa_co, nasa_co2, nasa_h2o, nasa_n2;

    Params(int n_, double Rb_, double Rout_, double stretch_,
           double p_, double mdot_, double YF_inj_,
           double XO2_inf_, double T_inf_, double Tb_,
           double Tign_, double tign_, double ignition_kernel_Rb_,
           bool rad_enabled_, double rad_mult_, double a_p_ref_,
           double lam_ref_, double lam_exponent_, double cp_,
           double Le_fuel_, double Le_o2_, double Le_product_,
           double Mo_, double Mn2_, double Mp_,
           double B_, double Ta_, double Qcp_, double s_, double Mf_,
           double cfl_, double t_end_, int n_iter_,
           double U_ = 0.0, double dt_max_ = 1.0e-3,
           double Y_co2_p_ = 0.55, double Y_h2o_p_ = 0.45,
           double Mco_ = 0.028, double M_co2_ = 0.044, double M_h2o_ = 0.018,
           std::string fuel_ = "CH4", bool cp_constant_ = false)
        : n(n_), Rb(Rb_), Rout(Rout_), stretch(stretch_),
          p(p_), mdot(mdot_), YF_inj(YF_inj_),
          XO2_inf(XO2_inf_), T_inf(T_inf_), Tb(Tb_),
          Tign(Tign_), tign(tign_), ignition_kernel_Rb(ignition_kernel_Rb_),
          rad_enabled(rad_enabled_), rad_mult(rad_mult_), a_p_ref(a_p_ref_),
          lam_ref(lam_ref_), lam_exponent(lam_exponent_), cp(cp_),
          Le_fuel(Le_fuel_), Le_o2(Le_o2_), Le_product(Le_product_),
          Mo(Mo_), Mn2(Mn2_), Mp(Mp_),
          B(B_), Ta(Ta_), Qcp(Qcp_), s(s_), Mf(Mf_),
          cfl(cfl_), t_end(t_end_), n_iter(n_iter_),
          U(U_), dt_max(dt_max_),
          Y_co2_p(Y_co2_p_), Y_h2o_p(Y_h2o_p_), Mco(Mco_), M_co2(M_co2_), M_h2o(M_h2o_),
          fuel(std::move(fuel_)), cp_constant(cp_constant_),
          nasa_fuel(nasa7_table().at(fuel)), nasa_o2(nasa7_table().at("O2")),
          nasa_co(nasa7_table().at("CO")), nasa_co2(nasa7_table().at("CO2")),
          nasa_h2o(nasa7_table().at("H2O")), nasa_n2(nasa7_table().at("N2"))
    {
        Yo_inf = (XO2_inf * Mo) / (XO2_inf * Mo + (1.0 - XO2_inf) * Mn2);

        // Плёночная поправка на поток (ТЗ п. 5.9): внешняя граница на r_film.
        Z_st = Yo_inf / (s * YF_inj + Yo_inf);
        T_flame_bs = T_inf + Qcp * YF_inj * Z_st;
        T_film = 0.5 * (T_inf + T_flame_bs);
        R_film = film_radius(U, Rb, T_film, p);
        Rout = std::min(Rout, R_film);
    }
};

}
