#include <cmath>

#include "kernels.hpp"

namespace ff1d {

std::vector<double> face_mass_flow(const Grid& g, double mdot, const std::vector<double>& drho_dt) {
    const int n = g.n;
    std::vector<double> mdot_face(n + 1);
    mdot_face[0] = mdot;
    double accum = 0.0;
    for (int i = 0; i < n; ++i) {
        accum += drho_dt[i] * g.volume[i];
        mdot_face[i + 1] = mdot - accum;
    }
    return mdot_face;
}

std::vector<double> cell_velocity(const Grid& g, const std::vector<double>& mdot_face,
                                   const std::vector<double>& rho) {
    const int n = g.n;
    std::vector<double> u(n);
    for (int i = 0; i < n; ++i) {
        double mdot_c = 0.5 * (mdot_face[i] + mdot_face[i + 1]);
        u[i] = mdot_c / (rho[i] * 4.0 * M_PI * g.r_c[i] * g.r_c[i]);
    }
    return u;
}

std::vector<double> compute_velocity(const Grid& g, const Params& p,
                                      const std::vector<double>& rho,
                                      const std::vector<double>& drho_dt) {
    std::vector<double> mdot_face = face_mass_flow(g, p.mdot, drho_dt);
    return cell_velocity(g, mdot_face, rho);
}

}
