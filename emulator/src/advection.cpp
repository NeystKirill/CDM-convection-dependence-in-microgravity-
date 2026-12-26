#include <algorithm>

#include "kernels.hpp"

namespace ff1d {

std::vector<double> upwind_term(const Grid& g, const std::vector<double>& phi,
                                 const std::vector<double>& u, double phi_rb) {
    const int n = g.n;
    std::vector<double> grad(n);

    double dr0 = g.r_c[0] - g.r_face[0];
    grad[0] = (phi[0] - phi_rb) / dr0;

    for (int i = 1; i < n; ++i) {
        double dr = g.r_c[i] - g.r_c[i - 1];
        grad[i] = (phi[i] - phi[i - 1]) / dr;
    }

    std::vector<double> out(n);
    for (int i = 0; i < n; ++i) out[i] = -u[i] * grad[i];
    return out;
}

// Конвекция в форме конечных объёмов через массовые потоки на гранях.
//
// rho V dphi/dt = max(m_i, 0) (phi_{i-1} - phi_i) + max(-m_{i+1}, 0) (phi_{i+1} - phi_i),
// m_i — массовый поток через грань i (кг/с, > 0 наружу). На грани 0 втекает газ
// горелки со значением phi_in, на внешней грани (если поток внутрь) — phi_out.
std::vector<double> upwind_mass_flux_term(const std::vector<double>& mdot_face,
                                           const std::vector<double>& rho,
                                           const std::vector<double>& volume,
                                           const std::vector<double>& phi,
                                           double phi_in, double phi_out) {
    const int n = static_cast<int>(phi.size());
    std::vector<double> flux(n);
    for (int i = 0; i < n; ++i) {
        double left = (i == 0) ? phi_in : phi[i - 1];
        double right = (i == n - 1) ? phi_out : phi[i + 1];
        double m_left = mdot_face[i];
        double m_right = mdot_face[i + 1];
        double f = std::max(m_left, 0.0) * (left - phi[i]) + std::max(-m_right, 0.0) * (right - phi[i]);
        flux[i] = f / (rho[i] * volume[i]);
    }
    return flux;
}

}
