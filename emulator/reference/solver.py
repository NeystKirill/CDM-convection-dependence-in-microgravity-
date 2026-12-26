import numpy as np

from .grid import Grid
from .gas import mean_molar_mass_species, cp_mix_species, density, conductivity
from .velocity import face_mass_flow, cell_velocity
from .diffusion import implicit_diffuse_conservative
from .advection import upwind_mass_flux_term
from .reaction import react_step_species
from .ignition import apply_ignition
from .qoi import QoiTracker, radiative_loss_species_linearized, flame_radius


class Solver:
    """1D сферическое пламя пористой горелки (уровень 1 ТЗ).

    Поля: T, Yf (топливо), Yo (O2), Yco (CO), Yco2 (CO2), Yh2o (H2O);
    N2 = 1 - Yf - Yo - Yco - Yco2 - Yh2o. Yco пока всегда 0 (кинетика CO появляется
    в M3-M4 — 2-шаговая схема). Подача через горелку — баланс потоков (конвекция газа
    горелки, нулевой диффузионный поток), внешняя граница — окружающая среда на
    min(Rout, r_film).

    Упрощение M2: CO/CO2/H2O используют общее Le_product (как раньше для лумпед Yp) —
    в конфигах нет отдельных чисел Льюиса на каждый из трёх видов.
    """

    def __init__(self, params):
        self.params = params
        self.grid = Grid(params.Rb, params.Rout, params.n, params.stretch)
        self.t = 0.0
        self.n_steps = 0
        self.dt_max = params.dt_max

        self.T = np.full(params.n, params.T_inf)
        self.Yf = np.zeros(params.n)
        self.Yo = np.full(params.n, params.Yo_inf)
        self.Yco = np.zeros(params.n)
        self.Yco2 = np.zeros(params.n)
        self.Yh2o = np.zeros(params.n)

        self.rho_prev = self._density()
        self.dt = None
        self.qoi_tracker = QoiTracker()

    def _molar_mass(self):
        p = self.params
        return mean_molar_mass_species(self.Yf, self.Yo, self.Yco, self.Yco2, self.Yh2o,
                                        p.Mf, p.Mo, p.Mco, p.M_co2, p.M_h2o, p.Mn2)

    def _density(self):
        return density(self.params.p, self.T, self._molar_mass())

    def _cp_mix(self):
        """Дж/(кг*К), NASA-7 по текущему составу/T (chem/thermo_nasa.py).

        M1 ТЗ §5.4: заменяет константу cp всюду, где она переводит поток/сток в
        скорость изменения T (диффузия, радиационная линеаризация). Qcp/Q_chem пока
        остаются на старой константе p.cp — уходят целиком в M3-M5 вместе с Qcp.
        """
        p = self.params
        if p.cp_constant:
            return np.full(p.n, p.cp)
        return cp_mix_species(self.Yf, self.Yo, self.Yco, self.Yco2, self.Yh2o, self.T, p.fuel)

    def _transport_coeffs(self, cp_local):
        """Gamma = lambda/cp для T и rho*D_k = lambda/(cp Le_k) для компонент."""
        p = self.params
        lam = conductivity(self.T, p.lam_ref, exponent=p.lam_exponent)
        G_T = lam / cp_local
        return G_T, G_T / p.Le_fuel, G_T / p.Le_o2, G_T / p.Le_product

    def _face_mass_flow(self, rho):
        p = self.params
        drho_dt = (rho - self.rho_prev) / self.dt if self.dt else np.zeros_like(rho)
        return face_mass_flow(self.grid, p.mdot, drho_dt)

    def _adaptive_dt(self, u):
        p = self.params
        dr = np.diff(self.grid.r_face)
        u_pos = np.maximum(np.abs(u), 1e-12)
        dt_adv = p.cfl * np.min(dr / u_pos)
        return min(dt_adv, self.dt_max, p.t_end - self.t)

    def _fuel_mass(self, rho, Yf):
        return float(np.sum(rho * Yf * self.grid.volume))

    def step(self):
        p, g = self.params, self.grid

        if self.t >= p.t_end:
            return 0.0

        rho = self._density()
        cp_local = self._cp_mix()
        G_T, G_f, G_o, G_p = self._transport_coeffs(cp_local)
        mdot_face = self._face_mass_flow(rho)
        u = cell_velocity(g, mdot_face, rho)
        self.dt = self._adaptive_dt(u)
        dt = self.dt

        Yf0 = self.Yf.copy()
        self.T, self.Yf, self.Yo, self.Yco2, self.Yh2o = react_step_species(
            self.T, self.Yf, self.Yo, self.Yco2, self.Yh2o, p, dt / 2)
        burned = self._fuel_mass(rho, Yf0 - self.Yf)

        T_adv = self.T + dt * upwind_mass_flux_term(mdot_face, rho, g.volume, self.T, p.Tb, p.T_inf)
        Yf_adv = self.Yf + dt * upwind_mass_flux_term(mdot_face, rho, g.volume, self.Yf, p.YF_inj, 0.0)
        Yo_adv = self.Yo + dt * upwind_mass_flux_term(mdot_face, rho, g.volume, self.Yo, 0.0, p.Yo_inf)
        Yco_adv = self.Yco + dt * upwind_mass_flux_term(mdot_face, rho, g.volume, self.Yco, 0.0, 0.0)
        Yco2_adv = self.Yco2 + dt * upwind_mass_flux_term(mdot_face, rho, g.volume, self.Yco2, 0.0, 0.0)
        Yh2o_adv = self.Yh2o + dt * upwind_mass_flux_term(mdot_face, rho, g.volume, self.Yh2o, 0.0, 0.0)

        W = self._molar_mass()
        q_rad, rad_slope = radiative_loss_species_linearized(self.T, self.Yco2, self.Yh2o, W, p)
        rad_const = q_rad - rad_slope * self.T
        diag_extra = dt * rad_slope / (rho * cp_local)
        rhs_extra = -dt * rad_const / (rho * cp_local)

        self.T = implicit_diffuse_conservative(g, T_adv, G_T, rho, p.Tb, G_T[0], p.T_inf, G_T[-1], dt,
                                               diag_extra, rhs_extra)
        self.Yf = np.clip(implicit_diffuse_conservative(g, Yf_adv, G_f, rho, 0.0, 0.0, 0.0, G_f[-1], dt), 0.0, 1.0)
        self.Yo = np.clip(implicit_diffuse_conservative(g, Yo_adv, G_o, rho, 0.0, 0.0, p.Yo_inf, G_o[-1], dt), 0.0, 1.0)
        self.Yco = np.clip(implicit_diffuse_conservative(g, Yco_adv, G_p, rho, 0.0, 0.0, 0.0, G_p[-1], dt), 0.0, 1.0)
        self.Yco2 = np.clip(implicit_diffuse_conservative(g, Yco2_adv, G_p, rho, 0.0, 0.0, 0.0, G_p[-1], dt), 0.0, 1.0)
        self.Yh2o = np.clip(implicit_diffuse_conservative(g, Yh2o_adv, G_p, rho, 0.0, 0.0, 0.0, G_p[-1], dt), 0.0, 1.0)

        T_before_ign = self.T
        self.T = apply_ignition(self.T, g, p, self.t)
        E_ign = float(np.sum(rho * p.cp * (self.T - T_before_ign) * g.volume))

        Yf1 = self.Yf.copy()
        self.T, self.Yf, self.Yo, self.Yco2, self.Yh2o = react_step_species(
            self.T, self.Yf, self.Yo, self.Yco2, self.Yh2o, p, dt / 2)
        burned += self._fuel_mass(rho, Yf1 - self.Yf)

        Q_chem = p.cp * p.Qcp * burned / dt
        Q_rad = float(np.sum(q_rad * g.volume))
        self.qoi_tracker.update(self.t + dt, dt, Q_chem, Q_rad, burned, float(np.max(self.T)), p, E_ign)
        self.rho_prev = rho
        self.t += dt
        self.n_steps += 1
        return dt

    def run(self, t_end=None, max_steps=None, on_step=None):
        t_end = self.params.t_end if t_end is None else t_end
        while self.t < t_end:
            if max_steps is not None and self.n_steps >= max_steps:
                break
            self.step()
            if on_step is not None:
                on_step(self)
        return self

    def state(self):
        return {
            "r": self.grid.r_c.copy(),
            "T": self.T.copy(),
            "Yf": self.Yf.copy(),
            "Yo": self.Yo.copy(),
            "Yco": self.Yco.copy(),
            "Yco2": self.Yco2.copy(),
            "Yh2o": self.Yh2o.copy(),
            "rho": self._density(),
        }

    def qoi(self):
        rho = self._density()
        tr = self.qoi_tracker
        return {
            "t": self.t,
            "r_f": flame_radius(self.T, self.Yf, self.Yo, rho, self.grid, self.params),
            "T_max": float(np.max(self.T)),
            "T_peak": tr.T_peak,
            "chi_rad": tr.chi_rad(),
            "chi_rad_inst": tr.chi_rad_instant(),
            "eta": tr.completeness(),
            "t_ext": tr.t_ext,
            "Q_chem": tr.Q_chem,
            "Q_rad": tr.Q_rad,
            "R_out": self.params.Rout,
            "rad_ratio_decline": tr.ratio_at_decline,
            "regime": tr.regime(),
        }
