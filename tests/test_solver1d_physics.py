"""Физические проверки уровня 1 (ТЗ: V2, V4, A3, п. 5.9)."""
import numpy as np
import pytest

from emulator.reference import Params, Solver
from emulator.reference.flow import film_radius


def _params(cfg="configs/sflame_ch4.yaml", **kw):
    p = Params.from_yaml(cfg)
    p.n = 80
    for k, v in kw.items():
        setattr(p, k, v)
    p.__post_init__()
    return p


def test_fuel_mass_balance():
    """V4 (топливо): в области + сгорело = подано (через горелку больше ничего не входит)."""
    p = _params(t_end=1.0)
    s = Solver(p).run()
    rho = s._density()
    in_domain = float(np.sum(rho * s.Yf * s.grid.volume))
    tr = s.qoi_tracker
    assert abs((in_domain + tr.fuel_burned) / tr.fuel_injected - 1.0) < 0.01


def test_mixture_fraction_profile_v2():
    """V2: без реакции, изотермично, постоянное rho*D, Le = 1.

    Точное решение с подачей через горелку и Z(Rout) = 0:
    Z(r) = 1 - exp(a/Rout - a/r), a = mdot / (4 pi rho D).
    """
    p = _params(B=0.0, rad_enabled=False, Tign=300.0, Tb=300.0, T_inf=300.0,
                lam_exponent=0.0, Le_fuel=1.0, Le_o2=1.0, Le_product=1.0,
                Rout=5 * 0.003175, Rout_domain=None, n=120, t_end=40.0, dt_max=0.05,
                cp_constant=True)
    s = Solver(p).run()
    rhoD = p.lam_ref / p.cp
    a = p.mdot / (4.0 * np.pi * rhoD)
    r = s.grid.r_c
    Z_exact = 1.0 - np.exp(a / p.Rout - a / r)
    err = np.max(np.abs(s.Yf - Z_exact))
    assert err < 0.01, err


def test_no_radiation_flame_is_steady():
    """A3: без излучения пламя горит устойчиво при T ~ T_ad."""
    p = _params(rad_enabled=False, t_end=2.0)
    q = Solver(p).run().qoi()
    assert q["regime"] == "steady"
    assert q["T_peak"] > 1900.0
    assert q["eta"] > 0.8


def test_radiation_causes_extinction():
    """A3: с излучением то же пламя гаснет, и потухание размечается как радиационное."""
    p = _params(t_end=2.0)
    q = Solver(p).run().qoi()
    assert q["t_ext"] is not None
    assert q["regime"] == "radiative_extinction"
    assert 0.0 < q["chi_rad"]


def test_film_radius_flow_correction():
    """п. 5.9: без потока граница не меняется; с потоком плёнка сжимается."""
    assert np.isinf(film_radius(0.0, 0.003175, 1200.0, 101325.0))
    r1 = film_radius(0.05, 0.003175, 1200.0, 101325.0)
    r2 = film_radius(0.3, 0.003175, 1200.0, 101325.0)
    assert 0.003175 < r2 < r1
    p0 = _params()
    p1 = _params(U=0.1)
    assert p0.Rout == pytest.approx(p0.Rout_domain)
    assert p1.Rout < p0.Rout
