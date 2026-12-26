from dataclasses import dataclass

import yaml

from .fuel import FUELS, M_O2, M_N2, M_CO, M_CO2, M_H2O, LE_FUEL, LE_O2, LE_PRODUCT, RB_SFLAME
from .gas import mole_to_mass_fraction
from .flow import film_radius


@dataclass
class Params:
    fuel: str
    Rb: float
    Rout: float
    n: int
    stretch: float
    p: float
    mdot: float
    YF_inj: float
    XO2_inf: float
    T_inf: float
    Tb: float
    Tign: float
    tign: float
    ignition_kernel_Rb: float
    rad_enabled: bool
    rad_mult: float
    a_p_ref: float
    lam_ref: float
    lam_exponent: float
    cp: float
    Le_fuel: float
    Le_o2: float
    Le_product: float
    Mo: float
    Mn2: float
    Mp: float
    B: float
    Ta: float
    Qcp: float
    s: float
    Mf: float
    cfl: float
    t_end: float
    n_iter: int
    U: float = 0.0
    dt_max: float = 1.0e-3
    Y_co2_p: float = 0.55
    Y_h2o_p: float = 0.45
    Mco: float = M_CO
    M_co2: float = M_CO2
    M_h2o: float = M_H2O
    Rout_domain: float = None
    # Для верификационных тестов численной схемы (V2 и т.п.), которые по условию
    # требуют постоянных свойств переноса: заморозить cp на p.cp вместо NASA-смеси.
    # В боевых конфигах не трогать — иначе теряется весь смысл M1 (ТЗ §5.4).
    cp_constant: bool = False

    def __post_init__(self):
        self.Yo_inf = mole_to_mass_fraction(self.XO2_inf, self.Mo, self.Mn2)
        if self.Rout_domain is None:
            self.Rout_domain = self.Rout
        # Плёночная поправка на поток (ТЗ п. 5.9): внешняя граница на r_film.
        self.Z_st = self.Yo_inf / (self.s * self.YF_inj + self.Yo_inf)
        self.T_flame_bs = self.T_inf + self.Qcp * self.YF_inj * self.Z_st
        self.T_film = 0.5 * (self.T_inf + self.T_flame_bs)
        self.R_film = film_radius(self.U, self.Rb, self.T_film, self.p)
        self.Rout = float(min(self.Rout_domain, self.R_film))

    @classmethod
    def from_yaml(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        fuel_type = cfg["fuel"]["type"]
        fuel_defaults = FUELS[fuel_type]
        kin = cfg["fuel"].get("kinetics", {})

        geom = cfg["geometry"]
        amb = cfg["ambient"]
        tr = cfg.get("transport", {})
        rad = cfg.get("radiation", {})
        ign = cfg["ignite"]
        num = cfg.get("numerics", cfg.get("time", {}))

        return cls(
            fuel=fuel_type,
            Rb=float(geom.get("Rb", RB_SFLAME)),
            Rout=float(geom.get("Rout", 30.0 * geom.get("Rb", RB_SFLAME))),
            Rout_domain=None,
            n=int(geom.get("n", 150)),
            stretch=float(geom.get("stretch", 1.0)),
            p=float(amb["p_atm"]) * 101325.0,
            mdot=float(cfg["fuel"]["mdot_mg_s"]) * 1.0e-6,
            YF_inj=float(cfg["fuel"].get("YF_inj", 1.0)),
            XO2_inf=float(amb["XO2"]),
            T_inf=float(amb.get("T_inf", 300.0)),
            Tb=float(cfg["fuel"].get("Tb", 400.0)),
            Tign=float(ign["T"]),
            tign=float(ign["t"]),
            ignition_kernel_Rb=float(ign.get("kernel_Rb_multiples", 2.0)),
            rad_enabled=bool(rad.get("enabled", True)),
            rad_mult=float(rad.get("mult", 1.0)),
            a_p_ref=float(rad.get("a_p_ref", 0.6)),
            lam_ref=float(tr.get("lam_ref", 0.0263)),
            lam_exponent=float(tr.get("lam_exponent", 0.8)),
            cp=float(tr.get("cp", 1167.0)),
            Le_fuel=float(tr.get("Le_fuel", LE_FUEL)),
            Le_o2=float(tr.get("Le_o2", LE_O2)),
            Le_product=float(tr.get("Le_product", LE_PRODUCT)),
            Mo=float(tr.get("M_o2", M_O2)),
            Mn2=float(tr.get("M_n2", M_N2)),
            Mp=float(tr.get("M_product", fuel_defaults["M_P"])),
            B=float(kin.get("B", fuel_defaults["B"])),
            Ta=float(kin.get("Ta", fuel_defaults["Ta"])),
            Qcp=float(kin.get("Qcp", fuel_defaults["Qcp"])),
            s=float(kin.get("s", fuel_defaults["s"])),
            Mf=float(kin.get("Mf", fuel_defaults["M"])),
            cfl=float(num.get("cfl", 0.4)),
            t_end=float(num["t_end"]),
            n_iter=int(num.get("reaction_iterations", 12)),
            U=float(amb.get("U", 0.0)),
            dt_max=float(num.get("dt_max", 1.0e-3)),
            Y_co2_p=float(fuel_defaults["Y_CO2_P"]),
            Y_h2o_p=float(fuel_defaults["Y_H2O_P"]),
        )
