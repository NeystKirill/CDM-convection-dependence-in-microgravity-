import csv
import re
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks, savgol_filter

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from emulator.reference import Params, Solver

DATA = ROOT / "data" / "psi23"
MOLAR_VOLUME = .022414
NITROGEN_CCS_PER_SLPM = 1000 / 60
CCS_PER_SLPM = {"19254": 22.08, "19256": 22.08, "19304": 18.8, "19308": 18.8, "19352": 16.6, "20006": 19.27, "20013": 18.2, "20024": 16.6, "20029": 22.08, "20132": 8.524, "20136": 8.764, "20142": 8.284, "20155": 14.016,
                "20160": 16.177, "20164": 15.019, "20170": 15.799, "20176": 16.578, "20190": 14.016}

FLAMES = {
    "19308D1": ("CH4", .45, .30), "19308F1": ("CH4", .20, .30), "19308G1": ("CH4", .20, .30),
    "20006B1": ("H2/CH4", .45, .21), "20006C1": ("H2/CH4", .45, .21),
    "20029A1": ("C2H4", .20, .21), "20029D1": ("C2H4", .20, .21), "20029F1": ("C2H4", .25, .21), "20029H1": ("C2H4", .25, .21),
    "20029J1": ("C2H4", .25, .21), "20029K1": ("C2H4", .20, .21), "20029L1": ("C2H4", .25, .21), "20029M1": ("C2H4", .30, .21),
    "20029Q1": ("C2H4", .30, .21), "20029R1": ("C2H4", .15, .21), "20029S1": ("C2H4", .20, .21), "20029T1": ("C2H4", .25, .21)}


def load(name):
    with open(DATA / f"{name}_data.csv", newline="") as handle:
        header = next(handle)
        columns = next(handle).strip().split(",")
        rows = [r for r in csv.reader(line for line in handle if "\0" not in line) if len(r) >= len(columns)]
    clock = [[float(x) for x in r[0].split(":")] for r in rows]
    t = np.array([h * 3600 + m * 60 + s + ms / 1000 for h, m, s, ms in clock])
    t = np.where(t < t[0] - 1, t + 86400, t)
    d = {c: np.array([float(r[i]) for r in rows]) for i, c in enumerate(columns) if i}
    d["fuel_scale"], d["nitrogen_scale"] = (float(re.search(rf"MFCA{k} Full Scale: ([\d.]+)", header)[1]) for k in (3, 2))
    return t - t[0], d


def flows(name, d):
    box = np.ones(25) / 25
    fuel = np.convolve(d["MFCA3FuelFlow"], box, "same") * d["fuel_scale"] / 5 * CCS_PER_SLPM[name[:5]]
    nitrogen = np.convolve(d["MFCA2BypassFlow"], box, "same") * d["nitrogen_scale"] / 5 * NITROGEN_CCS_PER_SLPM
    return fuel, np.maximum(nitrogen, 0.)


def fuel_shut_off(t, fuel, ignition):
    step = int(round(.5 / np.median(np.diff(t))))
    fell = np.nonzero((t[:-step] > ignition + .5) & (fuel[step:] < .5 * fuel[:-step]))[0]
    return float(t[fell[0]] + .25) if fell.size else np.inf


def last_cycles(t, light, end, noise, window=16.):
    use = (t > end - window) & (t < end)
    tt, y = t[use], light[use]
    if tt.size < 50:
        return []
    peaks, info = find_peaks(y, prominence=6 * noise, distance=int(.25 / np.median(np.diff(tt))))
    found = []
    for peak, base in zip(peaks, info["prominences"]):
        rise = base / max(y[peak] - base, 1e-6)
        if rise > .05:
            found.append((float(end - tt[peak]), float(rise)))
    return found


def measure(name):
    t, d = load(name)
    radiometer = d["RadiometerCenter"]
    ignition = t[np.nonzero(radiometer > np.median(radiometer[:200]) + .3)[0][0]]
    channel = d["PMT3"]
    dark, spread = np.median(channel[t > t[-1] - 8]), np.std(channel[t > t[-1] - 8])
    light = channel - dark
    opened = t[np.nonzero(channel < 3)[0][0]]
    dark_from = t[np.nonzero((light > 8 * spread + .01) & (t > opened))[0][-1]]
    fuel, nitrogen = flows(name, d)
    off = fuel_shut_off(t, fuel, ignition)
    end = min(dark_from, off)
    smooth = savgol_filter(light, 31, 2)
    cycles = [c for c in last_cycles(t, smooth, end, spread) if end - c[0] > ignition + 2]
    total = fuel + nitrogen
    return dict(name=name, burn=end - ignition, end=end, ignition=ignition, cycles=cycles, t=t, light=smooth, radiometer=radiometer, total=total,
                start_flow=float(np.median(total[(t > ignition + 1.5) & (t < ignition + 3)])),
                end_flow=float(np.median(total[(t > end - 1.) & (t < end - .4)])), cut=off < dark_from - .5)


def live_alarms(name, step):
    t, d = load(name)
    r = measure(name)
    channel = d["PMT3"]
    quiet = channel[t > t[-1] - 8]
    light = np.convolve(channel - np.median(quiet), np.ones(25) / 25)[:t.size]
    margin = 4 * np.std(quiet)
    low, high, rising, alarms = np.inf, -np.inf, False, []
    for now, value in zip(t, light):
        if not r["ignition"] + 2 <= now <= r["end"]:
            continue
        if rising:
            high = max(high, value)
            if value < high / (1 + step) - margin:
                alarms.append(float(r["end"] - now))
                rising, low = False, value
        else:
            low = min(low, value)
            if value > low * (1 + step) + margin:
                rising, high = True, value
    return alarms


def growth(cycles):
    run = steady_run(cycles) if cycles else []
    if len(run) < 3:
        return ""
    return f" | growth {np.polyfit([-c[0] for c in run], [np.log(c[1]) for c in run], 1)[0]:.2f} 1/s"


def steady_run(cycles):
    kept = cycles[-1:]
    for cycle in reversed(cycles[:-1]):
        gap = cycle[0] - kept[0][0]
        if len(kept) > 1 and not .6 < gap / (kept[0][0] - kept[1][0]) < 1.6:
            break
        if gap > 2.6:
            break
        kept.insert(0, cycle)
    return kept


def measured_flow(name):
    r = measure(name)
    since = r["t"] - r["ignition"]
    burning = (since > 1.5) & (since < r["burn"] - .4)
    x, y = since[burning], r["total"][burning]
    late = x > x[-1] - 4
    slope = np.polyfit(x[late], y[late], 1)[0]
    if abs(slope) < .04:
        slope = 0.
    return lambda s: float(np.interp(s, x, y)) if s <= x[-1] else float(np.clip(y[late].mean() + slope * (s - x[late].mean()), 1., 8. if slope else 99.))


def simulate(job):
    name, rad, *extra = job
    speed, activation = extra or (1., None)
    fuel, x_fuel, x_o2 = FLAMES[name]
    flow = measured_flow(name)
    molar = {"CH4": .01604, "C2H4": .02805}[fuel]
    mean = x_fuel * molar + (1 - x_fuel) * .02801
    p = Params.from_yaml(str(ROOT / "configs" / f"sflame_{fuel.lower()}.yaml"))
    p.YF_inj, p.XO2_inf, p.rad_mult, p.n = x_fuel * molar / mean, x_o2, rad, 100
    p.Tb, p.T_inf, p.U, p.Rout_domain, p.Rout = 300., 298., 0., None, .19
    p.mdot, p.t_end, p.dt_max, p.cfl = flow(0.) * 1e-6 / MOLAR_VOLUME * mean, 60., 2e-3, .8
    if activation:
        reference = 1500.
        p.B *= np.exp((activation - p.Ta) / reference)
        p.Ta = activation
    p.B *= speed
    p.__post_init__()
    solver, trace, started = Solver(p), [], time.time()
    while solver.t < 60. and time.time() - started < 25:
        p.mdot = flow(solver.t) * 1e-6 / MOLAR_VOLUME * mean
        solver.step()
        trace.append((solver.t, solver.qoi_tracker.Q_chem, solver.T.max()))
        if solver.t > .6 and trace[-1][2] < 650:
            break
    trace = np.array(trace)
    settled = trace[trace[:, 0] > .5]
    died = trace[-1, 2] < 650
    grid = np.arange(settled[0, 0], settled[-1, 0], .01)
    heat = np.interp(grid, settled[:, 0], settled[:, 1])
    end = grid[np.nonzero(heat > .05 * np.median(heat[:50]))[0][-1]] if died else grid[-1]
    cycles = last_cycles(grid, heat, end, 1e-3 * np.median(heat[:50]))
    before = settled[settled[:, 0] <= end - .3] if died else settled
    return name, rad, died, end, cycles, float(before[-1, 2]) if len(before) else np.nan


def describe(cycles):
    run = steady_run(cycles) if cycles else []
    period = np.mean(np.diff([-c[0] for c in run])) if len(run) > 1 else np.nan
    shown = "  ".join(f"-{c[0]:.1f}s x{1 + c[1]:.2f}" for c in run)
    return f"{len(run)} cycles, " + (f"{1 / period:.2f} Hz" if period == period else "   -   ") + f" | {shown}"


def figure(results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    shown = ("20029A1", "20029M1", "20029L1", "19308D1", "20029T1", "20029D1")
    fig, axes = plt.subplots(3, 2, figsize=(11, 8.5), sharey=True)
    for axis, name in zip(axes.flat, shown):
        r, f = results[name], FLAMES[name]
        use = (r["t"] > r["end"] - 14) & (r["t"] < r["end"] + 1) & (r["t"] > r["ignition"] + 1.5)
        axis.plot(r["t"][use] - r["end"], r["light"][use] / r["light"][use].max(), color="#1f5fa8", lw=1.6)
        changed = abs(r["end_flow"] - r["start_flow"]) > .3
        flow = f"{r['start_flow']:.1f} → {r['end_flow']:.1f} см³/с" if changed else f"{r['end_flow']:.1f} см³/с"
        axis.set_title(f"{name}: {f[0]} {f[1]:.0%}, O₂ {f[2]:.0%}, {flow}", fontsize=10, loc="left")
        axis.grid(alpha=.25)
        axis.spines[["top", "right"]].set_visible(False)
    for axis in axes[-1]:
        axis.set_xlabel("Время до гашения, с")
    for axis in axes[:, 0]:
        axis.set_ylabel("Свечение, доля максимума")
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def score(runs, measured):
    return float(np.exp(np.sqrt(np.mean([np.log(end / measured[name]) ** 2 for name, _, _, end, _, _ in runs]))))


def report_fit(pool, names, options):
    measured = {name: measure(name)["burn"] for name in names}
    runs = pool.map(simulate, [(name, *option) for option in options for name in names], chunksize=1)
    for i, option in enumerate(options):
        part = runs[i * len(names):(i + 1) * len(names)]
        print(f"rad x{option[0]} rate x{option[1]} Ta {option[2]}: typical factor {score(part, measured):.2f} | " + "  ".join(
            f"{n} {end:.1f}{'' if died else '+'}/{measured[n]:.1f}s {hot:.0f}K {len(steady_run(c)) if c else 0}cyc" for n, _, died, end, c, hot in part), flush=True)


if __name__ == "__main__":
    started = time.time()
    if sys.argv[1] == "signals":
        results = {name: measure(name) for name in FLAMES}
        for name, r in results.items():
            f = FLAMES[name]
            print(f"{name} {f[0]:7s}{f[1]:.0%} O2 {f[2]:.0%} flow {r['start_flow']:4.1f}->{r['end_flow']:4.1f} burn {r['burn']:5.1f} s{' FUEL CUT' if r['cut'] else ''} | {describe(r['cycles'])}{growth(r['cycles'])}")
        figure(results, ROOT / "docs" / "research" / "iss_oscillations.png")
    elif sys.argv[1] == "warn":
        step = float(sys.argv[2])
        first = []
        for name in FLAMES:
            alarms = live_alarms(name, step)
            first.append(alarms[0] if alarms else 0.)
            print(name, "first warning", f"{first[-1]:.1f} s before the end" if alarms else "none")
        print(f"median {np.median(first):.1f} s, at least 1 s: {sum(x >= 1 for x in first)} of {len(first)}, at least 4 s: {sum(x >= 4 for x in first)} of {len(first)}")
    else:
        options = [tuple(float(x) for x in o.split(",")) for o in sys.argv[4:]]
        with Pool(int(sys.argv[2])) as pool:
            report_fit(pool, sys.argv[3].split(","), options)
    print("wall", round(time.time() - started, 1), "s")
