import csv
import sys
from multiprocessing import Pool

import numpy as np
from scipy.signal import savgol_filter

from iss_atlas import last_light, merge_double_peaks, pick_channel
from iss_prediction import FAINT_DAYS, exponent
from iss_records import DATA, ROOT, last_cycles, load, steady_run

SIDES = {"far+": "Radiometer+60", "near+": "Radiometer+30", "center": "RadiometerCenter", "near-": "Radiometer-30", "far-": "Radiometer-60", "offset": "RadiometerOffset"}

SATURATION = 4.8
PAIR_KEYS = "near+", "near-", "far+", "far-"


def harmonic(t, signal, omega):
    u = np.linspace(-1, 1, t.size)
    basis = np.column_stack([np.ones(t.size), u, u ** 2, np.cos(omega * t), np.sin(omega * t)])
    fit = np.linalg.lstsq(basis, signal, rcond=None)[0]
    rest = signal - basis @ fit
    blocks = max(3., (t[-1] - t[0]) * omega / np.pi)
    return complex(fit[3], -fit[4]), float(np.std(rest) * np.sqrt(2 / blocks)), float(np.mean(basis[:, :3] @ fit[:3]))


def swing_window(row):
    t, d = load(row["id"])
    ready = t[np.nonzero(d["PMT3"] < 3)[0][0]]
    radiometer = d["RadiometerCenter"]
    ignition = t[np.nonzero((radiometer > np.median(radiometer[:200]) + .15) & (t > ready))[0][0]]
    end = ignition + float(row["burn_s"])
    _, light, spread, _ = pick_channel(t, d, ignition, end, ready)
    smooth = np.maximum(savgol_filter(light, 31, 2), 3 * spread)
    run = steady_run(merge_double_peaks([c for c in last_cycles(t, smooth, end, spread, 60.) if end - c[0] > ignition + 2]))
    peaks = np.sort([end - c[0] for c in run])
    period = float(np.mean(np.diff(peaks)))
    inside = (t > peaks[0] - period / 2) & (t < min(peaks[-1] + period / 2, end))
    return t, d, light, inside, period, ignition


def sensors(row):
    t, d, light, inside, period, ignition = swing_window(row)
    omega = 2 * np.pi / period
    before = t < ignition - .5
    found = {"light": harmonic(t[inside], light[inside], omega)}
    for label, name in SIDES.items():
        dark = float(np.median(d[name][before])) if before.sum() > 50 else float(np.median(d[name][:100]))
        found[label] = *harmonic(t[inside], d[name][inside] - dark, omega), float(d[name][inside].max())
    return row, found, float(inside.sum() / 125)


def chosen():
    with open(ROOT / "docs" / "research" / "iss_atlas.csv") as handle:
        return [r for r in csv.DictReader(handle) if r["ended_by"] == "went out" and r["frequency_hz"] and r["id"][:5] not in FAINT_DAYS + ("20190",)]


def one_sided_source(name):
    t, d = load(name)
    radiometer = d["RadiometerCenter"]
    off = np.nonzero(d["PMT3"] < 3)[0]
    hot = np.nonzero((radiometer > np.median(radiometer[:200]) + .15) & (t > (t[off[0]] if off.size else 0.)))[0]
    if not hot.size:
        return None
    ignition = t[hot[0]]
    before, now = t < ignition - .5, np.abs(t - ignition - .5) < .05
    if before.sum() < 50 or max(d[SIDES[k]][now].max() for k in PAIR_KEYS) > SATURATION:
        return None
    return [float(np.median(d[SIDES[k]][now]) - np.median(d[SIDES[k]][before])) for k in PAIR_KEYS]


def control(pool, names):
    seen = np.array([v for v in pool.map(one_sided_source, names) if v and min(v) > .03])
    for near, a, b in (("30 mm", 0, 1), ("60 mm", 2, 3)):
        share = seen[:, a] / seen[:, b]
        ratio = np.abs(1 - share) / (1 + share)
        print(f"control, igniter side burning, {near}: n {len(seen)}, plus/minus {np.percentile(share, [10, 50, 90]).round(2)}, ratio {np.percentile(ratio, [10, 50, 90]).round(2)}, called one side {np.mean(ratio >= .5):.0%}")


def pooled(title, rows, p, m):
    pairs = np.array([(f[p][0] / f[m][1], f[m][0] / f[m][1], f[p][2] / f[m][2]) for _, f, _ in rows if max(f[p][3], f[m][3]) < SATURATION])
    if len(pairs) < 6:
        return
    gain = lambda x: np.sum(x[:, 0] * np.conj(x[:, 1])) / np.sum(np.abs(x[:, 1]) ** 2)
    rng = np.random.default_rng(0)
    capped = pairs / np.maximum(1, np.abs(pairs[:, 1:2]) / 5) * np.array([1, 1, 0]) + pairs * np.array([0, 0, 1])
    draws = np.array([gain(capped[rng.integers(0, len(pairs), len(pairs))]) for _ in range(3000)])
    value = gain(capped)
    print(f"{title}: n {len(pairs)}, swing plus/minus {abs(value):.2f} ({np.percentile(abs(draws), 2.5):.2f} .. {np.percentile(abs(draws), 97.5):.2f}), turn {np.degrees(np.angle(value)):+.0f} deg, steady plus/minus {np.median(pairs[:, 2].real):.2f}")


def verdict(plus, minus, rng, draws=4000):
    noise = lambda e: e * (rng.standard_normal(draws) + 1j * rng.standard_normal(draws))
    ratio = lambda p, m: np.abs(p - m) / np.abs(p + m)
    if np.hypot(abs(plus[0]), abs(minus[0])) < 3 * np.hypot(plus[1], minus[1]):
        return "too weak", np.nan
    sample = ratio(plus[0] + noise(plus[1]), minus[0] + noise(minus[1]))
    share = {"whole": np.mean(sample < .5), "one side": np.mean((sample >= .5) & (sample <= 2)), "to and fro": np.mean(sample > 2)}
    kind = max(share, key=share.get)
    return kind if share[kind] >= .8 else "unclear", float(ratio(plus[0], minus[0]))


def trend(title, rows):
    groups = {}
    for r in rows:
        groups.setdefault((r["fuel"], r["diluent"], r["o2_percent"]), []).append((np.log(float(r["flow_at_end_ccs"])), np.log(float(r["frequency_hz"]))))
    parts = [np.array(g) for g in groups.values() if len(g) >= 3]
    count = sum(map(len, parts))
    if count < 8:
        print(f"{title}: {len(rows)} flames, {count} in usable groups, not enough")
        return
    rng = np.random.default_rng(0)
    low, high = np.nanpercentile([exponent([g[rng.integers(0, len(g), len(g))] for g in parts]) for _ in range(3000)], [2.5, 97.5])
    print(f"{title}: {len(rows)} flames, {count} in usable groups, exponent {exponent(parts):.2f} ({low:.2f} .. {high:.2f})")


def figure(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    plt.rcParams.update({"font.size": 11, "text.color": "#191919", "axes.labelcolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666"})
    examples = (("20006A5", "near+", "near-", 30, "Небольшое пламя, 4,9 см³/с"), ("19256A1", "far+", "far-", 60, "Крупное пламя, 13,5 см³/с"))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), facecolor="#ffffff")
    for axis, (name, plus, minus, offset, title) in zip(axes, examples):
        row = next(r for r in rows if r["id"] == name)
        t, d, _, inside, period, ignition = swing_window(row)
        end = ignition + float(row["burn_s"])
        shown = (t > max(end - 8 * period, ignition + 1.2)) & (t < end + .4)
        for label, colour, words in ((plus, "#257de0", f"Свободная сторона, +{offset} мм"), (minus, "#f47230", f"Сторона трубки, −{offset} мм")):
            signal = d[SIDES[label]] - np.median(d[SIDES[label]][t < ignition - .5])
            axis.plot(t[shown] - end, signal[shown], color=colour, lw=2, label=words)
        axis.set_title(title, loc="left", fontsize=12)
        axis.set_xlabel("Время относительно гашения, с")
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.set_ylim(0, 1.35 * axis.get_ylim()[1])
        axis.grid(color="#e7e7e7", lw=.8)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["left", "bottom"]].set_color("#e7e7e7")
        axis.legend(frameon=False, labelcolor="#666666", loc="upper left")
    axes[0].set_ylabel("Тепловое излучение, В")
    fig.tight_layout()
    fig.savefig(path, dpi=140)


if __name__ == "__main__":
    with Pool(int(sys.argv[1])) as pool:
        rows = pool.map(sensors, chosen())
        control(pool, sorted(p.name[:-9] for p in DATA.glob("*_data.csv")))
    rng = np.random.default_rng(0)
    whole = {}
    for near, (p, m) in {"30 mm": ("near+", "near-"), "60 mm": ("far+", "far-")}.items():
        kinds = {}
        for row, found, _ in rows:
            limit = max(found[p][3], found[m][3]) > SATURATION
            kind, ratio = ("saturated", np.nan) if limit else verdict(found[p], found[m], rng)
            kinds.setdefault(kind, []).append(row)
            if "-v" in sys.argv and not limit and kind != "too weak":
                turn = np.degrees(np.angle(found[p][0] / found[m][0]))
                print(f"  {row['id']} {row['fuel']} {row['diluent']} flow {row['flow_at_end_ccs']} {row['frequency_hz']} Hz x{row['swings_in_row']} | +: {abs(found[p][0]):.3f} of {found[p][2]:.2f} V  -: {abs(found[m][0]):.3f} of {found[m][2]:.2f} V | turn {turn:+.0f} deg | ratio {ratio:.2f} {kind}")
        whole.update({r["id"]: r for r in kinds.get("whole", [])})
        print(near, {k: len(v) for k, v in kinds.items()})
        for kind in ("whole", "one side"):
            trend(f"   {near} {kind}", kinds.get(kind, []))
        for low, high in ((0, 4), (4, 8), (8, 20)):
            pooled(f"   {near} pooled, flow {low}-{high}", [r for r in rows if low <= float(r[0]["flow_at_end_ccs"]) < high], p, m)
    trend("whole flame by either pair", list(whole.values()))
    trend("all other flames", [r for r, _, _ in rows if r["id"] not in whole])
    figure(chosen(), ROOT / "docs" / "research" / "iss_sides.png")
