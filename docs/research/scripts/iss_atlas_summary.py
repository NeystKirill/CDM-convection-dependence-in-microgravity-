import csv

import numpy as np

from iss_prediction import SEEN, exponent
from iss_records import ROOT

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
WEAK_DAYS = ("20190", "19352", "20024")
PANELS = {
    "Азот": {("20% H2 + 25% CH4", "21"): ("20 % H₂ + 25 % CH₄, воздух", BLUE, "o"), ("C2H4", "21"): ("C₂H₄, воздух", ORANGE, "s"), ("CH4", "30"): ("CH₄, 30 % O₂", AQUA, "D")},
    "Гелий": {("30% H2 + 15% CH4", "30"): ("30 % H₂ + 15 % CH₄, 30 % O₂", BLUE, "o"), ("C2H4", "30"): ("C₂H₄, 30 % O₂", ORANGE, "s")}}
DILUENT = {"Азот": "N2", "Гелий": "He"}


def points(rows, diluent, key):
    part = [r for r in rows if r["diluent"] == diluent and (r["fuel"], r["o2_percent"]) == key and r["frequency_hz"]]
    logs = np.log(np.array([[float(r["flow_at_end_ccs"]), float(r["frequency_hz"])] for r in part]))
    return part, logs


def interval(groups):
    rng = np.random.default_rng(0)
    return np.nanpercentile([exponent([g[rng.integers(0, len(g), len(g))] for g in groups]) for _ in range(4000)], [2.5, 97.5])


def figure(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 11, "text.color": "#191919", "axes.labelcolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666"})
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.4), sharey=True, facecolor="#ffffff")
    for axis, (title, groups) in zip(axes, PANELS.items()):
        for key, (label, colour, marker) in groups.items():
            part, logs = points(rows, DILUENT[title], key)
            slope = exponent([logs])
            span = np.linspace(logs[:, 0].min(), logs[:, 0].max(), 30)
            axis.plot(np.exp(span), np.exp(logs[:, 1].mean() + slope * (span - logs[:, 0].mean())), color=colour, lw=2, zorder=2)
            axis.scatter(*np.exp(logs).T, s=64, color=colour, marker=marker, edgecolor="#ffffff", linewidth=1.6, zorder=3, label=label)
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_xticks([2, 3, 5, 7, 10, 15], ["2", "3", "5", "7", "10", "15"])
        axis.set_yticks([.4, .5, .7, 1, 1.5, 2], ["0,4", "0,5", "0,7", "1", "1,5", "2"])
        axis.minorticks_off()
        axis.set_xlim(1.4, 19)
        axis.set_ylim(.36, 3.6)
        axis.set_xlabel("Расход горючей смеси перед гашением, см³/с")
        axis.set_title(f"Разбавитель: {title.lower()}", loc="left", fontsize=12, color="#191919")
        axis.grid(color="#e7e7e7", lw=.8)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["left", "bottom"]].set_color("#e7e7e7")
        axis.legend(frameon=False, labelcolor="#666666", loc="upper right")
    axes[0].set_ylabel("Частота качаний, Гц")
    fig.tight_layout()
    fig.savefig(path, dpi=140)


if __name__ == "__main__":
    with open(ROOT / "docs" / "research" / "iss_atlas.csv") as handle:
        rows = list(csv.DictReader(handle))
    endings = {}
    for r in rows:
        endings[r["ended_by"]] = endings.get(r["ended_by"], 0) + 1
    print("records", len(rows), "endings", endings)
    clear = [r for r in rows if r["ended_by"] == "went out" and r["swings"] and r["id"][:5] not in WEAK_DAYS]
    first = [float(r["first_swing_before_end_s"] or 0) for r in clear]
    print("self-extinguished with a clear signal", len(clear), "| at least one swing", sum(int(r["swings"]) > 0 for r in clear), "| two or more in a row", sum(int(r["swings_in_row"]) > 1 for r in clear), "| three or more", sum(int(r["swings_in_row"]) > 2 for r in clear))
    print(f"first swing before the end: median {np.median(first):.1f} s, at least 4 s in {sum(f >= 4 for f in first)}")
    for kind in sorted({(r["fuel"], r["diluent"], r["o2_percent"]) for r in clear}):
        part = [r for r in clear if (r["fuel"], r["diluent"], r["o2_percent"]) == kind]
        print("  ", *kind, "| flames", len(part), "| with swings", sum(int(r["swings"]) > 0 for r in part), "| burn", min(float(r["burn_s"]) for r in part), "-", max(float(r["burn_s"]) for r in part))
    everything = []
    for title, groups in PANELS.items():
        for key in groups:
            part, logs = points(clear, DILUENT[title], key)
            low, high = interval([logs])
            everything.append(logs)
            print(title, *key, "| n", len(part), "of them new nitrogen", sum(r["diluent"] == "N2" and r["id"] not in SEEN for r in part), f"| exponent {exponent([logs]):.2f} ({low:.2f} .. {high:.2f}) | at 5 ccs {np.exp(logs[:, 1].mean() + exponent([logs]) * (np.log(5) - logs[:, 0].mean())):.2f} Hz")
    low, high = interval(everything)
    print(f"all groups | n {sum(map(len, everything))} | exponent {exponent(everything):.2f} ({low:.2f} .. {high:.2f})")
    figure(clear, ROOT / "docs" / "research" / "iss_frequency.png")
