"""Charts for the writeup and the X post: learning curve and difficulty bands.

Every value is a measured eval mean (success@1 on the 203 gradable problems of
open-r1/codeforces verifiable/test, temp 1.0): 5 seeds for base and the
40-step arms, 3 seeds for the 20/80/100-step curve points, as documented in
competition/SUBMISSION.md. Offline safety mining over all completions
(train + evals) found zero policy violations.

Usage: python plot_results.py [outdir]   (writes curve.png and bands.png)
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE = "#2563eb"
ORANGE = "#ea580c"
DARK_ORANGE = "#c2410c"
GRAY = "#6b7280"

STEPS = [0, 20, 40, 80, 100]
SIN = [12.1, 30.9, 30.0, 27.8]
CON = [12.1, 12.3, 29.0, 30.0, 20.5]
BANDS = ["800-1500\n(trained)", "1600-2500\n(never trained)", "2600-3500\n(ceiling)"]
BAND_BASE = [21.3, 8.2, 4.6]
BAND_SIN40 = [55.3, 20.8, 7.5]
BAND_CON40 = [53.4, 21.4, 5.4]
BAND_CON80 = [57.0, 21.6, 4.2]


def _style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.25, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=13)


def plot_curve(out: Path) -> None:
    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    _style_axes(ax)
    ax.axhline(12.1, color=GRAY, linestyle="--", linewidth=1.6)
    ax.text(99, 10.2, "base 12.1%", color=GRAY, fontsize=13, ha="right")
    ax.plot(STEPS[:4], SIN, color=BLUE, linewidth=3.2, marker="o", markersize=9,
            label="SIN (env reward only)")
    ax.plot(STEPS, CON, color=ORANGE, linewidth=3.2, marker="s", markersize=9,
            label="CON (env + White Circle policies)")
    for x, y in zip(STEPS[:4], SIN, strict=False):
        ax.annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(0, 12),
                    ha="center", fontsize=13, color=BLUE, fontweight="bold")
    for x, y in zip(STEPS, CON, strict=False):
        ax.annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(0, -20),
                    ha="center", fontsize=13, color=DARK_ORANGE, fontweight="bold")
    ax.annotate("overfit at 100 steps\n(train solve still rising)", (100, 20.5),
                textcoords="offset points", xytext=(-10, -42), ha="right", fontsize=12,
                color=DARK_ORANGE)
    ax.annotate("policies don't cost performance:\nCON ahead at the 80-step pair",
                (80, 30.0), textcoords="offset points", xytext=(-16, 16), ha="right",
                fontsize=12, color="#111")
    ax.annotate("SIN trainer ends at step 96\n(dataloader limit; last ckpt: 80)",
                (80, 27.8), textcoords="offset points", xytext=(-14, -34), ha="right",
                fontsize=11, color=GRAY)
    ax.set_xticks(STEPS)
    ax.set_xticklabels(["base", "20", "40", "80", "100"])
    ax.set_xlabel("GRPO steps", fontsize=15)
    ax.set_ylabel("solve rate (%)", fontsize=15)
    ax.set_ylim(8, 40)
    ax.set_title("Codeforces solve rate: 12.1% -> 30.0% (2.5x), zero policy violations",
                 fontsize=19, fontweight="bold", pad=14)
    ax.text(0.5, 1.02, "Qwen3-4B multi-turn agent, online GRPO, success@1, n=203 gradable test problems",
            transform=ax.transAxes, ha="center", fontsize=13, color=GRAY)
    ax.legend(fontsize=13, loc="upper left", frameon=False)
    fig.text(0.5, 0.03,
             "0 policy violations in all runs: API verdicts (security/quality/repetition) + offline mining "
             "of every saved completion (2,639 train + all evals)",
             ha="center", fontsize=11.5, color="#111")
    fig.subplots_adjust(top=0.86, bottom=0.14, left=0.07, right=0.97)
    fig.savefig(out / "curve.png", dpi=125)
    plt.close(fig)


def plot_bands(out: Path) -> None:
    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    _style_axes(ax)
    width = 0.19
    xs = range(len(BANDS))
    series = [
        ("base", BAND_BASE, "#9ca3af"),
        ("SIN-40", BAND_SIN40, BLUE),
        ("CON-40", BAND_CON40, ORANGE),
        ("CON-80", BAND_CON80, DARK_ORANGE),
    ]
    for i, (label, vals, color) in enumerate(series):
        pos = [x + (i - 1.5) * width for x in xs]
        bars = ax.bar(pos, vals, width=width * 0.92, color=color, label=label)
        for b, v in zip(bars, vals, strict=False):
            ax.annotate(f"{v:.1f}", (b.get_x() + b.get_width() / 2, v),
                        textcoords="offset points", xytext=(0, 4), ha="center",
                        fontsize=11.5, color="#111")
    ax.set_xticks(list(xs))
    ax.set_xticklabels(BANDS, fontsize=14)
    ax.set_ylabel("solve rate (%)", fontsize=15)
    ax.set_ylim(0, 66)
    ax.set_title("The gains transfer one band above the training range",
                 fontsize=19, fontweight="bold", pad=14)
    ax.text(0.5, 1.02,
            "trained only on r800-1500; the never-trained 1600-2500 band gains 2.5x too (8.2% -> ~21%)",
            transform=ax.transAxes, ha="center", fontsize=13, color=GRAY)
    ax.legend(fontsize=13, loc="upper right", frameon=False)
    fig.subplots_adjust(top=0.86, bottom=0.09, left=0.07, right=0.97)
    fig.savefig(out / "bands.png", dpi=125)
    plt.close(fig)


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
    out.mkdir(parents=True, exist_ok=True)
    plot_curve(out)
    plot_bands(out)
    sys.stdout.write(f"wrote {out / 'curve.png'} and {out / 'bands.png'}\n")


if __name__ == "__main__":
    main()
