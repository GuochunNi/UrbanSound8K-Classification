"""Publication figures for UrbanSound8K. All input scores are fractions."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

DEST = Path(__file__).resolve().parent / "figures"
INK, MUTED, BLUE, TEAL = "#142B43", "#425970", "#375B99", "#047C71"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "font.size": 10,
                     "svg.fonttype": "path", "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    DEST.mkdir(exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(DEST / f"{name}.{ext}", dpi=400, facecolor="white", bbox_inches="tight", pad_inches=.16)
    plt.close(fig)


def confusion(data, normalized):
    names = [s.replace("_", " ").capitalize() for s in data.index]
    fig, ax = plt.subplots(figsize=(9.2, 8.7))
    title = "Row-normalized confusion matrix" if normalized else "Confusion matrix"
    ax.text(0, 1.093, f"MFCC + SVM  |  {title}", transform=ax.transAxes,
            fontsize=16, weight="bold")
    unit = "Percent of each true class" if normalized else "Number of clips"
    ax.text(0, 1.034, f"UrbanSound8K   /   Fold 10   /   837 clips   /   {unit}",
            transform=ax.transAxes, color=MUTED, fontsize=10.5)
    arr = data.to_numpy()
    im = ax.imshow(arr, cmap="Blues", vmin=0, vmax=1 if normalized else arr.max())
    ticks = np.arange(len(names))
    ax.set_xticks(ticks, names, rotation=40, ha="right", rotation_mode="anchor")
    ax.set_yticks(ticks, names)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_ticks(np.arange(-.5, len(names), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="both", length=0, pad=7)
    ax.spines[:].set_visible(False)
    ax.set_xlabel("Predicted class", weight="bold", labelpad=10)
    ax.set_ylabel("True class", weight="bold", labelpad=11)
    for (i, j), value in np.ndenumerate(arr):
        text = f"{value:.1%}" if normalized and value else str(int(value))
        ax.text(j, i, text, ha="center", va="center", fontsize=9 if normalized else 11,
                color="white" if im.norm(value) > .57 else (INK if value else "#738497"),
                weight="bold" if i == j else "normal")
    save(fig, "normalized_confusion_matrix" if normalized else "confusion_matrix")


def bars(scores):
    fig, ax = plt.subplots(figsize=(9.4, 4.7))
    fig.subplots_adjust(top=.75, bottom=.13, left=.09, right=.98)
    fig.text(.035, .923, "CNN and MFCC + SVM on the same test clips", weight="bold", fontsize=16)
    fig.text(.035, .848, "UrbanSound8K   /   Fold 10   /   837 clips", color=MUTED, fontsize=11)
    x = np.arange(4)
    for offset, (name, row), color in zip([-.175, .175], scores.iterrows(), [BLUE, TEAL]):
        b = ax.bar(x + offset, row.values, .32, color=color, label=name)
        ax.bar_label(b, labels=[f"{v:.2%}" for v in row], padding=4, fontsize=10, weight="bold")
    ax.set_xticks(x, ["Accuracy", "Macro precision", "Macro recall", "Macro F1"], fontsize=11)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="y", color="#D9E2EC", lw=.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=7)
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.legend(frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1, 1.055), fontsize=11)
    save(fig, "test_comparison")


def comparison_table(table):
    fig, ax = plt.subplots(figsize=(8.6, 4.35))
    ax.axis("off")
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.text(.01, .93, "UrbanSound8K  |  Model comparison", fontsize=16, weight="bold")
    ax.text(.01, .845, "Folds 1–8 for training, fold 9 for selection and fold 10 for testing.",
            color=MUTED, fontsize=10.5)
    cols = [.01, .50, .745, .985]
    for j, title in enumerate(["Metric", "CNN", "MFCC + SVM", "Δ (pp)"]):
        ax.text(cols[j], .72, title, weight="bold", ha="right" if j else "left", fontsize=11)
    ax.axhline(.685, lw=1.3, color=INK)
    for i, (name, r) in enumerate(table.iterrows()):
        y = .605 - .095 * i
        ax.text(cols[0], y, name, fontsize=11)
        for j in (1, 2):
            ax.text(cols[j], y, f"{r.iloc[j-1]:.2%}", ha="right", fontsize=11)
        ax.text(cols[3], y, f"{r.iloc[2]:+.2f}", ha="right", fontsize=11, weight="bold")
        ax.axhline(y - .032, color=INK if i == 5 else "#D3DEE7", lw=1 if i in [1, 5] else .55)
    ax.text(.01, .012, "Δ = MFCC + SVM minus CNN in percentage points. Both models were evaluated with fixed weights.",
            color=MUTED, fontsize=9.1)
    save(fig, "model_comparison")
