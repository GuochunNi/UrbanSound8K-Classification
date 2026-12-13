"""Regenerate English PNG/SVG figures from experiment CSVs without training."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, MaxNLocator
import numpy as np
import pandas as pd
from audio_data import HERE, OUT

DEST = HERE / "figures"
INK, LIGHT, BLUE, TEAL, ORANGE = "#172f48", "#d9e2ec", "#45649d", "#00766b", "#be501b"
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False,
                     "axes.spines.bottom": False, "svg.fonttype": "path"})


def save(fig, name):
    DEST.mkdir(exist_ok=True)
    for ext in ["png", "svg"]:
        fig.savefig(DEST / f"{name}.{ext}", dpi=400, bbox_inches="tight", pad_inches=.2)
    plt.close(fig)


def grid(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=LIGHT, lw=.7)
    ax.tick_params(length=0, pad=6)


def curves():
    trials = json.loads((OUT / "selection.json").read_text())["trials"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6), sharey="col")
    fig.subplots_adjust(hspace=.45, wspace=.16, top=.84)
    fig.text(.075, .95, "Improved CNN training and validation", weight="bold", fontsize=17)
    fig.text(.075, .905, "UrbanSound8K   /   Folds 1–8 for training   /   Fold 9 for selection   /   Dashed lines mark saved epochs")
    for i, r in enumerate(trials):
        h = pd.read_csv(OUT / (r["variant"] + "_history.csv"))
        variant = ["A   Log-Mel CNN", "B   With SpecAugment and cosine schedule"][i]
        for j, field in enumerate(["accuracy", "loss"]):
            ax = axes[i, j]
            ax.plot(h.epoch, h["train_" + field], color=BLUE, label="Training", lw=2)
            ax.plot(h.epoch, h["val_" + field], color=ORANGE, label="Validation", lw=2)
            ax.axvline(r["epoch"], color=INK, ls="--", lw=1)
            ax.scatter([r["epoch"]], [r["val_" + field]], color=ORANGE, ec="white", s=65, zorder=5)
            ax.set_xlim(.5, len(h)+.5)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
            ax.set_xlabel("Epoch")
            grid(ax)
            if j == 0:
                ax.set_title(variant, fontsize=11, weight="bold", loc="left", pad=10)
                ax.set_ylabel("Accuracy")
                ax.set_ylim(.3, 1.02)
                ax.yaxis.set_major_formatter(PercentFormatter(1))
            else:
                ax.set_title(f"Best validation accuracy   {r['val_accuracy']:.2%} at epoch {r['epoch']}",
                             fontsize=11, loc="left", pad=10)
                ax.set_ylabel("Cross-entropy loss")
                ax.set_ylim(bottom=0)
    axes[0, 0].legend(loc="lower right", ncol=2, frameon=False)
    save(fig, "learning_curves")


def comparison():
    table = pd.read_csv(OUT / "model_comparison.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(11, 5.1))
    fig.subplots_adjust(top=.77, left=.08, right=.99, bottom=.13)
    fig.text(.03, .925, "Environmental sound classification on UrbanSound8K", fontsize=17, weight="bold")
    fig.text(.03, .85, "Test set   /   Fold 10   /   837 clips")
    x = np.arange(4)
    for i, color in enumerate([BLUE, TEAL, ORANGE]):
        y = table.iloc[2:, i]
        rects = ax.bar(x + (i-1)*.279, y, width=.258, color=color, label=table.columns[i])
        ax.bar_label(rects, labels=[f"{v:.2%}" for v in y], fontsize=9, weight="bold", padding=4)
    ax.set_xticks(x, ["Accuracy", "Macro precision", "Macro recall", "Macro F1"], fontsize=11)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_ylim(0, 1)
    grid(ax)
    ax.legend(ncol=3, frameon=False, loc="lower right", bbox_to_anchor=(1, 1.056))
    save(fig, "model_comparison")


def matrix(normalize):
    name = ("normalized_" if normalize else "") + "confusion_matrix"
    frame = pd.read_csv(OUT / f"{name}.csv", index_col=0)
    labels = [s.replace("_", " ").capitalize() for s in frame.index]
    fig, ax = plt.subplots(figsize=(9.3, 8.9))
    title = "Row-normalized confusion matrix" if normalize else "Confusion matrix"
    unit = "Percentage within each true class" if normalize else "Clip counts"
    ax.text(0, 1.09, "Improved CNN   /   " + title, transform=ax.transAxes, fontsize=15, weight="bold")
    ax.text(0, 1.04, "UrbanSound8K   /   Fold 10   /   837 clips   /   " + unit, transform=ax.transAxes)
    im = ax.imshow(frame, cmap="Blues", vmin=0, vmax=1 if normalize else frame.values.max())
    ax.set_xticks(range(10), labels, rotation=40, rotation_mode="anchor", ha="right")
    ax.set_yticks(range(10), labels)
    ax.set_xlabel("Predicted class", labelpad=10, weight="bold")
    ax.set_ylabel("True class", labelpad=10, weight="bold")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_ticks(np.arange(.5, 9), minor=True)
    ax.grid(which="minor", color="white", lw=1.5)
    ax.tick_params(which="both", length=0, pad=7)
    for (i, j), value in np.ndenumerate(frame.values):
        txt = f"{value:.1%}" if normalize and value else str(int(value))
        ax.text(j, i, txt, ha="center", va="center", fontsize=9 if normalize else 11,
                color="white" if im.norm(value) > .58 else (INK if value else "#64758a"),
                weight="bold" if i == j else "normal")
    save(fig, name)


if __name__ == "__main__":
    curves()
    comparison()
    matrix(False)
    matrix(True)
