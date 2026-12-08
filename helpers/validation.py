"""Notebook 05: validation, ONNX export, drift and all figures."""
import copy
import os
import time
import warnings

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from .display import show_gif
from .style import GOLD_INK, GREEN, GREY, NAVY, RED, german, percent

FILLS = [["#E1F0E7", "#F4D3CE"], ["#FBEFD8", "#E1F0E7"]]       # confusion matrix: TP, FN / FP, TN
INKS = [[GREEN, RED], [GOLD_INK, GREEN]]
NOTES = [["Fehler gefunden", "Schlupf"], ["Pseudoausschuss", "Gutteil richtig"]]


# ---------------------------------------------------------------- model

class PrepareGrey(nn.Module):
    """Grey images (0 to 1) -> three channels, scaled like the ImageNet photos ResNet-18 was trained with."""
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        return (x.repeat(1, 3, 1, 1) - self.mean) / self.std


def to_tensor(images):
    """Grey value arrays (N x H x W, 0 to 255) -> tensor (N x 1 x H x W, 0 to 1)."""
    return torch.tensor(np.asarray(images), dtype=torch.float32).unsqueeze(1) / 255


def run_model(model, images, batch=64):
    """Apply a model to many images, batch by batch."""
    tensors = list(model.parameters())
    device = tensors[0].device
    model.eval()
    with torch.no_grad():
        return torch.cat([model(x.to(device)).cpu() for x in to_tensor(images).split(batch)]).numpy()


def to_layer(classifier):
    """Trained classifier (scaling + 512 weights) as one PyTorch layer."""
    scaler, regression = classifier[0], classifier[-1]
    weights = regression.coef_ / scaler.scale_
    bias = regression.intercept_ - (weights * scaler.mean_).sum(axis=1)
    layer = nn.Linear(weights.shape[1], 1)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor(weights, dtype=torch.float32))
        layer.bias.copy_(torch.tensor(bias, dtype=torch.float32))
    return layer


def export_onnx(model, path, size=128):
    """Save a model as ONNX file; uses the older exporter if the new one is not available."""
    model = copy.deepcopy(model).cpu().eval()
    example = torch.zeros(2, 1, size, size)
    names = dict(input_names=["image"], output_names=["score"])
    axes = {"image": {0: "batch"}, "score": {0: "batch"}}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            torch.onnx.export(model, (example,), path, dynamo=True, external_data=False, verbose=False,
                              dynamic_shapes=({0: torch.export.Dim("batch")},), **names)
        except Exception:
            try:
                torch.onnx.export(model, example, path, dynamo=False, dynamic_axes=axes, opset_version=17, **names)
            except TypeError:
                torch.onnx.export(model, example, path, dynamic_axes=axes, opset_version=17, **names)
    print(f"{path}: {german(os.path.getsize(path) / 1e6)} MB")


def milliseconds(function, runs=30):
    """Mean duration of one call in milliseconds."""
    for _ in range(5):
        function()
    start = time.perf_counter()
    for _ in range(runs):
        function()
    return (time.perf_counter() - start) / runs * 1000


# ---------------------------------------------------------------- small drawing helpers

def _grey(ax, image, title="", color=NAVY, **kwargs):
    ax.imshow(image, cmap="gray", **{"vmin": 0, "vmax": 255, **kwargs})
    ax.set_title(title, color=color)
    ax.axis("off")


def _comma(ax):
    """Tick labels with a decimal comma."""
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(lambda v, _: german(v) if abs(v) >= 1000 else f"{v:g}".replace(".", ","))


def _score_hist(ax, score, is_nok):
    """Scores of good parts and defects; shares, so that both groups have the same area."""
    bins = np.linspace(0, 1, 26)
    for group, name, color in ((~is_nok, "Gutteile", GREEN), (is_nok, "Fehlteile", RED)):
        ax.hist(score[group], bins=bins, weights=np.full(group.sum(), 100 / group.sum()), color=color, alpha=0.55, label=name)
    ax.set_yscale("log")
    ax.set(xlabel="Fehlerscore", ylabel="Anteil (%)", xlim=(0, 1), ylim=(0.15, 130))
    _comma(ax)


def _matrix(ax, numbers, size=24):
    """Confusion matrix: rows = part (NOK, OK), columns = model (NOK, OK)."""
    for (i, j), n in np.ndenumerate(np.array(numbers)):
        ax.add_patch(plt.Rectangle((j - 0.485, i - 0.48), 0.97, 0.96, color=FILLS[i][j]))
        ax.text(j, i - 0.12, german(n), ha="center", va="center", fontsize=size, fontweight="bold", color=INKS[i][j])
        ax.text(j, i + 0.27, NOTES[i][j], ha="center", va="center", fontsize=12, color="#333333")
    ax.set(xlim=(-0.5, 1.5), ylim=(1.5, -0.5))
    ax.set_xticks(range(2), ["Vorhersage NOK", "Vorhersage OK"])
    ax.set_yticks(range(2), ["Annotation NOK", "Annotation OK"])
    ax.xaxis.tick_top()
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelsize=12)


def _per_10000(score, is_nok, threshold):
    """TP, FN, FP, TN for 10,000 parts with 2 % defects."""
    recall, false_rate = np.mean(score[is_nok] >= threshold), np.mean(score[~is_nok] >= threshold)
    return 200 * recall, 200 * (1 - recall), 9800 * false_rate, 9800 * (1 - false_rate)


# ---------------------------------------------------------------- section 1 and 2: scores and confusion matrix

def show_scored(images, is_nok, score, count=6):
    """Good parts and defects, each from the lowest to the highest score."""
    fig, axes = plt.subplots(2, count, figsize=(1.95 * count, 4.8))
    for row, group, name in ((axes[0], ~is_nok, "OK"), (axes[1], is_nok, "NOK")):
        ranked = np.where(group)[0][np.argsort(score[group])]
        for ax, i in zip(row, ranked[np.linspace(0, len(ranked) - 1, count).astype(int)]):
            right = (score[i] >= 0.5) == is_nok[i]
            _grey(ax, images[i], f"Annotation {name}\nScore {german(score[i], 2)}", GREEN if right else RED)
    plt.tight_layout()
    plt.show()


def plot_confusion(tp, fn, fp, tn):
    """Confusion matrix of the weld inspection."""
    fig, ax = plt.subplots(figsize=(6.6, 3.7))
    _matrix(ax, [[tp, fn], [fp, tn]])
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------- section 3: threshold

def plot_threshold(score, is_nok, threshold):
    """Score histogram with threshold and the resulting confusion matrix for 10,000 parts."""
    tp, fn, fp, tn = _per_10000(score, is_nok, threshold)
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.5, 4), gridspec_kw={"width_ratios": [1.25, 1]})
    _score_hist(a, score, is_nok)
    a.axvline(threshold, ymax=0.86, color=NAVY, lw=3)
    a.legend(loc="upper center", ncols=2, frameon=True, framealpha=1, edgecolor="none")
    a.set_title(f"Schwellwert {german(threshold, 2)}", color=NAVY)
    _matrix(b, [[tp, fn], [fp, tn]], size=22)
    precision = tp / max(tp + fp, 1e-9)
    b.set_title(f"10.000 Teile:  Recall {percent(tp / 200)},  Precision {percent(precision)}", color=NAVY, pad=12)
    plt.tight_layout()
    plt.show()


def animate_curves(score, is_nok):
    """The threshold falls from 1 to 0; its point moves along the ROC curve and the precision-recall curve."""
    grid = np.linspace(0, 1, 401)
    tp, _, fp, _ = np.array([_per_10000(score, is_nok, t) for t in grid]).T
    recall, false_rate, precision = tp / 200, fp / 9800, tp / np.maximum(tp + fp, 1e-9)
    inside = tp > 0
    steps = np.r_[np.linspace(0.98, 0.1, 16), np.linspace(0.08, 0.02, 4)]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(11, 3.5))
    _score_hist(a, score, is_nok)
    a.set_yticks([])
    a.set_ylabel("")
    a.legend(loc="upper center", ncols=2, fontsize=9, handlelength=1, columnspacing=1, frameon=True, framealpha=1,
             edgecolor="none")
    line = a.axvline(1, ymax=0.86, color=NAVY, lw=3)
    b.plot(100 * false_rate, 100 * recall, color=NAVY, lw=2)
    b.plot([0, 100], [0, 100], ":", color=GREY)
    b.text(57, 46, "Raten", color="#6B7686")
    b.set(xlabel="Pseudoausschuss (% der Gutteile)", ylabel="Recall (%)", ylim=(0, 104), xlim=(-2, 102), title="ROC-Kurve")
    c.plot(100 * recall[inside], 100 * precision[inside], color=NAVY, lw=2)
    c.set(xlabel="Recall (%)", ylabel="Precision (%)", ylim=(0, 104), xlim=(-2, 102), title="Precision-Recall-Kurve")
    dots = [ax.plot([], [], "o", color=GOLD_INK, ms=12, mec="white", zorder=5)[0] for ax in (b, c)]
    for ax in (b, c):
        ax.grid(alpha=0.3)
        ax.title.set_color(NAVY)
    title = a.set_title(" ", color=NAVY)
    plt.tight_layout()

    def update(k):
        k = int(np.abs(grid - steps[min(k, len(steps) - 1)]).argmin())
        line.set_xdata([grid[k]] * 2)
        dots[0].set_data([100 * false_rate[k]], [100 * recall[k]])
        dots[1].set_data([100 * recall[k]], [100 * precision[k]])
        title.set_text(f"Schwellwert {german(grid[k], 2)}")

    show_gif(fig, update, frames=len(steps) + 2, interval=500, dpi=80)


# ---------------------------------------------------------------- section 4: costs

def plot_costs(thresholds, missed_cost, reject_cost):
    """Cost of missed defects, cost of false rejects and their sum."""
    total = np.array(missed_cost) + np.array(reject_cost)
    best = int(total.argmin())
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(thresholds, reject_cost, color=GOLD_INK, lw=2, ls="--", label="Pseudoausschuss")
    ax.plot(thresholds, missed_cost, color=RED, lw=2, ls="--", label="Schlupf")
    ax.plot(thresholds, total, color=NAVY, lw=3, label="Summe")
    ax.plot(thresholds[best], total[best], "o", color=NAVY, ms=12, mec="white")
    ax.annotate(f"Minimum bei {german(thresholds[best], 2)}:\n{german(total[best])} €", (thresholds[best], total[best]),
                (thresholds[best], total[best] + 0.38 * np.ptp([0, 5 * total.min()])), color=NAVY, fontweight="bold", ha="center",
                arrowprops=dict(arrowstyle="-", color=NAVY))
    ax.set(xlabel="Schwellwert", ylabel="Kosten je 10.000 Teile (€)", xlim=(0, 1), ylim=(0, 5 * total.min()))
    _comma(ax)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.52, 1))
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------- section 5: uncertainty

def plot_trials(misses, parts, true_rate):
    """How often a trial with few defects shows 0, 1, 2 ... missed defects."""
    counts = np.bincount(misses, minlength=8)[:8]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    bars = ax.bar(range(8), counts, color=[GOLD_INK if k == 0 else NAVY for k in range(8)], width=0.75)
    for bar, n in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, n + 4, n, ha="center", color="#333333")
    ax.set_xticks(range(8), [f"{k}\n({german(100 * k / parts)} %)" for k in range(8)])
    ax.set(xlabel="übersehene Fehlteile (gemessener Schlupf)", ylabel="Anzahl Tests", ylim=(0, counts.max() * 1.15))
    ax.set_title(f"{german(len(misses))} Tests mit je {parts} Fehlteilen, wahrer Schlupf {percent(true_rate, 0)}", color=NAVY)
    plt.tight_layout()
    plt.show()


def plot_upper_limit(rates, chance, limit):
    """Probability of a test without any missed defect over the assumed true rate."""
    fig, ax = plt.subplots(figsize=(9, 3.9))
    inside = rates <= limit
    ax.fill_between(100 * rates[inside], 100 * chance[inside], color=NAVY, alpha=0.12)
    ax.plot(100 * rates, 100 * chance, color=NAVY, lw=3)
    ax.axhline(5, color=RED, ls="--", lw=1.5)
    ax.text(12, 7, "5 %", color=RED, ha="right", fontweight="bold")
    ax.plot([100 * limit] * 2, [0, 40], color=GOLD_INK, lw=2.5)
    ax.text(100 * limit + 0.15, 37, f"Obergrenze {percent(limit)}", color=GOLD_INK, fontweight="bold")
    ax.text(40 * limit, 9, "Vertrauensbereich", color=NAVY, ha="center", fontweight="bold")
    ax.set(xlim=(0, 12), ylim=(0, 102), xlabel="angenommener wahrer Schlupf (%)", ylabel="Wahrscheinlichkeit\nfür 0 von 50 (%)")
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------- section 6: deployment

def plot_latency(times):
    """Duration per image: {name: milliseconds}."""
    fig, ax = plt.subplots(figsize=(8, 2.4))
    bars = ax.barh(list(times), list(times.values()), color=[GREY, NAVY], height=0.6)
    for bar, value in zip(bars, times.values()):
        ax.text(value, bar.get_y() + bar.get_height() / 2, f"  {german(value, 1)} ms", va="center", fontweight="bold", color=NAVY)
    ax.set(xlim=(0, max(times.values()) * 1.25), xlabel="Millisekunden je Bild (CPU)")
    ax.invert_yaxis()
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------- section 7: drift

def aged_images(images, level):
    """Same parts with a weaker lamp and dirty optics; level 0 = new, 1 = heavily aged."""
    if level <= 0:
        return images
    sigma = 2.4 * level
    blurred = np.stack([cv2.GaussianBlur(image.astype(np.float32), (0, 0), sigma) for image in images])
    return np.clip(blurred * (1 - 0.55 * level) + 10 * level, 0, 255).astype(np.uint8)


def line_images(images, day, count=40):
    """Images of one day at the line: 40 random parts; the station ages from day 11 on."""
    chosen = np.random.default_rng(100 + day).choice(len(images), count, replace=False)
    return aged_images(images[chosen], (day - 10) / 20), chosen


def animate_drift(images, contrast, lower, upper, accuracy):
    """Photo of the day, control chart of the contrast and (for illustration only) the share of correct predictions."""
    days = np.arange(1, len(contrast) + 1)
    values = np.array(contrast)
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(11, 3.7), gridspec_kw={"width_ratios": [0.75, 1.4, 1.15]})
    picture = a.imshow(images[0], cmap="gray", vmin=0, vmax=255)
    a.axis("off")
    title = a.set_title(" ", color=NAVY)
    _limits(b, lower, upper, values, days)
    line, = b.plot([], [], "-", color=NAVY, lw=1.5)
    inside, = b.plot([], [], "o", color=NAVY, ms=6)
    outside, = b.plot([], [], "o", color=RED, ms=7)
    curve, = c.plot([], [], "o-", color=GREY, ms=5)
    c.set(xlim=(0, days[-1] + 1), ylim=(40, 102), xlabel="Tag", ylabel="Trefferquote (%)", title="Vorhersagen des Modells")
    c.title.set_color(NAVY)
    c.grid(alpha=0.3)
    plt.tight_layout()

    def update(k):
        k = min(k, len(days) - 1)
        level = (days[k] - 10) / 20
        picture.set_data(aged_images(images[:1], level)[0])
        bad = (values < lower) | (values > upper)
        until = days <= days[k]
        line.set_data(days[until], values[until])
        inside.set_data(days[until & ~bad], values[until & ~bad])
        outside.set_data(days[until & bad], values[until & bad])
        curve.set_data(days[until], 100 * np.array(accuracy)[until])
        title.set_text(f"Tag {days[k]}")

    show_gif(fig, update, frames=len(days) + 2, interval=400, dpi=80)


def _limits(ax, lower, upper, values, days):
    """Frame of a control chart: limits, axes and labels."""
    for value, name in ((upper, "OEG"), (lower, "UEG")):
        ax.axhline(value, color=RED, ls="--", lw=1.5)
        ax.text(days[-1] + 1.2, value, name, color=RED, va="center", fontweight="bold")
    ax.axhline((lower + upper) / 2, color=GREY, lw=1)
    low, high = min(values.min(), lower), max(values.max(), upper)
    ax.set(xlim=(0, days[-1] + 1), ylim=(low - 2, high + 2), xlabel="Tag", ylabel="Bildkontrast", title="Regelkarte")
    ax.title.set_color(NAVY)
