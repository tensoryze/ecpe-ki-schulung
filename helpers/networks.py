"""Notebook 02: example data, training log and all figures for neural networks."""
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import ListedColormap
from torch import nn

from .data import CLASS_NAMES
from .display import show_gif
from .style import CLASS_COLORS, GOLD_INK, GREEN, GREY, NAVY, RED, TZ, TZ_DIV, german, percent

MARKERS = ["o", "s"]                                       # OK, NOK
REGIONS = ListedColormap(["#E1F0E7", "#F8E1DE"])           # decision areas OK, NOK
DARK = "#0A1A36"
LIMIT = 2.5                                                # axis range of the welding parts


# ---------------------------------------------------------------- example data

def welding_parts():
    """80 parts with two standardized process values; target 0 = OK, 1 = NOK."""
    rng = np.random.default_rng(3)
    points = np.r_[rng.normal([-0.8, -0.6], 0.45, (40, 2)), rng.normal([0.9, 0.7], 0.45, (40, 2))]
    target = np.repeat([0, 1], 40)
    order = np.random.default_rng(2).permutation(80)
    return points[order], target[order]


def process_window():
    """240 parts: OK inside the process window, NOK around it."""
    rng = np.random.default_rng(1)
    points = rng.uniform(-LIMIT, LIMIT, (340, 2))
    radius = np.hypot(points[:, 0] / 1.15, points[:, 1])
    keep = np.abs(radius - 1.3) > 0.16                     # small gap between both classes
    return points[keep][:240], (radius[keep][:240] > 1.3).astype(int)


def sensor_data():
    """40 measurements of a sensor: straight line with slope 0.8 and offset 2 plus noise."""
    generator = torch.Generator().manual_seed(0)
    x = torch.linspace(-5, 5, 40)
    return x, 0.8 * x + 2 + 0.8 * torch.randn(40, generator=generator)


def shift_right(images, pixels):
    """Move all images to the right; the free border repeats the first column."""
    if pixels == 0:
        return images
    return np.concatenate([np.repeat(images[:, :, :1], pixels, axis=2), images[:, :, :-pixels]], axis=2)


# ---------------------------------------------------------------- small drawing helpers

def _comma(*axes):
    """Tick labels with a decimal comma."""
    for ax in axes:
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−"))


def _num(x, digits=2):
    """German number with a true minus sign."""
    return german(x, digits).replace("-", "−")


def _parts(ax, points, target, size=30):
    for c in range(2):
        ax.scatter(*points[target == c].T, s=size, color=CLASS_COLORS[c], marker=MARKERS[c], edgecolor="white", linewidth=0.5,
                   label=CLASS_NAMES[c], zorder=3)


def _process_axes(ax):
    ax.set(xlim=(-LIMIT, LIMIT), ylim=(-LIMIT, LIMIT), xlabel="Schweißstrom (standardisiert)", ylabel="Schweißzeit (standardisiert)",
           xticks=range(-2, 3), yticks=range(-2, 3))
    _comma(ax)


def _grid(n=160):
    v = np.linspace(-LIMIT, LIMIT, n)
    a, b = np.meshgrid(v, v)
    return a, b, np.c_[a.ravel(), b.ravel()]


def _line(ax, w, b):
    """Decision areas and border of one neuron."""
    a, c, grid = _grid()
    z = (grid @ w + b).reshape(a.shape)
    ax.imshow(z > 0, extent=(-LIMIT, LIMIT) * 2, origin="lower", cmap=REGIONS, vmin=0, vmax=1, aspect="auto", zorder=0)
    if z.min() < 0 < z.max():
        ax.contour(a, c, z, [0], colors=[NAVY], linewidths=3, zorder=2)


# ---------------------------------------------------------------- sections 1 and 2: neuron, perceptron

def plot_line(points, target, w, b):
    """Parts, border of one neuron and number of correct verdicts."""
    w = np.asarray(w, float)
    fig, ax = plt.subplots(figsize=(6.6, 4.9))
    _line(ax, w, b)
    _parts(ax, points, target)
    _process_axes(ax)
    hits = int(np.sum((points @ w + b > 0) == target))
    ax.set_title(f"{hits} von {len(target)} Teilen richtig ({percent(hits / len(target), 0)})", color=NAVY)
    ax.legend(title="Label", loc="center left", bbox_to_anchor=(1.01, 0.5))
    plt.tight_layout()
    plt.show()


def animate_perceptron(points, target, history):
    """Every correction of the learning rule; the ring marks the part that caused it."""
    fig, ax = plt.subplots(figsize=(6.8, 4.9))

    def update(frame):
        k = min(frame, len(history) - 1)
        w, b, part = history[k]
        ax.clear()
        _line(ax, w, b)
        _parts(ax, points, target)
        if part is not None and frame < len(history):
            ax.plot(*points[part], "o", ms=19, mfc="none", mec=DARK, mew=2.5, zorder=4)
        _process_axes(ax)
        ax.legend(title="Label", loc="center left", bbox_to_anchor=(1.01, 0.5))
        ax.set_title(f"Korrektur {k}: {percent(np.mean((points @ w + b > 0) == target), 0)} richtig", color=NAVY)

    update(0)
    plt.tight_layout()
    show_gif(fig, update, frames=len(history) + 4, interval=600, dpi=90)


# ---------------------------------------------------------------- section 3: activation functions

def animate_window(neurons=8, activation="relu", steps=500):
    """A small network with one hidden layer learns the process window."""
    points, target = process_window()
    x, t = torch.tensor(points, dtype=torch.float32), torch.tensor(target, dtype=torch.float32)
    a, b, grid = _grid(90)
    grid = torch.tensor(grid, dtype=torch.float32)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(3)
        net = nn.Sequential(nn.Linear(2, neurons), nn.ReLU() if activation == "relu" else nn.Identity(), nn.Linear(neurons, 1))
        optimizer = torch.optim.Adam(net.parameters(), lr=0.03)
        marks = sorted(set(np.round(np.linspace(0, 1, 18) ** 1.6 * steps).astype(int)))
        frames = []
        for step in range(steps + 1):
            z = net(x).squeeze(1)
            if step in marks:
                with torch.no_grad():
                    p = torch.sigmoid(net(grid)).reshape(a.shape).numpy()
                frames.append((step, p, ((z > 0).float() == t).float().mean().item()))
            optimizer.zero_grad()
            nn.functional.binary_cross_entropy_with_logits(z, t).backward()
            optimizer.step()
    fig, ax = plt.subplots(figsize=(6.8, 4.9))
    name = "ReLU" if activation == "relu" else "keine Aktivierung"

    def update(frame):
        step, p, acc = frames[min(frame, len(frames) - 1)]
        ax.clear()
        ax.imshow(p > 0.5, extent=(-LIMIT, LIMIT) * 2, origin="lower", cmap=REGIONS, vmin=0, vmax=1, aspect="auto")
        if p.min() < 0.5 < p.max():
            ax.contour(a, b, p, [0.5], colors=[NAVY], linewidths=3, zorder=2)
        _parts(ax, points, target, 20)
        _process_axes(ax)
        ax.legend(title="Label", loc="center left", bbox_to_anchor=(1.01, 0.5))
        ax.set_title(f"{neurons} {'Neuron' if neurons == 1 else 'Neuronen'}, {name}, Schritt {step}: {percent(acc, 0)} richtig", color=NAVY)

    update(0)
    plt.tight_layout()
    show_gif(fig, update, frames=len(frames) + 4, interval=350, dpi=90)


# ---------------------------------------------------------------- section 4: gradient descent on loss = (2w - 6)^2

def _loss(w):
    return (2 * w - 6) ** 2


def _descent(learning_rate, steps, start=1.0):
    w = [start]
    for _ in range(steps):
        w.append(w[-1] - learning_rate * (8 * w[-1] - 24))
    return np.array(w)


def _valley(ax, title):
    w = np.linspace(-0.2, 6.2, 300)
    ax.plot(w, _loss(w), color=NAVY, lw=2.5)
    ax.set(xlim=(-0.2, 6.2), ylim=(-1.5, 32), xlabel="Gewicht w", xticks=range(7))
    ax.grid(alpha=0.25)
    ax.set_title(title, color=NAVY)


def plot_descent(learning_rate, steps=20):
    """Path through the valley and loss per step for one learning rate."""
    path = _descent(learning_rate, steps)
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.8))
    _valley(left, f"Lernrate {german(learning_rate, 3)}")
    inside = np.abs(path - 3) < 3.2
    stop = len(path) if inside.all() else int(np.argmin(inside))
    left.plot(path[:stop], _loss(path[:stop]), "o-", color=GOLD_INK, lw=1.2, ms=7, mec="white")
    left.plot(path[0], _loss(path[0]), "o", color=DARK, ms=11, mec="white")
    left.set_ylabel("Verlust")
    right.plot(_loss(path), "o-", color=NAVY, ms=5)
    right.set(xlabel="Schritt", ylabel="Verlust", xticks=range(0, steps + 1, 5), ylim=(-0.04 * max(17, _loss(path).max()), None))
    _comma(left, right)
    right.set_title(f"Verlust nach {steps} Schritten: {german(_loss(path[-1]), 2 if _loss(path[-1]) < 100 else 0)}", color=NAVY)
    right.grid(alpha=0.25)
    plt.tight_layout()
    plt.show()


def animate_learning_rates(rates, steps=16):
    """Gradient descent with several learning rates side by side."""
    paths = [_descent(rate, steps) for rate in rates]
    fig, axes = plt.subplots(1, len(rates), figsize=(10.6, 3.7), sharey=True)
    balls, trails = [], []
    for ax, rate in zip(axes, rates):
        _valley(ax, f"Lernrate {german(rate, 2)}")
        trails.append(ax.plot([], [], "-", color=GOLD_INK, lw=1.5)[0])
        balls.append(ax.plot([], [], "o", color=DARK, ms=13, mec="white", mew=1.5, zorder=4)[0])
    axes[0].set_ylabel("Verlust")
    title = fig.suptitle("Schritt 00", color=NAVY, fontweight="bold")
    plt.tight_layout()

    def update(frame):
        k = min(frame, steps)
        for path, ball, trail in zip(paths, balls, trails):
            visible = path[:k + 1]
            trail.set_data(visible, _loss(visible))
            ball.set_data([visible[-1]], [_loss(visible[-1])])
        title.set_text(f"Schritt {k}")

    show_gif(fig, update, frames=steps + 5, interval=450, dpi=90)


def _landscape(a, b):
    """Loss with two weights and two valleys."""
    return (0.05 * (a ** 2 + 1.4 * b ** 2) + 1.6 - 1.35 * np.exp(-((a - 2) ** 2 + (b - 0.8) ** 2) / 2.2)
            - 0.95 * np.exp(-((a + 1.9) ** 2 + (b + 1) ** 2) / 1.8))


def animate_landscape(learning_rate=0.9, steps=18):
    """Three starting points walk downhill on a loss surface with two valleys."""
    def slope(p):
        h = 1e-4
        return np.array([(_landscape(p[0] + h, p[1]) - _landscape(p[0] - h, p[1])) / (2 * h),
                         (_landscape(p[0], p[1] + h) - _landscape(p[0], p[1] - h)) / (2 * h)])

    starts = [(-3.5, 1.4), (0.6, 2.9), (3.6, -2.2)]
    colors = [GOLD_INK, DARK, "#EFE3B0"]
    walks = []
    for start in starts:
        walk = [np.array(start)]
        for _ in range(steps):
            walk.append(walk[-1] - learning_rate * slope(walk[-1]))
        walks.append(np.array(walk))
    a, b = np.meshgrid(np.linspace(-4.2, 4.2, 70), np.linspace(-3.4, 3.4, 60))
    fig = plt.figure(figsize=(10.4, 4.3))
    left = fig.add_axes([-0.01, 0.03, 0.51, 0.97], projection="3d", computed_zorder=False)
    right = fig.add_axes([0.57, 0.16, 0.41, 0.74])
    left.plot_surface(a, b, _landscape(a, b), cmap=TZ.reversed(), alpha=0.85, linewidth=0, antialiased=True, rcount=60, ccount=60, zorder=1)
    left.set(xlabel="Gewicht 1", ylabel="Gewicht 2", xticks=range(-4, 5, 2), yticks=range(-2, 3, 2), zticks=[])
    left.view_init(52, -62)
    left.set_box_aspect((8.4, 6.8, 4), zoom=0.98)
    right.contourf(a, b, _landscape(a, b), 12, cmap=TZ.reversed(), alpha=0.85)
    right.set(xlabel="Gewicht 1", ylabel="Gewicht 2")
    _comma(left, right)
    title = right.set_title("", color=NAVY)
    lines3, lines2, ends = [], [], []
    for walk, color in zip(walks, colors):
        lines3.append(left.plot([], [], [], "o-", color=color, ms=7, lw=2, zorder=5)[0])
        lines2.append(right.plot([], [], "-", color=color, lw=2.5)[0])
        ends.append(right.plot([], [], "o", color=color, ms=16, mec="white", mew=1.5)[0])

    def update(frame):
        k = min(frame, steps)
        for walk, l3, l2, end in zip(walks, lines3, lines2, ends):
            w = walk[:k + 1]
            l3.set_data_3d(w[:, 0], w[:, 1], _landscape(w[:, 0], w[:, 1]) + 0.04)
            l2.set_data(w[:, 0], w[:, 1])
            end.set_data([w[-1, 0]], [w[-1, 1]])
        title.set_text(f"Schritt {k}")

    show_gif(fig, update, frames=steps + 4, interval=350, dpi=90, colors=200)


# ---------------------------------------------------------------- section 6: straight line

def animate_fit(x, y, history):
    """Straight line during training; history holds (slope, offset, loss) of every step."""
    history = np.array(history)
    marks = sorted(set(np.round(np.linspace(0, 1, 20) ** 1.8 * (len(history) - 1)).astype(int)))
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.8))
    left.scatter(x, y, color=GREY, s=26)
    left.set(xlabel="Messgröße x", ylabel="Sensorwert y")
    line, = left.plot([], [], color=NAVY, lw=3)
    title = left.set_title("Schritt", color=NAVY)
    right.plot(history[:, 2], color=GREY, alpha=0.4, lw=2)
    curve, = right.plot([], [], color=NAVY, lw=2.5)
    point, = right.plot([], [], "o", color=GOLD_INK, ms=10)
    right.set(xlabel="Schritt", ylabel="Verlust", ylim=(0, None))
    title_right = right.set_title("Verlust", color=NAVY)
    _comma(left, right)
    plt.tight_layout()
    ends = np.array([float(x.min()), float(x.max())])

    def update(frame):
        k = marks[min(frame, len(marks) - 1)]
        slope, offset, loss = history[k]
        line.set_data(ends, slope * ends + offset)
        curve.set_data(np.arange(k + 1), history[:k + 1, 2])
        point.set_data([k], [loss])
        title.set_text(f"Schritt {k + 1}: y = {german(slope, 2)} · x + {german(offset, 2)}")
        title_right.set_text(f"Verlust {german(loss, 2)}")

    show_gif(fig, update, frames=len(marks) + 4, interval=350, dpi=90)


# ---------------------------------------------------------------- section 7: multilayer network

class TrainingLog:
    """Collects loss, accuracy and the weights of the first layer during training."""

    def __init__(self, model):
        self.layer = next(module for module in model.modules() if isinstance(module, nn.Linear))
        self.losses, self.train, self.val, self.snapshots = [], [], [], []
        self._snapshot()

    def _snapshot(self):
        self.snapshots.append((len(self.losses), self.layer.weight[:16].detach().cpu().numpy().copy()))

    def batch(self, loss):
        """Store the loss of one batch."""
        self.losses.append(loss.item())
        if len(self.losses) % 16 == 0:
            self._snapshot()

    def epoch(self, train, val):
        """Store the accuracy after one epoch."""
        self.train.append(train)
        self.val.append(val)
        if len(self.train) in (1, 2, 5, 10, 15, 20):
            print(f"Epoche {len(self.train):2}:  Verlust {german(np.mean(self.losses[-16:]), 2)}   "
                  f"Training {percent(train):>7}   Validierung {percent(val):>7}")


def show_probabilities(image, probabilities, title=""):
    """One image and the two probabilities."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.4, 2.7), gridspec_kw={"width_ratios": [1, 2.2]})
    left.imshow(image, cmap="gray", vmin=0, vmax=255)
    left.axis("off")
    bars = right.barh(CLASS_NAMES, 100 * np.asarray(probabilities), color=CLASS_COLORS, height=0.6)
    right.bar_label(bars, [percent(p, 0) for p in probabilities], padding=5, fontweight="bold")
    right.invert_yaxis()
    right.set(xlim=(0, 112), xticks=range(0, 101, 25), xlabel="Wahrscheinlichkeit (%)")
    right.set_title(title, color=NAVY)
    plt.tight_layout()
    plt.show()


def plot_learning_curve(log):
    """Loss and accuracy per epoch."""
    epochs = np.arange(1, len(log.train) + 1)
    size = len(log.losses) // len(epochs)
    loss = np.array(log.losses[-size * len(epochs):]).reshape(len(epochs), size).mean(axis=1)
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.4, 3.8))
    left.plot(epochs, loss, "o-", color=NAVY, ms=4)
    left.set(xlabel="Epoche", ylabel="mittlerer Verlust", ylim=(0, None), xticks=range(0, len(epochs) + 1, 5))
    left.set_title("Verlust im Training", color=NAVY)
    _comma(left)
    right.plot(epochs, 100 * np.array(log.train), "o-", color=GREY, ms=4, label="Training")
    right.plot(epochs, 100 * np.array(log.val), "o-", color=GOLD_INK, ms=4, label="Validierung")
    right.set(xlabel="Epoche", ylabel="Trefferquote (%)", ylim=(65, 101.5), xticks=range(0, len(epochs) + 1, 5))
    right.set_title("Trefferquote", color=NAVY)
    right.legend(loc="lower right")
    for ax in (left, right):
        ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.show()


def quick_training(inputs, targets, val_inputs, val_targets, batch_size=32, epochs=20):
    """Train the network of this notebook from scratch; validation accuracy after every epoch."""
    torch.manual_seed(42)
    model = nn.Sequential(nn.Flatten(), nn.Linear(1024, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 2)).to(inputs.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    curve = []
    for _ in range(epochs):
        for part in torch.randperm(len(inputs)).split(batch_size):
            loss = nn.functional.cross_entropy(model(inputs[part]), targets[part])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            curve.append((model(val_inputs).argmax(dim=1) == val_targets).float().mean().item())
    return curve


def plot_curves(curves):
    """Validation accuracy of several trainings."""
    fig, ax = plt.subplots(figsize=(9.6, 3.9))
    for (name, curve), color in zip(curves.items(), [NAVY, GOLD_INK, GREY]):
        ax.plot(np.arange(1, len(curve) + 1), 100 * np.array(curve), "o-", color=color, lw=2.2, ms=4, label=name)
    ax.set(xlabel="Epoche", ylabel="Trefferquote Validierung (%)", ylim=(34, 101.5), xticks=range(0, 21, 5))
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.show()


def animate_weights(log, count=10):
    """Change of the weights of some neurons of the first layer since the start, as images."""
    start = log.snapshots[0][1]
    changes = [(step, (w - start).reshape(-1, 32, 32)) for step, w in log.snapshots[1:]]
    strongest = np.argsort(-np.abs(changes[-1][1]).sum(axis=(1, 2)))[:count]
    limit = np.quantile(np.abs(changes[-1][1][strongest]), 0.99)
    fig, axes = plt.subplots(2, count // 2, figsize=(9.6, 4.5))
    pictures = [ax.imshow(changes[0][1][i], cmap=TZ_DIV, vmin=-limit, vmax=limit) for ax, i in zip(axes.flat, strongest)]
    for ax in axes.flat:
        ax.set(xticks=[], yticks=[])
        ax.spines[:].set_visible(True)
    title = fig.suptitle("Schritt 0", color=NAVY, fontweight="bold")
    plt.tight_layout()

    def update(frame):
        step, change = changes[frame - 1 if 0 < frame <= len(changes) else -1]      # starts with the final weights
        for picture, i in zip(pictures, strongest):
            picture.set_data(change[i])
        title.set_text(f"Schritt {step}")

    show_gif(fig, update, frames=len(changes) + 3, interval=350, dpi=66, colors=72)


# ---------------------------------------------------------------- section 8: predictions

def show_predictions(images, probabilities, y, parts):
    """Images with label, verdict and probability of NOK."""
    verdict = probabilities.argmax(axis=1)
    fig, axes = plt.subplots(2, len(parts), figsize=(1.8 * len(parts), 2.75), gridspec_kw={"height_ratios": [5, 1]}, squeeze=False)
    for (top, bottom), i in zip(axes.T, parts):
        right = verdict[i] == y[i]
        top.imshow(images[i], cmap="gray", vmin=0, vmax=255)
        top.axis("off")
        top.set_title(f"Label {CLASS_NAMES[y[i]]}", color=NAVY, fontsize=11)
        p = probabilities[i, 1]
        bottom.barh([0], [1], color="#E9ECF1", height=1)
        bottom.barh([0], [p], color=GREEN if right else RED, height=1)
        bottom.axvline(0.5, color=DARK, lw=1.2)
        bottom.set(xlim=(0, 1), ylim=(-0.5, 0.5), xticks=[], yticks=[])
        bottom.spines[:].set_visible(False)
        bottom.set_xlabel(f"NOK {percent(p, 0)}", color=GREEN if right else RED, fontweight="bold")
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------- section 9: shifted images

def animate_shift(images, shifts, hits, baseline, example=40):
    """One test image moves to the right; accuracy of the network for every shift."""
    shifts, hits = list(shifts), 100 * np.array(hits)
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.6, 3.8), gridspec_kw={"width_ratios": [1, 1.7]})
    picture = left.imshow(images[example], cmap="gray", vmin=0, vmax=255)
    left.axis("off")
    title = left.set_title("Verschoben", color=NAVY)
    right.plot(shifts, hits, "-", color=GREY, alpha=0.4, lw=2)
    right.axhline(100 * baseline, color=GOLD_INK, lw=1.8, ls="--")
    right.text(shifts[-1], 100 * baseline + 2, "immer NOK", color=GOLD_INK, ha="right", fontweight="bold")
    curve, = right.plot([], [], "o-", color=NAVY, lw=2.5, ms=6)
    point, = right.plot([], [], "o", color=DARK, ms=13, mec="white", mew=1.5)
    right.set(xlabel="Verschiebung nach rechts (Pixel)", ylabel="Trefferquote Test (%)", ylim=(0, 105), xlim=(-1.5, shifts[-1] + 1.5))
    right.grid(alpha=0.25)
    title_right = right.set_title("Trefferquote", color=NAVY)
    plt.tight_layout()

    def update(frame):
        k = min(frame, len(shifts) - 1)
        picture.set_data(shift_right(images[[example]], shifts[k])[0])
        curve.set_data(shifts[:k + 1], hits[:k + 1])
        point.set_data([shifts[k]], [hits[k]])
        title.set_text(f"{shifts[k]} Pixel verschoben")
        title_right.set_text(f"Trefferquote {german(hits[k])} %")

    show_gif(fig, update, frames=len(shifts) + 4, interval=500, dpi=90)
