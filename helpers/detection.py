"""Take-Home 3: scenes with several seams, object detection and all figures."""
import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch

from .data import CLASS_NAMES, load_split
from .display import show_gif
from .style import CLASS_COLORS, GOLD, GOLD_INK, NAVY, RED, TZ, german

BOX, SCENE_H, SCENE_W = 32, 128, 192       # seam size and scene size in pixels
KINDS = ["OK", "NOK", "Hintergrund"]
STEP = 4                                   # step of the sliding window in pixels


def to_tensor(images):
    """Grey value arrays (N x H x W, 0 to 255) -> tensor (N x 1 x H x W, 0 to 1)."""
    return torch.tensor(np.asarray(images), dtype=torch.float32).unsqueeze(1) / 255


def _grey(ax, image, title="", color=NAVY, **kwargs):
    ax.imshow(image, cmap="gray", **{"vmin": 0, "vmax": 255, **kwargs})
    ax.set_title(title, color=color)
    ax.axis("off")


def iou(a, b):
    """Overlap of two boxes (left, top, right, bottom): 0 = none, 1 = identical."""
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    overlap = width * height
    return overlap / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - overlap)


def load_seams(*splits):
    """Seams cut out of the photos, 32 x 32 pixels, with their classes."""
    images, classes = zip(*[load_split(split)[:2] for split in splits])
    seams = [cv2.resize(image[12:124, 12:116], (BOX, BOX), interpolation=cv2.INTER_AREA) for image in np.concatenate(images)]
    return np.array(seams), np.concatenate(classes)


def make_scene(seams, classes, rng):
    """Put 3 to 6 seams on a noisy surface; returns image, boxes and classes."""
    scene, boxes, kinds = rng.normal(25, 12, (SCENE_H, SCENE_W)), [], []
    for _ in range(rng.integers(3, 7)):
        for _ in range(50):
            x, y = int(rng.integers(0, SCENE_W - BOX)), int(rng.integers(0, SCENE_H - BOX))
            box = (x, y, x + BOX, y + BOX)
            if all(iou(box, other) == 0 for other in boxes):
                k = rng.integers(len(seams))
                area = scene[y:y + BOX, x:x + BOX]
                area[:] = np.maximum(area, seams[k])
                boxes.append(box)
                kinds.append(int(classes[k]))
                break
    return np.clip(scene, 0, 255).astype(np.uint8), np.array(boxes), np.array(kinds)


def training_crops(seams, classes, scenes=600, seed=1):
    """Cut-outs for training: 0 = OK, 1 = NOK (seam shifted by up to 2 pixels), 2 = background."""
    rng = np.random.default_rng(seed)
    crops, kinds = [], []
    for _ in range(scenes):
        scene, boxes, found = make_scene(seams, classes, rng)
        for (x, y, _, _), kind in zip(boxes, found):
            x = np.clip(x + rng.integers(-2, 3), 0, SCENE_W - BOX)
            y = np.clip(y + rng.integers(-2, 3), 0, SCENE_H - BOX)
            crops.append(scene[y:y + BOX, x:x + BOX])
            kinds.append(kind)
        for _ in range(8):
            x, y = rng.integers(0, SCENE_W - BOX + 1), rng.integers(0, SCENE_H - BOX + 1)
            if all(iou((x, y, x + BOX, y + BOX), box) < 0.4 for box in boxes):
                crops.append(scene[y:y + BOX, x:x + BOX])
                kinds.append(2)
    return np.stack(crops), np.array(kinds)


def show_crops(crops, kinds, count=10):
    """Examples of the three classes."""
    fig, axes = plt.subplots(3, count, figsize=(1.05 * count, 3.5))
    for k, row in enumerate(axes):
        for ax, i in zip(row, np.where(kinds == k)[0]):
            _grey(ax, crops[i])
        row[0].text(-6, 16, KINDS[k], ha="right", va="center", fontsize=12, fontweight="bold", color=NAVY)
    plt.subplots_adjust(left=0.12, right=1, top=1, bottom=0, wspace=0.06, hspace=0.06)
    plt.show()


def _frame(ax, box, color, lw=3, text=None, **kwargs):
    patch = ax.add_patch(plt.Rectangle(box[:2], box[2] - box[0], box[3] - box[1], fill=False, ec=color, lw=lw, **kwargs))
    if text:
        ax.text(box[0] - 0.4, box[1] - 1.5, text, color="white", fontsize=10, fontweight="bold", va="bottom",
                bbox=dict(boxstyle="square,pad=0.18", fc=color, ec="none"))
    return patch


def _scene(ax, scene, title=""):
    ax.imshow(scene, cmap="gray", vmin=0, vmax=255, extent=(0, SCENE_W, SCENE_H, 0))
    ax.set(xlim=(0, SCENE_W), ylim=(SCENE_H, 0))
    ax.set_title(title, color=NAVY)
    ax.axis("off")


def show_scene(scene, boxes, kinds):
    """One scene with the true boxes."""
    fig, ax = plt.subplots(figsize=(7.6, 5.4))
    _scene(ax, scene)
    for box, kind in zip(boxes, kinds):
        _frame(ax, box, CLASS_COLORS[kind], text=CLASS_NAMES[kind])
    plt.tight_layout()
    plt.show()


def animate_scan(scene, seam_map):
    """The window moves over the scene and fills the map of seam probabilities."""
    rows, cols = seam_map.shape
    ends = np.r_[np.arange(0, rows * cols, cols - 4), [rows * cols - 1] * 3].astype(int)
    shown = np.full(seam_map.shape, np.nan)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.9))
    _scene(a, scene, "Szene mit Fenster")
    window = _frame(a, (0, 0, BOX, BOX), GOLD, lw=4)
    half = STEP / 2
    extent = (BOX / 2 - half, SCENE_W - BOX / 2 + half, SCENE_H - BOX / 2 + half, BOX / 2 - half)
    picture = b.imshow(shown, cmap=TZ, vmin=0, vmax=1, extent=extent)
    b.set(xlim=(0, SCENE_W), ylim=(SCENE_H, 0), xticks=[], yticks=[])
    b.spines[:].set_visible(True)
    title = b.set_title(" ", color=NAVY)
    bar = fig.colorbar(picture, ax=b, fraction=0.03, ticks=[0, 0.5, 1], format=lambda v, _: f"{v:g}".replace(".", ","))
    bar.outline.set_visible(False)
    plt.tight_layout()

    def update(k):
        n = ends[k]
        shown.ravel()[:n + 1] = seam_map.ravel()[:n + 1]
        picture.set_data(shown)
        window.set_xy((n % cols * STEP, n // cols * STEP))
        title.set_text(f"Nahtwahrscheinlichkeit, Fenster {german(n + 1)} von {german(rows * cols)}")

    show_gif(fig, update, frames=len(ends), interval=350, dpi=80)


def animate_nms(scene, boxes, scores, limit=0.3):
    """Step by step: keep the best box, remove the boxes that overlap it."""
    order, steps = list(np.argsort(-scores)), []
    while order:
        best = order.pop(0)
        removed = [k for k in order if iou(boxes[best], boxes[k]) >= limit]
        order = [k for k in order if k not in removed]
        steps.append((best, removed))
    fig, ax = plt.subplots(figsize=(7, 5.2))
    _scene(ax, scene)
    patches = [_frame(ax, box, GOLD, lw=1.2) for box in boxes]
    title = ax.set_title(" ", color=NAVY)
    plt.tight_layout()

    def update(k):
        if k == 0:
            title.set_text(f"{len(boxes)} Kandidaten")
            return
        if k > 2 * len(steps):
            title.set_text(f"{len(steps)} Rahmen bleiben übrig")
            return
        best, removed = steps[(k - 1) // 2]
        patches[best].set(ec=NAVY, lw=5, zorder=5)
        if k % 2:
            title.set_text(f"Bester Rahmen: Score {german(np.floor(scores[best] * 1000) / 1000, 3)}")
            for r in removed:
                patches[r].set(ec=RED, lw=2)
        else:
            title.set_text(f"{len(removed)} überlappende Rahmen verworfen")
            patches[best].set(ec=GOLD, lw=4)
            for r in removed:
                patches[r].set_visible(False)

    show_gif(fig, update, frames=2 * len(steps) + 3, interval=1100, dpi=80)


def compare_boxes(boxes, kinds, true_boxes, true_kinds):
    """For every detection: 'right', 'wrong prediction' or 'false alarm'; plus the number of seams without a detection."""
    free, results = list(range(len(true_boxes))), []
    for box, kind in zip(boxes, kinds):
        match = next((k for k in free if iou(box, true_boxes[k]) >= 0.5), None)
        if match is None:
            results.append("false alarm")
        else:
            free.remove(match)
            results.append("right" if true_kinds[match] == kind else "wrong prediction")
    return results, len(free)


def evaluate(detect, seams, classes, scenes=100, seed=7):
    """Apply the detector to many scenes and count the results."""
    rng = np.random.default_rng(seed)
    count = {"seams": 0, "right": 0, "wrong prediction": 0, "missed": 0, "false alarm": 0}
    examples = []
    for _ in range(scenes):
        scene, true_boxes, true_kinds = make_scene(seams, classes, rng)
        boxes, kinds = detect(scene)
        results, missed = compare_boxes(boxes, kinds, true_boxes, true_kinds)
        count["seams"] += len(true_boxes)
        count["missed"] += missed
        for result in results:
            count[result] += 1
        examples.append((scene, boxes, kinds, results))
    return count, examples


def show_detections(examples, count=6):
    """Four scenes without and two with a wrong prediction; wrong ones carry a gold frame."""
    perfect = [e for e in examples if set(e[3]) == {"right"}]
    faulty = [e for e in examples if set(e[3]) != {"right"}]
    examples = (perfect[:count - 2] + faulty[:2] + perfect[count - 2:])[:count]
    fig, axes = plt.subplots(2, count // 2, figsize=(12.5, 5.9))
    for ax, (scene, boxes, kinds, results) in zip(axes.flat, examples):
        _scene(ax, scene)
        for box, kind, result in zip(boxes, kinds, results):
            right = result == "right"
            _frame(ax, box, CLASS_COLORS[kind] if right else GOLD_INK, text=CLASS_NAMES[kind] + ("" if right else " (falsch)"))
    plt.tight_layout()
    plt.show()
