"""Load the weld seam images and their labels."""
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "schweissnaht"
CLASS_NAMES = ["OK", "NOK"]
ROI = (230, 90, 1030, 890)                 # crop around the seam: left, top, right, bottom
COLUMNS = {"bild": "image", "teil": "part", "klasse": "label", "klasse_runde1": "label_round1", "menge": "split"}
SPLITS = {"training": "train", "validierung": "val", "test": "test"}


def _unpack():
    """Unpack the image archive once."""
    if not (DATA / "labels.csv").exists():
        with zipfile.ZipFile(ROOT / "schweissnaht.zip") as archive:
            archive.extractall(DATA.parent)


def load_labels():
    """Table with one row per image: image, part, label, label_round1, split."""
    _unpack()
    table = pd.read_csv(DATA / "labels.csv", keep_default_na=False).rename(columns=COLUMNS)
    table["split"] = table["split"].replace(SPLITS)
    return table


def load_photo(path, size=None, crop=True):
    """One image as a grey value array; cropped to the seam unless crop=False."""
    _unpack()
    photo = Image.open(DATA / path).convert("L")
    if crop:
        photo = photo.crop(ROI)
    if size:
        photo = photo.resize((size, size), Image.LANCZOS)
    return np.array(photo)


def load_split(split, size=128):
    """Images (N x size x size), classes (0 = OK, 1 = NOK) and paths of "train", "val" or "test"."""
    rows = load_labels().query("split == @split and label != ''")
    with ThreadPoolExecutor(8) as pool:
        images = np.stack(list(pool.map(lambda path: load_photo(path, size), rows["image"])))
    return images, (rows["label"] == "NOK").to_numpy().astype(int), rows["image"].tolist()
