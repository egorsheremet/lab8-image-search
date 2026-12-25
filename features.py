from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
TRAIN = ROOT / "data" / "train"
GALLERY = ROOT / "data" / "gallery"
EXAMPLES = ROOT / "examples"
ARTIFACTS = ROOT / "artifacts"
MODEL = ARTIFACTS / "kmeans.pkl"
INDEX = ARTIFACTS / "index.csv"
STATS = ARTIFACTS / "stats.json"
VOCAB_SIZE = 1024
SEED = 42
MAX_SIDE = 800
CONTRAST = 0.025

cv2.setNumThreads(1)


class NoFeatures(ValueError):
    pass


def open_image(source) -> Image.Image:
    with Image.open(source) as image:
        if image.width * image.height > 32_000_000:
            raise ValueError("Разрешение больше 32 мегапикселей. Уменьшите изображение.")
        image = ImageOps.exif_transpose(image)
        image.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
        return image.convert("RGB")


def descriptors(image: Image.Image) -> np.ndarray:
    gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
    sift = cv2.SIFT_create(contrastThreshold=CONTRAST)
    _, values = sift.detectAndCompute(gray, None)
    if values is None:
        return np.empty((0, 128), dtype=np.float32)
    return values


def encode(image: Image.Image, model) -> tuple[np.ndarray, int]:
    values = descriptors(image)
    if not len(values):
        raise NoFeatures("SIFT не нашёл ключевых точек. Выберите более детальное фото.")
    words = model.predict(values)
    counts = np.bincount(words, minlength=model.n_clusters).astype(np.float32)
    return counts / np.linalg.norm(counts), len(values)
