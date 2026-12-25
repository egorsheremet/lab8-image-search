import hashlib
import shutil
import urllib.request
import zipfile
from pathlib import Path

from features import ROOT, TRAIN, GALLERY, EXAMPLES

ARCHIVES = {
    "coco128.zip": ("ultralytics/coco128",
                    "4f299028ca05e4571aa6ea51c2663592e4ce82b4688de76c69da63cac1e2db7d"),
    "voc.zip": ("sovitrath/voc-2012-segmentation-data",
                "23859be433cbab2dd413a6ae9db6a3531f07613a10289e0303536de2794123f7"),
}
QUERIES = {
    "2010_001292.jpg": "Кошка",
    "2009_004409.jpg": "Самолёт",
    "2008_005541.jpg": "Лайнер",
    "2010_000814.jpg": "Эму",
    "2008_007012.jpg": "Собака",
}


def get_archive(name):
    dataset, digest = ARCHIVES[name]
    path = ROOT / "data" / name
    source = path if path.exists() else path.with_suffix(".part")
    if not path.exists():
        print(f"Загрузка {dataset}…", flush=True)
        url = f"https://www.kaggle.com/api/v1/datasets/download/{dataset}"
        request = urllib.request.Request(url, headers={"User-Agent": "kaggle-api/1.7"})
        with urllib.request.urlopen(request, timeout=180) as response, source.open("wb") as file:
            shutil.copyfileobj(response, file, length=1024**2)
    with source.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != digest:
            raise ValueError(f"Контрольная сумма {source.name} не совпала. Проверьте архив.")
    if source != path:
        source.replace(path)
    return path


def prepare():
    for folder in (TRAIN, GALLERY, EXAMPLES):
        folder.mkdir(parents=True, exist_ok=True)
    for name in ARCHIVES:
        with zipfile.ZipFile(get_archive(name)) as archive:
            for file in archive.namelist():
                if not file.lower().endswith(".jpg"):
                    continue
                filename = Path(file).name
                target = TRAIN if name == "coco128.zip" else GALLERY
                if filename in QUERIES:
                    target = EXAMPLES
                    previous = GALLERY / filename
                    if previous.exists() and not (EXAMPLES / filename).exists():
                        previous.rename(EXAMPLES / filename)
                (target / filename).write_bytes(archive.read(file))
    for folder in (TRAIN, GALLERY, EXAMPLES):
        print(folder.name, len(list(folder.glob("*.jpg"))))


if __name__ == "__main__":
    prepare()
