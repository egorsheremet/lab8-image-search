import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import argparse
import csv
import hashlib
import json
import pickle
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from sklearn.cluster import KMeans, kmeans_plusplus
from threadpoolctl import threadpool_limits

from features import (ROOT, TRAIN, GALLERY, EXAMPLES, ARTIFACTS, MODEL, INDEX,
                      STATS, SEED, VOCAB_SIZE, NoFeatures, descriptors, encode, open_image)

WORKERS = min(8, os.cpu_count() or 1)
SAMPLE_SIZE = 200_000


def train_vocabulary():
    paths = sorted(TRAIN.glob("*.jpg"))
    if not paths:
        raise FileNotFoundError("Нет обучающих изображений. Запустите prepare_data.py.")
    with ThreadPoolExecutor(WORKERS) as pool:
        parts = list(pool.map(lambda p: descriptors(open_image(p)), paths))
    all_features = np.vstack(parts)
    del parts
    rng = np.random.default_rng(SEED)
    size = min(SAMPLE_SIZE, len(all_features))
    if size < VOCAB_SIZE:
        raise ValueError("Недостаточно ключевых точек для заданного числа кластеров.")
    sample = all_features[rng.choice(len(all_features), size, replace=False)]
    print(f"SIFT: {len(paths)} фото, {len(all_features)} точек, выборка {size}.", flush=True)

    init, _ = kmeans_plusplus(sample[:12_000], VOCAB_SIZE, random_state=SEED)
    model = KMeans(n_clusters=VOCAB_SIZE, init=init, n_init=1, max_iter=200,
                   random_state=SEED, algorithm="lloyd")
    with threadpool_limits(limits=WORKERS, user_api="openmp"):
        model.fit(sample)
    stats = dict(train_images=len(paths), total_descriptors=len(all_features),
                 sampled=size, clusters=VOCAB_SIZE, iterations=model.n_iter_, seed=SEED)
    print(f"K-Means: {model.n_iter_} итераций, {VOCAB_SIZE} кластеров.", flush=True)
    return model, stats


def build_index(model, stats):
    paths = sorted(GALLERY.glob("*.jpg"))
    queries = {path.name for path in EXAMPLES.glob("*.jpg")}
    if not paths or any(path.name in queries for path in paths):
        raise ValueError("Проверьте разделение gallery и examples. Запустите prepare_data.py.")
    temporary = INDEX.with_suffix(".tmp")
    skipped = []

    def vector_for(path):
        try:
            return encode(open_image(path), model)[0]
        except NoFeatures:
            return None

    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "path", "vector"])
        with ThreadPoolExecutor(WORKERS) as pool:
            rows = pool.map(vector_for, paths)
            for i, (path, vector) in enumerate(zip(paths, rows), start=1):
                if vector is None:
                    skipped.append(path.name)
                    continue
                values = json.dumps(vector.tolist(), separators=(",", ":"))
                writer.writerow([i - len(skipped), path.relative_to(ROOT).as_posix(), values])
                if i % 250 == 0:
                    print(f"Индексация: {i}/{len(paths)}", flush=True)
    if len(paths) == len(skipped):
        raise ValueError("В базе нет фотографий с ключевыми точками.")
    temporary.replace(INDEX)
    stats.update(images=len(paths) - len(skipped), examples=len(queries), skipped=skipped,
                 model_sha256=hashlib.sha256(MODEL.read_bytes()).hexdigest())
    STATS.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"Индекс готов. Всего фотографий: {stats['images']}. Пропущено: {skipped}.")


def main():
    parser = argparse.ArgumentParser(description="Обучение словаря и индексация базы.")
    parser.add_argument("--index-only", action="store_true", help="Использовать обученную модель")
    args = parser.parse_args()
    ARTIFACTS.mkdir(exist_ok=True)
    if args.index_only:
        with MODEL.open("rb") as file:
            model, stats = pickle.load(file)
    else:
        model, stats = train_vocabulary()
        temporary = MODEL.with_suffix(".tmp")
        with temporary.open("wb") as file:
            pickle.dump((model, stats), file, protocol=5)
        temporary.replace(MODEL)
    build_index(model, stats)


if __name__ == "__main__":
    main()
