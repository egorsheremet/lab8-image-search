import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

from features import INDEX, ROOT, STATS, MODEL, encode


@dataclass(frozen=True)
class Match:
    id: int
    path: Path
    distance: float

    @property
    def similarity(self) -> float:
        return 1.0 - self.distance


class PhotoSearch:
    def __init__(self):
        self.stats = json.loads(STATS.read_text(encoding="utf-8"))
        raw = MODEL.read_bytes()
        if hashlib.sha256(raw).hexdigest() != self.stats["model_sha256"]:
            raise ValueError("Модель изменилась. Перестройте индекс командой python build.py --index-only.")
        self.model, _ = pickle.loads(raw)
        self.paths, self.ids, vectors = [], [], []
        with INDEX.open(encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file):
                self.ids.append(int(row["id"]))
                self.paths.append(ROOT / row["path"])
                vectors.append(np.asarray(json.loads(row["vector"]), dtype=np.float32))
        self.vectors = np.stack(vectors)
        expected = (self.stats["images"], self.model.n_clusters)
        if self.vectors.shape != expected or not np.allclose(
            np.linalg.norm(self.vectors, axis=1), 1.0, atol=1e-5
        ):
            raise ValueError("Неверная размерность или нормализация индекса.")
        self.neighbors = NearestNeighbors(metric="cosine", n_jobs=1).fit(self.vectors)

    def find(self, image, k=6) -> tuple[list[Match], int]:
        if not 1 <= k <= len(self.paths):
            raise ValueError(f"Количество результатов должно быть от 1 до {len(self.paths)}.")
        with threadpool_limits(limits=2):
            vector, count = encode(image, self.model)
            distances, positions = self.neighbors.kneighbors(
                vector.reshape(1, -1), n_neighbors=k
            )
        results = [
            Match(self.ids[pos], self.paths[pos], float(distance))
            for distance, pos in zip(distances[0], positions[0])
        ]
        return results, count
