from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class EmbeddingRecord:
    image_path: Path
    embedding: np.ndarray


def _normalize(array: np.ndarray) -> np.ndarray:
    denom = np.linalg.norm(array)
    return array if denom == 0 else array / denom


class DINOv2Embedder:
    """Pretrained DINOv2 image encoder using Hugging Face transformers."""

    def __init__(
        self,
        model_name: str = "facebook/dinov2-base",
        batch_size: int = 16,
        device: str | None = None,
    ) -> None:
        try:
            import torch
            from transformers import AutoImageProcessor, AutoModel
        except ImportError as exc:
            raise RuntimeError(
                "DINOv2 dependencies are not installed. Run `uv sync` before using this encoder."
            ) from exc

        self.torch = torch
        self.batch_size = batch_size
        if device is None:
            if torch.cuda.is_available():
                self.device = "cuda"
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"
        else:
            self.device = device
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()
        self.model_name = model_name

    def _encode_batch(self, image_paths: Sequence[Path]) -> List[EmbeddingRecord]:
        images = [Image.open(path).convert("RGB") for path in image_paths]
        inputs = self.processor(images=images, return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with self.torch.inference_mode():
            outputs = self.model(**inputs)
            embeddings = outputs.last_hidden_state[:, 0, :].detach().cpu().numpy().astype(np.float32)
        return [
            EmbeddingRecord(image_path=path, embedding=_normalize(embedding))
            for path, embedding in zip(image_paths, embeddings)
        ]

    def encode_many(self, image_paths: Sequence[Path]) -> List[EmbeddingRecord]:
        records: List[EmbeddingRecord] = []
        for start in range(0, len(image_paths), self.batch_size):
            batch_paths = image_paths[start : start + self.batch_size]
            records.extend(self._encode_batch(batch_paths))
        return records

    def encode_path(self, image_path: Path) -> np.ndarray:
        return self.encode_many([image_path])[0].embedding


def cosine_similarity(query: np.ndarray, reference: np.ndarray) -> float:
    return float(np.dot(_normalize(query), _normalize(reference)))


def save_embedding_archive(
    records: Sequence[EmbeddingRecord],
    output_path: Path,
    model_name: str,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    paths = np.array([str(record.image_path) for record in records], dtype=object)
    embeddings = np.stack([record.embedding for record in records], axis=0) if records else np.zeros((0, 0), dtype=np.float32)
    np.savez_compressed(output_path, paths=paths, embeddings=embeddings, model_name=np.array([model_name], dtype=object))


def load_embedding_archive(archive_path: Path) -> tuple[List[EmbeddingRecord], str]:
    data = np.load(archive_path, allow_pickle=True)
    paths = data["paths"].tolist()
    embeddings = data["embeddings"]
    model_name = str(data["model_name"][0]) if "model_name" in data else "unknown"
    records = [
        EmbeddingRecord(image_path=Path(path), embedding=np.asarray(embedding, dtype=np.float32))
        for path, embedding in zip(paths, embeddings)
    ]
    return records, model_name
