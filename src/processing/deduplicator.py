import logging
from pathlib import Path
from typing import Optional, Protocol

import cv2
import numpy as np
from PIL import Image

from src.schemas import DedupConfig
from src.state_db import StateDB

logger = logging.getLogger(__name__)


class ImageEmbedder(Protocol):
    device: str

    def embed_paths(self, paths: list[Path], batch_size: int) -> np.ndarray:
        """Повертає L2-нормалізовану матрицю float32 форми (N, D)."""
        ...


class OpenCLIPEmbedder:
    """Обгортка над open_clip із автоматичним вибором CUDA/CPU та нормалізацією."""

    def __init__(self, model_name: str, pretrained: str) -> None:
        import open_clip
        import torch

        self._torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info("Loading OpenCLIP %s (%s) on %s...", model_name, pretrained, self.device)
        model, _, preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained
        )
        model.eval().to(self.device)
        self._model = model
        self._preprocess = preprocess

    def embed_paths(self, paths: list[Path], batch_size: int = 16) -> np.ndarray:
        if not paths:
            return np.empty((0, 0), dtype=np.float32)

        torch = self._torch
        chunks: list[np.ndarray] = []

        with torch.no_grad():
            for i in range(0, len(paths), batch_size):
                batch_paths = paths[i : i + batch_size]
                tensors = []
                for p in batch_paths:
                    with Image.open(p) as im:
                        tensors.append(self._preprocess(im.convert("RGB")))
                batch_t = torch.stack(tensors).to(self.device)
                feats = self._model.encode_image(batch_t)
                feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                chunks.append(feats.detach().cpu().numpy().astype(np.float32))

        return np.vstack(chunks)


def compute_phash_hex(image_path: Path) -> str:
    """Обчислює 64-бітний перцептивний хеш (2D-DCT) на OpenCV без зовнішніх бібліотек."""
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Cannot read frame for pHash: {image_path}")

    small = cv2.resize(img, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(small)
    dct_low = dct[:8, :8].flatten()
    # Медіана без DC-компоненти [0] забезпечує інваріантність до яскравості
    med = float(np.median(dct_low[1:]))
    bits = dct_low > med

    val = 0
    for bit in bits:
        val = (val << 1) | int(bit)
    return f"{val:016x}"


def hamming_distance_hex(h1: str, h2: str) -> int:
    return (int(h1, 16) ^ int(h2, 16)).bit_count()


def run_deduplication(
    db: StateDB,
    cfg: DedupConfig,
    source_id: Optional[str] = None,
    embedder: Optional[ImageEmbedder] = None,
    dry_run: bool = True,
) -> dict:
    pending = db.get_frames_for_dedup(source_id=source_id)
    stats = {
        "pending": len(pending),
        "unique": 0,
        "dup_phash": 0,
        "dup_embedding": 0,
        "missing_file": 0,
    }
    if not pending:
        return stats

    if dry_run:
        return stats

    # Групуємо по сенсору (або в один пул, якщо same_sensor_only=False)
    grouped: dict[str, list[dict]] = {}
    for row in pending:
        key = row["sensor_type"] if cfg.same_sensor_only else "__all__"
        grouped.setdefault(key, []).append(row)

    active_embedder = embedder
    if cfg.embedding_enabled and active_embedder is None:
        active_embedder = OpenCLIPEmbedder(cfg.embedding_model, cfg.embedding_pretrained)

    for group_key, frames in grouped.items():
        sensor_filter = None if group_key == "__all__" else group_key
        refs = db.get_dedup_reference_index(sensor_type=sensor_filter)

        ref_hashes: list[tuple[str, str, str]] = [
            (r["frame_id"], r["cluster_id"], r["phash_hex"]) for r in refs
        ]
        ref_vec_ids: list[tuple[str, str]] = []
        ref_vecs_list: list[np.ndarray] = []
        for r in refs:
            if r["embedding_blob"]:
                vec = np.frombuffer(r["embedding_blob"], dtype=np.float32)
                if vec.size > 0:
                    ref_vec_ids.append((r["frame_id"], r["cluster_id"]))
                    ref_vecs_list.append(vec)

        # --- Етап 1: швидкий pHash ---
        stage1_survivors: list[tuple[dict, str]] = []
        for fr in frames:
            fpath = Path(fr["file_path"])
            if not fpath.exists():
                stats["missing_file"] += 1
                logger.warning("Frame missing on disk: %s", fpath)
                continue

            phash = compute_phash_hex(fpath)
            best_dist = 65
            best_ref: Optional[tuple[str, str]] = None
            for ref_fid, ref_cid, ref_h in ref_hashes:
                d = hamming_distance_hex(phash, ref_h)
                if d < best_dist:
                    best_dist = d
                    best_ref = (ref_fid, ref_cid)

            if best_ref is not None and best_dist <= cfg.phash_max_hamming:
                db.save_dedup_decision(
                    frame_id=fr["frame_id"],
                    sensor_type=fr["sensor_type"],
                    phash_hex=phash,
                    cluster_id=best_ref[1],
                    dup_stage="phash",
                    duplicate_of=best_ref[0],
                    similarity_score=float(best_dist),
                    embedding_blob=None,
                )
                stats["dup_phash"] += 1
            else:
                stage1_survivors.append((fr, phash))
                # Додаємо до хеш-індексу одразу, щоб зловити дублі в межах поточного батчу
                ref_hashes.append((fr["frame_id"], fr["frame_id"], phash))

        # Якщо Етап 2 вимкнено — одразу приймаємо всіх, хто пройшов pHash
        if not cfg.embedding_enabled or active_embedder is None:
            for fr, phash in stage1_survivors:
                db.save_dedup_decision(
                    frame_id=fr["frame_id"],
                    sensor_type=fr["sensor_type"],
                    phash_hex=phash,
                    cluster_id=fr["frame_id"],
                    dup_stage="unique",
                    duplicate_of=None,
                    similarity_score=0.0,
                    embedding_blob=None,
                )
                stats["unique"] += 1
            continue

        # --- Етап 2: візуальні ембединги (OpenCLIP) ---
        if not stage1_survivors:
            continue

        surv_paths = [Path(fr["file_path"]) for fr, _ in stage1_survivors]
        surv_vecs = active_embedder.embed_paths(surv_paths, batch_size=cfg.embedding_batch_size)

        for idx, (fr, phash) in enumerate(stage1_survivors):
            vec = surv_vecs[idx]
            best_sim = -1.0
            best_ref_vec: Optional[tuple[str, str]] = None

            if ref_vecs_list:
                ref_mat = np.vstack(ref_vecs_list)
                sims = ref_mat @ vec
                max_i = int(np.argmax(sims))
                best_sim = float(sims[max_i])
                best_ref_vec = ref_vec_ids[max_i]

            if best_ref_vec is not None and best_sim >= cfg.embedding_max_cosine_sim:
                db.save_dedup_decision(
                    frame_id=fr["frame_id"],
                    sensor_type=fr["sensor_type"],
                    phash_hex=phash,
                    cluster_id=best_ref_vec[1],
                    dup_stage="embedding",
                    duplicate_of=best_ref_vec[0],
                    similarity_score=round(best_sim, 5),
                    embedding_blob=vec.tobytes(),
                )
                stats["dup_embedding"] += 1
            else:
                db.save_dedup_decision(
                    frame_id=fr["frame_id"],
                    sensor_type=fr["sensor_type"],
                    phash_hex=phash,
                    cluster_id=fr["frame_id"],
                    dup_stage="unique",
                    duplicate_of=None,
                    similarity_score=round(max(0.0, best_sim), 5),
                    embedding_blob=vec.tobytes(),
                )
                ref_vecs_list.append(vec)
                ref_vec_ids.append((fr["frame_id"], fr["frame_id"]))
                stats["unique"] += 1

    return stats