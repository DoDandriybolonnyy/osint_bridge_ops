from pathlib import Path
import cv2
import numpy as np

from src.processing.deduplicator import compute_phash_hex, hamming_distance_hex, run_deduplication
from src.schemas import DedupConfig, ExtractedFrameRecord, RawAssetRecord, SensorType
from src.state_db import StateDB


class FakeEmbedder:
    device = "cpu"

    def __init__(self, vectors_by_stem: dict[str, np.ndarray]) -> None:
        self._map = vectors_by_stem

    def embed_paths(self, paths: list[Path], batch_size: int = 16) -> np.ndarray:
        out = []
        for p in paths:
            v = self._map[p.stem].astype(np.float32)
            v = v / np.linalg.norm(v)
            out.append(v)
        return np.vstack(out)


def _seed_asset_and_frame(
    db: StateDB,
    tmp_path: Path,
    frame_id: str,
    img: np.ndarray,
    lap_var: float,
    asset_id: str = "asset_01",
    osd_flag: bool = False,
) -> Path:
    db.register_asset(
        RawAssetRecord(
            asset_id=asset_id,
            source_id="yt_test",
            platform="youtube",
            external_post_id=asset_id,
            file_path=str(tmp_path / f"{asset_id}.mp4"),
            sha256_file=f"sha_{asset_id}",
            duration_sec=30.0,
            width=640,
            height=360,
            target_cell_ids=["eo_oblique_forest_winter_clean"],
            status="extracted",
        )
    )
    fpath = tmp_path / f"{frame_id}.jpg"
    cv2.imwrite(str(fpath), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    db.register_extracted_frame(
        ExtractedFrameRecord(
            frame_id=frame_id,
            asset_id=asset_id,
            source_id="yt_test",
            sensor_type=SensorType.EO_DIGITAL,
            timestamp_sec=1.0,
            file_path=str(fpath),
            sha256_frame=f"fsha_{frame_id}",
            width=img.shape[1],
            height=img.shape[0],
            laplacian_var=lap_var,
            brightness_mean=120.0,
            ssim_prev=0.0,
            osd_risk_flag=osd_flag,
            target_cell_ids=["eo_oblique_forest_winter_clean"],
        )
    )
    return fpath


def _make_pattern(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((240, 320, 3), 100, dtype=np.uint8)
    for _ in range(12):
        x, y = int(rng.integers(10, 250)), int(rng.integers(10, 180))
        color = tuple(int(c) for c in rng.integers(20, 240, size=3))
        cv2.rectangle(img, (x, y), (x + 50, y + 40), color, -1)
    return img


def test_phash_keeps_sharpest_and_rejects_reencoded_clone(tmp_path: Path) -> None:
    db = StateDB(tmp_path / "state.db")
    base = _make_pattern(1)
    # Симуляція перекодування Telegram: легке розмиття + інша якість
    clone = cv2.GaussianBlur(base, (3, 3), 0.6)
    other = _make_pattern(99)

    p1 = _seed_asset_and_frame(db, tmp_path, "f_low_sharp", clone, lap_var=120.0, asset_id="a1")
    p2 = _seed_asset_and_frame(db, tmp_path, "f_high_sharp", base, lap_var=480.0, asset_id="a2")
    _seed_asset_and_frame(db, tmp_path, "f_other", other, lap_var=300.0, asset_id="a3")

    assert hamming_distance_hex(compute_phash_hex(p1), compute_phash_hex(p2)) <= 8

    cfg = DedupConfig(phash_max_hamming=8, embedding_enabled=False)
    stats = run_deduplication(db, cfg, dry_run=False)

    assert stats["unique"] == 2
    assert stats["dup_phash"] == 1

    # Найрізкіший кадр f_high_sharp має залишитись унікальним, а f_low_sharp — відхиленим
    refs = {r["frame_id"] for r in db.get_dedup_reference_index("eo_digital")}
    assert "f_high_sharp" in refs
    assert "f_other" in refs
    assert "f_low_sharp" not in refs


def test_embedding_stage_catches_semantic_clone_and_is_incremental(tmp_path: Path) -> None:
    db = StateDB(tmp_path / "state.db")
    img_a = _make_pattern(10)
    img_b = _make_pattern(20)  # Інший pHash, але ембединг близький (cos ~ 0.98)
    img_c = _make_pattern(30)  # Зовсім інший вектор

    _seed_asset_and_frame(db, tmp_path, "fa", img_a, lap_var=500.0, asset_id="a1")
    _seed_asset_and_frame(db, tmp_path, "fb", img_b, lap_var=400.0, asset_id="a2")
    _seed_asset_and_frame(db, tmp_path, "fc", img_c, lap_var=350.0, asset_id="a3")

    fake_emb = FakeEmbedder(
        {
            "fa": np.array([1.0, 0.0, 0.0, 0.0]),
            "fb": np.array([0.98, 0.15, 0.0, 0.0]),
            "fc": np.array([0.0, 0.0, 1.0, 0.0]),
            "fd": np.array([0.99, 0.10, 0.0, 0.0]),  # Прийде у другому батчі
        }
    )
    cfg = DedupConfig(phash_max_hamming=6, embedding_enabled=True, embedding_max_cosine_sim=0.92)

    # Запуск 1
    res1 = run_deduplication(db, cfg, embedder=fake_emb, dry_run=False)
    assert res1["unique"] == 2
    assert res1["dup_embedding"] == 1

    # Повторний запуск без нових кадрів (ідемпотентність)
    res2 = run_deduplication(db, cfg, embedder=fake_emb, dry_run=False)
    assert res2["pending"] == 0

    # Запуск 3: додається новий кадр fd, схожий на збережений fa із БД
    _seed_asset_and_frame(db, tmp_path, "fd", _make_pattern(40), lap_var=300.0, asset_id="a4")
    res3 = run_deduplication(db, cfg, embedder=fake_emb, dry_run=False)
    assert res3["pending"] == 1
    assert res3["dup_embedding"] == 1
    assert res3["unique"] == 0