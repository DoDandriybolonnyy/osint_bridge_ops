from pathlib import Path
import cv2
import numpy as np

from src.processing.frame_extractor import (
    estimate_static_overlay_ratio,
    process_raw_asset,
)
from src.schemas import ExtractionConfig, RawAssetRecord, SensorQualityGate, SensorType
from src.state_db import StateDB


def _test_extract_cfg() -> ExtractionConfig:
    gate = SensorQualityGate(
        min_laplacian_var=50.0,
        min_brightness=20.0,
        max_brightness=235.0,
        min_contrast_std=15.0,
        max_ssim_similarity=0.85,
        border_crop_pct=0.0,
    )
    return ExtractionConfig(
        intro_trim_pct=0.0,
        outro_trim_pct=0.0,
        min_resolution_px=128,
        probes_per_bucket=3,
        tile_size_px=320,
        tile_max_black_ratio=0.15,
        osd_static_ratio_threshold=0.005,
        sensor_gates={s: gate for s in SensorType},
    )


def _textured_frame(seed: int, h: int = 360, w: int = 640) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = rng.integers(70, 190, size=(h, w, 3), dtype=np.uint8)
    # Великі контрастні зони (імітація ландшафту), щоб зберегти contrast_std після blur
    for idx in range(6):
        x1, y1 = int(rng.integers(0, w - 120)), int(rng.integers(0, h - 100))
        val = 35 if idx % 2 == 0 else 220
        cv2.rectangle(img, (x1, y1), (x1 + 120, y1 + 100), (val, val, val), -1)
    # Дрібні різкі контури для високої дисперсії Лапласіана
    for _ in range(20):
        x1, y1 = int(rng.integers(20, w - 60)), int(rng.integers(20, h - 60))
        cv2.rectangle(img, (x1, y1), (x1 + 40, y1 + 40), (20, 230, 20), 2)
    return img


def test_video_extraction_filters_black_blur_and_static(tmp_path: Path) -> None:
    db = StateDB(tmp_path / "state.db")
    vid_path = tmp_path / "sample.mp4"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (640, 360))

    f_sharp_1 = _textured_frame(1)
    f_sharp_2 = _textured_frame(2)
    f_blur = cv2.GaussianBlur(f_sharp_1, (31, 31), 12)
    f_black = np.zeros((360, 640, 3), dtype=np.uint8)

    # 4 сегменти: різкий1, дублікат різкий1, розмитий, чорний, різкий2
    sequence = [f_sharp_1] * 6 + [f_sharp_1] * 6 + [f_blur] * 6 + [f_black] * 6 + [f_sharp_2] * 6
    for fr in sequence:
        writer.write(fr)
    writer.release()

    rec = RawAssetRecord(
        asset_id="vid_001", source_id="yt_test", platform="youtube", external_post_id="abc",
        file_path=str(vid_path), sha256_file="h1", duration_sec=3.0, width=640, height=360,
        target_cell_ids=["eo_oblique_forest_winter_clean"],
    )
    db.register_asset(rec)
    pending = db.get_assets_for_extraction()
    assert len(pending) == 1

    res = process_raw_asset(
        pending[0], SensorType.EO_DIGITAL, max_frames=5,
        cfg=_test_extract_cfg(), db=db, frames_root=tmp_path / "frames",
    )
    assert res["saved"] == 2  # Лише 2 унікальні різкі сцени
    assert res["rej_blur"] > 0
    assert res["rej_exposure"] > 0
    assert db.get_assets_for_extraction() == []  # Статус переведено в extracted


def test_satellite_tiling_rejects_nodata_tiles(tmp_path: Path) -> None:
    db = StateDB(tmp_path / "state.db")
    img = np.zeros((640, 640, 3), dtype=np.uint8)
    # Лише верхня ліва чверть (320x320) містить текстурований ландшафт; інші 3 — чорні nodata
    img[0:320, 0:320] = _textured_frame(42, h=320, w=320)
    img_path = tmp_path / "sat_tile.png"
    cv2.imwrite(str(img_path), img)

    rec = RawAssetRecord(
        asset_id="sat_001", source_id="stac_test", platform="stac", external_post_id="s2_1",
        file_path=str(img_path), sha256_file="h2", duration_sec=0.0, width=640, height=640,
        target_cell_ids=["sat_nadir_field_summer_clean"],
    )
    db.register_asset(rec)
    pending = db.get_assets_for_extraction()

    res = process_raw_asset(
        pending[0], SensorType.SATELLITE_EO, max_frames=4,
        cfg=_test_extract_cfg(), db=db, frames_root=tmp_path / "frames",
    )
    assert res["saved"] == 1
    assert res["rej_black"] == 3


def test_static_osd_overlay_detection() -> None:
    clean_frames = [_textured_frame(i) for i in range(6)]
    osd_frames = []
    for f in clean_frames:
        copy = f.copy()
        cv2.putText(copy, "ALT 120M BAT 14.8V @CHANNEL", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
        osd_frames.append(copy)

    assert estimate_static_overlay_ratio(clean_frames) < 0.002
    assert estimate_static_overlay_ratio(osd_frames) > 0.005