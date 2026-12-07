import hashlib
import logging
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from src.harvesters.telegram_harvester import sha256_file
from src.schemas import (
    ExtractedFrameRecord,
    ExtractionConfig,
    SensorQualityGate,
    SensorType,
)
from src.state_db import StateDB

logger = logging.getLogger(__name__)
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def make_frame_id(asset_id: str, seq_idx: int) -> str:
    raw = f"{asset_id}:f{seq_idx:05d}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:24]


def compute_ssim_gray(gray1: np.ndarray, gray2: np.ndarray) -> float:
    """Швидкий SSIM (Wang et al.) на зменшених grayscale-кадрах без scikit-image."""
    size = (256, 144)
    i1 = cv2.resize(gray1, size, interpolation=cv2.INTER_AREA).astype(np.float64)
    i2 = cv2.resize(gray2, size, interpolation=cv2.INTER_AREA).astype(np.float64)

    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2

    mu1 = cv2.GaussianBlur(i1, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(i2, (11, 11), 1.5)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2

    sigma1_sq = cv2.GaussianBlur(i1 * i1, (11, 11), 1.5) - mu1_sq
    sigma2_sq = cv2.GaussianBlur(i2 * i2, (11, 11), 1.5) - mu2_sq
    sigma12 = cv2.GaussianBlur(i1 * i2, (11, 11), 1.5) - mu1_mu2

    num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    ssim_map = num / np.maximum(den, 1e-12)
    return float(np.clip(np.mean(ssim_map), -1.0, 1.0))


def crop_black_borders(frame: np.ndarray, threshold: int = 12) -> tuple[np.ndarray, bool]:
    """Обрізає чорні рамки letterbox/pillarbox, не чіпаючи темні нічні сцени."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    mask = gray > threshold
    coords = np.argwhere(mask)
    if coords.size == 0:
        return frame, False

    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0) + 1
    orig_h, orig_w = frame.shape[:2]
    crop_h, crop_w = y1 - y0, x1 - x0

    # Застосовуємо кроп лише якщо відсікається помітна рамка (>2%) і лишається >50% площі
    area_ratio = (crop_h * crop_w) / float(orig_h * orig_w)
    if area_ratio >= 0.98 or area_ratio < 0.50:
        return frame, False
    return frame[y0:y1, x0:x1], True


def apply_border_crop(frame: np.ndarray, pct: float) -> tuple[np.ndarray, bool]:
    """Зрізає верхню та нижню смуги (наприклад, для видалення OSD/телеметрії)."""
    if pct <= 0.0:
        return frame, False
    h, _ = frame.shape[:2]
    margin = int(h * pct)
    if margin <= 0 or (h - 2 * margin) < 64:
        return frame, False
    return frame[margin : h - margin, :], True


def estimate_static_overlay_ratio(sample_bgr_frames: list[np.ndarray]) -> float:
    """
    Виявляє статичні логотипи, титри та OSD навіть у відео зі склейками:
    перевіряє сталість пікселів у 65-му перцентилі відхилень від медіани
    та локальний контраст щодо 7x7 розмиття (ловить тонкі шрифти й логотипи).
    """
    if len(sample_bgr_frames) < 4:
        return 0.0

    grays = [
        cv2.resize(
            cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (320, 180), interpolation=cv2.INTER_AREA
        ).astype(np.float32)
        for f in sample_bgr_frames
    ]
    stack = np.stack(grays, axis=0)
    median_img = np.median(stack, axis=0).astype(np.float32)
    p65_dev = np.percentile(np.abs(stack - median_img), 65, axis=0)

    local_bg = cv2.GaussianBlur(median_img, (7, 7), 0)
    local_contrast = np.abs(median_img - local_bg)

    static_sharp_mask = (p65_dev < 4.0) & (local_contrast > 25.0)
    return float(np.mean(static_sharp_mask))

def has_pillarbox_bars(gray: np.ndarray, side_pct: float = 0.12) -> bool:
    """Виявляє суцільні цифрові чорні смуги зліва і справа (вертикальні вставки 9:16)."""
    w = gray.shape[1]
    band = max(8, int(w * side_pct))
    left = gray[:, :band]
    right = gray[:, w - band :]
    center = gray[:, band : w - band]

    left_black = float(np.mean(left)) < 5.0 and float(np.std(left)) < 3.0
    right_black = float(np.mean(right)) < 5.0 and float(np.std(right)) < 3.0
    center_visible = float(np.mean(center)) > 15.0
    return left_black and right_black and center_visible

def evaluate_frame_quality(
    frame: np.ndarray, gate: SensorQualityGate, min_res: int
) -> tuple[bool, str, float, float]:
    h, w = frame.shape[:2]
    if min(h, w) < min_res:
        return False, "rej_res", 0.0, 0.0

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    brightness = float(np.mean(gray))
    if not (gate.min_brightness <= brightness <= gate.max_brightness):
        return False, "rej_exposure", 0.0, brightness

    if has_pillarbox_bars(gray):
        return False, "rej_pillarbox", 0.0, brightness

    contrast_std = float(np.std(gray))
    if contrast_std < gate.min_contrast_std:
        return False, "rej_flat", 0.0, brightness

    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if lap_var < gate.min_laplacian_var:
        return False, "rej_blur", lap_var, brightness

    return True, "ok", lap_var, brightness


def _save_and_register_frame(
    frame: np.ndarray,
    asset: dict,
    sensor_type: SensorType,
    seq_idx: int,
    timestamp_sec: float,
    lap_var: float,
    brightness: float,
    ssim_prev: float,
    osd_risk: bool,
    osd_ratio: float,
    crop_applied: bool,
    out_dir: Path,
    cfg: ExtractionConfig,
    db: StateDB,
) -> bool:
    frame_id = make_frame_id(asset["asset_id"], seq_idx)
    out_path = out_dir / f"{frame_id}.jpg"
    ok = cv2.imwrite(str(out_path), frame, [cv2.IMWRITE_JPEG_QUALITY, cfg.jpeg_quality])
    if not ok or not out_path.exists():
        return False

    f_hash = sha256_file(out_path)
    if db.frame_hash_exists(f_hash):
        out_path.unlink(missing_ok=True)
        return False

    rec = ExtractedFrameRecord(
        frame_id=frame_id,
        asset_id=asset["asset_id"],
        source_id=asset["source_id"],
        sensor_type=sensor_type,
        timestamp_sec=round(timestamp_sec, 2),
        file_path=str(out_path),
        sha256_frame=f_hash,
        width=int(frame.shape[1]),
        height=int(frame.shape[0]),
        laplacian_var=round(lap_var, 2),
        brightness_mean=round(brightness, 2),
        ssim_prev=round(ssim_prev, 4),
        osd_risk_flag=osd_risk,
        osd_static_ratio=round(osd_ratio, 5),
        crop_applied=crop_applied,
        target_cell_ids=asset["target_cell_ids"],
    )
    db.register_extracted_frame(rec)
    return True


def extract_tiles_from_image(
    asset: dict,
    sensor_type: SensorType,
    max_frames: int,
    cfg: ExtractionConfig,
    db: StateDB,
    frames_root: Path,
) -> dict:
    stats = {"saved": 0, "rej_black": 0, "rej_blur": 0, "rej_exposure": 0, "rej_flat": 0, "rej_res": 0, "rej_dup": 0}
    img = cv2.imread(asset["file_path"])
    if img is None:
        logger.warning("Cannot read image: %s", asset["file_path"])
        return stats

    gate = cfg.sensor_gates[sensor_type]
    h, w = img.shape[:2]
    tile_sz = cfg.tile_size_px

    candidates: list[tuple[float, float, np.ndarray]] = []
    ys = list(range(0, max(1, h - tile_sz + 1), tile_sz)) if h >= tile_sz else [0]
    xs = list(range(0, max(1, w - tile_sz + 1), tile_sz)) if w >= tile_sz else [0]

    for y in ys:
        for x in xs:
            tile = img[y : min(y + tile_sz, h), x : min(x + tile_sz, w)]
            gray = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)
            if float(np.mean(gray < 10)) > cfg.tile_max_black_ratio:
                stats["rej_black"] += 1
                continue

            passed, reason, lap_var, brightness = evaluate_frame_quality(tile, gate, cfg.min_resolution_px)
            if not passed:
                stats[reason] = stats.get(reason, 0) + 1
                continue
            candidates.append((lap_var, brightness, tile))

    # Обираємо найінформативніші тайли в межах ліміту max_frames
    candidates.sort(key=lambda item: item[0], reverse=True)
    out_dir = frames_root / asset["source_id"] / asset["asset_id"]
    out_dir.mkdir(parents=True, exist_ok=True)

    for idx, (lap_var, brightness, tile) in enumerate(candidates[:max_frames]):
        saved = _save_and_register_frame(
            frame=tile, asset=asset, sensor_type=sensor_type, seq_idx=idx,
            timestamp_sec=0.0, lap_var=lap_var, brightness=brightness,
            ssim_prev=0.0, osd_risk=False, osd_ratio=0.0, crop_applied=False,
            out_dir=out_dir, cfg=cfg, db=db,
        )
        if saved:
            stats["saved"] += 1
        else:
            stats["rej_dup"] += 1

    return stats


def extract_frames_from_video(
    asset: dict,
    sensor_type: SensorType,
    max_frames: int,
    cfg: ExtractionConfig,
    db: StateDB,
    frames_root: Path,
) -> dict:
    stats = {
        "saved": 0, "rej_blur": 0, "rej_exposure": 0, "rej_flat": 0,
        "rej_res": 0, "rej_ssim": 0, "rej_dup": 0, "osd_risk": False, "osd_ratio": 0.0, "rej_pillarbox": 0
    }
    cap = cv2.VideoCapture(asset["file_path"])
    if not cap.isOpened():
        logger.warning("Cannot open video: %s", asset["file_path"])
        return stats

    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total_frames < 10:
            return stats

        start_idx = int(total_frames * cfg.intro_trim_pct)
        end_idx = max(start_idx + 1, int(total_frames * (1.0 - cfg.outro_trim_pct)))
        gate = cfg.sensor_gates[sensor_type]

        # Прохід 1: оцінка статичних вотермарок / OSD по 10 рівномірних кадрах
        osd_indices = np.linspace(start_idx, end_idx - 1, num=min(10, end_idx - start_idx), dtype=int)
        osd_samples: list[np.ndarray] = []
        for idx in osd_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ret, frame = cap.read()
            if ret and frame is not None:
                cropped, _ = crop_black_borders(frame)
                osd_samples.append(cropped)

        osd_ratio = estimate_static_overlay_ratio(osd_samples)
        osd_risk = osd_ratio >= cfg.osd_static_ratio_threshold
        stats["osd_ratio"] = round(osd_ratio, 4)
        stats["osd_risk"] = osd_risk

        # Прохід 2: темпоральне бакетування по всій довжині активної частини відео
        bucket_edges = np.linspace(start_idx, end_idx, num=max_frames + 1, dtype=int)
        out_dir = frames_root / asset["source_id"] / asset["asset_id"]
        out_dir.mkdir(parents=True, exist_ok=True)

        last_accepted_gray: Optional[np.ndarray] = None
        seq_counter = 0

        for b_idx in range(max_frames):
            b_start, b_end = int(bucket_edges[b_idx]), int(bucket_edges[b_idx + 1])
            if b_end <= b_start:
                continue

            probe_indices = np.linspace(b_start, b_end - 1, num=min(cfg.probes_per_bucket, b_end - b_start), dtype=int)
            best_candidate: Optional[tuple[float, float, float, bool, np.ndarray]] = None

            for f_idx in probe_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(f_idx))
                ret, raw_frame = cap.read()
                if not ret or raw_frame is None:
                    continue

                proc_frame, lb_cropped = crop_black_borders(raw_frame)
                proc_frame, border_cropped = apply_border_crop(proc_frame, gate.border_crop_pct)
                crop_flag = lb_cropped or border_cropped

                passed, reason, lap_var, brightness = evaluate_frame_quality(
                    proc_frame, gate, cfg.min_resolution_px
                )
                if not passed:
                    stats[reason] = stats.get(reason, 0) + 1
                    continue

                if best_candidate is None or lap_var > best_candidate[0]:
                    ts = float(f_idx) / float(fps)
                    best_candidate = (lap_var, brightness, ts, crop_flag, proc_frame)

            if best_candidate is None:
                continue

            lap_var, brightness, ts, crop_flag, best_frame = best_candidate
            cur_gray = cv2.cvtColor(best_frame, cv2.COLOR_BGR2GRAY)
            ssim_val = 0.0
            if last_accepted_gray is not None:
                ssim_val = compute_ssim_gray(last_accepted_gray, cur_gray)
                if ssim_val > gate.max_ssim_similarity:
                    stats["rej_ssim"] += 1
                    continue

            saved = _save_and_register_frame(
                frame=best_frame, asset=asset, sensor_type=sensor_type,
                seq_idx=seq_counter, timestamp_sec=ts, lap_var=lap_var,
                brightness=brightness, ssim_prev=ssim_val, osd_risk=osd_risk,
                osd_ratio=osd_ratio, crop_applied=crop_flag,
                out_dir=out_dir, cfg=cfg, db=db,
            )
            if saved:
                last_accepted_gray = cur_gray
                seq_counter += 1
                stats["saved"] += 1
            else:
                stats["rej_dup"] += 1
    finally:
        cap.release()

    return stats


def process_raw_asset(
    asset: dict,
    sensor_type: SensorType,
    max_frames: int,
    cfg: ExtractionConfig,
    db: StateDB,
    frames_root: Path,
) -> dict:
    path = Path(asset["file_path"])
    if not path.exists():
        logger.warning("Raw asset file missing on disk: %s", path)
        return {"saved": 0, "error": "missing_file"}

    if path.suffix.lower() in IMAGE_EXTS:
        res = extract_tiles_from_image(asset, sensor_type, max_frames, cfg, db, frames_root)
    else:
        res = extract_frames_from_video(asset, sensor_type, max_frames, cfg, db, frames_root)

    new_status = "extracted" if res.get("saved", 0) > 0 else "rejected_quality"
    db.update_asset_status(asset["asset_id"], new_status)
    return res

