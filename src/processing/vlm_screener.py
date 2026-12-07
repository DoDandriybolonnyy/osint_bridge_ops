import logging
import math
from pathlib import Path
from typing import Optional, Protocol

import numpy as np
from PIL import Image

from src.schemas import (
    BackgroundClass,
    CoverageCell,
    CoverageMatrixConfig,
    ScreeningConfig,
    SensorType,
)
from src.state_db import StateDB

logger = logging.getLogger(__name__)


class TextAndImageEncoder(Protocol):
    device: str

    def encode_texts(self, prompts: list[str]) -> np.ndarray:
        """Повертає L2-нормалізовану матрицю float32 форми (M, D)."""
        ...

    def encode_image(self, image_path: Path) -> np.ndarray:
        """Запасний шлях, якщо кадр пройшов dedup із --no-embeddings."""
        ...


class ObjectDetector(Protocol):
    def detect(self, image_path: Path) -> list[dict]:
        """Повертає список {'label': str, 'conf': float, 'area_ratio': float}."""
        ...


class OpenCLIPZeroShotEncoder:
    def __init__(self, model_name: str, pretrained: str) -> None:
        import open_clip
        import torch

        self._torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info("Loading OpenCLIP %s (%s) for screening on %s...", model_name, pretrained, self.device)
        model, _, preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained
        )
        model.eval().to(self.device)
        self._model = model
        self._preprocess = preprocess
        self._tokenizer = open_clip.get_tokenizer(model_name)

    def encode_texts(self, prompts: list[str]) -> np.ndarray:
        torch = self._torch
        with torch.no_grad():
            tokens = self._tokenizer(prompts).to(self.device)
            feats = self._model.encode_text(tokens)
            feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            return feats.detach().cpu().numpy().astype(np.float32)

    def encode_image(self, image_path: Path) -> np.ndarray:
        torch = self._torch
        with torch.no_grad(), Image.open(image_path) as im:
            t = self._preprocess(im.convert("RGB")).unsqueeze(0).to(self.device)
            feats = self._model.encode_image(t)
            feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            return feats[0].detach().cpu().numpy().astype(np.float32)


class UltralyticsObjectDetector:
    def __init__(self, model_name: str, conf_threshold: float, imgsz: int) -> None:
        import torch
        from ultralytics import YOLO

        self._device = 0 if torch.cuda.is_available() else "cpu"
        self._conf = conf_threshold
        self._imgsz = imgsz
        logger.info("Loading Ultralytics detector %s on %s...", model_name, self._device)
        self._model = YOLO(model_name)

    def detect(self, image_path: Path) -> list[dict]:
        results = self._model.predict(
            source=str(image_path),
            conf=self._conf,
            imgsz=self._imgsz,
            device=self._device,
            verbose=False,
        )
        detections: list[dict] = []
        if not results:
            return detections

        res = results[0]
        h, w = res.orig_shape
        img_area = float(max(1, h * w))
        names = res.names

        for box in res.boxes:
            cls_idx = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            area_ratio = max(0.0, (x2 - x1) * (y2 - y1)) / img_area
            detections.append(
                {
                    "label": str(names[cls_idx]).lower(),
                    "conf": round(conf, 4),
                    "area_ratio": round(area_ratio, 4),
                }
            )
        return detections


def _softmax_array(logits: np.ndarray, temperature: float) -> np.ndarray:
    scaled = logits / max(temperature, 1e-6)
    shifted = scaled - float(np.max(scaled))
    exps = np.exp(shifted)
    return exps / float(np.sum(exps))


def _binary_softmax(pos_sim: float, neg_sim: float, temperature: float) -> float:
    a = pos_sim / max(temperature, 1e-6)
    b = neg_sim / max(temperature, 1e-6)
    m = max(a, b)
    ea = math.exp(a - m)
    eb = math.exp(b - m)
    return float(ea / (ea + eb))


def _resolve_assigned_cell(
    sensor_type: SensorType,
    pred_biome: str,
    pred_season: str,
    target_cell_ids: list[str],
    cells_by_id: dict[str, CoverageCell],
    all_cells: list[CoverageCell],
) -> Optional[CoverageCell]:
    """
    Підбирає комірку матриці покриття:
    1) точний збіг (sensor, predicted_biome, predicted_season) серед усієї матриці;
    2) збіг за predicted_biome серед цільових комірок відео;
    3) fallback на першу валідну цільову комірку з реєстру джерела.
    """
    for cell in all_cells:
        if (
            cell.sensor_type == sensor_type
            and cell.biome.value == pred_biome
            and cell.season.value == pred_season
        ):
            return cell

    for cid in target_cell_ids:
        cell = cells_by_id.get(cid)
        if cell and cell.sensor_type == sensor_type and cell.biome.value == pred_biome:
            return cell

    for cid in target_cell_ids:
        cell = cells_by_id.get(cid)
        if cell:
            return cell
    return None


def run_screening(
    db: StateDB,
    matrix_cfg: CoverageMatrixConfig,
    cfg: ScreeningConfig,
    source_id: Optional[str] = None,
    encoder: Optional[TextAndImageEncoder] = None,
    detector: Optional[ObjectDetector] = None,
    dry_run: bool = True,
) -> dict:
    pending = db.get_frames_for_screening(source_id=source_id)
    stats = {
        "pending": len(pending),
        "vlm_clean": 0,
        "rej_non_aerial": 0,
        "rej_contamination": 0,
        "rej_closeup": 0,
        "missing_file": 0,
    }
    if not pending or dry_run:
        return stats

    active_encoder = encoder or OpenCLIPZeroShotEncoder(cfg.clip_model, cfg.clip_pretrained)
    active_detector = detector
    if cfg.detector.enabled and active_detector is None:
        active_detector = UltralyticsObjectDetector(
            cfg.detector.model_name, cfg.detector.conf_threshold, cfg.detector.imgsz
        )

    # Одноразове кодування всіх текстових груп
    pos_vecs = active_encoder.encode_texts(cfg.positive_prompts)
    neg_keys = list(cfg.negative_prompts.keys())
    neg_vecs = active_encoder.encode_texts([cfg.negative_prompts[k] for k in neg_keys])

    biome_keys = [b.value for b in cfg.biome_prompts.keys()]
    biome_vecs = active_encoder.encode_texts([cfg.biome_prompts[b] for b in cfg.biome_prompts.keys()])

    season_keys = [s.value for s in cfg.season_prompts.keys()]
    season_vecs = active_encoder.encode_texts([cfg.season_prompts[s] for s in cfg.season_prompts.keys()])

    cells_by_id = {c.cell_id: c for c in matrix_cfg.cells}
    skip_sensor_vals = {s.value for s in cfg.detector.skip_sensors}
    forbidden_clean = {c.lower() for c in cfg.detector.forbidden_classes_clean}
    forbidden_hardneg = {c.lower() for c in cfg.detector.forbidden_classes_hardneg}

    for fr in pending:
        fpath = Path(fr["file_path"])
        if not fpath.exists():
            stats["missing_file"] += 1
            logger.warning("Frame missing on disk: %s", fpath)
            continue

        # 1. Вектор зображення (беремо готовий із Кроку 4 або дораховуємо як fallback)
        if fr["embedding_blob"]:
            vec = np.frombuffer(fr["embedding_blob"], dtype=np.float32)
            norm = float(np.linalg.norm(vec))
            if norm > 1e-12:
                vec = vec / norm
        else:
            vec = active_encoder.encode_image(fpath)

        # 2. Domain Gate: аерозйомка/супутник vs влог/слайд/UI/люди з землі
        pos_max = float(np.max(pos_vecs @ vec))
        neg_sims = neg_vecs @ vec
        neg_idx = int(np.argmax(neg_sims))
        neg_max = float(neg_sims[neg_idx])
        top_neg_tag = neg_keys[neg_idx]

        aerial_score = _binary_softmax(pos_max, neg_max, cfg.softmax_temperature)

        # 3. Автотегування біому і сезону
        biome_probs = _softmax_array(biome_vecs @ vec, cfg.softmax_temperature)
        b_idx = int(np.argmax(biome_probs))
        pred_biome, biome_conf = biome_keys[b_idx], float(biome_probs[b_idx])

        season_probs = _softmax_array(season_vecs @ vec, cfg.softmax_temperature)
        s_idx = int(np.argmax(season_probs))
        pred_season, season_conf = season_keys[s_idx], float(season_probs[s_idx])

        if aerial_score < cfg.min_aerial_score:
            db.save_screening_decision(
                frame_id=fr["frame_id"],
                passed=False,
                aerial_score=round(aerial_score, 4),
                reject_reason=f"non_aerial:{top_neg_tag}",
                predicted_biome=pred_biome,
                biome_conf=round(biome_conf, 4),
                predicted_season=pred_season,
                season_conf=round(season_conf, 4),
                detected_objects=[],
                max_det_area_ratio=0.0,
                assigned_cell_id=None,
            )
            stats["rej_non_aerial"] += 1
            continue

        # 4. Прив'язка до комірки матриці
        sensor_enum = SensorType(fr["sensor_type"])
        assigned_cell = _resolve_assigned_cell(
            sensor_type=sensor_enum,
            pred_biome=pred_biome,
            pred_season=pred_season,
            target_cell_ids=fr["target_cell_ids"],
            cells_by_id=cells_by_id,
            all_cells=matrix_cfg.cells,
        )
        assigned_cell_id = assigned_cell.cell_id if assigned_cell else None

        # 5. Target Contamination Gate (YOLO)
        detections: list[dict] = []
        max_area = 0.0
        reject_reason: Optional[str] = None

        if active_detector is not None and fr["sensor_type"] not in skip_sensor_vals:
            detections = active_detector.detect(fpath)
            if detections:
                max_area = max(d["area_ratio"] for d in detections)

            # Крупний план будь-якого об'єкта (>25% кадру) не підходить для фону
            tracked_classes = forbidden_clean | forbidden_hardneg
            closeup = next(
                (
                 d for d in detections
                 if d["label"] in tracked_classes and d["area_ratio"] > cfg.detector.max_box_area_ratio
                ),
                None,
            )
            if closeup:
                reject_reason = f"closeup_object:{closeup['label']}"
                stats["rej_closeup"] += 1
            else:
                bg_class = (
                    assigned_cell.background_class
                    if assigned_cell
                    else BackgroundClass.CLEAN_TERRAIN
                )
                blocked_set = (
                    forbidden_clean
                    if bg_class == BackgroundClass.CLEAN_TERRAIN
                    else forbidden_hardneg
                )
                hit = next((d for d in detections if d["label"] in blocked_set), None)
                if hit:
                    prefix = "target_contamination" if bg_class == BackgroundClass.CLEAN_TERRAIN else "hardneg_forbidden"
                    reject_reason = f"{prefix}:{hit['label']}"
                    stats["rej_contamination"] += 1

        passed = reject_reason is None
        db.save_screening_decision(
            frame_id=fr["frame_id"],
            passed=passed,
            aerial_score=round(aerial_score, 4),
            reject_reason=reject_reason,
            predicted_biome=pred_biome,
            biome_conf=round(biome_conf, 4),
            predicted_season=pred_season,
            season_conf=round(season_conf, 4),
            detected_objects=detections,
            max_det_area_ratio=round(max_area, 4),
            assigned_cell_id=assigned_cell_id,
        )
        if passed:
            stats["vlm_clean"] += 1

    db.recompute_cell_progress()
    return stats