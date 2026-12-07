import hashlib
import json
import logging
import os
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional

from src.schemas import (
    BackgroundClass,
    CoverageMatrixConfig,
    ExportConfig,
    HandoffManifestRecord,
    SensorType,
)
from src.state_db import StateDB

logger = logging.getLogger(__name__)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def assign_group_split(
    split_group_id: str, ratios: dict[str, float]
) -> Literal["train", "val", "test"]:
    """Детермінований груповий спліт за SHA-256: усі кадри одного відео йдуть в один спліт."""
    digest = hashlib.sha256(split_group_id.encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:8], "big") / float(1 << 64)
    train_cut = ratios["train"]
    val_cut = train_cut + ratios["val"]
    if bucket < train_cut:
        return "train"
    if bucket < val_cut:
        return "val"
    return "test"


def is_deterministic_qa_sample(frame_id: str, ratio: float) -> bool:
    if ratio <= 0.0:
        return False
    if ratio >= 1.0:
        return True
    digest = hashlib.sha256(f"qa_audit:{frame_id}".encode("utf-8")).digest()
    return (int.from_bytes(digest[:8], "big") / float(1 << 64)) < ratio


def _materialize_image(src: Path, dst: Path, copy_mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if copy_mode == "hardlink":
        if dst.exists():
            dst.unlink()
        os.link(src, dst)
    else:
        shutil.copy2(src, dst)


def _build_label_studio_task(
    rec: HandoffManifestRecord, release_id: str, image_prefix: str
) -> dict:
    prefix = image_prefix.rstrip("/")
    rel_under_root = f"{release_id}/{rec.rel_image_path}"
    image_uri = f"{prefix}/{rel_under_root}" if not prefix.endswith("?d=") else f"{prefix}{rel_under_root}"
    return {
        "data": {"image": image_uri},
        "meta": {
            "release_id": rec.release_id,
            "frame_id": rec.frame_id,
            "asset_id": rec.asset_id,
            "source_id": rec.source_id,
            "split_group_id": rec.split_group_id,
            "recommended_split": rec.recommended_split,
            "quality_tier": rec.quality_tier,
            "route": rec.route,
            "qa_audit_sample": rec.qa_audit_sample,
            "sensor_type": rec.sensor_type.value,
            "background_class": rec.background_class.value,
            "assigned_cell_id": rec.assigned_cell_id,
            "predicted_biome": rec.predicted_biome,
            "predicted_season": rec.predicted_season,
            "aerial_score": rec.aerial_score,
            "osd_risk_flag": rec.osd_risk_flag,
            "source_tier": rec.source_tier,
            "sha256_frame": rec.sha256_frame,
        },
    }


def run_handoff_export(
    db: StateDB,
    matrix_cfg: CoverageMatrixConfig,
    cfg: ExportConfig,
    release_id: str,
    exports_root: Path,
    only_new: bool = False,
    source_id: Optional[str] = None,
    dry_run: bool = True,
) -> dict:
    release_dir = exports_root / release_id
    if not dry_run:
        if db.export_release_exists(release_id):
            raise FileExistsError(f"Release '{release_id}' already exists in ops_state.db")
        if release_dir.exists():
            raise FileExistsError(f"Export directory already exists: {release_dir}")

    candidates = db.get_frames_for_export(only_new=only_new, source_id=source_id)
    cells_by_id = {c.cell_id: c for c in matrix_cfg.cells}

    records: list[HandoffManifestRecord] = []
    source_paths: dict[str, Path] = {}
    missing_files = 0

    for row in candidates:
        src_path = Path(row["file_path"])
        if not src_path.exists():
            missing_files += 1
            logger.warning("Skipping missing vlm_clean frame on disk: %s", src_path)
            continue

        cell = cells_by_id.get(row["assigned_cell_id"]) if row["assigned_cell_id"] else None
        bg_class = cell.background_class if cell else BackgroundClass.CLEAN_TERRAIN
        osd_flag = bool(row["osd_risk_flag"])
        aerial_score = float(row["aerial_score"])

        is_tier1 = (
            bg_class == BackgroundClass.CLEAN_TERRAIN
            and not osd_flag
            and aerial_score >= cfg.tier1_min_aerial_score
        )
        quality_tier: Literal["tier_1", "tier_2"] = "tier_1" if is_tier1 else "tier_2"
        qa_sample = is_tier1 and is_deterministic_qa_sample(row["frame_id"], cfg.clean_qa_sample_ratio)
        route: Literal["direct_release_negative", "label_studio_batch"] = (
            "label_studio_batch" if (quality_tier == "tier_2" or qa_sample) else "direct_release_negative"
        )

        split_group_id = f"{row['source_id']}:{row['asset_id']}"
        rec_split = assign_group_split(split_group_id, cfg.split_ratios)

        rel_img = f"images/{bg_class.value}/{row['frame_id']}.jpg"
        rel_lbl = (
            f"labels_obb_empty/{row['frame_id']}.txt"
            if (cfg.create_empty_obb_labels and route == "direct_release_negative")
            else None
        )

        rec = HandoffManifestRecord(
            release_id=release_id,
            frame_id=row["frame_id"],
            asset_id=row["asset_id"],
            source_id=row["source_id"],
            platform=row["platform"],
            source_tier=row["source_tier"],
            split_group_id=split_group_id,
            recommended_split=rec_split,
            cluster_id=row["cluster_id"],
            rel_image_path=rel_img,
            rel_label_path=rel_lbl,
            sha256_frame=row["sha256_frame"],
            width=int(row["width"]),
            height=int(row["height"]),
            sensor_type=SensorType(row["sensor_type"]),
            background_class=bg_class,
            assigned_cell_id=row["assigned_cell_id"],
            predicted_biome=row["predicted_biome"],
            predicted_season=row["predicted_season"],
            quality_tier=quality_tier,
            route=route,
            qa_audit_sample=qa_sample,
            aerial_score=round(aerial_score, 4),
            laplacian_var=round(float(row["laplacian_var"]), 2),
            osd_risk_flag=osd_flag,
            osd_static_ratio=round(float(row["osd_static_ratio"]), 5),
            detected_objects=row["detected_objects"],
        )
        records.append(rec)
        source_paths[rec.frame_id] = src_path

    tier_counts = Counter(r.quality_tier for r in records)
    route_counts = Counter(r.route for r in records)
    split_counts = Counter(r.recommended_split for r in records)
    cell_counts = Counter(r.assigned_cell_id or "unassigned" for r in records)
    sensor_counts = Counter(r.sensor_type.value for r in records)

    stats = {
        "release_id": release_id,
        "total_exported": len(records),
        "missing_files": missing_files,
        "tier_1": tier_counts["tier_1"],
        "tier_2": tier_counts["tier_2"],
        "direct_release_negative": route_counts["direct_release_negative"],
        "label_studio_batch": route_counts["label_studio_batch"],
        "splits": dict(split_counts),
        "export_dir": str(release_dir),
    }

    if dry_run or not records:
        return stats

    release_dir.mkdir(parents=True, exist_ok=False)
    ls_tasks: list[dict] = []

    for rec in records:
        _materialize_image(source_paths[rec.frame_id], release_dir / rec.rel_image_path, cfg.copy_mode)
        if rec.rel_label_path:
            lbl_path = release_dir / rec.rel_label_path
            lbl_path.parent.mkdir(parents=True, exist_ok=True)
            lbl_path.write_text("", encoding="utf-8")
        if rec.route == "label_studio_batch":
            ls_tasks.append(_build_label_studio_task(rec, release_id, cfg.label_studio_image_prefix))

    # 1. Канонічний manifest.jsonl для data_ops_lab
    manifest_path = release_dir / "manifest.jsonl"
    with open(manifest_path, "w", encoding="utf-8") as mf:
        for rec in records:
            mf.write(rec.model_dump_json() + "\n")
    manifest_sha = _sha256_file(manifest_path)

    # 2. Готовий JSON для імпорту в Label Studio (+ нарізка на батчі під анотаторів)
    ls_combined_path = release_dir / "label_studio_tasks.json"
    ls_combined_path.write_text(json.dumps(ls_tasks, indent=2, ensure_ascii=False), encoding="utf-8")

    batch_files: list[str] = []
    if ls_tasks:
        batches_dir = release_dir / "label_studio_batches"
        batches_dir.mkdir(parents=True, exist_ok=True)
        chunk_sz = cfg.label_studio_max_batch_size
        for b_idx, start in enumerate(range(0, len(ls_tasks), chunk_sz), start=1):
            b_rel = f"label_studio_batches/batch_{b_idx:03d}.json"
            (release_dir / b_rel).write_text(
                json.dumps(ls_tasks[start : start + chunk_sz], indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            batch_files.append(b_rel)

    # 3. Зведений паспорт експорту export_summary.json
    summary = {
        "schema_version": "osint_handoff_v1",
        "release_id": release_id,
        "dataset_version": matrix_cfg.dataset_version,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "only_new_mode": only_new,
        "manifest_sha256": manifest_sha,
        "total_frames": len(records),
        "unique_split_groups": len({r.split_group_id for r in records}),
        "by_quality_tier": dict(tier_counts),
        "by_route": dict(route_counts),
        "by_split": dict(split_counts),
        "by_sensor": dict(sensor_counts),
        "by_cell_id": dict(cell_counts),
        "label_studio_batch_files": batch_files,
        "coverage_matrix_snapshot": {
            c.cell_id: {
                "target": c.target_frames,
                "in_this_export": cell_counts.get(c.cell_id, 0),
                "background_class": c.background_class.value,
            }
            for c in matrix_cfg.cells
        },
    }
    (release_dir / "export_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 4. Реєстрація релізу в ops_state.db
    db.register_export_batch(
        release_id=release_id,
        export_dir=str(release_dir),
        total_frames=len(records),
        tier1_count=tier_counts["tier_1"],
        tier2_count=tier_counts["tier_2"],
        ls_tasks_count=len(ls_tasks),
        manifest_sha256=manifest_sha,
        items=[(r.frame_id, r.quality_tier, r.route, r.recommended_split) for r in records],
    )

    stats["manifest_sha256"] = manifest_sha
    stats["ls_batches"] = len(batch_files)
    return stats