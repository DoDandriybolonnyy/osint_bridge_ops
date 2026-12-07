import json
from pathlib import Path
import pytest

from src.processing.exporter import run_handoff_export
from src.schemas import (
    Biome,
    CoverageCell,
    CoverageMatrixConfig,
    ExportConfig,
    ExtractedFrameRecord,
    RawAssetRecord,
    Season,
    SensorType,
)
from src.state_db import StateDB


def _test_matrix() -> CoverageMatrixConfig:
    return CoverageMatrixConfig(
        dataset_version="osint_bg_test",
        background_ratio_target=0.10,
        cells=[
            CoverageCell(
                cell_id="eo_forest_clean",
                priority="P0",
                sensor_type=SensorType.EO_DIGITAL,
                camera_angle="oblique_30_60",
                biome=Biome.FOREST_BELT,
                season=Season.WINTER_SNOW,
                background_class="clean_terrain",
                target_frames=100,
                max_frames_per_video=10,
            ),
            CoverageCell(
                cell_id="fpv_ruins_hardneg",
                priority="P0",
                sensor_type=SensorType.FPV_ANALOG,
                camera_angle="low_fpv",
                biome=Biome.URBAN_RUINS,
                season=Season.MUD_OFFSEASON,
                background_class="hard_negative",
                target_frames=100,
                max_frames_per_video=10,
            ),
        ],
    )


def _seed_screened_frame(
    db: StateDB,
    tmp_path: Path,
    asset_id: str,
    frame_id: str,
    sensor: SensorType,
    cell_id: str,
    passed: bool = True,
    aerial_score: float = 0.92,
    osd_flag: bool = False,
) -> None:
    if not db.external_post_exists("youtube", asset_id):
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
                target_cell_ids=[cell_id],
                status="extracted",
            )
        )
    fpath = tmp_path / f"{frame_id}.jpg"
    fpath.write_bytes(b"\xff\xd8\xff\xe0fake_jpeg")
    db.register_extracted_frame(
        ExtractedFrameRecord(
            frame_id=frame_id,
            asset_id=asset_id,
            source_id="yt_test",
            sensor_type=sensor,
            timestamp_sec=1.0,
            file_path=str(fpath),
            sha256_frame=f"fsha_{frame_id}",
            width=640,
            height=360,
            laplacian_var=320.0,
            brightness_mean=120.0,
            ssim_prev=0.0,
            osd_risk_flag=osd_flag,
            target_cell_ids=[cell_id],
        )
    )
    db.save_dedup_decision(
        frame_id=frame_id,
        sensor_type=sensor.value,
        phash_hex="0000000000000001",
        cluster_id=frame_id,
        dup_stage="unique",
        duplicate_of=None,
        similarity_score=0.0,
        embedding_blob=b"\x01" * 16,
    )
    db.save_screening_decision(
        frame_id=frame_id,
        passed=passed,
        aerial_score=aerial_score,
        reject_reason=None if passed else "non_aerial:ground_level",
        predicted_biome="forest_belt" if sensor == SensorType.EO_DIGITAL else "urban_ruins",
        biome_conf=0.9,
        predicted_season="winter_snow",
        season_conf=0.9,
        detected_objects=[],
        max_det_area_ratio=0.0,
        assigned_cell_id=cell_id if passed else None,
    )


def test_export_handoff_routing_group_splits_and_artifacts(tmp_path: Path) -> None:
    db = StateDB(tmp_path / "state.db")
    # Два чистих кадри з одного відео (один split_group_id) -> мають отримати однаковий split
    _seed_screened_frame(db, tmp_path, "vid_clean_01", "f_c1", SensorType.EO_DIGITAL, "eo_forest_clean", aerial_score=0.95)
    _seed_screened_frame(db, tmp_path, "vid_clean_01", "f_c2", SensorType.EO_DIGITAL, "eo_forest_clean", aerial_score=0.88)
    # Чистий кадр із OSD-ризиком -> потрапляє в tier_2 / label_studio_batch
    _seed_screened_frame(db, tmp_path, "vid_osd_02", "f_osd", SensorType.EO_DIGITAL, "eo_forest_clean", aerial_score=0.93, osd_flag=True)
    # Hard negative -> tier_2 / label_studio_batch
    _seed_screened_frame(db, tmp_path, "vid_fpv_03", "f_hn", SensorType.FPV_ANALOG, "fpv_ruins_hardneg", aerial_score=0.91)
    # Відхилений кадр -> НЕ має потрапити в експорт
    _seed_screened_frame(db, tmp_path, "vid_bad_04", "f_rej", SensorType.FPV_ANALOG, "fpv_ruins_hardneg", passed=False, aerial_score=0.30)

    cfg = ExportConfig(clean_qa_sample_ratio=0.0, label_studio_max_batch_size=1)
    exports_root = tmp_path / "exports"

    res = run_handoff_export(
        db=db,
        matrix_cfg=_test_matrix(),
        cfg=cfg,
        release_id="rel_v01",
        exports_root=exports_root,
        dry_run=False,
    )
    assert res["total_exported"] == 4
    assert res["tier_1"] == 2
    assert res["tier_2"] == 2
    assert res["direct_release_negative"] == 2
    assert res["label_studio_batch"] == 2
    assert res["ls_batches"] == 2

    rel_dir = exports_root / "rel_v01"
    lines = [json.loads(line) for line in (rel_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    by_fid = {item["frame_id"]: item for item in lines}

    assert "f_rej" not in by_fid
    # Захист від data leakage: обидва кадри vid_clean_01 в одному спліті
    assert by_fid["f_c1"]["split_group_id"] == by_fid["f_c2"]["split_group_id"]
    assert by_fid["f_c1"]["recommended_split"] == by_fid["f_c2"]["recommended_split"]

    # Перевірка порожніх OBB-лейблів для direct_release_negative
    assert (rel_dir / by_fid["f_c1"]["rel_label_path"]).exists()
    assert (rel_dir / by_fid["f_c1"]["rel_label_path"]).read_text(encoding="utf-8") == ""
    assert by_fid["f_hn"]["rel_label_path"] is None

    # Перевірка Label Studio tasks
    ls_tasks = json.loads((rel_dir / "label_studio_tasks.json").read_text(encoding="utf-8"))
    assert len(ls_tasks) == 2
    assert ls_tasks[0]["data"]["image"].startswith("/data/local-files/?d=rel_v01/images/")
    assert (rel_dir / "label_studio_batches" / "batch_001.json").exists()
    assert (rel_dir / "export_summary.json").exists()


def test_export_incremental_only_new_and_immutability(tmp_path: Path) -> None:
    db = StateDB(tmp_path / "state.db")
    _seed_screened_frame(db, tmp_path, "vid_01", "f1", SensorType.EO_DIGITAL, "eo_forest_clean")
    cfg = ExportConfig(clean_qa_sample_ratio=0.0)
    exports_root = tmp_path / "exports"

    res1 = run_handoff_export(db, _test_matrix(), cfg, "rel_v1", exports_root, dry_run=False)
    assert res1["total_exported"] == 1

    # Повторний запис у той самий release_id заблоковано
    with pytest.raises(FileExistsError):
        run_handoff_export(db, _test_matrix(), cfg, "rel_v1", exports_root, dry_run=False)

    # Інкрементальний експорт без нових кадрів повертає 0 і не створює порожній каталог
    res_empty = run_handoff_export(db, _test_matrix(), cfg, "rel_v2", exports_root, only_new=True, dry_run=False)
    assert res_empty["total_exported"] == 0
    assert not (exports_root / "rel_v2").exists()

    # Додаємо новий кадр -> only_new експортує лише його
    _seed_screened_frame(db, tmp_path, "vid_02", "f2", SensorType.FPV_ANALOG, "fpv_ruins_hardneg")
    res2 = run_handoff_export(db, _test_matrix(), cfg, "rel_v2", exports_root, only_new=True, dry_run=False)
    assert res2["total_exported"] == 1
    assert res2["tier_2"] == 1