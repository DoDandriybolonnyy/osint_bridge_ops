import sqlite3
from pathlib import Path

import pytest

from src.manage_ops import cmd_prune_raw, cmd_reextract, cmd_reject, cmd_status
from src.schemas import ExtractedFrameRecord, RawAssetRecord, SensorType
from src.state_db import StateDB


def _seed_asset_with_frame(
    db: StateDB,
    raw_root: Path,
    frames_root: Path,
    asset_id: str,
    source_id: str,
    ext_post_id: str,
    status: str = "extracted",
    create_raw: bool = True,
    create_frame: bool = True,
) -> tuple[Path, Path]:
    raw_dir = raw_root / source_id
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_path = raw_dir / f"{asset_id}.mp4"
    if create_raw:
        raw_path.write_bytes(b"fake-video-payload-" + asset_id.encode("utf-8"))

    rec = RawAssetRecord(
        asset_id=asset_id,
        source_id=source_id,
        platform="youtube",
        external_post_id=ext_post_id,
        file_path=str(raw_path),
        sha256_file=f"sha_raw_{asset_id}",
        duration_sec=45.0,
        width=1280,
        height=720,
        target_cell_ids=["fpv_analog_urban_mud_hardneg"],
        caption_excerpt=f"Sample video {ext_post_id}",
    )
    db.register_asset(rec)
    if status != "ingested":
        db.update_asset_status(asset_id, status)

    frame_dir = frames_root / source_id / asset_id
    frame_dir.mkdir(parents=True, exist_ok=True)
    frame_path = frame_dir / f"{asset_id}_f0.jpg"
    if create_frame:
        frame_path.write_bytes(b"fake-jpeg-frame")
        frame_rec = ExtractedFrameRecord(
            frame_id=f"frm_{asset_id[:10]}",
            asset_id=asset_id,
            source_id=source_id,
            sensor_type=SensorType.FPV_ANALOG,
            timestamp_sec=5.0,
            file_path=str(frame_path),
            sha256_frame=f"sha_frm_{asset_id}",
            width=1280,
            height=720,
            laplacian_var=180.5,
            brightness_mean=115.0,
            ssim_prev=0.45,
            osd_risk_flag=False,
            osd_static_ratio=0.0,
            crop_applied=True,
            target_cell_ids=["fpv_analog_urban_mud_hardneg"],
        )
        db.register_extracted_frame(frame_rec)

    return raw_path, frame_path


def _fetch_status_and_frame_count(db_path: Path, asset_id: str) -> tuple[str | None, int]:
    conn = sqlite3.connect(db_path)
    row = conn.execute(
        "SELECT status FROM raw_assets WHERE asset_id = ?", (asset_id,)
    ).fetchone()
    f_cnt = conn.execute(
        "SELECT COUNT(*) FROM extracted_frames WHERE asset_id = ?", (asset_id,)
    ).fetchone()[0]
    conn.close()
    return (row[0] if row else None), int(f_cnt)


def test_reject_dry_run_makes_no_changes(tmp_path: Path) -> None:
    db_path = tmp_path / "ops_state.db"
    raw_root = tmp_path / "raw"
    frames_root = tmp_path / "frames"
    db = StateDB(db_path)

    raw_path, frame_path = _seed_asset_with_frame(
        db, raw_root, frames_root, "aa1122334455", "yt_fpv", "vid_1"
    )

    cmd_reject(
        db_path=db_path,
        frames_root=frames_root,
        prefixes=["aa1122"],
        source_id=None,
        keep_raw=False,
        execute=False,
    )

    assert raw_path.exists()
    assert frame_path.exists()
    status, f_cnt = _fetch_status_and_frame_count(db_path, "aa1122334455")
    assert status == "extracted"
    assert f_cnt == 1


def test_reject_execute_blacklists_and_blocks_redownload(tmp_path: Path) -> None:
    db_path = tmp_path / "ops_state.db"
    raw_root = tmp_path / "raw"
    frames_root = tmp_path / "frames"
    db = StateDB(db_path)

    bad_raw, bad_frame = _seed_asset_with_frame(
        db, raw_root, frames_root, "aa1122334455", "yt_thermal", "yt_bad_01"
    )
    good_raw, good_frame = _seed_asset_with_frame(
        db, raw_root, frames_root, "bb3344556677", "yt_thermal", "yt_good_02"
    )

    cmd_reject(
        db_path=db_path,
        frames_root=frames_root,
        prefixes=["aa1122"],
        source_id=None,
        keep_raw=False,
        execute=True,
    )

    # Бракований актив: файли й кадри видалені, але Tombstone-запис у БД лишився
    assert not bad_raw.exists()
    assert not bad_frame.exists()
    assert not bad_frame.parent.exists()
    bad_status, bad_frames = _fetch_status_and_frame_count(db_path, "aa1122334455")
    assert bad_status == "rejected_audit"
    assert bad_frames == 0

    # Захист від повторного скачування блеклістом
    assert db.external_post_exists("youtube", "yt_bad_01") is True
    assert db.post_exists("youtube", "yt_thermal", "yt_bad_01") is True

    # Хороший актив не зачеплено
    assert good_raw.exists()
    assert good_frame.exists()
    good_status, good_frames = _fetch_status_and_frame_count(db_path, "bb3344556677")
    assert good_status == "extracted"
    assert good_frames == 1


def test_reject_keep_raw_preserves_video_file(tmp_path: Path) -> None:
    db_path = tmp_path / "ops_state.db"
    raw_root = tmp_path / "raw"
    frames_root = tmp_path / "frames"
    db = StateDB(db_path)

    raw_path, frame_path = _seed_asset_with_frame(
        db, raw_root, frames_root, "cc5566778899", "yt_fpv", "yt_keep_01"
    )

    cmd_reject(
        db_path=db_path,
        frames_root=frames_root,
        prefixes=["cc5566"],
        source_id=None,
        keep_raw=True,
        execute=True,
    )

    assert raw_path.exists()
    assert not frame_path.exists()
    status, f_cnt = _fetch_status_and_frame_count(db_path, "cc5566778899")
    assert status == "rejected_audit"
    assert f_cnt == 0


def test_reject_prefix_validation_short_and_ambiguous(tmp_path: Path) -> None:
    db_path = tmp_path / "ops_state.db"
    raw_root = tmp_path / "raw"
    frames_root = tmp_path / "frames"
    db = StateDB(db_path)

    _seed_asset_with_frame(db, raw_root, frames_root, "abcdef111111", "yt_fpv", "v1")
    _seed_asset_with_frame(db, raw_root, frames_root, "abcdef222222", "yt_fpv", "v2")

    with pytest.raises(ValueError, match="too short"):
        cmd_reject(db_path, frames_root, ["abc"], None, False, execute=False)

    with pytest.raises(ValueError, match="Ambiguous prefix"):
        cmd_reject(db_path, frames_root, ["abcdef"], None, False, execute=False)


def test_reextract_resets_valid_and_skips_missing_raw(tmp_path: Path) -> None:
    db_path = tmp_path / "ops_state.db"
    raw_root = tmp_path / "raw"
    frames_root = tmp_path / "frames"
    db = StateDB(db_path)

    raw_ok, frame_ok = _seed_asset_with_frame(
        db, raw_root, frames_root, "dd1111222233", "yt_fpv", "v_ok", status="extracted", create_raw=True
    )
    _, frame_missing_raw = _seed_asset_with_frame(
        db, raw_root, frames_root, "ee4444555566", "yt_fpv", "v_no_raw", status="extracted", create_raw=False
    )

    cmd_reextract(
        db_path=db_path,
        frames_root=frames_root,
        prefixes=None,
        source_id="yt_fpv",
        execute=True,
    )

    # Актив із наявним сирим відео повернуто в чергу ingested, старі кадри очищено
    assert raw_ok.exists()
    assert not frame_ok.exists()
    st_ok, cnt_ok = _fetch_status_and_frame_count(db_path, "dd1111222233")
    assert st_ok == "ingested"
    assert cnt_ok == 0
    pending_ids = [a["asset_id"] for a in db.get_assets_for_extraction()]
    assert pending_ids == ["dd1111222233"]

    # Актив без сирого відео на диску безпечно пропущено (кадри збережені)
    assert frame_missing_raw.exists()
    st_miss, cnt_miss = _fetch_status_and_frame_count(db_path, "ee4444555566")
    assert st_miss == "extracted"
    assert cnt_miss == 1


def test_prune_raw_removes_only_selected_statuses_and_keeps_lineage(tmp_path: Path) -> None:
    db_path = tmp_path / "ops_state.db"
    raw_root = tmp_path / "raw"
    frames_root = tmp_path / "frames"
    db = StateDB(db_path)

    raw_rej, _ = _seed_asset_with_frame(
        db, raw_root, frames_root, "ff1111111111", "yt_th", "v_rej", status="rejected_audit", create_frame=False
    )
    raw_ext, frame_ext = _seed_asset_with_frame(
        db, raw_root, frames_root, "ff2222222222", "yt_th", "v_ext", status="extracted", create_frame=True
    )
    raw_ing, _ = _seed_asset_with_frame(
        db, raw_root, frames_root, "ff3333333333", "yt_th", "v_ing", status="ingested", create_frame=False
    )

    # Dry-run не видаляє нічого
    cmd_prune_raw(db_path, statuses=["rejected_audit", "rejected_quality"], execute=False)
    assert raw_rej.exists() and raw_ext.exists() and raw_ing.exists()

    # Реальний prune-raw лише для відбракованих
    cmd_prune_raw(db_path, statuses=["rejected_audit", "rejected_quality"], execute=True)
    assert not raw_rej.exists()
    assert raw_ext.exists()
    assert frame_ext.exists()
    assert raw_ing.exists()

    # Блекліст у БД збережено після видалення сирого файлу
    assert db.external_post_exists("youtube", "v_rej") is True


def test_status_output_smoke(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    db_path = tmp_path / "ops_state.db"
    raw_root = tmp_path / "raw"
    frames_root = tmp_path / "frames"
    db = StateDB(db_path)

    _seed_asset_with_frame(db, raw_root, frames_root, "998877665544", "yt_winter", "v_smoke")
    cmd_status(db_path, frames_root)

    out = capsys.readouterr().out
    assert "RAW ASSETS BY SOURCE & STATUS" in out
    assert "EXTRACTED FRAMES BY SOURCE" in out
    assert "998877" in out
    assert "yt_winter" in out
    
def test_reject_after_dedup_cleans_fk_and_requeues_orphaned_duplicates(tmp_path: Path) -> None:
    import sqlite3
    from src.manage_ops import cmd_reject
    from src.schemas import ExtractedFrameRecord, RawAssetRecord, SensorType
    from src.state_db import StateDB

    db_path = tmp_path / "state.db"
    frames_root = tmp_path / "frames"
    db = StateDB(db_path)

    # Два активи: bad_asset_001 (канонічний у dedup) та good_asset_002 (позначений як його дубль)
    for aid, fid in [("bad_asset_001", "frame_bad_01"), ("good_asset_002", "frame_good_02")]:
        raw_file = tmp_path / f"{aid}.mp4"
        raw_file.write_bytes(b"fake_video_bytes")
        f_dir = frames_root / "yt_test" / aid
        f_dir.mkdir(parents=True, exist_ok=True)
        frame_file = f_dir / f"{fid}.jpg"
        frame_file.write_bytes(b"fake_jpg")

        db.register_asset(
            RawAssetRecord(
                asset_id=aid,
                source_id="yt_test",
                platform="youtube",
                external_post_id=aid,
                file_path=str(raw_file),
                sha256_file=f"sha_{aid}",
                duration_sec=30.0,
                width=640,
                height=360,
                target_cell_ids=["eo_oblique_forest_winter_clean"],
                status="extracted",
            )
        )
        db.register_extracted_frame(
            ExtractedFrameRecord(
                frame_id=fid,
                asset_id=aid,
                source_id="yt_test",
                sensor_type=SensorType.EO_DIGITAL,
                timestamp_sec=1.0,
                file_path=str(frame_file),
                sha256_frame=f"fsha_{fid}",
                width=640,
                height=360,
                laplacian_var=300.0,
                brightness_mean=120.0,
                ssim_prev=0.0,
                target_cell_ids=["eo_oblique_forest_winter_clean"],
            )
        )

    db.save_dedup_decision(
        frame_id="frame_bad_01",
        sensor_type="eo_digital",
        phash_hex="0000000000000000",
        cluster_id="frame_bad_01",
        dup_stage="unique",
        duplicate_of=None,
        similarity_score=0.0,
        embedding_blob=b"\x00" * 16,
    )
    db.save_dedup_decision(
        frame_id="frame_good_02",
        sensor_type="eo_digital",
        phash_hex="0000000000000001",
        cluster_id="frame_bad_01",
        dup_stage="embedding",
        duplicate_of="frame_bad_01",
        similarity_score=0.96,
        embedding_blob=b"\x00" * 16,
    )

    # Виконання reject не має падати через FOREIGN KEY
    cmd_reject(
        db_path=db_path,
        frames_root=frames_root,
        prefixes=["bad_asset"],
        source_id=None,
        keep_raw=False,
        execute=True,
    )

    with sqlite3.connect(db_path) as conn:
        bad_status = conn.execute(
            "SELECT status FROM raw_assets WHERE asset_id='bad_asset_001'"
        ).fetchone()[0]
        assert bad_status == "rejected_audit"

        # Кадр і запис дедуплікації бракованого відео повністю видалені
        assert conn.execute(
            "SELECT COUNT(*) FROM extracted_frames WHERE asset_id='bad_asset_001'"
        ).fetchone()[0] == 0
        assert conn.execute(
            "SELECT COUNT(*) FROM frame_dedup_index WHERE frame_id='frame_bad_01'"
        ).fetchone()[0] == 0

        # Осиротілий дублікат з хорошого відео повернуто в чергу 'extracted' і прибрано з індексу
        good_status = conn.execute(
            "SELECT status FROM extracted_frames WHERE frame_id='frame_good_02'"
        ).fetchone()[0]
        assert good_status == "extracted"
        assert conn.execute(
            "SELECT COUNT(*) FROM frame_dedup_index WHERE frame_id='frame_good_02'"
        ).fetchone()[0] == 0


def test_reextract_after_dedup_cleans_dedup_index(tmp_path: Path) -> None:
    import sqlite3
    from src.manage_ops import cmd_reextract
    from src.schemas import ExtractedFrameRecord, RawAssetRecord, SensorType
    from src.state_db import StateDB

    db_path = tmp_path / "state.db"
    frames_root = tmp_path / "frames"
    db = StateDB(db_path)

    raw_file = tmp_path / "reex_asset_001.mp4"
    raw_file.write_bytes(b"fake_video_bytes")
    f_dir = frames_root / "yt_test" / "reex_asset_001"
    f_dir.mkdir(parents=True, exist_ok=True)
    frame_file = f_dir / "frame_reex_01.jpg"
    frame_file.write_bytes(b"fake_jpg")

    db.register_asset(
        RawAssetRecord(
            asset_id="reex_asset_001",
            source_id="yt_test",
            platform="youtube",
            external_post_id="reex_01",
            file_path=str(raw_file),
            sha256_file="sha_reex",
            duration_sec=20.0,
            width=640,
            height=360,
            target_cell_ids=["eo_oblique_forest_winter_clean"],
            status="extracted",
        )
    )
    db.register_extracted_frame(
        ExtractedFrameRecord(
            frame_id="frame_reex_01",
            asset_id="reex_asset_001",
            source_id="yt_test",
            sensor_type=SensorType.EO_DIGITAL,
            timestamp_sec=2.0,
            file_path=str(frame_file),
            sha256_frame="fsha_reex",
            width=640,
            height=360,
            laplacian_var=250.0,
            brightness_mean=110.0,
            ssim_prev=0.0,
            target_cell_ids=["eo_oblique_forest_winter_clean"],
        )
    )
    db.save_dedup_decision(
        frame_id="frame_reex_01",
        sensor_type="eo_digital",
        phash_hex="1234567890abcdef",
        cluster_id="frame_reex_01",
        dup_stage="unique",
        duplicate_of=None,
        similarity_score=0.0,
        embedding_blob=b"\x01" * 16,
    )

    cmd_reextract(
        db_path=db_path,
        frames_root=frames_root,
        prefixes=["reex_asset"],
        source_id=None,
        execute=True,
    )

    with sqlite3.connect(db_path) as conn:
        assert conn.execute(
            "SELECT status FROM raw_assets WHERE asset_id='reex_asset_001'"
        ).fetchone()[0] == "ingested"
        assert conn.execute(
            "SELECT COUNT(*) FROM frame_dedup_index WHERE frame_id='frame_reex_01'"
        ).fetchone()[0] == 0
        assert conn.execute(
            "SELECT COUNT(*) FROM extracted_frames WHERE asset_id='reex_asset_001'"
        ).fetchone()[0] == 0
        
def test_rescreen_resets_status_preserves_embeddings_and_updates_progress(tmp_path: Path) -> None:
    import sqlite3
    from src.manage_ops import cmd_rescreen
    from src.schemas import ExtractedFrameRecord, RawAssetRecord, SensorType
    from src.state_db import StateDB

    db_path = tmp_path / "state.db"
    db = StateDB(db_path)

    for aid, fid, passed in [
        ("rescr_asset_01", "f_rescr_clean", True),
        ("rescr_asset_02", "f_rescr_rej", False),
    ]:
        db.register_asset(
            RawAssetRecord(
                asset_id=aid,
                source_id="yt_winter_forest_eo",
                platform="youtube",
                external_post_id=aid,
                file_path=str(tmp_path / f"{aid}.mp4"),
                sha256_file=f"sha_{aid}",
                duration_sec=30.0,
                width=640,
                height=360,
                target_cell_ids=["eo_oblique_forest_winter_clean"],
                status="extracted",
            )
        )
        db.register_extracted_frame(
            ExtractedFrameRecord(
                frame_id=fid,
                asset_id=aid,
                source_id="yt_winter_forest_eo",
                sensor_type=SensorType.EO_DIGITAL,
                timestamp_sec=1.0,
                file_path=str(tmp_path / f"{fid}.jpg"),
                sha256_frame=f"fsha_{fid}",
                width=640,
                height=360,
                laplacian_var=300.0,
                brightness_mean=120.0,
                ssim_prev=0.0,
                target_cell_ids=["eo_oblique_forest_winter_clean"],
            )
        )
        db.save_dedup_decision(
            frame_id=fid,
            sensor_type="eo_digital",
            phash_hex="0000000000000001",
            cluster_id=fid,
            dup_stage="unique",
            duplicate_of=None,
            similarity_score=0.0,
            embedding_blob=b"\x01" * 16,
        )
        db.save_screening_decision(
            frame_id=fid,
            passed=passed,
            aerial_score=0.9 if passed else 0.4,
            reject_reason=None if passed else "non_aerial:ground_level",
            predicted_biome="forest_belt",
            biome_conf=0.95,
            predicted_season="winter_snow",
            season_conf=0.95,
            detected_objects=[],
            max_det_area_ratio=0.0,
            assigned_cell_id="eo_oblique_forest_winter_clean",
        )
    db.recompute_cell_progress()
    assert db.get_collected_frames_map() == {"eo_oblique_forest_winter_clean": 1}

    # 1. Dry-run не змінює базу
    cmd_rescreen(db_path, None, "yt_winter_forest_eo", False, ["vlm_rejected"], execute=False)
    with sqlite3.connect(db_path) as conn:
        assert conn.execute(
            "SELECT status FROM extracted_frames WHERE frame_id='f_rescr_rej'"
        ).fetchone()[0] == "vlm_rejected"

    # 2. Execute по vlm_rejected: скидає лише відхилений кадр, не чіпаючи vlm_clean та ембединги
    cmd_rescreen(db_path, None, "yt_winter_forest_eo", False, ["vlm_rejected"], execute=True)
    with sqlite3.connect(db_path) as conn:
        assert conn.execute(
            "SELECT status FROM extracted_frames WHERE frame_id='f_rescr_rej'"
        ).fetchone()[0] == "dedup_passed"
        assert conn.execute(
            "SELECT status FROM extracted_frames WHERE frame_id='f_rescr_clean'"
        ).fetchone()[0] == "vlm_clean"
        assert conn.execute(
            "SELECT COUNT(*) FROM frame_screening WHERE frame_id='f_rescr_rej'"
        ).fetchone()[0] == 0
        # Ембединг із Кроку 4 зберігся
        assert conn.execute(
            "SELECT COUNT(*) FROM frame_dedup_index WHERE frame_id='f_rescr_rej'"
        ).fetchone()[0] == 1

    # 3. Execute по vlm_clean скидає і чистий кадр та оновлює cell_progress до порожнього
    cmd_rescreen(db_path, None, "yt_winter_forest_eo", False, ["vlm_clean"], execute=True)
    assert db.get_collected_frames_map() == {}