from pathlib import Path
import numpy as np

from src.processing.vlm_screener import run_screening
from src.schemas import (
    Biome,
    CoverageCell,
    CoverageMatrixConfig,
    DetectorGateConfig,
    ExtractedFrameRecord,
    RawAssetRecord,
    ScreeningConfig,
    Season,
    SensorType,
)
from src.state_db import StateDB


class FakeTextEncoder:
    device = "cpu"

    def __init__(self) -> None:
        # 8-вимірний ортогональний простір для детермінованої перевірки
        self._table = {
            "aerial_pos": np.array([1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32),
            "portrait_neg": np.array([0, 1, 0, 0, 0, 0, 0, 0], dtype=np.float32),
            "slide_neg": np.array([0, 0, 1, 0, 0, 0, 0, 0], dtype=np.float32),
            "forest": np.array([0, 0, 0, 1, 0, 0, 0, 0], dtype=np.float32),
            "ruins": np.array([0, 0, 0, 0, 1, 0, 0, 0], dtype=np.float32),
            "winter": np.array([0, 0, 0, 0, 0, 1, 0, 0], dtype=np.float32),
            "mud": np.array([0, 0, 0, 0, 0, 0, 1, 0], dtype=np.float32),
            "other": np.array([0, 0, 0, 0, 0, 0, 0, 1], dtype=np.float32),
        }

    def encode_texts(self, prompts: list[str]) -> np.ndarray:
        vecs = []
        for p in prompts:
            key = p if p in self._table else "other"
            vecs.append(self._table[key])
        return np.vstack(vecs)

    def encode_image(self, image_path: Path) -> np.ndarray:
        return self._table["aerial_pos"]


class FakeDetector:
    def __init__(self, dets_by_stem: dict[str, list[dict]]) -> None:
        self._map = dets_by_stem

    def detect(self, image_path: Path) -> list[dict]:
        return self._map.get(image_path.stem, [])


def _test_matrix() -> CoverageMatrixConfig:
    return CoverageMatrixConfig(
        dataset_version="screen_test_v1",
        background_ratio_target=0.10,
        cells=[
            CoverageCell(
                cell_id="eo_forest_winter_clean",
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
                cell_id="fpv_ruins_mud_hardneg",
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


def _test_screen_cfg() -> ScreeningConfig:
    return ScreeningConfig(
        softmax_temperature=0.05,
        min_aerial_score=0.55,
        positive_prompts=["aerial_pos"],
        negative_prompts={"portrait": "portrait_neg", "slide": "slide_neg"},
        biome_prompts={
            Biome.FOREST_BELT: "forest",
            Biome.URBAN_RUINS: "ruins",
            Biome.ARABLE_FIELD: "other",
            Biome.INDUSTRIAL: "other",
            Biome.ROAD_NETWORK: "other",
        },
        season_prompts={
            Season.WINTER_SNOW: "winter",
            Season.MUD_OFFSEASON: "mud",
            Season.GREEN_SUMMER: "other",
        },
        detector=DetectorGateConfig(
            enabled=True,
            max_box_area_ratio=0.25,
            forbidden_classes_clean=["person", "car"],
            forbidden_classes_hardneg=["person"],
        ),
    )


def _seed_dedup_frame(
    db: StateDB,
    tmp_path: Path,
    frame_id: str,
    sensor: SensorType,
    target_cells: list[str],
    emb_vec: np.ndarray,
) -> None:
    aid = f"asset_{frame_id}"
    db.register_asset(
        RawAssetRecord(
            asset_id=aid,
            source_id="src_test",
            platform="youtube",
            external_post_id=aid,
            file_path=str(tmp_path / f"{aid}.mp4"),
            sha256_file=f"sha_{aid}",
            duration_sec=30.0,
            width=640,
            height=360,
            target_cell_ids=target_cells,
            status="extracted",
        )
    )
    fpath = tmp_path / f"{frame_id}.jpg"
    fpath.write_bytes(b"jpg_placeholder")
    db.register_extracted_frame(
        ExtractedFrameRecord(
            frame_id=frame_id,
            asset_id=aid,
            source_id="src_test",
            sensor_type=sensor,
            timestamp_sec=1.0,
            file_path=str(fpath),
            sha256_frame=f"fsha_{frame_id}",
            width=640,
            height=360,
            laplacian_var=300.0,
            brightness_mean=120.0,
            ssim_prev=0.0,
            target_cell_ids=target_cells,
        )
    )
    norm_vec = (emb_vec / np.linalg.norm(emb_vec)).astype(np.float32)
    db.save_dedup_decision(
        frame_id=frame_id,
        sensor_type=sensor.value,
        phash_hex="0000000000000001",
        cluster_id=frame_id,
        dup_stage="unique",
        duplicate_of=None,
        similarity_score=0.0,
        embedding_blob=norm_vec.tobytes(),
    )


def test_screening_gates_contamination_and_updates_cell_progress(tmp_path: Path) -> None:
    db = StateDB(tmp_path / "state.db")

    # 1. Чистий зимовий ліс (пройде)
    v_clean = np.array([0.8, 0, 0, 0.5, 0, 0.4, 0, 0], dtype=np.float32)
    _seed_dedup_frame(db, tmp_path, "f_clean_forest", SensorType.EO_DIGITAL, ["eo_forest_winter_clean"], v_clean)

    # 2. Влогер / портрет (має відхилитись Domain Gate)
    v_vlog = np.array([0, 0.9, 0, 0.1, 0, 0.1, 0, 0], dtype=np.float32)
    _seed_dedup_frame(db, tmp_path, "f_vlogger", SensorType.EO_DIGITAL, ["eo_forest_winter_clean"], v_vlog)

    # 3. Чистий ліс, але YOLO знайшов авто (має відхилитись як contamination)
    _seed_dedup_frame(db, tmp_path, "f_car_in_clean", SensorType.EO_DIGITAL, ["eo_forest_winter_clean"], v_clean)

    # 4. FPV руїни (hard_negative) із дрібним цивільним авто (допустимий hard negative -> пройде)
    v_ruins = np.array([0.8, 0, 0, 0, 0.5, 0, 0.4, 0], dtype=np.float32)
    _seed_dedup_frame(db, tmp_path, "f_hardneg_car", SensorType.FPV_ANALOG, ["fpv_ruins_mud_hardneg"], v_ruins)

    # 5. FPV руїни з крупним об'єктом на 40% кадру (має відхилитись як closeup)
    _seed_dedup_frame(db, tmp_path, "f_closeup", SensorType.FPV_ANALOG, ["fpv_ruins_mud_hardneg"], v_ruins)

    fake_det = FakeDetector(
        {
            "f_clean_forest": [],
            "f_car_in_clean": [{"label": "car", "conf": 0.72, "area_ratio": 0.03}],
            "f_hardneg_car": [{"label": "car", "conf": 0.65, "area_ratio": 0.04}],
            "f_closeup": [{"label": "car", "conf": 0.85, "area_ratio": 0.40}],
        }
    )

    res1 = run_screening(
        db=db,
        matrix_cfg=_test_matrix(),
        cfg=_test_screen_cfg(),
        encoder=FakeTextEncoder(),
        detector=fake_det,
        dry_run=False,
    )
    assert res1 == {
        "pending": 5,
        "vlm_clean": 2,
        "rej_non_aerial": 1,
        "rej_contamination": 1,
        "rej_closeup": 1,
        "missing_file": 0,
    }

    # Перевірка реального оновлення cell_progress
    progress = db.get_collected_frames_map()
    assert progress == {
        "eo_forest_winter_clean": 1,
        "fpv_ruins_mud_hardneg": 1,
    }

    # Ідемпотентність: повторний запуск бачить 0 pending
    res2 = run_screening(
        db=db,
        matrix_cfg=_test_matrix(),
        cfg=_test_screen_cfg(),
        encoder=FakeTextEncoder(),
        detector=fake_det,
        dry_run=False,
    )
    assert res2["pending"] == 0