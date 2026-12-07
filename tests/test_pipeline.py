from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from pydantic import ValidationError
from rasterio.transform import from_origin

from src.harvesters.stac_harvester import harvest_stac_source
from src.harvesters.telegram_harvester import text_passes_filters
from src.matrix_manager import build_harvest_plans
from src.schemas import (
    CoverageCell,
    CoverageMatrixConfig,
    RawAssetRecord,
    SourceConfig,
    SourcesRegistryConfig,
)
from src.state_db import StateDB


def _sample_matrix() -> CoverageMatrixConfig:
    return CoverageMatrixConfig(
        dataset_version="test_v0.1",
        background_ratio_target=0.10,
        cells=[
            CoverageCell(
                cell_id="p1_sat_nadir",
                priority="P1",
                sensor_type="satellite_eo",
                camera_angle="nadir_90",
                biome="arable_field",
                season="green_summer",
                background_class="clean_terrain",
                target_frames=50,
                max_frames_per_video=5,
            ),
            CoverageCell(
                cell_id="p0_tg_forest",
                priority="P0",
                sensor_type="eo_digital",
                camera_angle="oblique_30_60",
                biome="forest_belt",
                season="winter_snow",
                background_class="clean_terrain",
                target_frames=100,
                max_frames_per_video=10,
            ),
        ],
    )


def test_matrix_rejects_duplicate_cell_ids() -> None:
    cell = _sample_matrix().cells[0]
    with pytest.raises(ValidationError):
        CoverageMatrixConfig(
            dataset_version="dup_test",
            background_ratio_target=0.10,
            cells=[cell, cell],
        )


def test_gap_report_priority_and_matching(tmp_path: Path) -> None:
    db = StateDB(tmp_path / "state.db")
    matrix = _sample_matrix()
    sources = SourcesRegistryConfig(
        sources=[
            SourceConfig(
                source_id="stac_01",
                platform="stac",
                handle_or_query="https://example.stac/v1",
                expected_sensors=["satellite_eo"],
                expected_biomes=["arable_field"],
                expected_seasons=["green_summer"],
                stac_collection="sentinel-2-l2a",
                bbox=[24.0, 49.5, 24.2, 49.7],
            ),
            SourceConfig(
                source_id="disabled_tg",
                platform="telegram",
                handle_or_query="chan",
                enabled=False,
                expected_sensors=["eo_digital"],
                expected_biomes=["forest_belt"],
                expected_seasons=["winter_snow"],
            ),
        ]
    )

    gap_report, plans = build_harvest_plans(matrix, sources, db)
    assert gap_report[0]["priority"] == "P0"
    assert len(plans) == 1
    assert plans[0].source.source_id == "stac_01"
    assert plans[0].estimated_videos_needed == 10


def test_state_db_idempotency_and_binary_dedup(tmp_path: Path) -> None:
    db = StateDB(tmp_path / "state.db")
    rec = RawAssetRecord(
        asset_id="asset_001",
        source_id="tg_01",
        platform="telegram",
        external_post_id="999",
        file_path="data/raw/tg_01/asset_001.mp4",
        sha256_file="deadbeef1234",
        duration_sec=45.0,
        width=1280,
        height=720,
        target_cell_ids=["p0_tg_forest"],
    )
    db.register_asset(rec)
    assert db.post_exists("telegram", "tg_01", "999") is True
    assert db.binary_hash_exists("deadbeef1234") == "asset_001"

    db.update_checkpoint("tg_01", "1050")
    assert db.get_checkpoint("tg_01") == "1050"


def test_keyword_prefilter() -> None:
    assert text_passes_filters("Розвідка посадки Mavic", ["посадк", "mavic"], ["інтерв'ю"]) is True
    assert text_passes_filters("Інтерв'ю з пілотом Mavic", ["mavic"], ["інтерв'ю"]) is False
    assert text_passes_filters("Звичайний текст", ["тепловізор"], []) is False


def test_stac_harvester_execute_and_idempotency(tmp_path: Path) -> None:
    db = StateDB(tmp_path / "state.db")
    matrix = _sample_matrix()
    src = SourceConfig(
        source_id="stac_test",
        platform="stac",
        handle_or_query="https://mock.stac/v1",
        expected_sensors=["satellite_eo"],
        expected_biomes=["arable_field"],
        expected_seasons=["green_summer"],
        stac_collection="sentinel-2-l2a",
        bbox=[24.0, 49.5, 24.2, 49.7],
        min_height_px=64,
    )
    _, plans = build_harvest_plans(matrix, SourcesRegistryConfig(sources=[src]), db)

    fake_item = SimpleNamespace(
        id="S2A_TILE_001",
        datetime=datetime(2025, 6, 15, tzinfo=timezone.utc),
        properties={"eo:cloud_cover": 2.5},
        assets={"visual": SimpleNamespace(href="https://mock.cog/tci.tif")},
    )
    fake_search = MagicMock()
    fake_search.items.return_value = [fake_item]
    fake_catalog = MagicMock()
    fake_catalog.search.return_value = fake_search

    fake_ds = MagicMock()
    fake_ds.count = 3
    fake_ds.crs = "EPSG:4326"
    fake_ds.width = 500
    fake_ds.height = 500
    fake_ds.transform = from_origin(23.9, 49.8, 0.001, 0.001)
    fake_ds.read.return_value = np.full((3, 128, 128), 140, dtype=np.uint8)
    fake_ds.__enter__.return_value = fake_ds

    with (
        patch("src.harvesters.stac_harvester.Client.open", return_value=fake_catalog),
        patch("src.harvesters.stac_harvester.rasterio.open", return_value=fake_ds),
    ):
        res1 = harvest_stac_source(plans[0], db, tmp_path / "raw", max_downloads=2, dry_run=False)
        res2 = harvest_stac_source(plans[0], db, tmp_path / "raw", max_downloads=2, dry_run=False)

    assert res1["downloaded"] == 1
    assert res2["downloaded"] == 0
    assert res2["skipped_dup"] == 1
    assert db.post_exists("stac", "stac_test", "S2A_TILE_001") is True