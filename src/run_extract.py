import argparse
import logging
from pathlib import Path
import yaml

from src.processing.frame_extractor import process_raw_asset
from src.schemas import CoverageMatrixConfig, ExtractionConfig, SensorType
from src.state_db import StateDB

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def load_extraction_configs(
    matrix_path: Path, extract_cfg_path: Path
) -> tuple[CoverageMatrixConfig, ExtractionConfig]:
    with open(matrix_path, "r", encoding="utf-8") as f:
        matrix_cfg = CoverageMatrixConfig(**yaml.safe_load(f))
    with open(extract_cfg_path, "r", encoding="utf-8") as f:
        extract_cfg = ExtractionConfig(**yaml.safe_load(f))
    return matrix_cfg, extract_cfg


def resolve_asset_policy(
    target_cell_ids: list[str], cells_by_id: dict
) -> tuple[SensorType, int]:
    matched = [cells_by_id[cid] for cid in target_cell_ids if cid in cells_by_id]
    if not matched:
        return SensorType.EO_DIGITAL, 10
    sensor = matched[0].sensor_type
    max_frames = max(c.max_frames_per_video for c in matched)
    return sensor, max_frames


def main() -> None:
    parser = argparse.ArgumentParser(description="OSINT Bridge Frame Extraction CLI (Step 3)")
    parser.add_argument("--matrix", type=Path, default=Path("configs/coverage_matrix.yaml"))
    parser.add_argument("--extract-cfg", type=Path, default=Path("configs/extraction_config.yaml"))
    parser.add_argument("--db", type=Path, default=Path("data/ops_state.db"))
    parser.add_argument("--frames-dir", type=Path, default=Path("data/frames"))
    parser.add_argument("--source", type=str, default=None, help="Фільтр по source_id")
    parser.add_argument("--limit", type=int, default=20, help="Макс. сирих файлів за прогін")
    parser.add_argument("--execute", action="store_true", help="Виконати нарізку (інакше dry-run)")
    args = parser.parse_args()

    matrix_cfg, extract_cfg = load_extraction_configs(args.matrix, args.extract_cfg)
    cells_by_id = {c.cell_id: c for c in matrix_cfg.cells}
    db = StateDB(args.db)

    assets = db.get_assets_for_extraction(source_id=args.source, limit=args.limit)
    logger.info(
        "=== STEP 3 EXTRACTION | PENDING ASSETS: %d | MODE: %s ===",
        len(assets), "EXECUTE" if args.execute else "DRY-RUN",
    )

    total_saved = 0
    for asset in assets:
        sensor, max_frames = resolve_asset_policy(asset["target_cell_ids"], cells_by_id)
        if not args.execute:
            logger.info(
                "[DRY-RUN] Asset %s (%s) | sensor=%s | cap=%d | file=%s",
                asset["asset_id"], asset["source_id"], sensor.value, max_frames, asset["file_path"],
            )
            continue

        res = process_raw_asset(asset, sensor, max_frames, extract_cfg, db, args.frames_dir)
        total_saved += res.get("saved", 0)
        logger.info("Extracted %s (%s | %s): %s", asset["asset_id"], asset["source_id"], sensor.value, res)

    if args.execute:
        logger.info("=== STEP 3 DONE | TOTAL FRAMES SAVED: %d ===", total_saved)


if __name__ == "__main__":
    main()