import argparse
import logging
from pathlib import Path
import yaml

from src.processing.vlm_screener import run_screening
from src.schemas import CoverageMatrixConfig, ScreeningConfig
from src.state_db import StateDB

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def load_screening_configs(
    matrix_path: Path, screen_cfg_path: Path
) -> tuple[CoverageMatrixConfig, ScreeningConfig]:
    with open(matrix_path, "r", encoding="utf-8") as f:
        matrix_cfg = CoverageMatrixConfig(**yaml.safe_load(f))
    with open(screen_cfg_path, "r", encoding="utf-8") as f:
        screen_cfg = ScreeningConfig(**yaml.safe_load(f))
    return matrix_cfg, screen_cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="OSINT Bridge VLM Pre-screening CLI (Step 5)")
    parser.add_argument("--matrix", type=Path, default=Path("configs/coverage_matrix.yaml"))
    parser.add_argument("--screen-cfg", type=Path, default=Path("configs/screening_config.yaml"))
    parser.add_argument("--db", type=Path, default=Path("data/ops_state.db"))
    parser.add_argument("--source", type=str, default=None, help="Фільтр по source_id")
    parser.add_argument(
        "--no-detector",
        action="store_true",
        help="Виконати лише CLIP zero-shot без YOLO-детектора",
    )
    parser.add_argument("--execute", action="store_true", help="Виконати скринінг (інакше dry-run)")
    args = parser.parse_args()

    matrix_cfg, screen_cfg = load_screening_configs(args.matrix, args.screen_cfg)
    if args.no_detector:
        screen_cfg.detector.enabled = False

    db = StateDB(args.db)
    mode = "EXECUTE" if args.execute else "DRY-RUN"
    logger.info(
        "=== STEP 5 VLM SCREENING | MODE: %s | CLIP=%s | DETECTOR=%s ===",
        mode,
        screen_cfg.clip_model,
        screen_cfg.detector.model_name if screen_cfg.detector.enabled else "OFF",
    )

    stats = run_screening(
        db=db,
        matrix_cfg=matrix_cfg,
        cfg=screen_cfg,
        source_id=args.source,
        dry_run=not args.execute,
    )
    logger.info("Screening result: %s", stats)

    if args.execute:
        progress = db.get_collected_frames_map()
        logger.info("=== UPDATED COVERAGE PROGRESS ===")
        for cell in matrix_cfg.cells:
            done = progress.get(cell.cell_id, 0)
            pct = (100.0 * done / cell.target_frames) if cell.target_frames else 0.0
            logger.info(
                "[%s] %s | %d / %d (%.1f%%)",
                cell.priority, cell.cell_id, done, cell.target_frames, pct,
            )


if __name__ == "__main__":
    main()