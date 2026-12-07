import argparse
import logging
from datetime import datetime, timezone
from pathlib import Path
import yaml

from src.processing.exporter import run_handoff_export
from src.schemas import CoverageMatrixConfig, ExportConfig
from src.state_db import StateDB

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def load_export_configs(
    matrix_path: Path, export_cfg_path: Path
) -> tuple[CoverageMatrixConfig, ExportConfig]:
    with open(matrix_path, "r", encoding="utf-8") as f:
        matrix_cfg = CoverageMatrixConfig(**yaml.safe_load(f))
    with open(export_cfg_path, "r", encoding="utf-8") as f:
        export_cfg = ExportConfig(**yaml.safe_load(f))
    return matrix_cfg, export_cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="OSINT Bridge Handoff Exporter CLI (Step 6)")
    parser.add_argument("--matrix", type=Path, default=Path("configs/coverage_matrix.yaml"))
    parser.add_argument("--export-cfg", type=Path, default=Path("configs/export_config.yaml"))
    parser.add_argument("--db", type=Path, default=Path("data/ops_state.db"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/exports"))
    parser.add_argument(
        "--release-id",
        type=str,
        default=None,
        help="Унікальна назва релізу (за замовчуванням: <dataset_version>_YYYYMMDD_HHMM)",
    )
    parser.add_argument("--source", type=str, default=None, help="Фільтр по source_id")
    parser.add_argument(
        "--only-new",
        action="store_true",
        help="Експортувати лише vlm_clean кадри, які ще не входили в жоден попередній реліз",
    )
    parser.add_argument("--execute", action="store_true", help="Створити пакет експорту (інакше dry-run)")
    args = parser.parse_args()

    matrix_cfg, export_cfg = load_export_configs(args.matrix, args.export_cfg)
    release_id = args.release_id or (
        f"{matrix_cfg.dataset_version}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M')}"
    )

    db = StateDB(args.db)
    mode = "EXECUTE" if args.execute else "DRY-RUN"
    logger.info(
        "=== STEP 6 HANDOFF EXPORT | RELEASE: %s | MODE: %s | ONLY_NEW: %s ===",
        release_id, mode, args.only_new,
    )

    stats = run_handoff_export(
        db=db,
        matrix_cfg=matrix_cfg,
        cfg=export_cfg,
        release_id=release_id,
        exports_root=args.out_dir,
        only_new=args.only_new,
        source_id=args.source,
        dry_run=not args.execute,
    )
    logger.info("Export result: %s", stats)


if __name__ == "__main__":
    main()