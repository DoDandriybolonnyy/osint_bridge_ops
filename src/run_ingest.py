import argparse
import asyncio
import logging
from pathlib import Path
from dotenv import load_dotenv

from src.harvesters.telegram_harvester import harvest_telegram_source
from src.harvesters.youtube_harvester import harvest_youtube_source
from src.matrix_manager import build_harvest_plans, load_configs
from src.state_db import StateDB
from src.harvesters.stac_harvester import harvest_stac_source
from src.harvesters.reddit_harvester import harvest_reddit_source

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


async def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="OSINT Bridge Ingestion CLI (Steps 1-2)")
    parser.add_argument("--matrix", type=Path, default=Path("configs/coverage_matrix.yaml"))
    parser.add_argument("--sources", type=Path, default=Path("configs/sources_registry.yaml"))
    parser.add_argument("--db", type=Path, default=Path("data/ops_state.db"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--max-per-source", type=int, default=5)
    parser.add_argument("--execute", action="store_true", help="Реальне завантаження (інакше dry-run)")
    parser.add_argument(
        "--platform",
        choices=["telegram", "youtube", "stac", "reddit"],
        default=None,
        help="Запустити лише конкретну платформу",
    )
    parser.add_argument("--source", type=str, default=None, help="Запустити лише один source_id")
    args = parser.parse_args()

    dry_run = not args.execute
    db = StateDB(args.db)
    matrix_cfg, sources_cfg = load_configs(args.matrix, args.sources)
    gap_report, plans = build_harvest_plans(matrix_cfg, sources_cfg, db)
    if args.platform:
        plans = [p for p in plans if p.source.platform == args.platform]
    if args.source:
        plans = [p for p in plans if p.source.source_id == args.source]

    logger.info("=== COVERAGE GAP REPORT (%s) ===", matrix_cfg.dataset_version)
    for g in gap_report:
        logger.info("[%s] %s | collected=%d / target=%d (deficit=%d)",
                    g["priority"], g["cell_id"], g["collected"], g["target"], g["deficit"])

    logger.info("=== MATCHED SOURCES: %d | MODE: %s ===", len(plans), "EXECUTE" if args.execute else "DRY-RUN")
    for plan in plans:
        src = plan.source
        logger.info(
            "Running %s (%s) -> covers %d deficit cells (~%d videos needed)",
            src.source_id, src.platform, len(plan.matched_cells), plan.estimated_videos_needed,
        )
        if src.platform == "telegram":
            res = await harvest_telegram_source(plan, db, args.raw_dir, args.max_per_source, dry_run)
        elif src.platform == "youtube":
            res = harvest_youtube_source(plan, db, args.raw_dir, args.max_per_source, dry_run)
        elif src.platform == "stac":
            res = harvest_stac_source(plan, db, args.raw_dir, args.max_per_source, dry_run)
        elif src.platform == "reddit":
            res = harvest_reddit_source(plan, db, args.raw_dir, args.max_per_source, dry_run)
        else:
            continue

        logger.info("Result %s: %s", src.source_id, res)


if __name__ == "__main__":
    asyncio.run(main())