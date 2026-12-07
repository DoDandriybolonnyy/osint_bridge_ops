import argparse
import logging
from pathlib import Path
import yaml

from src.processing.deduplicator import run_deduplication
from src.schemas import DedupConfig
from src.state_db import StateDB

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def load_dedup_config(path: Path) -> DedupConfig:
    with open(path, "r", encoding="utf-8") as f:
        return DedupConfig(**yaml.safe_load(f))


def main() -> None:
    parser = argparse.ArgumentParser(description="OSINT Bridge Deduplication CLI (Step 4)")
    parser.add_argument("--dedup-cfg", type=Path, default=Path("configs/dedup_config.yaml"))
    parser.add_argument("--db", type=Path, default=Path("data/ops_state.db"))
    parser.add_argument("--source", type=str, default=None, help="Фільтр по source_id")
    parser.add_argument(
        "--no-embeddings",
        action="store_true",
        help="Виконати лише Етап 1 (pHash) без завантаження CLIP",
    )
    parser.add_argument("--execute", action="store_true", help="Виконати дедуплікацію (інакше dry-run)")
    args = parser.parse_args()

    cfg = load_dedup_config(args.dedup_cfg)
    if args.no_embeddings:
        cfg.embedding_enabled = False

    db = StateDB(args.db)
    mode = "EXECUTE" if args.execute else "DRY-RUN"
    logger.info(
        "=== STEP 4 DEDUPLICATION | MODE: %s | pHash<=%d | CLIP=%s (cos>=%.2f) ===",
        mode,
        cfg.phash_max_hamming,
        cfg.embedding_model if cfg.embedding_enabled else "OFF",
        cfg.embedding_max_cosine_sim,
    )

    stats = run_deduplication(db=db, cfg=cfg, source_id=args.source, dry_run=not args.execute)
    logger.info("Deduplication result: %s", stats)


if __name__ == "__main__":
    main()