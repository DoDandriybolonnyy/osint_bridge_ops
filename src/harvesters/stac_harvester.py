import logging
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from pystac_client import Client
from rasterio.warp import transform_bounds
from rasterio.windows import Window, from_bounds

from src.harvesters.telegram_harvester import make_asset_id, sha256_file
from src.matrix_manager import HarvestPlan
from src.schemas import RawAssetRecord
from src.state_db import StateDB

logger = logging.getLogger(__name__)


def _to_uint8_rgb(arr: np.ndarray) -> np.ndarray:
    """Конвертує (3, H, W) масив у чистий uint8 (H, W, 3) для збереження в PNG."""
    rgb = np.transpose(arr, (1, 2, 0))
    if rgb.dtype == np.uint8:
        return rgb
    p2, p98 = np.percentile(rgb, (2, 98))
    if p98 <= p2:
        return np.zeros_like(rgb, dtype=np.uint8)
    scaled = np.clip((rgb.astype(np.float32) - p2) / (p98 - p2) * 255.0, 0, 255)
    return scaled.astype(np.uint8)


def harvest_stac_source(
    plan: HarvestPlan,
    db: StateDB,
    raw_root: Path,
    max_downloads: int = 5,
    dry_run: bool = True,
    max_patch_px: int = 2048,
) -> dict:
    src = plan.source
    if not src.bbox or len(src.bbox) != 4 or not src.stac_collection:
        raise ValueError(f"STAC source {src.source_id} requires bbox[4] and stac_collection")

    out_dir = raw_root / src.source_id
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = {"scanned": 0, "matched": 0, "downloaded": 0, "skipped_dup": 0, "rejected": 0}

    if src.date_from or src.date_to:
       start = f"{src.date_from}T00:00:00Z" if src.date_from else ".."
       end = f"{src.date_to}T23:59:59Z" if src.date_to else ".."
       date_filter = f"{start}/{end}"
    else:
       date_filter = None
       
    catalog = Client.open(src.handle_or_query)
    search = catalog.search(
        collections=[src.stac_collection],
        bbox=src.bbox,
        datetime=date_filter,
        query={"eo:cloud_cover": {"lt": src.max_cloud_cover}},
        max_items=max_downloads * 4,
    )

    gdal_env_opts = {"GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR"}
    if os.getenv("GDAL_HTTP_PROXY"):
        gdal_env_opts["GDAL_HTTP_PROXY"] = os.environ["GDAL_HTTP_PROXY"]

    for item in search.items():
        stats["scanned"] += 1
        if db.post_exists("stac", src.source_id, item.id):
            stats["skipped_dup"] += 1
            continue

        asset = item.assets.get(src.asset_key)
        if not asset or not asset.href:
            stats["rejected"] += 1
            continue

        cloud_pct = item.properties.get("eo:cloud_cover", 0.0)
        stats["matched"] += 1

        if dry_run:
            logger.info(
                "[DRY-RUN] STAC Match %s item=%s date=%s clouds=%.1f%%",
                src.source_id, item.id, item.datetime, cloud_pct,
            )
            if stats["matched"] >= max_downloads:
                break
            continue

        asset_id = make_asset_id("stac", src.source_id, item.id)
        final_path = out_dir / f"{asset_id}.png"
        part_path = out_dir / f"{asset_id}.part.png"

        try:
            with rasterio.Env(**gdal_env_opts):
                with rasterio.open(asset.href) as ds:
                    if ds.count < 3:
                        stats["rejected"] += 1
                        continue

                    proj_bounds = transform_bounds("EPSG:4326", ds.crs, *src.bbox)
                    win = from_bounds(*proj_bounds, transform=ds.transform)
                    full_win = Window(0, 0, ds.width, ds.height)
                    win = win.intersection(full_win)

                    if win.width < src.min_height_px or win.height < src.min_height_px:
                        stats["rejected"] += 1
                        continue

                    out_h = min(int(win.height), max_patch_px)
                    out_w = min(int(win.width), max_patch_px)
                    data = ds.read([1, 2, 3], window=win, out_shape=(3, out_h, out_w))

            img_rgb = _to_uint8_rgb(data)
            # Відсіювання порожніх (чорних) країв орбітального треку
            if float(np.mean(img_rgb == 0)) > 0.25:
                stats["rejected"] += 1
                continue

            # Збереження у PNG автоматично очищає геоприв'язку та EXIF
            Image.fromarray(img_rgb).save(part_path, format="PNG")
            file_hash = sha256_file(part_path)

            if db.binary_hash_exists(file_hash):
                part_path.unlink(missing_ok=True)
                stats["skipped_dup"] += 1
                continue

            part_path.rename(final_path)
            pub_dt = item.datetime or datetime.now(timezone.utc)
            record = RawAssetRecord(
                asset_id=asset_id,
                source_id=src.source_id,
                platform="stac",
                external_post_id=item.id,
                published_at=pub_dt,
                file_path=str(final_path),
                sha256_file=file_hash,
                duration_sec=0.0,
                width=int(img_rgb.shape[1]),
                height=int(img_rgb.shape[0]),
                target_cell_ids=[c.cell_id for c in plan.matched_cells],
                caption_excerpt=f"collection={src.stac_collection};cloud={cloud_pct:.1f}%",
            )
            db.register_asset(record)
            stats["downloaded"] += 1

        except Exception as exc:
            part_path.unlink(missing_ok=True)
            logger.warning("STAC failed on %s: %s", item.id, exc)
            stats["rejected"] += 1

        if stats["downloaded"] >= max_downloads:
            break

    return stats