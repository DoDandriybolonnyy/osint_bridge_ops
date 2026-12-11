import logging
from datetime import datetime, timezone
from pathlib import Path
import yt_dlp

from src.harvesters.telegram_harvester import make_asset_id, sha256_file, text_passes_filters
from src.matrix_manager import HarvestPlan
from src.schemas import RawAssetRecord
from src.state_db import StateDB

logger = logging.getLogger(__name__)


def _parse_yt_date(upload_date: str | None) -> datetime | None:
    if not upload_date or len(upload_date) != 8:
        return None
    return datetime.strptime(upload_date, "%Y%m%d").replace(tzinfo=timezone.utc)


def _date_in_window(dt: datetime | None, date_from: str | None, date_to: str | None) -> bool:
    if not dt:
        return True
    if date_from:
        start = datetime.fromisoformat(date_from).replace(tzinfo=timezone.utc)
        if dt < start:
            return False
    if date_to:
        end = datetime.fromisoformat(date_to).replace(hour=23, minute=59, second=59, tzinfo=timezone.utc)
        if dt > end:
            return False
    return True


def _max_video_height(info: dict) -> int:
    heights = [
        int(f.get("height") or 0)
        for f in (info.get("formats") or [])
        if f.get("vcodec") not in (None, "none")
    ]
    return max(heights, default=int(info.get("height") or 0))


def harvest_youtube_source(
    plan: HarvestPlan,
    db: StateDB,
    raw_root: Path,
    max_downloads: int = 5,
    dry_run: bool = True,
) -> dict:
    src = plan.source
    out_dir = raw_root / src.source_id
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = {
        "scanned": 0,
        "matched": 0,
        "downloaded": 0,
        "skipped_dup": 0,
        "rej_dur": 0,
        "rej_date": 0,
        "rej_kw": 0,
        "rej_res": 0,
        "rej_err": 0,
    }

    flat_opts = {
     "quiet": True,
     "no_warnings": True,
     "extract_flat": "in_playlist",
     "playlistend": 250,
     "socket_timeout": 15,
     "retries": 2,
     "skip_download": True,
     "ignoreerrors": True,
    }
    with yt_dlp.YoutubeDL(flat_opts) as ydl:
        search_res = ydl.extract_info(src.handle_or_query, download=False)
        entries = search_res.get("entries", [search_res]) if search_res else []

    detail_opts = {
     "quiet": True,
     "no_warnings": True,
     "socket_timeout": 15,
     "retries": 2,
     "skip_download": True,
     "ignoreerrors": True,
     "remote_components": ["ejs:github"],
    }

    for flat_entry in entries:
        vid_id = flat_entry.get("id")
        if not vid_id:
            stats["rej_err"] += 1
            continue
        if db.external_post_exists("youtube", vid_id):
            stats["skipped_dup"] += 1
            logger.info("[SKIP-DUP] YT already in DB: %s id=%s", src.source_id, vid_id)
            continue

        # Відсіюємо YouTube Shorts лише якщо джерело явно містить "-shorts"
        flat_url = flat_entry.get("url") or ""
        if "/shorts/" in flat_url and "-shorts" in (src.handle_or_query or "").lower():
            stats["rej_dur"] += 1
            continue

        flat_dur = flat_entry.get("duration")
        if flat_dur is not None:
            if flat_dur < src.min_duration_sec or flat_dur > src.max_duration_sec:
                stats["rej_dur"] += 1
                continue

        flat_title = (flat_entry.get("title") or "").lower()
        if any(ex.lower() in flat_title for ex in src.exclude_keywords):
            stats["rej_kw"] += 1
            continue
        if flat_title and src.include_keywords:
            if not any(inc.lower() in flat_title for inc in src.include_keywords):
                stats["rej_kw"] += 1
                continue

        url = flat_url if flat_url.startswith("http") else f"https://www.youtube.com/watch?v={vid_id}"
        with yt_dlp.YoutubeDL(detail_opts) as ydl:
            entry = ydl.extract_info(url, download=False)
        if not entry:
            stats["rej_err"] += 1
            continue

        duration = entry.get("duration") or 0
        max_h = _max_video_height(entry)
        pub_dt = _parse_yt_date(entry.get("upload_date"))
        title = entry.get("title") or ""
        title_desc = f"{title} {entry.get('description', '')}"

        if not (src.min_duration_sec <= duration <= src.max_duration_sec):
            stats["rej_dur"] += 1
            continue
        if max_h < src.min_height_px:
            stats["rej_res"] += 1
            continue
        if not _date_in_window(pub_dt, src.date_from, src.date_to):
            stats["rej_date"] += 1
            continue

        # exclude_keywords — ТІЛЬКИ по заголовку; include_keywords — по заголовку + опису
        if any(ex.lower() in title.lower() for ex in src.exclude_keywords):
            stats["rej_kw"] += 1
            continue
        if src.include_keywords and not text_passes_filters(title_desc, src.include_keywords, []):
            stats["rej_kw"] += 1
            continue

        stats["matched"] += 1
        if dry_run:
            logger.info(
                "[DRY-RUN] YT Match %s id=%s dur=%ss max=%sp date=%s | %s",
                src.source_id, vid_id, duration, max_h,
                entry.get("upload_date"), title[:60],
            )
            if stats["matched"] >= max_downloads:
                break
            continue

        asset_id = make_asset_id("youtube", src.source_id, vid_id)
        out_template = str(out_dir / f"{asset_id}.%(ext)s")
        dl_opts = {
            "quiet": True,
            "no_warnings": True,
            "remote_components": ["ejs:github"],
            "format": (
                f"bestvideo[height>={src.min_height_px}][height<=1080][ext=mp4]/"
                f"bestvideo[height>={src.min_height_px}][height<=1080]/"
                "best[height<=1080][ext=mp4]"
            ),
            "outtmpl": out_template,
            "max_filesize": src.max_file_size_mb * 1024 * 1024,
            "noplaylist": True,
        }
        try:
            with yt_dlp.YoutubeDL(dl_opts) as ydl:
                ydl.download([url])
        except Exception as exc:
            logger.warning("YT download failed for %s: %s", vid_id, exc)
            stats["rej_err"] += 1
            continue

        downloaded_files = [p for p in out_dir.glob(f"{asset_id}.*") if not p.name.endswith(".part")]
        if not downloaded_files:
            stats["rej_err"] += 1
            continue
        final_path = downloaded_files[0]

        file_hash = sha256_file(final_path)
        if db.binary_hash_exists(file_hash):
            final_path.unlink(missing_ok=True)
            stats["skipped_dup"] += 1
            continue

        record = RawAssetRecord(
            asset_id=asset_id,
            source_id=src.source_id,
            platform="youtube",
            external_post_id=vid_id,
            published_at=pub_dt,
            file_path=str(final_path),
            sha256_file=file_hash,
            duration_sec=float(duration),
            width=int(entry.get("width") or 0),
            height=int(min(max_h, 1080)),
            target_cell_ids=[c.cell_id for c in plan.matched_cells],
            caption_excerpt=title[:300],
        )
        db.register_asset(record)
        stats["downloaded"] += 1

        if stats["downloaded"] >= max_downloads:
            break

    return stats