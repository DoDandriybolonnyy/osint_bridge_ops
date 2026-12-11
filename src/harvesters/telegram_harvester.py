import asyncio
import hashlib
import logging
import os
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
import socks
from telethon import TelegramClient
from telethon.errors import FloodWaitError
from telethon.tl.types import DocumentAttributeVideo, InputMessagesFilterVideo

from src.matrix_manager import HarvestPlan
from src.schemas import RawAssetRecord
from src.state_db import StateDB

logger = logging.getLogger(__name__)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def make_asset_id(platform: str, source_id: str, external_post_id: str) -> str:
    raw = f"{platform}:{source_id}:{external_post_id}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:24]


def text_passes_filters(text: str, include_kw: list[str], exclude_kw: list[str]) -> bool:
    low = (text or "").lower()
    if any(ex.lower() in low for ex in exclude_kw):
        return False
    if include_kw and not any(inc.lower() in low for inc in include_kw):
        return False
    return True


def build_proxy_from_env() -> Optional[tuple]:
    host = os.getenv("SOCKS5_HOST")
    port = os.getenv("SOCKS5_PORT")
    if not host or not port:
        return None
    user = os.getenv("SOCKS5_USER") or None
    pwd = os.getenv("SOCKS5_PASS") or None
    return (socks.SOCKS5, host, int(port), True, user, pwd)

async def _expand_album_messages(client: TelegramClient, entity, anchor_msg) -> list:
    """Повертає всі повідомлення альбому з тим самим grouped_id або лише anchor_msg."""
    gid = getattr(anchor_msg, "grouped_id", None)
    if not gid:
        return [anchor_msg]

    neighbor_ids = list(range(max(1, anchor_msg.id - 9), anchor_msg.id + 10))
    try:
        neighbors = await client.get_messages(entity, ids=neighbor_ids)
    except FloodWaitError as e:
        logger.warning("FloodWait %ss during album expand (gid=%s)", e.seconds, gid)
        await asyncio.sleep(e.seconds + 2)
        neighbors = await client.get_messages(entity, ids=neighbor_ids)

    album_msgs = [m for m in neighbors if m and getattr(m, "grouped_id", None) == gid]
    album_msgs.sort(key=lambda m: m.id)
    return album_msgs or [anchor_msg]

async def harvest_telegram_source(
    plan: HarvestPlan,
    db: StateDB,
    raw_root: Path,
    max_downloads: int = 10,
    dry_run: bool = True,
) -> dict:
    src = plan.source
    api_id = int(os.environ["TG_API_ID"])
    api_hash = os.environ["TG_API_HASH"]
    session_name = os.getenv("TG_SESSION_PATH", "data/osint_worker")

    stats = {"scanned": 0, "matched": 0, "downloaded": 0, "skipped_dup": 0, "rejected": 0}
    out_dir = raw_root / src.source_id
    out_dir.mkdir(parents=True, exist_ok=True)

    date_from = (
        datetime.fromisoformat(src.date_from).replace(tzinfo=timezone.utc)
        if src.date_from else None
    )
    date_to = (
        datetime.fromisoformat(src.date_to).replace(hour=23, minute=59, second=59, tzinfo=timezone.utc)
        if src.date_to else None
    )
    last_id = db.get_checkpoint(src.source_id)
    min_id = int(last_id) if last_id else 0

    client = TelegramClient(session_name, api_id, api_hash, proxy=build_proxy_from_env())
    await client.connect()
    try:
        if not await client.is_user_authorized():
            raise RuntimeError(
                f"Telegram session '{session_name}' is not authorized. "
                "Run 'python -m src.auth_telegram' first."
            )

        entity = await client.get_entity(src.handle_or_query)
        # Якщо задані include_keywords — шукаємо на стороні сервера по кожному слову;
        # інакше скануємо всі відео каналу.
        search_queries: list[Optional[str]] = list(src.include_keywords) if src.include_keywords else [None]
        seen_msg_ids: set[int] = set()
        seen_group_ids: set[int] = set()
        newest_seen_id = min_id
        stopped_early = False

        for idx, query_term in enumerate(search_queries):
            if stopped_early:
                break
            if idx > 0:
                await asyncio.sleep(random.uniform(1.5, 3.0))

            iter_kwargs = {
                "filter": InputMessagesFilterVideo(),
                "min_id": min_id,
                "limit": 300,
            }
            if query_term:
                iter_kwargs["search"] = query_term

            async for msg in client.iter_messages(entity, **iter_kwargs):
                if msg.id in seen_msg_ids:
                    continue
                if date_to and msg.date and msg.date > date_to:
                    continue
                if date_from and msg.date and msg.date < date_from:
                    break

                gid = getattr(msg, "grouped_id", None)
                if gid and gid in seen_group_ids:
                    continue
                if gid:
                    seen_group_ids.add(gid)

                album_msgs = await _expand_album_messages(client, entity, msg)
                album_caption = " ".join(
                    (m.message or "").strip() for m in album_msgs if m.message
                ).strip()

                # Перевіряємо exclude_keywords один раз по спільному підпису всього альбому
                if any(ex.lower() in album_caption.lower() for ex in src.exclude_keywords):
                    for m in album_msgs:
                        seen_msg_ids.add(m.id)
                        newest_seen_id = max(newest_seen_id, m.id)
                    stats["rejected"] += 1
                    continue

                for item_msg in album_msgs:
                    if item_msg.id in seen_msg_ids:
                        continue
                    seen_msg_ids.add(item_msg.id)
                    stats["scanned"] += 1
                    newest_seen_id = max(newest_seen_id, item_msg.id)

                    if not item_msg.document:
                        continue
                    if db.post_exists("telegram", src.source_id, str(item_msg.id)):
                        stats["skipped_dup"] += 1
                        continue

                    video_attr = next(
                        (a for a in item_msg.document.attributes if isinstance(a, DocumentAttributeVideo)),
                        None,
                    )
                    if not video_attr or getattr(video_attr, "round_message", False):
                        continue

                    duration = video_attr.duration or 0
                    width = video_attr.w or 0
                    height = video_attr.h or 0
                    size_mb = (item_msg.document.size or 0) / (1024 * 1024)

                    if not (src.min_duration_sec <= duration <= src.max_duration_sec):
                        stats["rejected"] += 1
                        continue
                    if height < src.min_height_px or size_mb > src.max_file_size_mb:
                        stats["rejected"] += 1
                        continue

                    stats["matched"] += 1
                    if dry_run:
                        logger.info(
                            "[DRY-RUN] TG Match %s msg=%s grp=%s kw=%s dur=%ss %sx%s | %s",
                            src.source_id, item_msg.id, gid or "-", query_term,
                            duration, width, height,
                            album_caption.replace("\n", " ")[:60],
                        )
                        if stats["matched"] >= max_downloads:
                            stopped_early = True
                            break
                        continue

                    asset_id = make_asset_id("telegram", src.source_id, str(item_msg.id))
                    final_path = out_dir / f"{asset_id}.mp4"
                    part_path = out_dir / f"{asset_id}.mp4.part"

                    try:
                        
                        await asyncio.wait_for(
                            client.download_media(item_msg, file=str(part_path)),
                            timeout=120,
                        )
                        if not part_path.exists():
                            stats["rejected"] += 1
                            continue
                        if not part_path.exists():
                            stats["rejected"] += 1
                            continue

                        file_hash = sha256_file(part_path)
                        existing = db.binary_hash_exists(file_hash)

                        if existing:
                            part_path.unlink(missing_ok=True)
                            stats["skipped_dup"] += 1
                            logger.info("Binary duplicate skipped: msg=%s matches asset=%s", item_msg.id, existing)
                            continue

                        part_path.rename(final_path)
                        record = RawAssetRecord(
                            asset_id=asset_id,
                            source_id=src.source_id,
                            platform="telegram",
                            external_post_id=str(item_msg.id),
                            published_at=item_msg.date,
                            file_path=str(final_path),
                            sha256_file=file_hash,
                            duration_sec=float(duration),
                            width=int(width),
                            height=int(height),
                            target_cell_ids=[c.cell_id for c in plan.matched_cells],
                            caption_excerpt=album_caption[:300],
                        )
                        db.register_asset(record)
                        stats["downloaded"] += 1

                        await asyncio.sleep(random.uniform(1.5, 4.0))

                    except FloodWaitError as e:
                        part_path.unlink(missing_ok=True)
                        logger.warning("FloodWait %ss on %s", e.seconds, src.source_id)
                        await asyncio.sleep(e.seconds + 2)
                    except (asyncio.TimeoutError, ConnectionError, OSError) as e:
                        part_path.unlink(missing_ok=True)
                        stats["rejected"] += 1
                        logger.warning(
                            "Download failed/timed out on %s msg=%s: %s",
                            src.source_id, item_msg.id, e,
                        )

                    if stats["downloaded"] >= max_downloads:
                        stopped_early = True
                        break

                if stopped_early:
                    break

        # Оновлюємо чекпойнт лише якщо сканування дійшло до кінця без ліміту max_downloads
        if not dry_run and not stopped_early and newest_seen_id > min_id:
            db.update_checkpoint(src.source_id, str(newest_seen_id))
    finally:
        await client.disconnect()

    return stats