import hashlib
import html
import json
import logging
import os
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import yt_dlp

from src.matrix_manager import HarvestPlan
from src.schemas import RawAssetRecord
from src.state_db import StateDB

import xml.etree.ElementTree as ET
from curl_cffi import requests as cffi_requests

logger = logging.getLogger(__name__)

ARCTIC_SHIFT_URL = "https://arctic-shift.photon-reddit.com/api/posts/search"
DEFAULT_USER_AGENT = "osint_bridge_ops/0.1 (research dataset collector)"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def make_asset_id(platform: str, source_id: str, external_post_id: str) -> str:
    raw = f"{platform}:{source_id}:{external_post_id}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:24]


def _extract_reddit_video_info(post: dict) -> Optional[dict]:
    """Повертає чистий URL маніфесту DASHPlaylist.mpd без query-параметрів."""
    for candidate in [post, *(post.get("crosspost_parent_list") or [])]:
        if not isinstance(candidate, dict):
            continue
        rvid = None
        for media_key in ("secure_media", "media"):
            media = candidate.get(media_key)
            if isinstance(media, dict) and isinstance(media.get("reddit_video"), dict):
                rvid = media["reddit_video"]
                break

        dash_url = ""
        if rvid and rvid.get("dash_url"):
            dash_url = html.unescape(str(rvid["dash_url"])).split("?")[0]
        if not dash_url:
            raw_url = str(candidate.get("url_overridden_by_dest") or candidate.get("url") or "")
            if "v.redd.it/" in raw_url:
                base = raw_url.split("?")[0].rstrip("/")
                dash_url = f"{base}/DASHPlaylist.mpd"

        if dash_url:
            return {
                "dash_url": dash_url,
                "duration": float((rvid or {}).get("duration") or 0),
                "width": int((rvid or {}).get("width") or 0),
                "height": int((rvid or {}).get("height") or 0),
            }
    return None


def _download_from_dash_mpd(
    dash_url: str,
    dest_path: Path,
    min_height_px: int,
    max_file_size_mb: float,
    proxy_url: Optional[str] = None,
) -> Optional[int]:
    """Завантажує найкращий відеопотік MP4 із DASHPlaylist.mpd; повертає height або None."""
    headers = {
        "Referer": "https://www.reddit.com/",
        "Origin": "https://www.reddit.com",
    }
    proxies = {"http": proxy_url, "https": proxy_url} if proxy_url else None
    max_bytes = int(max_file_size_mb * 1024 * 1024)

    with cffi_requests.Session(impersonate="chrome") as s:
        mpd_resp = s.get(dash_url, headers=headers, proxies=proxies, timeout=20)
        if mpd_resp.status_code != 200:
            return None

        root = ET.fromstring(mpd_resp.text)
        tracks: list[tuple[int, int, str]] = []
        for aset in root.iter():
            if not aset.tag.endswith("AdaptationSet"):
                continue
            ctype = (aset.attrib.get("contentType") or "").lower()
            amime = (aset.attrib.get("mimeType") or "").lower()
            if ctype and ctype != "video":
                continue
            if amime and not amime.startswith("video/"):
                continue
            for rep in aset:
                if not rep.tag.endswith("Representation"):
                    continue
                rmime = (rep.attrib.get("mimeType") or amime).lower()
                if rmime and not rmime.startswith("video/"):
                    continue
                h = int(rep.attrib.get("height") or 0)
                bw = int(rep.attrib.get("bandwidth") or 0)
                for child in rep:
                    if child.tag.endswith("BaseURL") and child.text:
                        tracks.append((h, bw, urllib.parse.urljoin(dash_url, child.text.strip())))
                        break

        if not tracks:
            return None

        tracks.sort(key=lambda x: (x[0], x[1]), reverse=True)
        best_h, _, video_url = tracks[0]
        if best_h > 0 and best_h < min_height_px:
            return None

        total = 0
        rv = s.get(video_url, headers=headers, proxies=proxies, timeout=30, stream=True)
        try:
            if rv.status_code != 200:
                return None
            with open(dest_path, "wb") as f:
                for chunk in rv.iter_content(chunk_size=262144):
                    if not chunk:
                        continue
                    total += len(chunk)
                    if total > max_bytes:
                        return None
                    f.write(chunk)
        finally:
            rv.close()

        return best_h if total > 10_000 else None


def _fetch_subreddit_page(
    subreddit: str,
    limit: int = 100,
    before_ts: Optional[int] = None,
    proxy_url: Optional[str] = None,
) -> list[dict]:
    """Отримує одну сторінку свіжих постів сабреддіту за часовим індексом без важкого title-пошуку."""
    clean_sub = subreddit.strip().removeprefix("r/").strip("/")
    query_params: dict[str, str] = {
        "subreddit": clean_sub,
        "limit": str(limit),
        "sort": "desc",
    }
    if before_ts is not None:
        query_params["before"] = str(before_ts)

    url = f"{ARCTIC_SHIFT_URL}?{urllib.parse.urlencode(query_params)}"
    handlers = []
    if proxy_url:
        handlers.append(urllib.request.ProxyHandler({"http": proxy_url, "https": proxy_url}))
    opener = urllib.request.build_opener(*handlers)

    for attempt in range(1, 5):
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": os.getenv("REDDIT_USER_AGENT", DEFAULT_USER_AGENT),
                "Accept": "application/json",
            },
        )
        try:
            with opener.open(req, timeout=25) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
                data = payload.get("data", [])
                return [item for item in data if isinstance(item, dict)]
        except urllib.error.HTTPError as e:
            err_body = ""
            try:
                err_body = e.read().decode("utf-8", errors="ignore")[:160]
            except Exception:
                pass
            logger.warning(
                "Arctic Shift HTTP %s for r/%s (before=%s, try=%s): %s",
                e.code, clean_sub, before_ts, attempt, err_body,
            )
            if e.code in {422, 429, 500, 502, 503, 504} and attempt < 4:
                time.sleep(attempt * 5)
                continue
            return []
        except Exception as e:
            logger.warning(
                "Arctic Shift request failed for r/%s (before=%s, try=%s): %s",
                clean_sub, before_ts, attempt, e,
            )
            if attempt < 3:
                time.sleep(attempt * 2.5)
                continue
            return []
    return []


def _cleanup_tmp_files(out_dir: Path, prefix: str) -> None:
    for p in out_dir.glob(f"{prefix}.*"):
        p.unlink(missing_ok=True)


def harvest_reddit_source(
    plan: HarvestPlan,
    db: StateDB,
    raw_root: Path,
    max_downloads: int = 10,
    dry_run: bool = True,
    max_pages: int = 8,
) -> dict:
    src = plan.source
    stats = {"scanned": 0, "matched": 0, "downloaded": 0, "skipped_dup": 0, "rejected": 0}
    out_dir = raw_root / src.source_id
    out_dir.mkdir(parents=True, exist_ok=True)

    proxy_url = os.getenv("REDDIT_PROXY") or None
    date_from = (
        datetime.fromisoformat(src.date_from).replace(tzinfo=timezone.utc)
        if src.date_from else None
    )
    date_to = (
        datetime.fromisoformat(src.date_to).replace(hour=23, minute=59, second=59, tzinfo=timezone.utc)
        if src.date_to else None
    )

    before_ts: Optional[int] = int(date_to.timestamp()) if date_to else None
    seen_post_ids: set[str] = set()
    stopped_early = False

    for page in range(max_pages):
        if stopped_early:
            break
        if page > 0:
            time.sleep(random.uniform(4.5, 6.5))

        posts = _fetch_subreddit_page(
            src.handle_or_query,
            limit=50,
            before_ts=before_ts,
            proxy_url=proxy_url,
        )
        if not posts:
            break

        page_timestamps: list[int] = []

        for post in posts:
            post_id = str(post.get("id") or "")
            created_utc = post.get("created_utc")
            if created_utc is not None:
                page_timestamps.append(int(float(created_utc)))

            if not post_id or post_id in seen_post_ids:
                continue
            seen_post_ids.add(post_id)
            stats["scanned"] += 1

            published_at = (
                datetime.fromtimestamp(float(created_utc), tz=timezone.utc)
                if created_utc else datetime.now(timezone.utc)
            )
            if date_to and published_at > date_to:
                continue
            if date_from and published_at < date_from:
                stopped_early = True
                break

            if db.post_exists("reddit", src.source_id, post_id):
                stats["skipped_dup"] += 1
                continue

            vinfo = _extract_reddit_video_info(post)
            if not vinfo:
                continue

            title = (post.get("title") or "").strip()
            selftext = (post.get("selftext") or "").strip()
            caption = f"{title} {selftext}".strip()
            low_caption = caption.lower()

            if any(ex.lower() in low_caption for ex in src.exclude_keywords):
                stats["rejected"] += 1
                continue
            if src.include_keywords and not any(inc.lower() in low_caption for inc in src.include_keywords):
                continue

            duration = vinfo["duration"]
            width = vinfo["width"]
            height = vinfo["height"]

            if duration > 0 and not (src.min_duration_sec <= duration <= src.max_duration_sec):
                stats["rejected"] += 1
                continue
            if height > 0 and height < src.min_height_px:
                stats["rejected"] += 1
                continue

            stats["matched"] += 1
            dash_url = vinfo["dash_url"]

            if dry_run:
                logger.info(
                    "[DRY-RUN] Reddit Match %s id=%s dur=%ss %sx%s | %s",
                    src.source_id, post_id, int(duration), width, height, title[:70],
                )
                if stats["matched"] >= max_downloads:
                    stopped_early = True
                    break
                continue

            asset_id = make_asset_id("reddit", src.source_id, post_id)
            final_path = out_dir / f"{asset_id}.mp4"
            tmp_prefix = f"tmp_{asset_id}"

            ydl_opts = {
                "outtmpl": str(out_dir / f"{tmp_prefix}.%(ext)s"),
                "format": f"bestvideo[height>={src.min_height_px}]/bestvideo/best",
                "merge_output_format": "mp4",
                "socket_timeout": 20,
                "retries": 2,
                "quiet": True,
                "no_warnings": True,
                "noprogress": True,
                "http_headers": {
                    "Referer": "https://www.reddit.com/",
                    "Origin": "https://www.reddit.com",
                },
            }
            if proxy_url:
                ydl_opts["proxy"] = proxy_url

            try:
                info = {}
                downloaded_file: Optional[Path] = None
                direct_tmp = out_dir / f"{tmp_prefix}.mp4"
                parsed_h = _download_from_dash_mpd(
                    dash_url,
                    direct_tmp,
                    src.min_height_px,
                    src.max_file_size_mb,
                    proxy_url=proxy_url,
                )
                if parsed_h is not None and direct_tmp.exists():
                    downloaded_file = direct_tmp
                    if parsed_h > 0:
                        height = parsed_h
                else:
                    direct_tmp.unlink(missing_ok=True)
                    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                        info = ydl.extract_info(dash_url, download=True) or {}
                    candidates = [
                        p for p in out_dir.glob(f"{tmp_prefix}.*")
                        if p.suffix not in {".part", ".ytdl"} and p.is_file()
                    ]
                    if candidates:
                        downloaded_file = max(candidates, key=lambda p: p.stat().st_size)

                if not downloaded_file or not downloaded_file.exists():
                    _cleanup_tmp_files(out_dir, tmp_prefix)
                    stats["rejected"] += 1
                    continue

                size_mb = downloaded_file.stat().st_size / (1024 * 1024)
                if size_mb > src.max_file_size_mb:
                    _cleanup_tmp_files(out_dir, tmp_prefix)
                    stats["rejected"] += 1
                    continue

                file_hash = sha256_file(downloaded_file)
                existing = db.binary_hash_exists(file_hash)
                if existing:
                    _cleanup_tmp_files(out_dir, tmp_prefix)
                    stats["skipped_dup"] += 1
                    logger.info("Binary duplicate skipped: reddit=%s matches asset=%s", post_id, existing)
                    continue

                downloaded_file.rename(final_path)
                _cleanup_tmp_files(out_dir, tmp_prefix)

                final_dur = float(info.get("duration") or duration)
                final_w = int(info.get("width") or width)
                final_h = int(info.get("height") or height)

                record = RawAssetRecord(
                    asset_id=asset_id,
                    source_id=src.source_id,
                    platform="reddit",
                    external_post_id=post_id,
                    published_at=published_at,
                    file_path=str(final_path),
                    sha256_file=file_hash,
                    duration_sec=final_dur,
                    width=final_w,
                    height=final_h,
                    target_cell_ids=[c.cell_id for c in plan.matched_cells],
                    caption_excerpt=caption[:300],
                )
                db.register_asset(record)
                stats["downloaded"] += 1
                time.sleep(random.uniform(1.0, 2.0))

            except Exception as e:
                _cleanup_tmp_files(out_dir, tmp_prefix)
                stats["rejected"] += 1
                logger.warning("Reddit download failed for %s id=%s: %s", src.source_id, post_id, e)

            if stats["downloaded"] >= max_downloads:
                stopped_early = True
                break

        if not page_timestamps:
            break
        oldest_ts = min(page_timestamps)
        before_ts = oldest_ts - 1 if before_ts is not None and oldest_ts >= before_ts else oldest_ts
    time.sleep(4.0)
    return stats