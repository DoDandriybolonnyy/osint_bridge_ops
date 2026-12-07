import argparse
import shutil
import sqlite3
from pathlib import Path


def _connect(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


def _resolve_assets(
    conn: sqlite3.Connection,
    prefixes: list[str] | None,
    source_id: str | None,
    statuses: list[str] | None = None,
) -> list[sqlite3.Row]:
    if prefixes:
        rows: list[sqlite3.Row] = []
        seen: set[str] = set()
        for pref in prefixes:
            if len(pref) < 6:
                raise ValueError(f"Prefix '{pref}' is too short; use at least 6 chars.")
            matches = conn.execute(
                "SELECT * FROM raw_assets WHERE asset_id LIKE ?",
                (f"{pref}%",),
            ).fetchall()
            if not matches:
                print(f"[WARN] No asset found for prefix: {pref}")
            elif len(matches) > 1:
                raise ValueError(f"Ambiguous prefix '{pref}' matched {len(matches)} assets.")
            else:
                aid = matches[0]["asset_id"]
                if aid not in seen:
                    seen.add(aid)
                    rows.append(matches[0])
        return rows

    if not source_id:
        raise ValueError("Specify either --assets or --source.")

    query = "SELECT * FROM raw_assets WHERE source_id = ?"
    params: list[str] = [source_id]
    if statuses:
        placeholders = ",".join("?" for _ in statuses)
        query += f" AND status IN ({placeholders})"
        params.extend(statuses)
    return conn.execute(query, params).fetchall()


def _unlink_file(path_str: str, dry_run: bool) -> int:
    p = Path(path_str)
    if not p.exists():
        return 0
    size = p.stat().st_size
    if not dry_run:
        p.unlink(missing_ok=True)
    return size


def _cleanup_empty_dirs(frame_dir: Path, dry_run: bool) -> None:
    if not dry_run and frame_dir.exists() and frame_dir.is_dir():
        try:
            if not any(frame_dir.iterdir()):
                frame_dir.rmdir()
        except OSError:
            pass

def _table_exists(conn: sqlite3.Connection, table_name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
        (table_name,),
    ).fetchone()
    return row is not None


def _purge_asset_frames_db(conn: sqlite3.Connection, asset_id: str) -> int:
    """
    Видаляє кадри активу з урахуванням FK frame_dedup_index -> extracted_frames.
    Повертає кількість дублікатів з інших активів, повернутих у чергу 'extracted'.
    """
    requeued = 0
    if _table_exists(conn, "frame_dedup_index"):
        # 1. Знаходимо кадри інших активів, які посилалися на кадри цього активу
        orphaned = conn.execute(
            """
            SELECT d.frame_id
            FROM frame_dedup_index d
            JOIN extracted_frames f ON f.frame_id = d.frame_id
            WHERE f.asset_id != ?
              AND d.duplicate_of IN (
                  SELECT frame_id FROM extracted_frames WHERE asset_id = ?
              )
            """,
            (asset_id, asset_id),
        ).fetchall()

        if orphaned:
            orphan_ids = [r["frame_id"] for r in orphaned]
            placeholders = ",".join("?" for _ in orphan_ids)
            conn.execute(
                f"DELETE FROM frame_dedup_index WHERE frame_id IN ({placeholders})",
                orphan_ids,
            )
            conn.execute(
                f"UPDATE extracted_frames SET status = 'extracted' WHERE frame_id IN ({placeholders})",
                orphan_ids,
            )
            requeued = len(orphan_ids)

        # 2. Видаляємо записи індексу дедуплікації цього активу до очищення extracted_frames
        conn.execute(
            """
            DELETE FROM frame_dedup_index
            WHERE frame_id IN (
                SELECT frame_id FROM extracted_frames WHERE asset_id = ?
            )
            """,
            (asset_id,),
        )

    # 3. Безпечно видаляємо самі кадри
    conn.execute("DELETE FROM extracted_frames WHERE asset_id = ?", (asset_id,))
    return requeued

def _recompute_cell_progress(conn: sqlite3.Connection) -> None:
    """Синхронізує cell_progress із фактичною кількістю vlm_clean кадрів."""
    if not (_table_exists(conn, "cell_progress") and _table_exists(conn, "frame_screening")):
        return
    rows = conn.execute(
        """
        SELECT s.assigned_cell_id AS cell_id, COUNT(*) AS cnt
        FROM frame_screening s
        JOIN extracted_frames f ON f.frame_id = s.frame_id
        WHERE f.status = 'vlm_clean' AND s.assigned_cell_id IS NOT NULL
        GROUP BY s.assigned_cell_id
        """
    ).fetchall()
    conn.execute("DELETE FROM cell_progress")
    for r in rows:
        conn.execute(
            """
            INSERT INTO cell_progress (cell_id, collected_frames, updated_at)
            VALUES (?, ?, CURRENT_TIMESTAMP)
            """,
            (r["cell_id"], r["cnt"]),
        )


def cmd_rescreen(
    db_path: Path,
    prefixes: list[str] | None,
    source_id: str | None,
    all_sources: bool,
    statuses: list[str],
    execute: bool,
) -> None:
    """Скидає результати Кроку 5 (vlm_clean / vlm_rejected) назад у dedup_passed."""
    allowed = {"vlm_clean", "vlm_rejected"}
    invalid = set(statuses) - allowed
    if invalid:
        raise ValueError(f"Unsupported statuses for rescreen: {sorted(invalid)}")
    if not (prefixes or source_id or all_sources):
        raise ValueError("Specify --assets, --source, or --all.")

    dry_run = not execute
    mode = "EXECUTE" if execute else "DRY-RUN"

    with _connect(db_path) as conn:
        st_ph = ",".join("?" for _ in statuses)
        params: list[str] = list(statuses)
        where_parts = [f"status IN ({st_ph})"]

        if prefixes:
            assets = _resolve_assets(conn, prefixes, None)
            if not assets:
                print(f"=== RESET FOR RE-SCREENING ({mode}) | MATCHED FRAMES: 0 ===")
                return
            aids = [a["asset_id"] for a in assets]
            aid_ph = ",".join("?" for _ in aids)
            where_parts.append(f"asset_id IN ({aid_ph})")
            params.extend(aids)
        elif source_id:
            where_parts.append("source_id = ?")
            params.append(source_id)

        where_sql = " AND ".join(where_parts)
        rows = conn.execute(
            f"SELECT frame_id, asset_id, source_id, status FROM extracted_frames WHERE {where_sql}",
            params,
        ).fetchall()

        print(
            f"=== RESET FOR RE-SCREENING ({mode}) | STATUSES: {statuses} | MATCHED FRAMES: {len(rows)} ==="
        )
        if not rows:
            return

        by_group: dict[tuple[str, str], int] = {}
        for r in rows:
            key = (r["source_id"], r["status"])
            by_group[key] = by_group.get(key, 0) + 1
        for (src, st), cnt in sorted(by_group.items()):
            print(f"  [{mode}] {src:<26} | {st:<14} -> dedup_passed | frames={cnt}")

        if not dry_run:
            frame_ids = [r["frame_id"] for r in rows]
            has_screening = _table_exists(conn, "frame_screening")
            for i in range(0, len(frame_ids), 500):
                chunk = frame_ids[i : i + 500]
                ph = ",".join("?" for _ in chunk)
                if has_screening:
                    conn.execute(f"DELETE FROM frame_screening WHERE frame_id IN ({ph})", chunk)
                conn.execute(
                    f"UPDATE extracted_frames SET status = 'dedup_passed' WHERE frame_id IN ({ph})",
                    chunk,
                )
            _recompute_cell_progress(conn)

def cmd_status(db_path: Path, frames_root: Path) -> None:
    with _connect(db_path) as conn:
        print("=== RAW ASSETS BY SOURCE & STATUS ===")
        rows = conn.execute(
            """
            SELECT source_id, status, COUNT(*) AS cnt
            FROM raw_assets
            GROUP BY source_id, status
            ORDER BY source_id, status
            """
        ).fetchall()
        for r in rows:
            print(f"  {r['source_id']:<26} | {r['status']:<18} | {r['cnt']}")

        print("\n=== EXTRACTED FRAMES BY SOURCE ===")
        f_rows = conn.execute(
            """
            SELECT source_id, sensor_type, COUNT(*) AS frames,
                   SUM(osd_risk_flag) AS osd_flagged
            FROM extracted_frames
            GROUP BY source_id, sensor_type
            ORDER BY source_id
            """
        ).fetchall()
        for r in f_rows:
            print(
                f"  {r['source_id']:<26} | {r['sensor_type']:<14} | "
                f"frames={r['frames']:<4} | osd_flagged={r['osd_flagged']}"
            )

        print("\n=== RECENT ASSETS (for reject / reextract vid) ===")
        recent = conn.execute(
            """
            SELECT substr(r.asset_id, 1, 6) AS vid, r.source_id, r.status,
                   COUNT(f.frame_id) AS frames, r.caption_excerpt
            FROM raw_assets r
            LEFT JOIN extracted_frames f ON r.asset_id = f.asset_id
            GROUP BY r.asset_id
            ORDER BY r.downloaded_at DESC
            LIMIT 20
            """
        ).fetchall()
        for r in recent:
            print(
                f"  {r['vid']} | {r['source_id']:<24} | {r['status']:<15} | "
                f"f={r['frames']:<3} | {(r['caption_excerpt'] or '')[:55]}"
            )


def cmd_reject(
    db_path: Path,
    frames_root: Path,
    prefixes: list[str] | None,
    source_id: str | None,
    keep_raw: bool,
    execute: bool,
) -> None:
    dry_run = not execute
    mode = "EXECUTE" if execute else "DRY-RUN"
    freed_bytes = 0

    with _connect(db_path) as conn:
        assets = _resolve_assets(conn, prefixes, source_id)
        print(f"=== REJECT & BLACKLIST ({mode}) | MATCHED ASSETS: {len(assets)} ===")

        for a in assets:
            aid = a["asset_id"]
            frames = conn.execute(
                "SELECT file_path FROM extracted_frames WHERE asset_id = ?", (aid,)
            ).fetchall()

            for f in frames:
                freed_bytes += _unlink_file(f["file_path"], dry_run)

            asset_frame_dir = frames_root / a["source_id"] / aid
            if not dry_run and asset_frame_dir.exists():
                shutil.rmtree(asset_frame_dir, ignore_errors=True)

            if not keep_raw:
                freed_bytes += _unlink_file(a["file_path"], dry_run)

            requeued = 0
            if not dry_run:
                requeued = _purge_asset_frames_db(conn, aid)
                conn.execute(
                    "UPDATE raw_assets SET status = 'rejected_audit' WHERE asset_id = ?",
                    (aid,),
                )

            print(
                f"  [{mode}] {aid[:6]} ({a['source_id']}) -> rejected_audit | "
                f"del_frames={len(frames)} | del_raw={not keep_raw} | "
                f"requeued_dups={requeued} | {(a['caption_excerpt'] or '')[:50]}"
            )
        if not dry_run:
            _recompute_cell_progress(conn)    

    print(f"Total disk space freed: {freed_bytes / (1024 * 1024):.2f} MB")


def cmd_reextract(
    db_path: Path,
    frames_root: Path,
    prefixes: list[str] | None,
    source_id: str | None,
    execute: bool,
) -> None:
    dry_run = not execute
    mode = "EXECUTE" if execute else "DRY-RUN"

    with _connect(db_path) as conn:
        assets = _resolve_assets(
            conn, prefixes, source_id, statuses=["extracted", "rejected_quality"]
        )
        print(f"=== RESET FOR RE-EXTRACTION ({mode}) | CANDIDATES: {len(assets)} ===")

        for a in assets:
            aid = a["asset_id"]
            if not Path(a["file_path"]).exists():
                print(f"  [SKIP] {aid[:6]} raw file missing on disk ({a['file_path']}); cannot re-extract.")
                continue

            frames = conn.execute(
                "SELECT file_path FROM extracted_frames WHERE asset_id = ?", (aid,)
            ).fetchall()
            for f in frames:
                _unlink_file(f["file_path"], dry_run)

            _cleanup_empty_dirs(frames_root / a["source_id"] / aid, dry_run)

            requeued = 0
            if not dry_run:
                requeued = _purge_asset_frames_db(conn, aid)
                conn.execute(
                    "UPDATE raw_assets SET status = 'ingested' WHERE asset_id = ?", (aid,)
                )

            print(
                f"  [{mode}] {aid[:6]} ({a['source_id']}) -> ingested "
                f"(cleared {len(frames)} frames, requeued_dups={requeued})"
            )
        if not dry_run:
            _recompute_cell_progress(conn)    


def cmd_prune_raw(
    db_path: Path, statuses: list[str], execute: bool
) -> None:
    """Видаляє сирі відео з диска для вже оброблених або відхилених активів, залишаючи записи в БД."""
    dry_run = not execute
    mode = "EXECUTE" if execute else "DRY-RUN"
    freed_bytes = 0
    removed_count = 0

    with _connect(db_path) as conn:
        placeholders = ",".join("?" for _ in statuses)
        rows = conn.execute(
            f"SELECT asset_id, source_id, status, file_path FROM raw_assets WHERE status IN ({placeholders})",
            statuses,
        ).fetchall()

        print(f"=== PRUNE RAW FILES ({mode}) | STATUSES: {statuses} ===")
        for r in rows:
            p = Path(r["file_path"])
            if p.exists():
                freed_bytes += _unlink_file(str(p), dry_run)
                removed_count += 1
                print(f"  [{mode}] rm {r['file_path']} ({r['status']})")

    print(f"Raw files to remove: {removed_count} | Space freed: {freed_bytes / (1024 * 1024):.2f} MB")


def main() -> None:
    parser = argparse.ArgumentParser(description="OSINT Bridge DataOps Lifecycle CLI")
    parser.add_argument("--db", type=Path, default=Path("data/ops_state.db"))
    parser.add_argument("--frames-dir", type=Path, default=Path("data/frames"))
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="Зведена статистика БД і останні 20 активів")

    p_rej = sub.add_parser("reject", help="Відбракувати відео (блекліст у БД + очистка диска)")
    p_rej.add_argument("--assets", nargs="+", help="6+ символьні префікси asset_id (vid з контакт-листа)")
    p_rej.add_argument("--source", type=str, help="Відбракувати всі активи джерела")
    p_rej.add_argument("--keep-raw", action="store_true", help="Не видаляти сирий відеофайл із data/raw")
    p_rej.add_argument("--execute", action="store_true", help="Виконати реально (інакше dry-run)")

    p_re = sub.add_parser("reextract", help="Скинути статус в ingested для повторної нарізки")
    p_re.add_argument("--assets", nargs="+", help="6+ символьні префікси asset_id")
    p_re.add_argument("--source", type=str, help="Скинути всі extracted/rejected_quality активи джерела")
    p_re.add_argument("--execute", action="store_true", help="Виконати реально (інакше dry-run)")

    p_pr = sub.add_parser("prune-raw", help="Видалити сирі відеофайли з диска для економії SSD")
    p_pr.add_argument(
        "--statuses",
        nargs="+",
        default=["rejected_audit", "rejected_quality"],
        help="Які статуси очищати (додайте 'extracted', якщо повторна нарізка не потрібна)",
    )
    p_pr.add_argument("--execute", action="store_true", help="Виконати реально (інакше dry-run)")

    p_rs = sub.add_parser("rescreen", help="Скинути статус кадрів у dedup_passed для повторного Кроку 5")
    p_rs.add_argument("--assets", nargs="+", help="6+ символьні префікси asset_id")
    p_rs.add_argument("--source", type=str, help="Фільтр по source_id")
    p_rs.add_argument("--all", action="store_true", dest="all_sources", help="Скинути по всіх джерелах")
    p_rs.add_argument(
            "--statuses",
            nargs="+",
            default=["vlm_rejected"],
            help="Які статуси скидати: vlm_rejected, vlm_clean (за замовчуванням лише vlm_rejected)",
        )
    p_rs.add_argument("--execute", action="store_true", help="Виконати реально (інакше dry-run)")
    
    args = parser.parse_args()
    if args.cmd == "status":
        cmd_status(args.db, args.frames_dir)
    elif args.cmd == "reject":
        cmd_reject(args.db, args.frames_dir, args.assets, args.source, args.keep_raw, args.execute)
    elif args.cmd == "reextract":
        cmd_reextract(args.db, args.frames_dir, args.assets, args.source, args.execute)
    elif args.cmd == "prune-raw":
        cmd_prune_raw(args.db, args.statuses, args.execute)
    elif args.cmd == "rescreen":
        cmd_rescreen(args.db, args.assets, args.source, args.all_sources, args.statuses, args.execute)
        
    


if __name__ == "__main__":
    main()