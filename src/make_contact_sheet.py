import argparse
import math
import sqlite3
from pathlib import Path
import cv2
import numpy as np


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
    ).fetchone()
    return row is not None


def build_sheets(
    db_path: Path,
    out_dir: Path,
    source_id: str | None = None,
    status: str | None = None,
    cols: int = 4,
    per_sheet: int = 24,
) -> None:
    if not source_id and not status:
        raise ValueError("Specify at least --source or --status")

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    has_screening = _table_exists(conn, "frame_screening")

    select_cols = (
        "f.frame_id, f.asset_id, f.source_id, f.file_path, f.laplacian_var, "
        "f.osd_static_ratio, f.status"
    )
    join_sql = ""
    if has_screening:
        select_cols += (
            ", s.aerial_score, s.reject_reason, s.predicted_biome, s.predicted_season"
        )
        join_sql = "LEFT JOIN frame_screening s ON s.frame_id = f.frame_id"

    where_clauses: list[str] = []
    params: list[str] = []
    if source_id:
        where_clauses.append("f.source_id = ?")
        params.append(source_id)
    if status:
        where_clauses.append("f.status = ?")
        params.append(status)

    where_sql = "WHERE " + " AND ".join(where_clauses)
    order_sql = (
        "ORDER BY s.aerial_score ASC, f.source_id, f.asset_id"
        if has_screening and status == "vlm_rejected"
        else "ORDER BY f.source_id, f.asset_id, f.timestamp_sec"
    )

    rows = conn.execute(
        f"SELECT {select_cols} FROM extracted_frames f {join_sql} {where_sql} {order_sql}",
        params,
    ).fetchall()
    conn.close()

    if not rows:
        print(f"No frames found (source={source_id}, status={status})")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    cell_w, img_h, bar_h = 340, 190, 38
    cell_h = img_h + bar_h

    if source_id and status:
        prefix = f"sheet_{source_id}_{status}"
    elif source_id:
        prefix = f"sheet_{source_id}"
    else:
        prefix = f"sheet_all_{status}"

    for sheet_idx in range(0, len(rows), per_sheet):
        chunk = rows[sheet_idx : sheet_idx + per_sheet]
        n_rows = math.ceil(len(chunk) / cols)
        canvas = np.full((n_rows * cell_h, cols * cell_w, 3), 25, dtype=np.uint8)

        for i, row in enumerate(chunk):
            r, c = divmod(i, cols)
            y0, x0 = r * cell_h, c * cell_w
            img = cv2.imread(row["file_path"])
            if img is not None:
                thumb = cv2.resize(img, (cell_w, img_h), interpolation=cv2.INTER_AREA)
                canvas[y0 + bar_h : y0 + cell_h, x0 : x0 + cell_w] = thumb

            line1 = f"vid:{row['asset_id'][:6]} | {row['source_id'][:18]} | lap:{row['laplacian_var']:.0f}"
            cv2.putText(
                canvas, line1, (x0 + 6, y0 + 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (235, 235, 235), 1, cv2.LINE_AA,
            )

            if has_screening and row["aerial_score"] is not None:
                if row["status"] == "vlm_rejected":
                    line2 = f"scr:{row['aerial_score']:.2f} | {row['reject_reason'] or 'rejected'}"
                    color = (110, 150, 255)
                else:
                    line2 = f"scr:{row['aerial_score']:.2f} | {row['predicted_biome']}/{row['predicted_season']}"
                    color = (130, 235, 130)
            else:
                line2 = f"osd:{row['osd_static_ratio']:.4f} | {row['status']}"
                color = (190, 190, 190)

            cv2.putText(
                canvas, line2[:46], (x0 + 6, y0 + 31),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA,
            )

        out_file = out_dir / f"{prefix}_{sheet_idx // per_sheet + 1}.jpg"
        cv2.imwrite(str(out_file), canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(f"Saved {out_file} ({len(chunk)} frames)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", default=None)
    p.add_argument("--status", default=None, help="Наприклад: vlm_rejected, vlm_clean, dedup_rejected")
    p.add_argument("--db", type=Path, default=Path("data/ops_state.db"))
    p.add_argument("--out-dir", type=Path, default=Path("data/audit"))
    args = p.parse_args()
    build_sheets(args.db, args.out_dir, source_id=args.source, status=args.status)